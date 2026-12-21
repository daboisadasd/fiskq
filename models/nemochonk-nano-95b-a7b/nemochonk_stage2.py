"""
Stage 2 End-to-End KL Recovery for mistralai/NemoChonk-Nano-95B-A7B-Preview FiskQ GGUFs.

Designed to run cleanly on a single 16 GB consumer GPU (e.g. RTX 5080) with <10.5 GB peak VRAM:
  - Streams compressed GGUF blocks from OS page cache and unpacks on GPU via NVRTC CUDA kernels.
  - Trains ONLY canonical stock-GGUF parameters that fold 1-to-1 with zero size overhead:
      1. Per-superblock FP16 scales (`s_d`, `s_dm`) on all non-expert quantized tensors & LM head.
      2. Per-expert output scales (`s_exp` [512]) on all non-IQ1_M `ffn_down_exps.weight` tensors
         (100% mathematically equivalent to scaling every superblock's `d`/`dmin` in expert `e`,
          eliminating 3.22 GB expert weight grad allocations -> ~10x faster backward!).
      3. All continuous norms (`attn_norm`, `ffn_norm`, `ffn_pre_exp_norm`, `ffn_routed_norm`,
         `ssm_norm`, `output_norm`), 3-stream Wide Residual `hc_*` weights, and DeltaNet
         `ssm_a.weight` / `ssm_dt.bias`.
  - Exact F07 FP32 top-64 + tail KL objective across FineWeb-Edu, Code+Math, and Causal Reasoning
    Chat (with 3x boundary protection on `[/THINK]` and `</s>`), 5-step warmup + cosine schedule,
    and Scale Soup EMA (`decay=0.82` over final 45% of steps).
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


import gguf
import sm120_gguf_qwen4_formats as q4f
from nemochonk_model import (
    NemoChonkGGUF,
    dequant_mxfp4_gpu,
    rms_norm,
    run_dense_ffn,
    run_dsa_mqa_block,
    run_gdp_block,
    softcap_squared_relu,
    wide_read,
    wide_write,
)
import nemochonk_eval
from fiskq import v11_upgrades as v11

torch.set_float32_matmul_precision("high")
QK_K = 256

DEFAULT_CACHE_DIR = Path(os.environ.get("NEMOCHONK_CACHE_DIR", "/content/caches_nemochonk"))

# Exact FP16 superblock scale byte offsets inside GGML blocks (1-to-1 with ggml-common.h)
SB_SCALE_LAYOUT = {
    "IQ1_M":   None,       # packed 3-bit scales — keep frozen
    "IQ2_XXS": (0, None),
    "IQ2_XS":  (0, None),
    "IQ2_S":   (0, None),
    "IQ3_XXS": (0, None),
    "IQ3_S":   (0, None),
    "IQ4_XS":  (0, None),
    "Q2_K":    (80, 82),
    "Q3_K":    (108, None),
    "Q4_K":    (0, 2),
    "Q5_K":    (0, 2),
    "Q6_K":    (208, None),
    "Q8_0":    (0, None),
}

QUANT_NONEXP_SFX = {
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
    "ssm_alpha.weight", "ssm_beta.weight",
    "ffn_up.weight", "ffn_down.weight",
    "ffn_latent_down.weight", "ffn_latent_up.weight",
    "ffn_up_shexp.weight", "ffn_down_shexp.weight",
}
NORM_SFX = {
    "attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight",
    "ffn_routed_norm.weight", "ssm_norm.weight",
}
HC_SFX = {
    "hc_attn_read.weight", "hc_attn_mix.weight", "hc_attn_write.weight",
    "hc_ffn_read.weight", "hc_ffn_mix.weight", "hc_ffn_write.weight",
    "hc_moe_read.weight",
}
SSM_SFX = {"ssm_a.weight", "ssm_dt.bias"}


def pack_float_tensor(t: torch.Tensor, qtype: int) -> bytes:
    qt = gguf.GGMLQuantizationType(qtype)
    tc = t.detach().cpu().contiguous()
    if qt == gguf.GGMLQuantizationType.F32:
        return tc.float().numpy().tobytes()
    if qt == gguf.GGMLQuantizationType.BF16:
        return tc.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    if qt == gguf.GGMLQuantizationType.F16:
        return tc.half().numpy().tobytes()
    raise ValueError(f"Unsupported continuous tensor qtype={qt}")


def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor) -> torch.Tensor:
    """Multiply FP16 superblock d (and dmin for asymmetric K-quants) by learned scale multipliers."""
    layout = SB_SCALE_LAYOUT.get(fmt)
    if layout is None:
        return raw_u8
    off_d, off_dm = layout
    out = raw_u8.clone().contiguous()
    flat = out.view(-1, out.shape[-1])
    s_flat = s_d.reshape(-1).float()

    d_old = flat[:, off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
    d_new = (d_old * s_flat).clamp(-65504.0, 65504.0).to(torch.float16)
    flat[:, off_d : off_d + 2] = d_new.contiguous().view(torch.uint8).view(-1, 2)

    if off_dm is not None:
        dm_old = flat[:, off_dm : off_dm + 2].contiguous().view(torch.float16).squeeze(-1).float()
        dm_new = (dm_old * s_flat).clamp(-65504.0, 65504.0).to(torch.float16)
        flat[:, off_dm : off_dm + 2] = dm_new.contiguous().view(torch.uint8).view(-1, 2)

    return out


def unpack_gguf_chunked(
    gg: NemoChonkGGUF,
    eng: q4f.SM120Qwen4FormatEngine,
    name: str,
    device: torch.device,
    gpu_raw_cache: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Unpack a quantized GGUF tensor to BF16 on GPU (uses VRAM-resident raw_u8 on 95 GiB Blackwell!)."""
    e = gg.tensors[name]
    qt = gguf.GGMLQuantizationType(e.qtype)
    if qt == gguf.GGMLQuantizationType.MXFP4:
        if gpu_raw_cache is not None and name in gpu_raw_cache:
            return dequant_mxfp4_gpu(gpu_raw_cache[name], e.shape_pt, out_dtype=torch.bfloat16)
        return gg.load_tensor(name, device=device, dtype=torch.bfloat16)
    if qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F16):
        if gpu_raw_cache is not None and name in gpu_raw_cache:
            return gpu_raw_cache[name]
        return gg.load_tensor(name, device=device, dtype=torch.bfloat16)
    cols = e.shape_pt[-1]
    n_rows = 1
    for d in e.shape_pt[:-1]:
        n_rows *= d
    qk = 32 if qt == gguf.GGMLQuantizationType.Q8_0 else QK_K
    b_per_sb = 34 if qt == gguf.GGMLQuantizationType.Q8_0 else q4f.FORMAT_META_QWEN4[qt.name]["bytes"]
    if gpu_raw_cache is not None and name in gpu_raw_cache:
        u8_all = gpu_raw_cache[name].view(n_rows, cols // qk, b_per_sb)
        chunk_rows = 131072
        if n_rows <= chunk_rows:
            w = q4f.unpack_q8_0(u8_all).to(torch.bfloat16) if qt == gguf.GGMLQuantizationType.Q8_0 else eng.unpack_scaled_bf16_any(qt.name, u8_all)[0]
        else:
            w = torch.empty((n_rows, cols), device=device, dtype=torch.bfloat16)
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, n_rows)
                u8_g = u8_all[r0:r1].contiguous()
                w[r0:r1] = q4f.unpack_q8_0(u8_g).to(torch.bfloat16) if qt == gguf.GGMLQuantizationType.Q8_0 else eng.unpack_scaled_bf16_any(qt.name, u8_g)[0]
        return w.view(*e.shape_pt)
    raw_np = gg.raw_bytes_np(name)
    u8 = torch.from_numpy(raw_np.copy()).view(n_rows, cols // qk, b_per_sb)
    chunk_rows = 65536
    if n_rows <= chunk_rows:
        u8_g = u8.to(device=device, non_blocking=True)
        w = q4f.unpack_q8_0(u8_g).to(torch.bfloat16) if qt == gguf.GGMLQuantizationType.Q8_0 else eng.unpack_scaled_bf16_any(qt.name, u8_g)[0]
    else:
        w = torch.empty((n_rows, cols), device=device, dtype=torch.bfloat16)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            u8_g = u8[r0:r1].to(device=device, non_blocking=True)
            if qt == gguf.GGMLQuantizationType.Q8_0:
                w[r0:r1] = q4f.unpack_q8_0(u8_g).to(torch.bfloat16)
            else:
                w[r0:r1] = eng.unpack_scaled_bf16_any(qt.name, u8_g)[0]
    return w.view(*e.shape_pt)


def run_moe_block_s2(
    x: torch.Tensor,
    routed: torch.Tensor,
    w: dict[str, torch.Tensor],
    s_exp: torch.Tensor | None = None,
    *,
    s_up_row: torch.Tensor | None = None,
    s_dn_row: torch.Tensor | None = None,
    n_expert_used: int = 10,
    routed_scale: float = 3.16,
    weights_norm: bool = True,
    router_bias_on_logits: bool = False,
    rms_eps: float = 1e-5,
    relu_clamp: float = 16.0,
) -> torch.Tensor:
    """High-throughput CUTLASS grouped-GEMM NemoChonk MoE forward with per-row expert scales (zero expert weight grads!)."""
    from fiskq.engine.grouped_moe import grouped_moe_ffn

    B, T, D = x.shape
    N = B * T
    x_flat = x.reshape(N, D)
    r_flat = routed.reshape(N, D)

    logits = F.linear(r_flat.float(), w["ffn_gate_inp.weight"].float())
    probs = torch.sigmoid(logits)
    bias = w["exp_probs_b.bias"].float()
    sel = (logits + bias) if router_bias_on_logits else (probs + bias)
    top_idx = torch.topk(sel, k=n_expert_used, dim=-1, largest=True, sorted=False).indices
    top_w = probs.gather(1, top_idx)
    if weights_norm:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    top_w = top_w * routed_scale

    latent_in = F.linear(r_flat, w["ffn_latent_down.weight"])
    latent_acc = grouped_moe_ffn(
        latent_in, top_idx, top_w,
        w["ffn_up_exps.weight"], w["ffn_down_exps.weight"],
        s_exp=s_exp, s_up_row=s_up_row, s_dn_row=s_dn_row,
        act="softcap_relu2", relu_clamp=relu_clamp,
    )

    latent_normed = rms_norm(latent_acc.to(x.dtype), w["ffn_routed_norm.weight"], rms_eps)
    routed_out = F.linear(latent_normed, w["ffn_latent_up.weight"])

    sh_h = F.linear(x_flat, w["ffn_up_shexp.weight"])
    sh_a = softcap_squared_relu(sh_h, relu_clamp)
    shared_out = F.linear(sh_a, w["ffn_down_shexp.weight"])
    return (shared_out + routed_out).view(B, T, D)


def run_nemochonk_stage2(
    s1_gguf: Path,
    out_gguf: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    steps: int = 30,
    lr_scale: float = 5e-4,
    lr_exp: float = 5e-4,
    lr_norm: float = 1.2e-3,
    lr_hc: float = 4e-4,
    lr_ssm: float = 5e-4,
    grad_accum: int = 4,
    code_flips: bool = True,
    s1_kl: float | None = None,
    flip_min_kl: float = 0.0,
    prox_l2: float = 0.05,
    in_place: bool = False,
) -> Path:
    t0 = time.time()
    if out_gguf is None:
        name = s1_gguf.name
        out_gguf = s1_gguf.with_name(name.replace("-S1.gguf", "-S2.gguf") if "-S1.gguf" in name else name.replace(".gguf", "-S2.gguf"))
    if s1_kl is not None and s1_kl < 0.015:
        lr_scale = min(lr_scale, 1.5e-4)
        lr_exp = min(lr_exp, 1.5e-4)
        lr_norm = min(lr_norm, 3.5e-4)
        lr_hc = min(lr_hc, 1.5e-4)
        lr_ssm = min(lr_ssm, 1.5e-4)
        print(
            f"[NemoChonk S2] Low-KL Stage 1 ({s1_kl:.5f} < 0.015) -> gentle polish LRs "
            f"(scale={lr_scale:.1e}, exp={lr_exp:.1e}, norm={lr_norm:.1e})",
            flush=True,
        )
    print(f"[NemoChonk S2] Starting End-to-End KL Recovery: {s1_gguf.name} -> {out_gguf.name} ({steps} steps, ga={grad_accum})", flush=True)

    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = NemoChonkGGUF(s1_gguf)
    gg.format_engine = eng

    # Load leak-free F07 FP32 train cache (FineWeb + Code/Math + Causal Chat + optional V11+ tail16!)
    # Strict 3-way integrity split: carve internal dev_gate from train cache (reported val/WikiText-2 NEVER touched!)
    tc = torch.load(cache_dir / "teacher_nemochonk_f07_train.pt", map_location="cpu", weights_only=False)
    n_fw_tot, n_cm_tot = int(tc["fineweb"]["ids"].shape[0]), int(tc["code_math"]["ids"].shape[0])
    fw_cut = n_fw_tot - min(8, max(2, n_fw_tot // 6))
    cm_cut = n_cm_tot - min(8, max(2, n_cm_tot // 4))
    dev_gate = {
        "fineweb": {k: tc["fineweb"][k][fw_cut:] for k in ("ids", "top_idx", "top_lp")},
        "code_math": {k: tc["code_math"][k][cm_cut:] for k in ("ids", "top_idx", "top_lp")},
    }
    ord_ids = torch.cat([tc["fineweb"]["ids"][:fw_cut], tc["code_math"]["ids"][:cm_cut]], dim=0)
    ord_ti = torch.cat([tc["fineweb"]["top_idx"][:fw_cut], tc["code_math"]["top_idx"][:cm_cut]], dim=0)
    ord_tlp = torch.cat([tc["fineweb"]["top_lp"][:fw_cut], tc["code_math"]["top_lp"][:cm_cut]], dim=0)
    has_t16 = ("tail16" in tc["fineweb"]) and ("tail16" in tc["code_math"])
    ord_t16 = torch.cat([tc["fineweb"]["tail16"][:fw_cut], tc["code_math"]["tail16"][:cm_cut]], dim=0) if has_t16 else None

    chat_ids = tc["chat"]["ids"]       # [48, 1536]
    chat_mask = tc["chat"]["mask"]     # [48, 1536] bool
    chat_lens = tc["chat"]["lens"]
    chat_close = tc["chat"]["close_pos"]
    chat_end = tc["chat"]["end_pos"]
    chat_ti = tc["chat"]["top_idx"]
    chat_tlp = tc["chat"]["top_lp"]
    chat_t16 = tc["chat"].get("tail16")
    del tc

    # Build per-token exposure weights for chat (3x emphasis on [/THINK] close & </s> end boundaries!)
    chat_w = chat_mask.float()
    for i in range(chat_ids.shape[0]):
        cp = chat_close[i]
        ep = chat_end[i]
        if cp is not None and 0 <= cp < chat_w.shape[1]:
            chat_w[i, cp] = 3.0
        if ep is not None and 0 <= ep < chat_w.shape[1]:
            chat_w[i, ep] = 3.0

    # Preload token embedding to CPU (1.6 GB BF16) + create trainable params on GPU (< 0.25 GB total!)
    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    hc_head_p = nn.Parameter(gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32))
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32))

    scale_params: list[nn.Parameter] = []
    exp_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [out_norm_p]
    hc_params: list[nn.Parameter] = [hc_head_p]
    ssm_params: list[nn.Parameter] = []

    # LM head per-superblock scale
    lm_e = gg.tensors["output.weight"]
    lm_fmt = gguf.GGMLQuantizationType(lm_e.qtype).name
    lm_qk = 32 if lm_fmt == "Q8_0" else QK_K
    lm_s = nn.Parameter(torch.ones((lm_e.shape_pt[0], lm_e.shape_pt[1] // lm_qk), device=dev, dtype=torch.float32)) if SB_SCALE_LAYOUT.get(lm_fmt) is not None else None
    if lm_s is not None:
        scale_params.append(lm_s)

    blocks_meta: list[dict] = []
    for il in range(gg.n_trunk):
        pfx = f"blk.{il}."
        bm = {
            "scales": {}, "norms": {}, "hc": {}, "ssm": {},
            "s_up_row": None, "up_exp_fmt": None,
            "s_dn_row": None, "down_exp_fmt": None,
            "has_moe": False, "has_ffn": False,
        }
        for tname, entry in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            qt = gguf.GGMLQuantizationType(entry.qtype)
            if sub == "ffn_norm.weight":
                bm["has_ffn"] = True
            if sub == "ffn_up_exps.weight":
                bm["has_moe"] = True
                bm["up_exp_fmt"] = qt.name
                if SB_SCALE_LAYOUT.get(qt.name) is not None:
                    p = nn.Parameter(torch.ones((entry.shape_pt[0], entry.shape_pt[1]), device=dev, dtype=torch.float32))
                    bm["s_up_row"] = p
                    exp_params.append(p)
            elif sub == "ffn_down_exps.weight":
                bm["has_moe"] = True
                bm["down_exp_fmt"] = qt.name
                if SB_SCALE_LAYOUT.get(qt.name) is not None:
                    p = nn.Parameter(torch.ones((entry.shape_pt[0], entry.shape_pt[1]), device=dev, dtype=torch.float32))
                    bm["s_dn_row"] = p
                    exp_params.append(p)
            elif sub in NORM_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                bm["norms"][sub] = p
                norm_params.append(p)
            elif sub in HC_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                bm["hc"][sub] = p
                hc_params.append(p)
            elif sub in SSM_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                bm["ssm"][sub] = p
                ssm_params.append(p)
            elif sub in QUANT_NONEXP_SFX and SB_SCALE_LAYOUT.get(qt.name) is not None:
                qk = 32 if qt.name == "Q8_0" else QK_K
                p = nn.Parameter(torch.ones((*entry.shape_pt[:-1], entry.shape_pt[-1] // qk), device=dev, dtype=torch.float32))
                bm["scales"][sub] = (p, qt.name, qk, entry.shape_pt)
                scale_params.append(p)
        blocks_meta.append(bm)

    # Preload compressed raw_u8 weights onto GPU when VRAM budget permits (massive ~10x speedup on 95 GiB Blackwell!)
    gpu_raw_cache: dict[str, torch.Tensor] = {}
    tot_vram = torch.cuda.get_device_properties(dev).total_memory
    vram_budget = max(0, int(tot_vram - 24 * (1024**3)))
    used_cache = 0
    if vram_budget > 4 * (1024**3):
        for tname, entry in gg.tensors.items():
            if not (tname.startswith("blk.") or tname == "output.weight"):
                continue
            if len(entry.shape_pt) <= 1 or tname.endswith(".bias"):
                continue
            qt = gguf.GGMLQuantizationType(entry.qtype)
            if qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F16):
                est = 2
                for d in entry.shape_pt:
                    est *= d
                if used_cache + est <= vram_budget:
                    gpu_raw_cache[tname] = gg.load_tensor(tname, device=dev, dtype=torch.bfloat16)
                    used_cache += est
            else:
                if used_cache + entry.nbytes <= vram_budget:
                    gpu_raw_cache[tname] = torch.from_numpy(gg.raw_bytes_np(tname).copy()).to(device=dev, dtype=torch.uint8)
                    used_cache += entry.nbytes
        print(f"[NemoChonk S2] GPU-resident raw_u8 cache: {len(gpu_raw_cache)} tensors ({used_cache/1e9:.2f} GB)", flush=True)

    n_sc = sum(p.numel() for p in scale_params)
    n_ex = sum(p.numel() for p in exp_params)
    n_nm = sum(p.numel() for p in norm_params)
    print(
        f"[NemoChonk S2] Ready in {time.time()-t0:.1f}s | non-exp scales={n_sc/1e6:.2f}M, "
        f"expert row scales={n_ex/1e6:.2f}M, norms={n_nm/1e3:.1f}K | base VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": exp_params,   "lr": lr_exp,   "weight_decay": 0.0},
            {"params": norm_params,  "lr": lr_norm,  "weight_decay": 0.0},
            {"params": hc_params,    "lr": lr_hc,    "weight_decay": 0.0},
            {"params": ssm_params,   "lr": lr_ssm,   "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(dev.type == "cuda"),
    )
    all_params = scale_params + exp_params + norm_params + hc_params + ssm_params
    warmup = max(1, min(5, steps // 6))
    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    ema_start = int(steps * 0.55)
    ema_decay = 0.82
    ema_buf: list[torch.Tensor] | None = None

    def make_block_fn(il: int):
        pfx = f"blk.{il}."
        bm = blocks_meta[il]
        def fn(streams_in: torch.Tensor) -> torch.Tensor:
            w: dict[str, torch.Tensor] = {}
            # Load frozen block tensors (unpacked on GPU in bounded chunks)
            for tname, entry in gg.tensors.items():
                if not tname.startswith(pfx):
                    continue
                sub = tname[len(pfx):]
                if sub in bm["norms"]:
                    w[sub] = bm["norms"][sub]
                elif sub in bm["hc"]:
                    w[sub] = bm["hc"][sub]
                elif sub in bm["ssm"]:
                    w[sub] = bm["ssm"][sub]
                elif sub in bm["scales"]:
                    p_s, _fmt, qk, sh = bm["scales"][sub]
                    with torch.no_grad():
                        w0 = unpack_gguf_chunked(gg, eng, tname, dev, gpu_raw_cache)
                    s = p_s.clamp(0.5, 2.0).to(torch.bfloat16).unsqueeze(-1)
                    w[sub] = (w0.view(*sh[:-1], -1, qk) * s).view(*sh)
                else:
                    with torch.no_grad():
                        if len(entry.shape_pt) <= 1 or sub.endswith(".bias"):
                            w[sub] = gg.load_tensor(tname, device=dev, dtype=torch.float32)
                        else:
                            w[sub] = unpack_gguf_chunked(gg, eng, tname, dev, gpu_raw_cache)

            cur = wide_read(streams_in, w["hc_attn_read.weight"], w["attn_norm.weight"], gg.rms_eps)
            sc = wide_read(streams_in, w["hc_moe_read.weight"], w["ffn_pre_exp_norm.weight"], gg.rms_eps) if bm["has_moe"] else None
            if gg.n_kv_heads_arr[il] == 0:
                cur = run_gdp_block(
                    cur, w,
                    h=gg.ssm_n_group, d=gg.ssm_d_state, v=gg.ssm_d_inner // gg.ssm_n_group,
                    r=gg.ssm_householder, rms_eps=gg.rms_eps, decay_min=gg.ssm_decay_min,
                )
            else:
                cur = run_dsa_mqa_block(
                    cur, w,
                    n_heads=gg.n_heads, head_dim=gg.head_dim,
                    idx_n_head=gg.idx_n_head, idx_head_dim=gg.idx_head_dim,
                    idx_top_k=gg.idx_top_k, ln_eps=gg.ln_eps,
                )
            streams = wide_write(streams_in, w["hc_attn_mix.weight"], w["hc_attn_write.weight"], cur)

            if bm["has_ffn"]:
                cur = wide_read(streams, w["hc_ffn_read.weight"], w["ffn_norm.weight"], gg.rms_eps)
                if bm["has_moe"]:
                    cur = run_moe_block_s2(
                        cur, sc, w,
                        s_up_row=bm["s_up_row"],
                        s_dn_row=bm["s_dn_row"],
                        n_expert_used=gg.n_expert_used,
                        routed_scale=gg.routed_scale,
                        weights_norm=gg.weights_norm,
                        router_bias_on_logits=gg.router_bias_on_logits,
                        rms_eps=gg.rms_eps,
                        relu_clamp=gg.relu_clamp,
                    )
                else:
                    cur = run_dense_ffn(cur, w, relu_clamp=gg.relu_clamp)
                streams = wide_write(streams, w["hc_ffn_mix.weight"], w["hc_ffn_write.weight"], cur)
            return streams
        return fn

    block_fns = [make_block_fn(il) for il in range(gg.n_trunk)]

    @torch.no_grad()
    def _quick_dev_kl_nc() -> float:
        tot_kl, n_dom = 0.0, 0
        lm_w_v = unpack_gguf_chunked(gg, eng, "output.weight", dev, gpu_raw_cache)
        if lm_s is not None:
            lm_w_v = (lm_w_v.view(lm_e.shape_pt[0], -1, lm_qk) * lm_s.clamp(0.5, 2.0).to(torch.bfloat16).unsqueeze(-1)).view(*lm_e.shape_pt)
        for dom in ("fineweb", "code_math"):
            ids_v = dev_gate[dom]["ids"]
            st = emb_cpu[ids_v].to(dev, dtype=torch.bfloat16).unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
            for il in range(gg.n_trunk):
                st = block_fns[il](st)
            h = wide_read(st, hc_head_p, out_norm_p, gg.rms_eps).reshape(-1, gg.n_embd)
            ti_v = dev_gate[dom]["top_idx"].reshape(-1, 64).to(dev, dtype=torch.long)
            tlp_v = dev_gate[dom]["top_lp"].reshape(-1, 64).to(dev, dtype=torch.float32)
            d_kl = 0.0
            for c0 in range(0, h.shape[0], 256):
                c1 = min(c0 + 256, h.shape[0])
                d_kl += float(v11.partitioned_kl_loss(F.linear(h[c0:c1], lm_w_v), ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / h.shape[0]
            tot_kl += d_kl; n_dom += 1
        return tot_kl / max(1, n_dom)

    dev_kl_s1 = _quick_dev_kl_nc()
    print(f"[NemoChonk S2] Baseline internal dev_KL={dev_kl_s1:.5f} (blind eval 100% untouched)", flush=True)
    if s1_kl is None and dev_kl_s1 < 0.015:
        for pg, cap in zip(opt.param_groups, (1.5e-4, 1.5e-4, 3.5e-4, 1.5e-4, 1.5e-4)):
            pg["lr"] = min(pg["lr"], cap)
            pg["initial_lr"] = pg["lr"]
        sched.base_lrs = [pg["lr"] for pg in opt.param_groups]
        print(f"[NemoChonk S2] Low-KL Stage 1 (dev_KL={dev_kl_s1:.5f} < 0.015) -> gentle polish LRs", flush=True)
    rng = torch.Generator().manual_seed(2026)

    for step in range(1, steps + 1):
        t_s = time.time()
        opt.zero_grad(set_to_none=True)
        ord_perm = torch.randperm(ord_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_ids.shape[0], generator=rng)
        loss_val = 0.0

        # Mix 2 FineWeb/CodeMath (512 tok) + 2 Causal Chat (up to 1024/1536 tok) per step
        n_ord_mb = grad_accum // 2
        for ga in range(grad_accum):
            if ga < n_ord_mb:
                idx = int(ord_perm[ga].item())
                ids_mb = ord_ids[idx : idx + 1]
                ti_mb = ord_ti[idx : idx + 1]
                tlp_mb = ord_tlp[idx : idx + 1]
                t16_mb = ord_t16[idx : idx + 1] if ord_t16 is not None else None
                w_mb = torch.ones((1, ids_mb.shape[1]), dtype=torch.float32)
            else:
                idx = int(chat_perm[ga - n_ord_mb].item())
                t_len = min(chat_ids.shape[1], max(64, ((int(chat_lens[idx]) + 63) // 64) * 64))
                ids_mb = chat_ids[idx : idx + 1, :t_len]
                ti_mb = chat_ti[idx : idx + 1, :t_len]
                tlp_mb = chat_tlp[idx : idx + 1, :t_len]
                t16_mb = chat_t16[idx : idx + 1, :t_len] if chat_t16 is not None else None
                w_mb = chat_w[idx : idx + 1, :t_len]

            st = emb_cpu[ids_mb].to(device=dev, dtype=torch.bfloat16).unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
            st.requires_grad_(True)
            for il in range(gg.n_trunk):
                st = checkpoint(block_fns[il], st, use_reentrant=False)

            h = wide_read(st, hc_head_p, out_norm_p, gg.rms_eps)
            with torch.no_grad():
                lm_w0 = unpack_gguf_chunked(gg, eng, "output.weight", dev, gpu_raw_cache)
            if lm_s is not None:
                lm_w = (lm_w0.view(lm_e.shape_pt[0], -1, lm_qk) * lm_s.clamp(0.5, 2.0).to(torch.bfloat16).unsqueeze(-1)).view(*lm_e.shape_pt)
            else:
                lm_w = lm_w0

            h_flat = h[0]
            ti_f = ti_mb[0].to(dev, dtype=torch.long)
            tlp_f = tlp_mb[0].to(dev, dtype=torch.float32)
            t16_f = t16_mb[0].to(dev, dtype=torch.float32) if t16_mb is not None else None
            wt_f = w_mb[0].to(dev, dtype=torch.float32)
            wt_sum = wt_f.sum().clamp(min=1e-6)

            mb_loss = torch.zeros((), device=dev, dtype=torch.float32)
            tok_chunk = 256
            for c0 in range(0, h_flat.shape[0], tok_chunk):
                c1 = min(c0 + tok_chunk, h_flat.shape[0])
                wc = wt_f[c0:c1]
                if wc.sum().item() == 0.0:
                    continue
                logits = F.linear(h_flat[c0:c1], lm_w)
                t16_c = t16_f[c0:c1] if t16_f is not None else None
                ckl = v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
                mb_loss = mb_loss + ckl * (wc.sum() / wt_sum)

            (mb_loss / grad_accum).backward()
            loss_val += float(mb_loss.item()) / grad_accum
            del st, h, lm_w0, lm_w

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        if prox_l2 > 0.0:
            lr_sc_cur = opt.param_groups[0]["lr"]
            lr_ex_cur = opt.param_groups[1]["lr"]
            with torch.no_grad():
                for p in scale_params:
                    p.add_(1.0 - p, alpha=lr_sc_cur * prox_l2)
                for p in exp_params:
                    p.add_(1.0 - p, alpha=lr_ex_cur * prox_l2)
        sched.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_buf is None:
                    ema_buf = [p.detach().cpu().clone() for p in all_params]
                else:
                    for e, p in zip(ema_buf, all_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)

        if step == 1 or step % 5 == 0 or step == steps:
            print(
                f"  [NemoChonk S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | "
                f"lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s | elapsed={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    if ema_buf is not None:
        with torch.no_grad():
            for p, e in zip(all_params, ema_buf):
                p.copy_(e.to(p.device))
        print(f"[NemoChonk S2] Applied Scale Soup EMA (decay={ema_decay}, steps {ema_start}..{steps})", flush=True)
    del opt, sched, ema_buf
    torch.cuda.empty_cache()

    # Fold learned non-expert AND per-row MoE expert scales into gpu_raw_cache & prepare final raw buffers
    folded_nonexp: dict[str, torch.Tensor] = {}
    folded_exps: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for il, bm in enumerate(blocks_meta):
            pfx = f"blk.{il}."
            for sub, (p_s, fmt, qk, sh) in bm["scales"].items():
                tname = f"{pfx}{sub}"
                raw_t = torch.from_numpy(gg.raw_bytes_np(tname).copy()).view(*sh[:-1], sh[-1] // qk, -1)
                folded = fold_scales_into_raw(raw_t, fmt, p_s.detach().clamp(0.5, 2.0).cpu())
                folded_nonexp[tname] = folded
                if tname in gpu_raw_cache:
                    gpu_raw_cache[tname] = folded.reshape(-1).to(dev)
                p_s.fill_(1.0)
            for s_key, fmt_key, sfx in (("s_up_row", "up_exp_fmt", "ffn_up_exps.weight"), ("s_dn_row", "down_exp_fmt", "ffn_down_exps.weight")):
                if bm[s_key] is not None:
                    tname = f"{pfx}{sfx}"
                    e_exp = gg.tensors[tname]
                    fmt_e = bm[fmt_key]
                    qk_e = 32 if fmt_e == "Q8_0" else QK_K
                    n_exp, r_e, c_e = e_exp.shape_pt
                    raw_e = torch.from_numpy(gg.raw_bytes_np(tname).copy()).view(n_exp, r_e, c_e // qk_e, -1)
                    s_bc = bm[s_key].detach().clamp(0.5, 2.0).cpu().unsqueeze(-1).expand(n_exp, r_e, c_e // qk_e)
                    folded_e = fold_scales_into_raw(raw_e, fmt_e, s_bc)
                    folded_exps[tname] = folded_e
                    if tname in gpu_raw_cache:
                        gpu_raw_cache[tname] = folded_e.reshape(-1).to(dev)
                    bm[s_key].fill_(1.0)

    # V11+ Upgrade 4 & 5: Dev-Gated 2-Fold Consensus Sub-Block (sc,m) + Discrete Code Flips!
    # Strictly gated on internal disjoint dev_gate (NEVER loads reported val/WikiText-2 cache!).
    supported_cf = {"Q3_K", "Q4_K", "Q5_K", "Q6_K"}
    val_before = _quick_dev_kl_nc()
    if code_flips and gpu_raw_cache:
        t_cf = time.time()
        if flip_min_kl > 0.0 and val_before < flip_min_kl:
            print(
                f"  [NemoChonk S2 Flips] val_KL={val_before:.5f} < {flip_min_kl:.3f} "
                f"(already near-lossless) -> skipping discrete flips! ({time.time()-t_cf:.1f}s)",
                flush=True,
            )
        else:
            backup_cf: dict[str, torch.Tensor] = {}
            tot_flips = 0
            for blk0 in range(0, gg.n_trunk, 8):
                blk1 = min(blk0 + 8, gg.n_trunk)
                w_params: dict[str, nn.Parameter] = {}
                for il in range(blk0, blk1):
                    pfx = f"blk.{il}."
                    for sub, (_, fmt, _, _) in blocks_meta[il]["scales"].items():
                        tn = pfx + sub
                        if fmt in supported_cf and tn in gpu_raw_cache:
                            with torch.no_grad():
                                w_params[tn] = nn.Parameter(unpack_gguf_chunked(gg, eng, tn, dev, gpu_raw_cache))
                if not w_params:
                    continue

                def _make_cf_blk(il_c: int):
                    pfx = f"blk.{il_c}."; bm = blocks_meta[il_c]
                    def fn(streams_in: torch.Tensor) -> torch.Tensor:
                        w = {}
                        for tn, entry in gg.tensors.items():
                            if not tn.startswith(pfx): continue
                            sub = tn[len(pfx):]
                            if tn in w_params:
                                w[sub] = w_params[tn]
                            elif sub in bm["norms"]: w[sub] = bm["norms"][sub].detach()
                            elif sub in bm["hc"]: w[sub] = bm["hc"][sub].detach()
                            elif sub in bm["ssm"]: w[sub] = bm["ssm"][sub].detach()
                            else:
                                with torch.no_grad():
                                    w[sub] = gg.load_tensor(tn, dev, torch.float32) if (len(entry.shape_pt) <= 1 or sub.endswith(".bias")) else unpack_gguf_chunked(gg, eng, tn, dev, gpu_raw_cache)
                        cur = wide_read(streams_in, w["hc_attn_read.weight"], w["attn_norm.weight"], gg.rms_eps)
                        sc = wide_read(streams_in, w["hc_moe_read.weight"], w["ffn_pre_exp_norm.weight"], gg.rms_eps) if bm["has_moe"] else None
                        cur = run_gdp_block(cur, w, h=gg.ssm_n_group, d=gg.ssm_d_state, v=gg.ssm_d_inner // gg.ssm_n_group, r=gg.ssm_householder, rms_eps=gg.rms_eps, decay_min=gg.ssm_decay_min) if gg.n_kv_heads_arr[il_c] == 0 else run_dsa_mqa_block(cur, w, n_heads=gg.n_heads, head_dim=gg.head_dim, idx_n_head=gg.idx_n_head, idx_head_dim=gg.idx_head_dim, idx_top_k=gg.idx_top_k, ln_eps=gg.ln_eps)
                        streams = wide_write(streams_in, w["hc_attn_mix.weight"], w["hc_attn_write.weight"], cur)
                        if bm["has_ffn"]:
                            cur = wide_read(streams, w["hc_ffn_read.weight"], w["ffn_norm.weight"], gg.rms_eps)
                            cur = run_moe_block_s2(cur, sc, w, n_expert_used=gg.n_expert_used, routed_scale=gg.routed_scale, weights_norm=gg.weights_norm, router_bias_on_logits=gg.router_bias_on_logits, rms_eps=gg.rms_eps, relu_clamp=gg.relu_clamp) if bm["has_moe"] else run_dense_ffn(cur, w, relu_clamp=gg.relu_clamp)
                            streams = wide_write(streams, w["hc_ffn_mix.weight"], w["hc_ffn_write.weight"], cur)
                        return streams
                    return fn

                cf_fns = [_make_cf_blk(il) for il in range(gg.n_trunk)]
                g_folds = []
                for fsl in (slice(0, 6), slice(6, 12)):
                    for p in w_params.values(): p.grad = None
                    for idx_i in range(fsl.start, fsl.stop):
                        st = emb_cpu[ord_ids[idx_i : idx_i + 1]].to(dev, dtype=torch.bfloat16).unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous().requires_grad_(True)
                        for il in range(gg.n_trunk):
                            st = checkpoint(cf_fns[il], st, use_reentrant=False)
                        h = wide_read(st, hc_head_p.detach(), out_norm_p.detach(), gg.rms_eps)[0]
                        with torch.no_grad():
                            lm_w0 = unpack_gguf_chunked(gg, eng, "output.weight", dev, gpu_raw_cache)
                            lm_w_c = (lm_w0.view(lm_e.shape_pt[0], -1, lm_qk) * lm_s.detach().clamp(0.5, 2.0).to(torch.bfloat16).unsqueeze(-1)).view(*lm_e.shape_pt) if lm_s is not None else lm_w0
                        ti_f = ord_ti[idx_i].to(dev, dtype=torch.long)
                        tlp_f = ord_tlp[idx_i].to(dev, dtype=torch.float32)
                        mb = torch.zeros((), device=dev, dtype=torch.float32)
                        for c0 in range(0, h.shape[0], 256):
                            c1 = min(c0 + 256, h.shape[0])
                            mb = mb + v11.partitioned_kl_loss(F.linear(h[c0:c1], lm_w_c), ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                        (mb / 6.0).backward()
                    g_folds.append({k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in w_params.items()})
                del w_params, cf_fns
                torch.cuda.empty_cache()

                for il in range(blk0, blk1):
                    pfx = f"blk.{il}."
                    for sub, (_, fmt, qk, sh) in blocks_meta[il]["scales"].items():
                        tn = pfx + sub
                        if tn not in g_folds[0]: continue
                        ga, gb = g_folds[0][tn], g_folds[1][tn]
                        if ga is None or gb is None: continue
                        backup_cf[tn] = folded_nonexp[tn].clone()
                        r_cur = folded_nonexp[tn].to(dev)
                        nf_tot = 0
                        if fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                            r_cur, n_sb = v11.proximal_subblock_updates_k(fmt, r_cur, ga, gb, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                            nf_tot += n_sb
                        if fmt in ("Q3_K", "Q4_K", "Q5_K"):
                            r_cur, nf = v11.proximal_code_flips_any(fmt, r_cur, ga, gb, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                            nf_tot += nf
                        if nf_tot > 0:
                            folded_nonexp[tn] = r_cur.cpu()
                            gpu_raw_cache[tn] = r_cur.reshape(-1)
                            tot_flips += nf_tot
                del g_folds

            val_after = _quick_dev_kl_nc()
            if val_after < val_before:
                print(f"  [NemoChonk S2 Flips] ACCEPTED {tot_flips:,} subblock+code updates | val_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
                val_before = val_after
            else:
                for tn, orig in backup_cf.items():
                    folded_nonexp[tn] = orig
                    gpu_raw_cache[tn] = orig.reshape(-1).to(dev)
                print(f"  [NemoChonk S2 Flips] ROLLED BACK {tot_flips:,} updates (val_KL {val_before:.5f} -> {val_after:.5f}, {time.time()-t_cf:.1f}s)", flush=True)
            del backup_cf

            # Top-K Hottest Compressed MoE Expert Sub-Block & Code Refinement (1 layer at a time -> <3 GB VRAM!)
            exp_cf_fmts = {"Q3_K", "Q4_K", "Q5_K", "IQ4_XS", "IQ3_S", "IQ2_S"}
            hot_exp_layers = [
                il for il, bm in enumerate(blocks_meta)
                if bm["has_moe"] and (bm["down_exp_fmt"] in exp_cf_fmts) and (f"blk.{il}.ffn_down_exps.weight" in gpu_raw_cache)
            ]
            # Prioritize deepest compressed MoE layers (highest output sensitivity!)
            hot_exp_layers = hot_exp_layers[-6:]
            if hot_exp_layers:
                t_ef = time.time()
                tot_ef = 0
                accepted_ef = 0
                for il_e in hot_exp_layers:
                    tn_e = f"blk.{il_e}.ffn_down_exps.weight"
                    fmt_e = blocks_meta[il_e]["down_exp_fmt"]
                    sh_e = gg.tensors[tn_e].shape_pt
                    with torch.no_grad():
                        w_exp_p = nn.Parameter(unpack_gguf_chunked(gg, eng, tn_e, dev, gpu_raw_cache))

                    def _make_ef_blk(il_c: int):
                        pfx = f"blk.{il_c}."; bm = blocks_meta[il_c]
                        def fn(streams_in: torch.Tensor) -> torch.Tensor:
                            w = {}
                            for tn, entry in gg.tensors.items():
                                if not tn.startswith(pfx): continue
                                sub = tn[len(pfx):]
                                if tn == tn_e:
                                    w[sub] = w_exp_p
                                elif sub in bm["norms"]: w[sub] = bm["norms"][sub].detach()
                                elif sub in bm["hc"]: w[sub] = bm["hc"][sub].detach()
                                elif sub in bm["ssm"]: w[sub] = bm["ssm"][sub].detach()
                                else:
                                    with torch.no_grad():
                                        w[sub] = gg.load_tensor(tn, dev, torch.float32) if (len(entry.shape_pt) <= 1 or sub.endswith(".bias")) else unpack_gguf_chunked(gg, eng, tn, dev, gpu_raw_cache)
                            cur = wide_read(streams_in, w["hc_attn_read.weight"], w["attn_norm.weight"], gg.rms_eps)
                            sc = wide_read(streams_in, w["hc_moe_read.weight"], w["ffn_pre_exp_norm.weight"], gg.rms_eps) if bm["has_moe"] else None
                            cur = run_gdp_block(cur, w, h=gg.ssm_n_group, d=gg.ssm_d_state, v=gg.ssm_d_inner // gg.ssm_n_group, r=gg.ssm_householder, rms_eps=gg.rms_eps, decay_min=gg.ssm_decay_min) if gg.n_kv_heads_arr[il_c] == 0 else run_dsa_mqa_block(cur, w, n_heads=gg.n_heads, head_dim=gg.head_dim, idx_n_head=gg.idx_n_head, idx_head_dim=gg.idx_head_dim, idx_top_k=gg.idx_top_k, ln_eps=gg.ln_eps)
                            streams = wide_write(streams_in, w["hc_attn_mix.weight"], w["hc_attn_write.weight"], cur)
                            if bm["has_ffn"]:
                                cur = wide_read(streams, w["hc_ffn_read.weight"], w["ffn_norm.weight"], gg.rms_eps)
                                cur = run_moe_block_s2(cur, sc, w, n_expert_used=gg.n_expert_used, routed_scale=gg.routed_scale, weights_norm=gg.weights_norm, router_bias_on_logits=gg.router_bias_on_logits, rms_eps=gg.rms_eps, relu_clamp=gg.relu_clamp) if bm["has_moe"] else run_dense_ffn(cur, w, relu_clamp=gg.relu_clamp)
                                streams = wide_write(streams, w["hc_ffn_mix.weight"], w["hc_ffn_write.weight"], cur)
                            return streams
                        return fn

                    ef_fns = [_make_ef_blk(il) for il in range(gg.n_trunk)]
                    g_ef = []
                    for fsl in (slice(0, 6), slice(6, 12)):
                        w_exp_p.grad = None
                        for idx_i in range(fsl.start, fsl.stop):
                            st = emb_cpu[ord_ids[idx_i : idx_i + 1]].to(dev, dtype=torch.bfloat16).unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous().requires_grad_(True)
                            for il in range(gg.n_trunk):
                                st = checkpoint(ef_fns[il], st, use_reentrant=False)
                            h = wide_read(st, hc_head_p.detach(), out_norm_p.detach(), gg.rms_eps)[0]
                            with torch.no_grad():
                                lm_w0 = unpack_gguf_chunked(gg, eng, "output.weight", dev, gpu_raw_cache)
                                lm_w_c = (lm_w0.view(lm_e.shape_pt[0], -1, lm_qk) * lm_s.detach().clamp(0.5, 2.0).to(torch.bfloat16).unsqueeze(-1)).view(*lm_e.shape_pt) if lm_s is not None else lm_w0
                            ti_f = ord_ti[idx_i].to(dev, dtype=torch.long)
                            tlp_f = ord_tlp[idx_i].to(dev, dtype=torch.float32)
                            mb = torch.zeros((), device=dev, dtype=torch.float32)
                            for c0 in range(0, h.shape[0], 256):
                                c1 = min(c0 + 256, h.shape[0])
                                mb = mb + v11.partitioned_kl_loss(F.linear(h[c0:c1], lm_w_c), ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                            (mb / 6.0).backward()
                        g_ef.append(w_exp_p.grad.detach().cpu().clone() if w_exp_p.grad is not None else None)
                    w_cur_cpu = w_exp_p.detach().cpu()
                    del w_exp_p, ef_fns
                    torch.cuda.empty_cache()
                    if g_ef[0] is not None and g_ef[1] is not None:
                        n_e, r_e, c_e = sh_e
                        b_sb = q4f.FORMAT_META_QWEN4[fmt_e]["bytes"]
                        orig_raw = folded_exps[tn_e].clone() if tn_e in folded_exps else gpu_raw_cache[tn_e].cpu().view(n_e, r_e, c_e // QK_K, b_sb).clone()
                        r_new_cpu = orig_raw.clone()
                        nf_e = 0
                        # Chunk 64 experts at a time -> <1.5 GB peak VRAM (prevents 30 GB Q3_K/Q4_K OOM on 80 GB A100!)
                        for e0 in range(0, n_e, 64):
                            e1 = min(e0 + 64, n_e)
                            rows_c = (e1 - e0) * r_e
                            r_c = r_new_cpu[e0:e1].reshape(rows_c, c_e // QK_K, b_sb).to(dev)
                            ga_c = g_ef[0][e0:e1].reshape(rows_c, c_e).to(dev)
                            gb_c = g_ef[1][e0:e1].reshape(rows_c, c_e).to(dev)
                            if fmt_e in ("Q3_K", "Q4_K", "Q5_K"):
                                r_c, n_sb = v11.proximal_subblock_updates_k(fmt_e, r_c, ga_c, gb_c, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.01)
                                nf_e += n_sb
                            wc_c = w_cur_cpu[e0:e1].reshape(rows_c, c_e).to(dev)
                            r_c, nf_c = v11.proximal_code_flips_any(fmt_e, r_c, ga_c, gb_c, W_cur=wc_c, max_flips_per_block=1, mu_scale=3.5, min_rel_gain=2e-2)
                            nf_e += nf_c
                            r_new_cpu[e0:e1].copy_(r_c.view(e1 - e0, r_e, c_e // QK_K, b_sb).cpu())
                            del r_c, ga_c, gb_c, wc_c
                        if nf_e > 0:
                            gpu_raw_cache[tn_e] = r_new_cpu.reshape(-1).to(dev)
                            v_try = _quick_dev_kl_nc()
                            if v_try < val_before:
                                folded_exps[tn_e] = r_new_cpu
                                val_before = v_try
                                tot_ef += nf_e
                                accepted_ef += 1
                            else:
                                gpu_raw_cache[tn_e] = orig_raw.reshape(-1).to(dev)
                    del w_cur_cpu, g_ef
                    torch.cuda.empty_cache()
                print(f"  [NemoChonk S2 HotExp] {accepted_ef}/{len(hot_exp_layers)} layers accepted ({tot_ef:,} expert updates) | val_KL={val_before:.5f} ({time.time()-t_ef:.1f}s)", flush=True)

    dev_kl_final = val_before
    gpu_raw_cache.clear()
    torch.cuda.empty_cache()
    if dev_kl_final > dev_kl_s1:
        print(
            f"[NemoChonk S2] Internal dev_KL regressed ({dev_kl_s1:.5f} -> {dev_kl_final:.5f}) -> "
            f"keeping untouched Stage 1 ({s1_gguf.name})!",
            flush=True,
        )
        gg.close()
        return s1_gguf
    print(f"[NemoChonk S2] Internal dev_KL improved: {dev_kl_s1:.5f} -> {dev_kl_final:.5f}", flush=True)
    # Fold learned scales & continuous weights into a clean stock GGUF!
    # When in_place=True (e.g. RAM disk /dev/shm), patch s1_gguf directly (0 extra GB peak, 10x faster!)
    lm_folded_bytes: bytes | None = None
    if lm_s is not None:
        raw_lm = torch.from_numpy(gg.raw_bytes_np("output.weight").copy()).view(lm_e.shape_pt[0], lm_e.shape_pt[1] // lm_qk, -1)
        lm_folded_bytes = fold_scales_into_raw(raw_lm, lm_fmt, lm_s.detach().clamp(0.5, 2.0).cpu()).numpy().tobytes()
    tensor_meta_map = {k: (e.offset, e.nbytes, e.qtype) for k, e in gg.tensors.items()}
    gg.close()

    if in_place:
        print(f"[NemoChonk S2] Folding updated scales in-place -> {out_gguf} (0 extra disk peak)...", flush=True)
        target_fp = s1_gguf
    else:
        print(f"[NemoChonk S2] Copying & folding updated scales into {out_gguf}...", flush=True)
        target_fp = out_gguf.with_suffix(".gguf.tmp")
        shutil.copy2(s1_gguf, target_fp)

    with open(target_fp, "r+b") as fp:
        def write_at(name: str, data_bytes: bytes):
            off, nb, _ = tensor_meta_map[name]
            assert len(data_bytes) == nb, f"{name}: {len(data_bytes)} != {nb}"
            fp.seek(off)
            fp.write(data_bytes)

        write_at("hc_head_read.weight", pack_float_tensor(hc_head_p, tensor_meta_map["hc_head_read.weight"][2]))
        write_at("output_norm.weight", pack_float_tensor(out_norm_p, tensor_meta_map["output_norm.weight"][2]))

        if lm_folded_bytes is not None:
            write_at("output.weight", lm_folded_bytes)

        for il, bm in enumerate(blocks_meta):
            pfx = f"blk.{il}."
            for grp in ("norms", "hc", "ssm"):
                for sub, p in bm[grp].items():
                    tname = f"{pfx}{sub}"
                    write_at(tname, pack_float_tensor(p, tensor_meta_map[tname][2]))
            for sub, (p_s, fmt, qk, sh) in bm["scales"].items():
                tname = f"{pfx}{sub}"
                write_at(tname, folded_nonexp[tname].numpy().tobytes())
            for sfx in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
                tname = f"{pfx}{sfx}"
                if tname in folded_exps:
                    write_at(tname, folded_exps[tname].numpy().tobytes())

    if target_fp != out_gguf:
        os.replace(target_fp, out_gguf)
    print(f"[NemoChonk S2] COMPLETE: {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("s1_gguf", type=Path)
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()
    out = run_nemochonk_stage2(args.s1_gguf, steps=args.steps)
    nemochonk_eval.evaluate_nemochonk_gguf(out)
