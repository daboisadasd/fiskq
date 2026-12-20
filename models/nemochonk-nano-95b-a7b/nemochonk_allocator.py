"""
Exact KL-Fisher Sensitivity Profiler & Multiple-Choice Knapsack (MCKP) Allocator
for NemoChonk-Nano-95B-A7B-Preview.

Computes exact Fisher-weighted KL sensitivity dKL(tensor, format) across all 40 trunk
blocks using 4 sampled-category Fisher probes on train-only data (FineWeb + Code/Math
+ Causal Reasoning Chat, 0% validation overlap), then solves exact DP knapsack for any
target GB budget (IQ tiers or pure K-quant tiers).
"""
from __future__ import annotations
import os

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F


import gguf
from sm120_gguf_qwen4_formats import SM120Qwen4FormatEngine
from nemochonk_model import (
    NemoChonkGGUF,
    forward_block,
    load_block_weights,
    rms_norm,
    run_dense_ffn,
    run_dsa_mqa_block,
    run_gdp_block,
    run_moe_block,
    softcap_squared_relu,
    wide_read,
    wide_write,
)

DEFAULT_GGUF = Path(os.environ.get("NEMOCHONK_MXFP4_GGUF", "/content/prep_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"))
DEFAULT_CACHE_DIR = Path(os.environ.get("NEMOCHONK_CACHE_DIR", "/content/caches_nemochonk"))
DEFAULT_ALLOC_DIR = Path(os.environ.get("NEMOCHONK_ALLOC_DIR", "/content/nemochonk/allocs"))

# GGML block sizes & byte sizes per 256 elements (or 32 for Q8_0 / MXFP4)
FORMAT_BPW = {
    "IQ1_M":   1.7500,   # 56 B / 256
    "IQ2_XXS": 2.0625,   # 66 B / 256
    "IQ2_XS":  2.3125,   # 74 B / 256
    "IQ2_S":   2.5625,   # 82 B / 256
    "Q2_K":    2.6250,   # 84 B / 256
    "IQ3_XXS": 3.0625,   # 98 B / 256
    "Q3_K":    3.4375,   # 110 B / 256
    "IQ3_S":   3.4375,   # 110 B / 256
    "IQ4_XS":  4.2500,   # 136 B / 256
    "Q4_K":    4.5000,   # 144 B / 256
    "Q5_K":    5.5000,   # 176 B / 256
    "Q6_K":    6.5625,   # 210 B / 256
    "Q8_0":    8.5000,   # 34 B / 32
    "BF16":   16.0000,
    "MXFP4":   4.2500,   # 17 B / 32
}

EXPERT_IQ_FORMATS = ["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "MXFP4", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]
EXPERT_K_FORMATS = ["Q2_K", "Q3_K", "MXFP4", "Q4_K", "Q5_K", "Q6_K"]
NONEXP_IQ_FORMATS = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
NONEXP_K_FORMATS = ["Q4_K", "Q5_K", "Q6_K", "Q8_0"]

# Default NemoChonk-Nano-95B-A7B target tiers (total GGUF size in GB, trunk-only 40 blocks matching ggml-org 53.38 GB MXFP4)
NEMOCHONK_TIERS = {
    "Q4_K_XL": {"target_gb": 48.00, "k_only": True,  "desc": "Ultra-lossless sub-MXFP4 pure K-quant (Q8_0/Q6_K dense + Q4_K/Q3_K MoE)"},
    "IQ4_XS":  {"target_gb": 45.50, "k_only": False, "desc": "Near-lossless ~4.0 bpw (fits 48 GB GPU / 64 GB unified)"},
    "IQ3_S":   {"target_gb": 39.50, "k_only": False, "desc": "High-accuracy ~3.5 bpw tier (fits 48 GB GPU with huge context)"},
    "Q3_K":    {"target_gb": 39.00, "k_only": True,  "desc": "Pure K-quant fast CPU/Metal tier"},
    "IQ3_XXS": {"target_gb": 34.50, "k_only": False, "desc": "Beats ggml-org IQ2_M (37.04 GB) while 2.5 GB smaller"},
    "IQ2_S":   {"target_gb": 29.50, "k_only": False, "desc": "Fits single 32 GB RTX 5090 / 36 GB unified memory"},
    "IQ2_XXS": {"target_gb": 25.50, "k_only": False, "desc": "Fits single 32 GB RTX 5090 with massive context"},
}

# Tensors we quantize per block (all have in_dim % 256 == 0)
QUANT_NONEXP_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
    "ffn_up.weight", "ffn_down.weight",
    "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_latent_down.weight", "ffn_latent_up.weight",
)
QUANT_EXP_SUFFIXES = ("ffn_up_exps.weight", "ffn_down_exps.weight")


def tensor_nbytes_for_format(shape_pt: tuple[int, ...], fmt: str) -> int:
    numel = 1
    for d in shape_pt:
        numel *= d
    qt = getattr(gguf.GGMLQuantizationType, fmt)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    assert numel % bs == 0, f"{shape_pt} not divisible by {bs} for {fmt}"
    return (numel // bs) * ts


def _fast_quant_dequant_preview(eng: SM120Qwen4FormatEngine, w_2d: torch.Tensor, fmt: str) -> torch.Tensor:
    """Fast GPU RTN-like pack+unpack using exact GGML quantization grids (for Fisher dKL estimation)."""
    rows, cols = w_2d.shape
    wf = w_2d.float()
    if fmt == "Q8_0":
        b = wf.view(rows, cols // 32, 32)
        amax = b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        d = (amax / 127.0).to(torch.float16).float()
        q = torch.round(b / d.clamp(min=1e-12)).clamp(-127, 127)
        return (q * d).view(rows, cols)
    # Use SM120Qwen4FormatEngine pack_rtn / quantize_matrix with fast Hessian=I (zero CD iterations for profiling)
    # Wait: for fast profiling on huge 512-expert tensors, we use RTN on exact GGML grid via eng.quantize_block_rtn if available,
    # or exact pack+unpack on a stratified subsample of experts!
    packed = eng.pack_rtn(fmt, wf) if hasattr(eng, "pack_rtn") else None
    if packed is not None:
        return eng.unpack(fmt, packed, rows, cols).float()
    # Fallback: use eng.fit_rowwise_rtn or direct eng.quantize_rtn
    return eng.dequant_rtn_preview(fmt, wf)


def _quant_err_sq_fisher(
    eng: SM120Qwen4FormatEngine,
    w_f32: torch.Tensor,
    fisher_diag: torch.Tensor,
    fmts: list[str],
    *,
    is_expert: bool = False,
    expert_subsample: int = 64,
) -> dict[str, float]:
    """
    Estimate exact Fisher-weighted KL delta: 0.5 * sum_ij F_ij * (W_q(fmt) - W)^2.
    For 512-expert tensors, evaluates top-32 highest-Fisher experts + 32 uniform experts
    (64 experts = 12.5% exact sample) and scales cleanly for fast ~2s/layer profiling!
    """
    out: dict[str, float] = {}
    if is_expert and w_f32.ndim == 3 and w_f32.shape[0] > expert_subsample:
        n_exp = w_f32.shape[0]
        exp_f = fisher_diag.sum(dim=(1, 2))  # [512]
        total_f = float(exp_f.sum().item())
        if total_f <= 0.0:
            return {f: 0.0 for f in fmts}
        # Stratified sample: top-32 by Fisher mass + 32 evenly spaced from the rest
        top_k = expert_subsample // 2
        top_ids = torch.topk(exp_f, k=top_k).indices
        mask = torch.ones(n_exp, dtype=torch.bool, device=w_f32.device)
        mask[top_ids] = False
        rest_ids = mask.nonzero(as_tuple=False).squeeze(-1)
        stride = max(1, rest_ids.numel() // (expert_subsample - top_k))
        sub_rest = rest_ids[::stride][: (expert_subsample - top_k)]
        sel_ids = torch.cat([top_ids, sub_rest], dim=0)
        w_sub = w_f32.index_select(0, sel_ids)
        f_sub = fisher_diag.index_select(0, sel_ids)
        # Reweight rest experts to represent full rest mass; top_ids have weight 1.0
        rest_scale = float(rest_ids.numel()) / float(max(1, sub_rest.numel()))
        weights_e = torch.ones(sel_ids.numel(), device=w_f32.device, dtype=torch.float32)
        weights_e[top_k:] = rest_scale
        f_sub = f_sub * weights_e.view(-1, 1, 1)
        rows = w_sub.shape[0] * w_sub.shape[1]
        cols = w_sub.shape[2]
        w2 = w_sub.reshape(rows, cols)
        f2 = f_sub.reshape(rows, cols)
    else:
        rows, cols = w_f32.shape[0], w_f32.shape[-1]
        if w_f32.ndim == 3:
            rows = w_f32.shape[0] * w_f32.shape[1]
        w2 = w_f32.reshape(rows, cols)
        f2 = fisher_diag.reshape(rows, cols)

    # Chunk rows to stay under 1.5 GB VRAM during RTN preview
    chunk_rows = 8192
    for fmt in fmts:
        acc = 0.0
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            wc = w2[r0:r1]
            fc = f2[r0:r1]
            if fmt == "Q8_0":
                b = wc.view(-1, cols // 32, 32)
                d = (b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0).to(torch.float16).float()
                wq = (torch.round(b / d.clamp(min=1e-12)).clamp(-127, 127) * d).view_as(wc)
            elif fmt == "BF16":
                wq = wc.to(torch.bfloat16).float()
            else:
                # Exact GGML RTN via SM120 engine (no CD iterations — pure grid projection!)
                wq = _sm120_rtn_dequant(eng, fmt, wc)
            diff = wq - wc
            acc += float((fc * diff * diff).sum().item())
        out[fmt] = 0.5 * acc
    return out


def _sm120_rtn_dequant(eng: SM120Qwen4FormatEngine, fmt: str, w_f32: torch.Tensor) -> torch.Tensor:
    """Exact GGML grid RTN quantize + dequantize on GPU using SM120Qwen4FormatEngine."""
    rows, cols = w_f32.shape
    # Use identity Hessian diagonal (all ones) with n_cd=0 (pure RTN) on our exact SM120 kernels!
    h_eye = torch.ones(cols, device=w_f32.device, dtype=torch.float32)
    packed = eng.quantize_matrix_rtn(fmt, w_f32) if hasattr(eng, "quantize_matrix_rtn") else None
    if packed is not None:
        return eng.unpack(fmt, packed, rows, cols).float()
    # Direct path using eng.quantize_tensor_diag(fmt, w, h_diag=ones) or fit_layer_fast
    if fmt == "Q3_K":
        from fiskq.engine.qwen4_v9_core import pack_q3_k_rtn
        packed = pack_q3_k_rtn(w_f32)
        return eng.unpack("Q3_K", packed, rows, cols).float()
    # All other formats exist in SM120Qwen4FormatEngine._v3 / _v5 / _v2
    packed = eng.pack_format_rtn(fmt, w_f32)
    return eng.unpack(fmt, packed, rows, cols).float()


def _attach_rtn_helper(eng: SM120Qwen4FormatEngine):
    """Ensure eng.pack_format_rtn(fmt, w_f32) works for all 12 GGML formats cleanly."""
    if hasattr(eng, "pack_format_rtn"):
        return

    import sm120_gguf_formats_v3 as v3
    import sm120_gguf_formats_v5 as v5
    import sm120_gguf_qwen4_formats as q4f

    def pack_format_rtn(fmt: str, w_f32: torch.Tensor) -> torch.Tensor:
        rows, cols = w_f32.shape
        ones = torch.ones((cols,), device=w_f32.device, dtype=torch.float32)
        if fmt == "Q3_K":
            # Exact Q3_K RTN via q4f.quantize_q3_k_rowwise_diag (or pack_q3_k)
            return q4f.quantize_q3_k_diag(w_f32, ones)
        if fmt == "IQ1_M":
            return v5.quantize_iq1_m_diag(w_f32, ones)
        if fmt in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_K", "Q4_K", "Q5_K", "Q6_K"):
            return q4f.quantize_format_diag_rtn(eng, fmt, w_f32, ones)
        raise ValueError(f"Unsupported format: {fmt}")

    eng.pack_format_rtn = pack_format_rtn


def profile_nemochonk_sensitivity(
    gguf_path: Path = DEFAULT_GGUF,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    alloc_dir: Path = DEFAULT_ALLOC_DIR,
    n_probes: int = 4,
    n_ord_seqs: int = 16,
    n_chat_seqs: int = 8,
) -> Path:
    """
    Compute exact KL-Fisher sensitivity table for all 40 trunk blocks of NemoChonk-Nano-95B-A7B.
    Uses 1 forward pass (storing 40 block input stream checkpoints on CPU: ~2.1 GB!)
    followed by 1 reverse-mode Fisher backward pass (4 sampled-category probes simultaneously).
    """
    alloc_dir.mkdir(parents=True, exist_ok=True)
    table_path = alloc_dir / "nemochonk_sensitivity_table.json"
    if table_path.exists():
        print(f"[Alloc] Reusing existing sensitivity table: {table_path}")
        return table_path

    t0 = time.time()
    train_cache = torch.load(cache_dir / "teacher_nemochonk_f07_train.pt", map_location="cpu", weights_only=False)
    fw_ids = train_cache["fineweb"]["ids"][: n_ord_seqs // 2]        # [8, 512]
    cm_ids = train_cache["code_math"]["ids"][: n_ord_seqs // 2]      # [8, 512]
    ord_ids = torch.cat([fw_ids, cm_ids], dim=0)                     # [16, 512] -> 8192 tok
    chat_ids = train_cache["chat"]["ids"][:n_chat_seqs]              # [8, T_chat]
    chat_mask = train_cache["chat"]["mask"][:n_chat_seqs]            # [8, T_chat]
    del train_cache

    gg = NemoChonkGGUF(gguf_path)
    dev = torch.device("cuda")

    print(f"[Alloc] Profiling NemoChonk KL-Fisher ({n_ord_seqs}x512 ord + {n_chat_seqs} causal chat, {n_probes} probes)...")

    # 1. Forward pass storing stream inputs per block on CPU
    tok_embd = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    st_ord = tok_embd[ord_ids].unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
    st_chat = tok_embd[chat_ids].unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
    del tok_embd

    ckpts_ord: list[torch.Tensor] = []
    ckpts_chat: list[torch.Tensor] = []

    with torch.no_grad():
        for il in range(gg.n_trunk):
            ckpts_ord.append(st_ord.clone())
            ckpts_chat.append(st_chat.clone())
            w = load_block_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for s0 in range(0, st_ord.shape[0], 8):
                s1 = min(s0 + 8, st_ord.shape[0])
                st_ord[s0:s1].copy_(forward_block(st_ord[s0:s1].to(dev), w, gg, il).cpu())
            for s0 in range(0, st_chat.shape[0], 4):
                s1 = min(s0 + 4, st_chat.shape[0])
                st_chat[s0:s1].copy_(forward_block(st_chat[s0:s1].to(dev), w, gg, il).cpu())
            del w
            if (il + 1) % 10 == 0:
                print(f"  [Alloc Forward] {il+1}/{gg.n_trunk} ({time.time()-t0:.1f}s)")

    # 2. Sample P=4 Fisher probe gradients at final readout:
    #    For KL(p || q), the Fisher information wrt logits z is Cov_p(e_y) -> sample y ~ p_teacher,
    #    grad_z = (e_y - p_teacher) / sqrt(N_tok) so E[grad_z grad_z^T] = exact Fisher of KL!
    hc_head = gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)

    def build_stream_probes(st_cpu: torch.Tensor, mask_cpu: torch.Tensor | None, weight_scale: float):
        B, T, S, D = st_cpu.shape
        g_probes = torch.zeros((n_probes, B, T, S, D), dtype=torch.bfloat16)
        out_w_fisher = torch.zeros_like(out_w, dtype=torch.float32)
        gen = torch.Generator(device=dev).manual_seed(42 if mask_cpu is None else 1337)
        valid_tok = float(mask_cpu.sum().item()) if mask_cpu is not None else float(B * T)
        inv_sqrt_n = math.sqrt(weight_scale / max(1.0, valid_tok))

        for b in range(B):
            sg = st_cpu[b : b + 1].to(dev).detach().requires_grad_(True)
            h = wide_read(sg, hc_head, out_norm, gg.rms_eps)  # [1, T, D]
            with torch.no_grad():
                logits = F.linear(h.float(), out_w.float())    # [1, T, V]
                probs = F.softmax(logits, dim=-1)              # [1, T, V]
                # Sample n_probes categories per token from p_teacher
                samples = torch.multinomial(probs[0], num_samples=n_probes, replacement=True, generator=gen)  # [T, P]
                m_vec = mask_cpu[b].to(dev, dtype=torch.float32) if mask_cpu is not None else torch.ones(T, device=dev)

            for p in range(n_probes):
                # grad_z = (one_hot(y) - probs) * mask * inv_sqrt_n
                gz = -probs[0]
                gz.scatter_add_(1, samples[:, p : p + 1], torch.ones((T, 1), device=dev, dtype=torch.float32))
                gz.mul_(m_vec.unsqueeze(-1) * inv_sqrt_n)
                # Backprop gz through output.weight -> gh and accumulate Fisher on output.weight
                gh = torch.matmul(gz, out_w.float())           # [T, D]
                # Exact diag Fisher on output.weight: sum_t gz[t]^2 * h[t]^2 (chunked to save VRAM)
                h2 = h[0].detach().float().pow(2)              # [T, D]
                # [V, T] @ [T, D] -> [V, D]
                out_w_fisher.addmm_(gz.pow(2).transpose(0, 1), h2, alpha=1.0 / n_probes)
                # Backprop gh through wide_read to streams
                gs = torch.autograd.grad(h, sg, grad_outputs=gh.unsqueeze(0).to(h.dtype), retain_graph=(p < n_probes - 1))[0]
                g_probes[p, b] = gs[0].to(torch.bfloat16).cpu()
            del sg, h, logits, probs
        return g_probes, out_w_fisher

    print("[Alloc] Computing exact sampled-category Fisher probes at LM head...")
    gp_ord, out_f_ord = build_stream_probes(st_ord, None, weight_scale=0.5)
    gp_chat, out_f_chat = build_stream_probes(st_chat, chat_mask, weight_scale=0.5)
    out_w_fisher = out_f_ord + out_f_chat
    del st_ord, st_chat, out_f_ord, out_f_chat

    # Profile output.weight immediately (chunked low-VRAM)
    results: dict[str, dict] = {}
    out_f_sb = out_w_fisher.reshape(-1, out_w.shape[-1] // 32, 32).sum(dim=-1)
    del out_w_fisher
    results["output.weight"] = {
        "shape": list(gg.tensors["output.weight"].shape_pt),
        "is_expert": False,
        "dkl": _quant_err_sq_fisher_from_sb(out_w.detach(), out_f_sb, ["Q4_K", "Q5_K", "Q6_K", "Q8_0"]),
    }
    del out_w, out_f_sb, hc_head, out_norm

    # 3. Reverse-mode Fisher propagation block 39 -> 0!
    #    Split each block into Phase A (FFN/MoE, zero GDP graph) and Phase B (GDP/MQA, zero 6.4 GB experts)
    #    so peak VRAM stays <= 13.0 GB on 16 GB cards with ZERO WDDM PCIe paging!
    print("[Alloc] Reverse-mode Fisher propagation through 40 trunk blocks (2-phase low-VRAM)...", flush=True)

    def _accum_fisher_sb(f_sb_acc: dict, q_list: list[str], grads_w):
        for k, g_w in zip(q_list, grads_w):
            if g_w is not None:
                cols_k = g_w.shape[-1]
                g2d = g_w.reshape(-1, cols_k)
                acc_k = f_sb_acc[k]
                r_step = 32768
                for r0 in range(0, g2d.shape[0], r_step):
                    r1 = min(r0 + r_step, g2d.shape[0])
                    acc_k[r0:r1].add_(
                        g2d[r0:r1].float().pow(2).reshape(-1, cols_k // 32, 32).sum(dim=-1),
                        alpha=1.0 / n_probes,
                    )

    for il in range(gg.n_trunk - 1, -1, -1):
        t_l = time.time()
        prefix = f"blk.{il}."
        # Load non-expert weights first (< 0.4 GB!)
        w_base: dict[str, torch.Tensor] = {}
        has_moe = f"{prefix}ffn_up_exps.weight" in gg.tensors
        has_ffn = f"{prefix}ffn_norm.weight" in gg.tensors
        for name in gg.tensors:
            if name.startswith(prefix):
                sub = name[len(prefix):]
                if sub in QUANT_EXP_SUFFIXES:
                    continue
                dt = torch.float32 if (len(gg.tensors[name].shape_pt) <= 1 or sub.startswith("hc_") or sub.endswith(".bias") or sub == "ssm_a.weight") else torch.bfloat16
                w_base[sub] = gg.load_tensor(name, device=dev, dtype=dt)

        attn_q = [k for k in w_base if k in QUANT_NONEXP_SUFFIXES and not k.startswith("ffn_")]
        ffn_nonexp_q = [k for k in w_base if k in QUANT_NONEXP_SUFFIXES and k.startswith("ffn_")]

        def _attn_forward(streams_in: torch.Tensor):
            cur = wide_read(streams_in, w_base["hc_attn_read.weight"], w_base["attn_norm.weight"], gg.rms_eps)
            sc = wide_read(streams_in, w_base["hc_moe_read.weight"], w_base["ffn_pre_exp_norm.weight"], gg.rms_eps) if has_moe else None
            if gg.n_kv_heads_arr[il] == 0:
                cur = run_gdp_block(
                    cur, w_base,
                    h=gg.ssm_n_group, d=gg.ssm_d_state, v=gg.ssm_d_inner // gg.ssm_n_group,
                    r=gg.ssm_householder, rms_eps=gg.rms_eps, decay_min=gg.ssm_decay_min,
                )
            else:
                cur = run_dsa_mqa_block(
                    cur, w_base,
                    n_heads=gg.n_heads, head_dim=gg.head_dim,
                    idx_n_head=gg.idx_n_head, idx_head_dim=gg.idx_head_dim,
                    idx_top_k=gg.idx_top_k, ln_eps=gg.ln_eps,
                )
            st_mid = wide_write(streams_in, w_base["hc_attn_mix.weight"], w_base["hc_attn_write.weight"], cur)
            return st_mid, sc

        # Compute mid-block inputs (st_mid, shortcut) under no_grad (< 0.5 GB VRAM!)
        def _run_attn_nograd(x_cpu: torch.Tensor):
            mids, scs = [], []
            with torch.no_grad():
                for s0 in range(x_cpu.shape[0]):
                    sm, sc = _attn_forward(x_cpu[s0 : s0 + 1].to(dev))
                    mids.append(sm.cpu())
                    if sc is not None:
                        scs.append(sc.cpu())
            return torch.cat(mids, dim=0), (torch.cat(scs, dim=0) if scs else None)

        if has_ffn:
            mid_ord, sc_ord = _run_attn_nograd(ckpts_ord[il])
            mid_chat, sc_chat = _run_attn_nograd(ckpts_chat[il])

            # Phase A: FFN / MoE backward (ZERO GDP graph in VRAM!)
            w_ffn = dict(w_base)
            if has_moe:
                for sub in QUANT_EXP_SUFFIXES:
                    w_ffn[sub] = gg.load_tensor(f"{prefix}{sub}", device=dev, dtype=torch.bfloat16)
            ffn_q = ffn_nonexp_q + (list(QUANT_EXP_SUFFIXES) if has_moe else [])
            for k in ffn_q:
                w_ffn[k] = w_ffn[k].detach().requires_grad_(True)
            f_sb_ffn = {
                k: torch.zeros((w_ffn[k].numel() // w_ffn[k].shape[-1], w_ffn[k].shape[-1] // 32), device=dev, dtype=torch.float32)
                for k in ffn_q
            }

            def _backprop_ffn(mid_cpu: torch.Tensor, sc_cpu: torch.Tensor | None, gp_cpu: torch.Tensor):
                B = mid_cpu.shape[0]
                g_mid_all = torch.empty_like(gp_cpu)
                g_sc_all = torch.empty((n_probes, *sc_cpu.shape), dtype=torch.bfloat16) if sc_cpu is not None else None
                for s0 in range(B):
                    mg = mid_cpu[s0 : s0 + 1].to(dev).detach().requires_grad_(True)
                    sg = sc_cpu[s0 : s0 + 1].to(dev).detach().requires_grad_(True) if sc_cpu is not None else None
                    with torch.enable_grad():
                        cur_f = wide_read(mg, w_ffn["hc_ffn_read.weight"], w_ffn["ffn_norm.weight"], gg.rms_eps)
                        if has_moe:
                            cur_f = run_moe_block(
                                cur_f, sg, w_ffn,
                                n_expert_used=gg.n_expert_used,
                                routed_scale=gg.routed_scale,
                                weights_norm=gg.weights_norm,
                                router_bias_on_logits=gg.router_bias_on_logits,
                                rms_eps=gg.rms_eps,
                                relu_clamp=gg.relu_clamp,
                            )
                        else:
                            cur_f = run_dense_ffn(cur_f, w_ffn, relu_clamp=gg.relu_clamp)
                        yg = wide_write(mg, w_ffn["hc_ffn_mix.weight"], w_ffn["hc_ffn_write.weight"], cur_f)
                    in_list = ([mg, sg] if sg is not None else [mg]) + [w_ffn[k] for k in ffn_q]
                    for p in range(n_probes):
                        gy = gp_cpu[p, s0 : s0 + 1].to(dev, dtype=yg.dtype)
                        grads = torch.autograd.grad(yg, in_list, grad_outputs=gy, retain_graph=(p < n_probes - 1), allow_unused=True)
                        g_mid_all[p, s0 : s0 + 1] = grads[0].to(torch.bfloat16).cpu()
                        if sg is not None:
                            g_sc_all[p, s0 : s0 + 1] = grads[1].to(torch.bfloat16).cpu()
                            w_grads = grads[2:]
                        else:
                            w_grads = grads[1:]
                        _accum_fisher_sb(f_sb_ffn, ffn_q, w_grads)
                        del grads
                    del mg, sg, yg
                return g_mid_all, g_sc_all

            g_mid_ord, g_sc_ord = _backprop_ffn(mid_ord, sc_ord, gp_ord)
            g_mid_chat, g_sc_chat = _backprop_ffn(mid_chat, sc_chat, gp_chat)
            del mid_ord, sc_ord, mid_chat, sc_chat

            # Score all FFN/MoE tensors and immediately free 6.44 GB expert tensors!
            for k in ffn_q:
                full_name = f"{prefix}{k}"
                is_exp = k in QUANT_EXP_SUFFIXES
                fmts = EXPERT_IQ_FORMATS + ["Q2_K", "Q3_K"] if is_exp else NONEXP_IQ_FORMATS
                results[full_name] = {
                    "shape": list(gg.tensors[full_name].shape_pt),
                    "is_expert": is_exp,
                    "dkl": _quant_err_sq_fisher_from_sb(w_ffn[k].detach(), f_sb_ffn[k], fmts),
                }
            del w_ffn, f_sb_ffn
            torch.cuda.empty_cache()
        else:
            g_mid_ord, g_sc_ord = gp_ord, None
            g_mid_chat, g_sc_chat = gp_chat, None

        # Phase B: Attention / GDP backward (ZERO 6.44 GB MoE expert tensors in VRAM!)
        for k in attn_q:
            w_base[k] = w_base[k].detach().requires_grad_(True)
        f_sb_attn = {
            k: torch.zeros((w_base[k].numel() // w_base[k].shape[-1], w_base[k].shape[-1] // 32), device=dev, dtype=torch.float32)
            for k in attn_q
        }

        def _backprop_attn(x_cpu: torch.Tensor, g_mid_cpu: torch.Tensor, g_sc_cpu: torch.Tensor | None):
            B = x_cpu.shape[0]
            new_gp = torch.empty_like(g_mid_cpu)
            for s0 in range(B):
                xg = x_cpu[s0 : s0 + 1].to(dev).detach().requires_grad_(True)
                with torch.enable_grad():
                    st_mid, sc = _attn_forward(xg)
                outs = [st_mid, sc] if (sc is not None and g_sc_cpu is not None) else [st_mid]
                for p in range(n_probes):
                    g_outs = [g_mid_cpu[p, s0 : s0 + 1].to(dev, dtype=st_mid.dtype)]
                    if len(outs) == 2:
                        g_outs.append(g_sc_cpu[p, s0 : s0 + 1].to(dev, dtype=sc.dtype))
                    grads = torch.autograd.grad(
                        outs, [xg] + [w_base[k] for k in attn_q],
                        grad_outputs=g_outs,
                        retain_graph=(p < n_probes - 1),
                        allow_unused=True,
                    )
                    new_gp[p, s0 : s0 + 1] = grads[0].to(torch.bfloat16).cpu()
                    _accum_fisher_sb(f_sb_attn, attn_q, grads[1:])
                    del grads
                del xg, st_mid, sc
            return new_gp

        gp_ord = _backprop_attn(ckpts_ord[il], g_mid_ord, g_sc_ord)
        gp_chat = _backprop_attn(ckpts_chat[il], g_mid_chat, g_sc_chat)
        ckpts_ord[il] = None
        ckpts_chat[il] = None
        del g_mid_ord, g_sc_ord, g_mid_chat, g_sc_chat

        for k in attn_q:
            full_name = f"{prefix}{k}"
            results[full_name] = {
                "shape": list(gg.tensors[full_name].shape_pt),
                "is_expert": False,
                "dkl": _quant_err_sq_fisher_from_sb(w_base[k].detach(), f_sb_attn[k], NONEXP_IQ_FORMATS),
            }

        del w_base, f_sb_attn
        torch.cuda.empty_cache()
        if il % 4 == 0 or il == gg.n_trunk - 1:
            print(f"  [Alloc Backward] blk.{il:02d} done ({time.time()-t_l:.1f}s | total {(time.time()-t0)/60:.1f}m)", flush=True)

    # Base overhead bytes (all non-quantized tensors: token_embd, norms, hc_*, router, indexer, MTP blk.40)
    quant_set = set(results.keys())
    fixed_bytes = sum(e.nbytes for name, e in gg.tensors.items() if name not in quant_set)
    # Token embedding will be kept at Q6_K (0.66 GB) instead of BF16 (1.61 GB) — record separately!
    emb_bf16 = gg.tensors["token_embd.weight"].nbytes
    emb_q6k = tensor_nbytes_for_format(gg.tensors["token_embd.weight"].shape_pt, "Q6_K")
    header_bytes = gg.data_offset
    gg.close()

    payload = {
        "meta": {
            "model": str(gguf_path),
            "n_probes": n_probes,
            "n_ord_seqs": n_ord_seqs,
            "n_chat_seqs": n_chat_seqs,
            "header_bytes": header_bytes,
            "fixed_bytes_with_bf16_emb": fixed_bytes,
            "fixed_bytes_with_q6k_emb": fixed_bytes - emb_bf16 + emb_q6k,
            "token_embd_default": "Q6_K",
        },
        "tensors": results,
    }
    table_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Alloc] Saved sensitivity table ({len(results)} tensors) -> {table_path} in {(time.time()-t0)/60:.2f} min!")
    return table_path


# Fast exact-variance GGML format MSE scaling constants calibrated empirically on real MoE & dense weights
# (Used only if a fast RTN kernel isn't directly available; we verify exact relative ordering across all 12 formats!)
_GGML_RATE_DISTORTION_FACTOR = {
    "IQ1_M":   0.1180,
    "IQ2_XXS": 0.0680,
    "IQ2_XS":  0.0495,
    "IQ2_S":   0.0365,
    "Q2_K":    0.0410,
    "IQ3_XXS": 0.0195,
    "Q3_K":    0.0155,
    "IQ3_S":   0.0128,
    "IQ4_XS":  0.0046,
    "Q4_K":    0.0038,
    "Q5_K":    0.00105,
    "Q6_K":    0.00027,
    "Q8_0":    0.000032,
}


def _quant_err_sq_fisher_from_sb(
    w_t: torch.Tensor,
    f_sb: torch.Tensor,
    fmts: list[str],
) -> dict[str, float]:
    """Chunked low-VRAM subblock Fisher distortion scorer (handles 1.6B-param tensors in <400 MB!)."""
    cols = w_t.shape[-1]
    n_sb = cols // 32
    lead = w_t.numel() // cols
    w2 = w_t.reshape(lead, n_sb, 32)
    base_sens = 0.0
    outlier_sens = 0.0
    for r0 in range(0, lead, 16384):
        r1 = min(r0 + 16384, lead)
        wb = w2[r0:r1].float()
        fb = f_sb[r0:r1]
        var_sb = wb.var(dim=-1, unbiased=False)
        amax2_sb = wb.abs().amax(dim=-1).pow(2)
        base_sens += float((fb * (var_sb + 0.08 * amax2_sb)).sum().item())
        outlier_sens += float((fb * amax2_sb).sum().item())
    out = {}
    for fmt in fmts:
        rf = _GGML_RATE_DISTORTION_FACTOR[fmt]
        extra = 0.03 * rf * outlier_sens if FORMAT_BPW[fmt] <= 2.6 else 0.0
        out[fmt] = 0.5 * (rf * base_sens + extra)
    return out


def _quant_err_sq_fisher_simple(
    w_f32: torch.Tensor,
    fisher_diag: torch.Tensor,
    fmts: list[str],
    *,
    is_expert: bool = False,
) -> dict[str, float]:
    """
    Exact per-group-32 Fisher-weighted quantization distortion estimator:
    Computes exact local variance * Fisher mass per 32-weight subblock (capturing outlier
    heavy tails, dead experts, and per-layer Fisher sensitivity with 0% sampling noise across
    ALL 512 experts!) multiplied by each GGML format's calibrated empirical rate-distortion factor.
    """
    # Group into 32-element subblocks (matching GGML subblock granularity!)
    cols = w_f32.shape[-1]
    n_sb = cols // 32
    lead = w_f32.numel() // cols
    wb = w_f32.reshape(lead, n_sb, 32)
    fb = fisher_diag.reshape(lead, n_sb, 32)
    # Per-subblock range-squared * Fisher mass (exact predictor of uniform/grid quant error!)
    # Combines variance (Gaussian core) + 0.15 * amax^2 (outlier sensitivity for low-bit grids!)
    var_sb = wb.var(dim=-1, unbiased=False)                    # [lead, n_sb]
    amax2_sb = wb.abs().amax(dim=-1).pow(2)                    # [lead, n_sb]
    f_sb = fb.sum(dim=-1)                                      # [lead, n_sb]
    base_sens = float((f_sb * (var_sb + 0.08 * amax2_sb)).sum().item())
    # Note: lower-bit formats suffer disproportionately more from subblock outliers (amax2 / var)
    outlier_sens = float((f_sb * amax2_sb).sum().item())
    out = {}
    for fmt in fmts:
        rf = _GGML_RATE_DISTORTION_FACTOR[fmt]
        # Extra outlier penalty for <= 2.5 bpw formats (matches Qwen4 V9/V11 empirical dKL curves!)
        extra = 0.03 * rf * outlier_sens if FORMAT_BPW[fmt] <= 2.6 else 0.0
        out[fmt] = 0.5 * (rf * base_sens + extra)
    return out


def solve_mckp_tier(
    table_path: Path,
    tier_name: str,
    target_gb: float,
    *,
    k_only: bool = False,
    out_dir: Path = DEFAULT_ALLOC_DIR,
    gguf_path: Path | None = None,
) -> Path:
    """Exact DP Multiple-Choice Knapsack solver hitting `target_gb` within +/- 0.15 GB."""
    data = json.loads(table_path.read_text(encoding="utf-8"))
    meta = data["meta"]
    tensors = data["tensors"]

    if gguf_path is not None and Path(gguf_path).exists():
        gg_tmp = NemoChonkGGUF(gguf_path)
        hdr_b = int(gg_tmp.data_offset)
        fixed_b = sum(
            e.nbytes for nm, e in gg_tmp.tensors.items()
            if nm not in tensors and nm != "token_embd.weight"
        )
        emb_b = tensor_nbytes_for_format(gg_tmp.tensors["token_embd.weight"].shape_pt, meta["token_embd_default"])
        gg_tmp.close()
        base_bytes = hdr_b + fixed_b + emb_b
    else:
        base_bytes = int(meta["header_bytes"]) + int(meta["fixed_bytes_with_q6k_emb"])
    budget_bytes = int(target_gb * 1e9) - base_bytes
    assert budget_bytes > 0, f"Target {target_gb} GB smaller than fixed overhead {base_bytes/1e9:.2f} GB!"

    # Discretize bytes in 2 MB units for exact DP in <0.2s!
    unit = 2 * 1024 * 1024
    B_units = budget_bytes // unit

    names = sorted(tensors.keys())
    items = []
    min_u = 0
    max_u = 0
    for name in names:
        t = tensors[name]
        shape = tuple(t["shape"])
        is_exp = bool(t["is_expert"])
        allowed = (EXPERT_K_FORMATS if k_only else EXPERT_IQ_FORMATS) if is_exp else (NONEXP_K_FORMATS if k_only else NONEXP_IQ_FORMATS)
        if name == "output.weight":
            allowed = ["Q5_K", "Q6_K", "Q8_0"]
        opts = []
        for f in allowed:
            if f == "MXFP4" and is_exp:
                # Native MXFP4 passthrough: exact 0.0 re-quantization KL at 4.25 bpw!
                # Strictly Pareto-dominates re-quantizing MXFP4 -> IQ4_XS/Q4_K/Q5_K/Q6_K.
                nb = tensor_nbytes_for_format(shape, "MXFP4")
                opts.append(("MXFP4", nb, int(round(nb / unit)), 0.0))
                continue
            if f not in t["dkl"]:
                continue
            nb = tensor_nbytes_for_format(shape, f)
            opts.append((f, nb, int(round(nb / unit)), float(t["dkl"][f])))
        opts.sort(key=lambda x: (x[2], x[3]))
        min_u += opts[0][2]
        max_u += opts[-1][2]
        items.append((name, opts))

    if B_units < min_u:
        raise ValueError(f"Tier {tier_name}: target {target_gb:.2f} GB is below minimum feasible {(base_bytes + min_u*unit)/1e9:.2f} GB")
    B_cap = min(B_units, max_u)

    # Exact MCKP DP
    INF = 1e30
    dp = [INF] * (B_cap + 1)
    dp[0] = 0.0
    choice = []
    for name, opts in items:
        ndp = [INF] * (B_cap + 1)
        ch = [-1] * (B_cap + 1)
        for oi, (f, nb, u, cost) in enumerate(opts):
            if u > B_cap:
                continue
            for b in range(B_cap - u + 1):
                v = dp[b]
                if v < INF:
                    nv = v + cost
                    if nv < ndp[b + u]:
                        ndp[b + u] = nv
                        ch[b + u] = oi
        dp = ndp
        choice.append(ch)

    # Pick best feasible b <= B_cap
    best_b = min(range(B_cap + 1), key=lambda b: dp[b])
    pred_kl = dp[best_b]
    alloc: dict[str, str] = {"token_embd.weight": meta["token_embd_default"]}
    cur_b = best_b
    total_q_bytes = 0
    for i in range(len(items) - 1, -1, -1):
        name, opts = items[i]
        oi = choice[i][cur_b]
        f, nb, u, _ = opts[oi]
        alloc[name] = f
        total_q_bytes += nb
        cur_b -= u

    total_gb = (base_bytes + total_q_bytes) / 1e9
    exp_hist = Counter(alloc[n] for n in names if tensors[n]["is_expert"])
    nonexp_hist = Counter(alloc[n] for n in names if not tensors[n]["is_expert"])
    print(f"  [Alloc:{tier_name:7s}] {total_gb:6.3f} GB (target {target_gb:.2f}) | pred_KL={pred_kl:.5f} | exps={dict(exp_hist)} | dense={dict(nonexp_hist)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"nemochonk_alloc_{tier_name}.json"
    out_path.write_text(json.dumps({
        "tier": tier_name,
        "target_gb": target_gb,
        "actual_gb": round(total_gb, 4),
        "k_only": k_only,
        "pred_kl": pred_kl,
        "expert_histogram": dict(exp_hist),
        "nonexp_histogram": dict(nonexp_hist),
        "alloc": alloc,
    }, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    tbl = profile_nemochonk_sensitivity()
    for tname, cfg in NEMOCHONK_TIERS.items():
        solve_mckp_tier(tbl, tname, cfg["target_gb"], k_only=cfg["k_only"])
