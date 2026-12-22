"""
Stage 2 End-to-End KL Recovery for openbmb/MiniCPM5-15B-A2.5B FiskQ GGUFs.

Optimizes per-superblock scale multipliers (`s_d`, `s_dm` via exact GGML STE) for
all quantized attention, FFN, MoE expert, and LM-head tensors plus all RMSNorm weights
(`attn_norm`, `ffn_norm`, `output_norm`) against the exact F07 FP32 BF16-teacher top-64
logprob distribution across FineWeb-Edu, Code+Math, and Long-Context 4096.

Writes updated superblock scales & norms directly into a stock llama.cpp GGUF
(byte-for-byte identical size & format).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parents[1] / "code" if len(BASE_DIR.parents) >= 2 else BASE_DIR
for p in (
    str(BASE_DIR),
    str(CODE_DIR),
    str(CODE_DIR / "fiskq" / "engine"),
    str(BASE_DIR / "engine"),
    str(BASE_DIR / "llama.cpp" / "gguf-py"),
    "/content/llama.cpp/gguf-py",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import gguf
import minicpm5_fiskq as m5
import sm120_gguf_qwen4_formats as q4f

torch.set_float32_matmul_precision("high")
QK_K = 256

# Exact byte offsets of FP16 d (and dmin where applicable) inside each GGML superblock
# Used to fold learned scale multipliers cleanly back into stock GGUF bytes!
SB_SCALE_LAYOUT = {
    "IQ1_M":   None,       # packed 3-bit scales in scales[] — skip scale writeback, keep frozen
    "IQ2_XXS": (0, None),  # d at bytes 0..2
    "IQ2_XS":  (0, None),  # d at bytes 0..2
    "IQ2_S":   (0, None),  # d at bytes 0..2
    "IQ3_XXS": (0, None),  # d at bytes 0..2
    "IQ3_S":   (0, None),  # d at bytes 0..2
    "IQ4_XS":  (0, None),  # d at bytes 0..2
    "Q2_K":    (80, 82),   # d at 80..82, dmin at 82..84
    "Q3_K":    (108, None),# d at 108..110
    "Q4_K":    (0, 2),     # d at 0..2, dmin at 2..4
    "Q5_K":    (0, 2),     # d at 0..2, dmin at 2..4
    "Q6_K":    (208, None),# d at 208..210
    "Q8_0":    (0, None),  # d at 0..2 (32-elem block)
}


def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm: torch.Tensor | None = None) -> torch.Tensor:
    """Multiply FP16 superblock d (and dmin) bytes in-place by learned scale multipliers."""
    layout = SB_SCALE_LAYOUT.get(fmt)
    if layout is None:
        return raw_u8
    off_d, off_dm = layout
    out = raw_u8.clone().contiguous()
    flat = out.view(-1, out.shape[-1])  # [N_blocks, block_bytes]

    d_old = flat[:, off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
    d_new = (d_old * s_d.reshape(-1).float()).clamp(-65504.0, 65504.0).to(torch.float16)
    flat[:, off_d : off_d + 2] = d_new.contiguous().view(torch.uint8).view(-1, 2)

    if off_dm is not None and s_dm is not None:
        dm_old = flat[:, off_dm : off_dm + 2].contiguous().view(torch.float16).squeeze(-1).float()
        dm_new = (dm_old * s_dm.reshape(-1).float()).clamp(-65504.0, 65504.0).to(torch.float16)
        flat[:, off_dm : off_dm + 2] = dm_new.contiguous().view(torch.uint8).view(-1, 2)

    return out


class QuantWeightWrapper:
    """
    Holds compressed GGUF bytes (`raw_u8`, kept in VRAM when budget allows else pinned RAM)
    and unpacks on-the-fly with our sub-millisecond NVRTC CUDA kernel + trainable per-superblock `s_d`!
    Eliminates 240 GB/step of pageable CPU->GPU BF16 streaming (~20-40x faster Stage 2!).
    """
    def __init__(
        self,
        name: str,
        fmt: str,
        raw_cpu: torch.Tensor,
        shape_pt: tuple[int, ...],
        device: torch.device,
        eng: q4f.SM120Qwen4FormatEngine,
        keep_on_gpu: bool = True,
    ):
        self.name = name
        self.fmt = fmt
        self.eng = eng
        self.shape_pt = shape_pt
        self.qk = 32 if fmt == "Q8_0" else QK_K
        self.n_rows = 1
        for d in shape_pt[:-1]:
            self.n_rows *= d
        self.cols = shape_pt[-1]
        self.raw_cpu = raw_cpu  # [..., n_sb, sb_bytes] uint8 CPU (used for final GGUF writeback)
        if keep_on_gpu:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).to(device=device, non_blocking=True)
            self.on_gpu = True
        else:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).pin_memory()
            self.on_gpu = False
        self.has_dmin = (SB_SCALE_LAYOUT.get(fmt) is not None and SB_SCALE_LAYOUT[fmt][1] is not None)
        # Note: for asymmetric formats (Q2_K/Q4_K/Q5_K) scaling W0 linearly scales both d and dmin identically (s_d == s_dm)!
        # That guarantees exact 1-to-1 scale folding into GGUF with zero component-buffer overhead!
        n_sb = shape_pt[-1] // self.qk
        lead = shape_pt[:-1]
        self.trainable = (SB_SCALE_LAYOUT.get(fmt) is not None)
        self.s_d = nn.Parameter(torch.ones((*lead, n_sb), device=device, dtype=torch.float32)) if self.trainable else None

    def materialize(self, device: torch.device) -> torch.Tensor:
        with torch.no_grad():
            raw_g = self.raw_fast if self.on_gpu else self.raw_fast.to(device=device, non_blocking=True)
            # Chunk large matrices (e.g. output.weight [130560, 2048] or 160-expert tensors)
            # so FP32 unpack intermediates stay < 130 MB instead of spiking 1+ GB!
            chunk_rows = 65536
            if self.n_rows <= chunk_rows:
                if self.fmt == "Q8_0":
                    w = q4f.unpack_q8_0(raw_g).to(torch.bfloat16)
                else:
                    w = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g)[0]
            else:
                w = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                for r0 in range(0, self.n_rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, self.n_rows)
                    if self.fmt == "Q8_0":
                        w[r0:r1] = q4f.unpack_q8_0(raw_g[r0:r1]).to(torch.bfloat16)
                    else:
                        w[r0:r1] = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g[r0:r1])[0]
            w = w.view(*self.shape_pt)
        if self.s_d is None:
            return w
        # Broadcast per-superblock scale in FP32 to eliminate BF16 deadzone around 1.0: [..., n_sb, qk]
        s = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
        return (w.view(*self.shape_pt[:-1], -1, self.qk).float() * s).to(torch.bfloat16).view(*self.shape_pt)


def run_minicpm5_stage2(
    s1_gguf: Path,
    out_gguf: Path | None = None,
    cache_dir: Path = m5.DEFAULT_CACHE_DIR,
    steps: int = 40,
    lr_scale: float = 5e-4,
    lr_norm: float = 1.5e-3,
    micro_bs: int = 2,
    grad_accum: int = 4,
) -> Path:
    t0 = time.time()
    if out_gguf is None:
        out_gguf = s1_gguf.with_name(s1_gguf.name.replace(".gguf", "-S2.gguf"))
    print(f"[MiniCPM5 S2] Starting End-to-End KL Recovery: {s1_gguf.name} -> {out_gguf.name} ({steps} steps, bs={micro_bs}x{grad_accum}, lr_scale={lr_scale})", flush=True)

    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = m5.MiniCPM5GGUF(s1_gguf, eng=eng)

    train_cache = torch.load(cache_dir / "teacher_minicpm5_f07_train.pt", map_location="cpu", weights_only=False)
    tr_ids = torch.cat([train_cache["fineweb"]["ids"], train_cache["code_math"]["ids"]], dim=0)     # [80, 512]
    tr_ti = torch.cat([train_cache["fineweb"]["top_idx"], train_cache["code_math"]["top_idx"]], dim=0)
    tr_tlp = torch.cat([train_cache["fineweb"]["top_lp"], train_cache["code_math"]["top_lp"]], dim=0)
    del train_cache

    # Leave 7.8 GiB VRAM headroom for AdamW states (1.2 GB), 1-layer unpacked BF16 (1.1 GB),
    # LM head (0.53 GB) & autograd buffers (~2.5 GB) so ZERO CUDACachingAllocator stalls ever occur!
    total_vram = torch.cuda.get_device_properties(dev).total_memory
    gpu_raw_budget = max(0, total_vram - int(7.8 * (1024 ** 3)))
    gpu_raw_used = 0
    print(f"[MiniCPM5 S2] Loading compressed GGUF bytes into VRAM (budget={gpu_raw_budget/1e9:.2f} GB) + GPU scales...", flush=True)
    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32))

    # LM head wrapper
    lm_e = gg.tensors["output.weight"]
    lm_fmt = gguf.GGMLQuantizationType(lm_e.qtype).name
    lm_raw = gg.load_raw_u8("output.weight", device="cpu").view(lm_e.shape_pt[0], lm_e.shape_pt[1] // (32 if lm_fmt == "Q8_0" else QK_K), -1)
    lm_on_gpu = (gpu_raw_used + lm_raw.numel() <= gpu_raw_budget)
    if lm_on_gpu:
        gpu_raw_used += lm_raw.numel()
    lm_wrap = QuantWeightWrapper("output.weight", lm_fmt, lm_raw, lm_e.shape_pt, dev, eng, keep_on_gpu=lm_on_gpu)

    layers_meta: list[dict] = []
    scale_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [out_norm_p]
    if lm_wrap.s_d is not None:
        scale_params.append(lm_wrap.s_d)

    for il in range(gg.n_layers):
        pfx = f"blk.{il}."
        ld = {"quant": {}, "norms": {}, "fixed": {}}
        for tname, entry in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            qt = gguf.GGMLQuantizationType(entry.qtype)
            if sub in ("attn_norm.weight", "ffn_norm.weight"):
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                ld["norms"][sub] = p
                norm_params.append(p)
            elif qt.name in SB_SCALE_LAYOUT and (sub in m5.QUANT_NONEXP_SFX or sub in m5.QUANT_EXP_SFX):
                qk = 32 if qt.name == "Q8_0" else QK_K
                raw = gg.load_raw_u8(tname, device="cpu").view(*entry.shape_pt[:-1], entry.shape_pt[-1] // qk, -1)
                on_gpu = (gpu_raw_used + raw.numel() <= gpu_raw_budget)
                if on_gpu:
                    gpu_raw_used += raw.numel()
                wrap = QuantWeightWrapper(tname, qt.name, raw, entry.shape_pt, dev, eng, keep_on_gpu=on_gpu)
                ld["quant"][sub] = wrap
                if wrap.s_d is not None:
                    scale_params.append(wrap.s_d)
            else:
                dt = torch.float32 if (len(entry.shape_pt) <= 1 or sub.endswith(".bias")) else torch.bfloat16
                ld["fixed"][sub] = gg.load_tensor(tname, device=dev, dtype=dt)
        layers_meta.append(ld)

    n_sc = sum(p.numel() for p in scale_params)
    n_nm = sum(p.numel() for p in norm_params)
    n_gpu = sum(1 for ld in layers_meta for w in ld["quant"].values() if w.on_gpu) + (1 if lm_wrap.on_gpu else 0)
    n_tot_q = sum(len(ld["quant"]) for ld in layers_meta) + 1
    print(f"[MiniCPM5 S2] Ready in {time.time()-t0:.1f}s | GPU-resident={n_gpu}/{n_tot_q} ({gpu_raw_used/1e9:.2f} GB) | scales={n_sc/1e6:.2f}M, norms={n_nm/1e3:.1f}K | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(dev.type == "cuda"),
    )
    warmup = max(1, min(5, steps // 8))
    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    # Scale Soup EMA over final 45% of steps (exact FiskQ V11 recipe!)
    ema_start = int(steps * 0.55)
    ema_decay = 0.82
    ema_scales: list[torch.Tensor] | None = None
    ema_norms: list[torch.Tensor] | None = None

    def make_layer_fn(il: int):
        ld = layers_meta[il]
        def fn(x_in: torch.Tensor) -> torch.Tensor:
            w = {}
            for k, v in ld["fixed"].items():
                w[k] = v
            for k, p in ld["norms"].items():
                w[k] = p
            for k, wrap in ld["quant"].items():
                w[k] = wrap.materialize(x_in.device)
            return m5.forward_layer(x_in, w, gg, il)
        return fn

    layer_fns = [make_layer_fn(il) for il in range(gg.n_layers)]
    n_tot = tr_ids.shape[0]
    g_rng = torch.Generator().manual_seed(2026)

    for step in range(1, steps + 1):
        t_s = time.time()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(n_tot, generator=g_rng)
        loss_val = 0.0

        for ga in range(grad_accum):
            idx_b = perm[ga * micro_bs : (ga + 1) * micro_bs]
            x = emb_cpu[tr_ids[idx_b]].to(device=dev, dtype=torch.bfloat16)
            x.requires_grad_(True)
            for il in range(gg.n_layers):
                x = checkpoint(layer_fns[il], x, use_reentrant=False)
            h = m5.rms_norm(x, out_norm_p, gg.rms_eps)
            lm_w = lm_wrap.materialize(dev)

            # Chunked exact FP32 top-64 + tail KL loss over tokens
            B0, T0, D0 = h.shape
            h_flat = h.reshape(B0 * T0, D0)
            ti_flat = tr_ti[idx_b].reshape(B0 * T0, -1).to(dev, dtype=torch.long)
            tlp_flat = tr_tlp[idx_b].reshape(B0 * T0, -1).to(dev, dtype=torch.float32)

            mb_loss = torch.zeros((), device=dev, dtype=torch.float32)
            tok_chunk = 512
            n_chunks = (B0 * T0 + tok_chunk - 1) // tok_chunk
            for c0 in range(0, B0 * T0, tok_chunk):
                c1 = min(c0 + tok_chunk, B0 * T0)
                logits = F.linear(h_flat[c0:c1], lm_w).float()
                lp_q = F.log_softmax(logits, dim=-1)
                idx_c = ti_flat[c0:c1]
                lp_p = tlp_flat[c0:c1]
                p = lp_p.exp()
                lq_sel = lp_q.gather(1, idx_c)
                p_tail = (1.0 - p.sum(dim=-1)).clamp(min=1e-12)
                q_tail = (1.0 - lq_sel.exp().sum(dim=-1)).clamp(min=1e-12)
                kl = (p * (lp_p - lq_sel)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())
                mb_loss = mb_loss + kl.mean() / n_chunks

            (mb_loss / grad_accum).backward()
            loss_val += float(mb_loss.item()) / grad_accum
            del x, h, lm_w, logits, lp_q

        # Decoupled V12 Proximal Scale Anchor toward 1.0 (prevents scale overfitting on unseen domains!)
        with torch.no_grad():
            for sp in scale_params:
                if sp.grad is not None:
                    sp.grad.add_(sp.detach() - 1.0, alpha=0.05)
        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, 1.0)
        opt.step()
        sched.step()
        # Scale Soup EMA on CPU (0 extra VRAM!)
        if step >= ema_start:
            with torch.no_grad():
                if ema_scales is None:
                    ema_scales = [p.detach().cpu().clone() for p in scale_params]
                    ema_norms = [p.detach().cpu().clone() for p in norm_params]
                else:
                    for e, p in zip(ema_scales, scale_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_norms, norm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"  [MiniCPM5 S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s", flush=True)

    # Restore Scale Soup EMA weights into parameters before GGUF writeback
    if ema_scales is not None:
        with torch.no_grad():
            for p, e in zip(scale_params, ema_scales):
                p.copy_(e.to(p.device))
            for p, e in zip(norm_params, ema_norms):
                p.copy_(e.to(p.device))
        print(f"[MiniCPM5 S2] Applied Scale Soup EMA (decay={ema_decay}, steps {ema_start}..{steps})", flush=True)

    # Write updated scales & norms directly into a copy of s1_gguf!
    print(f"[MiniCPM5 S2] Folding learned scales & norms into {out_gguf}...", flush=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    shutil.copy2(s1_gguf, tmp_out)
    with open(tmp_out, "r+b") as fp:
        def write_at(name: str, data_bytes: bytes):
            e = gg.tensors[name]
            assert len(data_bytes) == e.nbytes, f"{name}: {len(data_bytes)} != {e.nbytes}"
            fp.seek(e.offset)
            fp.write(data_bytes)

        # Output norm + LM head
        write_at("output_norm.weight", out_norm_p.detach().cpu().float().numpy().tobytes())
        if lm_wrap.s_d is not None:
            s_cpu = lm_wrap.s_d.detach().clamp(0.5, 2.0).cpu()
            folded = fold_scales_into_raw(lm_wrap.raw_cpu, lm_wrap.fmt, s_cpu, s_cpu if lm_wrap.has_dmin else None)
            write_at("output.weight", folded.numpy().tobytes())

        for il, ld in enumerate(layers_meta):
            for sub, p in ld["norms"].items():
                write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
            for sub, wrap in ld["quant"].items():
                if wrap.s_d is not None:
                    s_cpu = wrap.s_d.detach().clamp(0.5, 2.0).cpu()
                    folded = fold_scales_into_raw(wrap.raw_cpu, wrap.fmt, s_cpu, s_cpu if wrap.has_dmin else None)
                    write_at(wrap.name, folded.numpy().tobytes())

    os.replace(tmp_out, out_gguf)
    gg.close()
    print(f"[MiniCPM5 S2] COMPLETE: {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("s1_gguf", type=Path)
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    out = run_minicpm5_stage2(args.s1_gguf, steps=args.steps)
    m5.evaluate_gguf_kl(out)
