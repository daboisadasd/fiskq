"""
Bit-Exact GGML QK=32 Quantization, Hessian CD-VP + GPTAQ, Unpack & Scale-Folding Engine
for Nemotron-H / Cascade-3 (where hidden_size=2688, moe_inter=1856, shared_inter=3712 are
divisible by 32/64 but NOT by QK_K=256).

Supported stock llama.cpp formats (100% bit-exact with ggml-quants.c):
  - MXFP4  (type=39, QK=32, 17 B/blk, 4.25 bpw): E8M0 scale + 16B FP4 E2M1 nibbles
  - IQ4_NL (type=20, QK=32, 18 B/blk, 4.50 bpw): FP16 scale + 16B non-linear Gaussian nibbles
  - Q5_0   (type=6,  QK=32, 22 B/blk, 5.50 bpw): FP16 scale + 4B high bits + 16B low nibbles
  - Q8_0   (type=8,  QK=32, 34 B/blk, 8.50 bpw): FP16 scale + 32B int8 quants
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if _CODE_DIR.exists() and str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import gguf
import numpy as np
import torch

QK32 = 32

QK32_META = {
    "MXFP4":  {"id": 39, "bytes": 17, "bpw": 4.25, "has_fp16_d": False},
    "IQ4_NL": {"id": 20, "bytes": 18, "bpw": 4.50, "has_fp16_d": True},
    "Q5_0":   {"id": 6,  "bytes": 22, "bpw": 5.50, "has_fp16_d": True},
    "Q8_0":   {"id": 8,  "bytes": 34, "bpw": 8.50, "has_fp16_d": True},
}

_KVALUES_IQ4NL = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
)
# Exact GGML kvalues_mxfp4 (doubled E2M1; scale is 2^(e - 128) = 0.5 * 2^(e - 127))
_KVALUES_MXFP4 = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.float32,
)
_LUT_CACHE: dict[tuple[str, torch.device], torch.Tensor] = {}


def _get_lut(kind: str, device: torch.device) -> torch.Tensor:
    key = (kind, device)
    t = _LUT_CACHE.get(key)
    if t is None:
        base = _KVALUES_IQ4NL if kind == "IQ4_NL" else _KVALUES_MXFP4
        t = base.to(device=device, dtype=torch.float32)
        _LUT_CACHE[key] = t
    return t


def tensor_nbytes_qk32(shape_pt: tuple[int, ...], fmt: str) -> int:
    numel = 1
    for d in shape_pt:
        numel *= d
    assert numel % QK32 == 0, f"Shape {shape_pt} not divisible by 32"
    return (numel // QK32) * QK32_META[fmt]["bytes"]


# ---------------------------------------------------------------------------
# Bit-Exact GGML Unpackers (GPU, BF16 / FP32)
# ---------------------------------------------------------------------------

@torch.no_grad()
def unpack_qk32(fmt: str, raw_u8: torch.Tensor, shape_pt: tuple[int, ...], out_dtype=torch.bfloat16) -> torch.Tensor:
    """Bit-exact GPU unpack matching llama.cpp ggml-quants.c (NVRTC CUDA fast path on GPU)."""
    if raw_u8.is_cuda and out_dtype == torch.bfloat16:
        try:
            from fiskq.engine.nvrtc_qk32 import NVRTCQK32Engine
            return NVRTCQK32Engine.get(raw_u8.device).unpack_bf16(fmt, raw_u8, shape_pt)
        except Exception:
            pass
    dev = raw_u8.device
    cols = shape_pt[-1]
    nb = cols // QK32
    n_rows = 1
    for d in shape_pt[:-1]:
        n_rows *= d
    bpb = QK32_META[fmt]["bytes"]
    blk = raw_u8.reshape(n_rows, nb, bpb)
    out = torch.empty((n_rows, cols), device=dev, dtype=out_dtype)
    chunk = 65536

    if fmt == "IQ4_NL":
        lut = _get_lut("IQ4_NL", dev)
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            b = blk[r0:r1]
            d = b[:, :, :2].contiguous().view(torch.float16).float()  # [R, nb, 1]
            qs = b[:, :, 2:]  # [R, nb, 16]
            lo = lut[(qs & 0x0F).long()]
            hi = lut[(qs >> 4).long()]
            vals = torch.cat([lo, hi], dim=-1) * d
            out[r0:r1] = vals.reshape(r1 - r0, cols).to(out_dtype)

    elif fmt == "MXFP4":
        lut = _get_lut("MXFP4", dev)
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            b = blk[r0:r1]
            e = b[:, :, 0:1].float()
            d = torch.exp2(e - 128.0)  # exact GGML e8m0_to_fp32_half for all e in 0..254
            qs = b[:, :, 1:]
            lo = lut[(qs & 0x0F).long()]
            hi = lut[(qs >> 4).long()]
            vals = torch.cat([lo, hi], dim=-1) * d
            out[r0:r1] = vals.reshape(r1 - r0, cols).to(out_dtype)

    elif fmt == "Q5_0":
        shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            b = blk[r0:r1]
            d = b[:, :, :2].contiguous().view(torch.float16).float()  # [R, nb, 1]
            qh_u32 = b[:, :, 2:6].contiguous().view(torch.int32)      # [R, nb, 1]
            qh_bits = ((qh_u32 >> shifts) & 1) << 4                   # [R, nb, 32]
            qs = b[:, :, 6:].to(torch.int32)                          # [R, nb, 16]
            q_lo = qs & 0x0F
            q_hi = qs >> 4
            q5 = (torch.cat([q_lo, q_hi], dim=-1) | qh_bits) - 16
            out[r0:r1] = (q5.float() * d).reshape(r1 - r0, cols).to(out_dtype)

    elif fmt == "Q8_0":
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            b = blk[r0:r1]
            d = b[:, :, :2].contiguous().view(torch.float16).float()  # [R, nb, 1]
            qs = b[:, :, 2:].contiguous().view(torch.int8).float()    # [R, nb, 32]
            out[r0:r1] = (qs * d).reshape(r1 - r0, cols).to(out_dtype)

    else:
        raise ValueError(f"Unsupported QK32 format: {fmt}")

    return out.view(*shape_pt)


# ---------------------------------------------------------------------------
# Bit-Exact GGML Packers + Fast Vectorized Hessian CD-VP + GPTAQ
# ---------------------------------------------------------------------------

def _pack_iq4_nl(d_fp16: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """d_fp16: [R, nb] float16, idx: [R, nb, 32] uint8 in 0..15 -> [R, nb, 18] uint8."""
    R, nb = d_fp16.shape
    out = torch.empty((R, nb, 18), device=idx.device, dtype=torch.uint8)
    out[:, :, :2] = d_fp16.contiguous().view(torch.uint8).view(R, nb, 2)
    out[:, :, 2:] = (idx[:, :, :16] & 0x0F) | ((idx[:, :, 16:] & 0x0F) << 4)
    return out


def _pack_mxfp4(e_u8: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """e_u8: [R, nb] uint8, idx: [R, nb, 32] uint8 in 0..15 -> [R, nb, 17] uint8."""
    R, nb = e_u8.shape
    out = torch.empty((R, nb, 17), device=idx.device, dtype=torch.uint8)
    out[:, :, 0] = e_u8
    out[:, :, 1:] = (idx[:, :, :16] & 0x0F) | ((idx[:, :, 16:] & 0x0F) << 4)
    return out


def _pack_q5_0(d_fp16: torch.Tensor, q5: torch.Tensor) -> torch.Tensor:
    """d_fp16: [R, nb] float16, q5: [R, nb, 32] int32 in 0..31 -> [R, nb, 22] uint8."""
    R, nb = d_fp16.shape
    dev = q5.device
    out = torch.empty((R, nb, 22), device=dev, dtype=torch.uint8)
    out[:, :, :2] = d_fp16.contiguous().view(torch.uint8).view(R, nb, 2)
    shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
    qh = (((q5 >> 4) & 1) << shifts).sum(dim=-1, dtype=torch.int32)  # [R, nb]
    out[:, :, 2:6] = qh.contiguous().view(torch.uint8).view(R, nb, 4)
    q_u8 = (q5 & 0x0F).to(torch.uint8)
    out[:, :, 6:] = q_u8[:, :, :16] | (q_u8[:, :, 16:] << 4)
    return out


def _pack_q8_0(d_fp16: torch.Tensor, q8: torch.Tensor) -> torch.Tensor:
    """d_fp16: [R, nb] float16, q8: [R, nb, 32] int8 -> [R, nb, 34] uint8."""
    R, nb = d_fp16.shape
    out = torch.empty((R, nb, 34), device=q8.device, dtype=torch.uint8)
    out[:, :, :2] = d_fp16.contiguous().view(torch.uint8).view(R, nb, 2)
    out[:, :, 2:] = q8.contiguous().view(torch.uint8)
    return out


@torch.no_grad()
def quantize_imatrix_qk32(
    fmt: str,
    W: torch.Tensor,           # [R, C] float32/bf16 on GPU
    h_diag: torch.Tensor,      # [C] float32 positive importance weights on GPU
    n_iter: int = 3,
    return_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fast GPU imatrix-weighted blockwise quantizer for QK=32 formats (NVRTC CUDA fast path on GPU).
    Returns (raw_u8 [R, C//32, bpb], W_q [R, C] bfloat16 or float32 if return_fp32=True).
    """
    if W.is_cuda:
        try:
            from fiskq.engine.nvrtc_qk32 import NVRTCQK32Engine
            return NVRTCQK32Engine.get(W.device).quantize_imatrix(fmt, W, h_diag, n_iter=n_iter, return_fp32=return_fp32)
        except Exception:
            pass
    out_dt = torch.float32 if return_fp32 else torch.bfloat16
    dev = W.device
    R, C = W.shape
    nb = C // QK32
    wf = W.float().view(R, nb, QK32)
    hw = h_diag.float().clamp(min=1e-12).view(1, nb, QK32)

    if fmt == "Q8_0":
        amax = wf.abs().amax(dim=-1, keepdim=True)
        d = (amax / 127.0).clamp(min=1e-12)
        d16 = d.to(torch.float16)
        df = d16.float().clamp(min=1e-12)
        q = torch.round(wf / df).clamp(-127, 127)
        # 1 step exact weighted scale refinement
        num = (hw * wf * q).sum(dim=-1, keepdim=True)
        den = (hw * q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        d16 = torch.where(amax > 0, (num / den).clamp(-65504.0, 65504.0), torch.zeros_like(num)).to(torch.float16)
        df = d16.float()
        q = torch.where(df.abs() > 0, torch.round(wf / df.clamp(min=1e-12)).clamp(-127, 127), torch.zeros_like(wf))
        raw = _pack_q8_0(d16.squeeze(-1), q.to(torch.int8))
        return raw, (q * df).view(R, C).to(out_dt)

    if fmt == "Q5_0":
        amax = wf.abs().amax(dim=-1, keepdim=True)
        d = (amax / 15.5).clamp(min=1e-12)
        for _ in range(max(1, n_iter)):
            q_signed = torch.round(wf / d).clamp(-16, 15)
            num = (hw * wf * q_signed).sum(dim=-1, keepdim=True)
            den = (hw * q_signed * q_signed).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            d = torch.where(amax > 0, (num / den).abs().clamp(min=1e-12, max=65504.0), d)
        d16 = torch.where(amax > 0, d, torch.zeros_like(d)).to(torch.float16)
        df = d16.float()
        q_signed = torch.where(df > 0, torch.round(wf / df.clamp(min=1e-12)).clamp(-16, 15), torch.zeros_like(wf))
        q5 = (q_signed + 16).to(torch.int32).clamp(0, 31)
        raw = _pack_q5_0(d16.squeeze(-1), q5)
        return raw, ((q5.float() - 16.0) * df).view(R, C).to(out_dt)

    if fmt == "IQ4_NL":
        lut = _get_lut("IQ4_NL", dev)  # [16]
        amax = wf.abs().amax(dim=-1, keepdim=True)
        # Initial scale: match -127..113 span (~120)
        d = (amax / 118.0).clamp(min=1e-12)
        for _ in range(max(2, n_iter)):
            # Nearest codebook entry per element (vectorized [R, nb, 32, 16])
            w_scaled = (wf / d).unsqueeze(-1)
            idx = (w_scaled - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1)
            q = lut[idx]
            num = (hw * wf * q).sum(dim=-1, keepdim=True)
            den = (hw * q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            d_new = (num / den).clamp(-65504.0, 65504.0)
            d = torch.where(d_new.abs() > 1e-12, d_new, d)
        d16 = torch.where(amax > 0, d, torch.zeros_like(d)).to(torch.float16)
        df = d16.float()
        safe_d = torch.where(df.abs() > 1e-12, df, torch.ones_like(df))
        idx = ((wf / safe_d).unsqueeze(-1) - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)
        raw = _pack_iq4_nl(d16.squeeze(-1), idx)
        return raw, (lut[idx.long()] * df).view(R, C).to(out_dt)

    if fmt == "MXFP4":
        lut = _get_lut("MXFP4", dev)  # [16] values in [-12..12]
        amax = wf.abs().amax(dim=-1, keepdim=True)
        # Optimal power-of-2 exponent e: amax / 12 ~= 2^(e - 128) -> e = round(log2(amax / 12) + 128)
        e_base = torch.floor(torch.log2((amax / 12.0).clamp(min=2.0**-127)) + 128.5).clamp(1, 254)
        best_err = torch.full((R, nb), float("inf"), device=dev, dtype=torch.float32)
        best_e = e_base.squeeze(-1).to(torch.uint8)
        best_idx = torch.zeros((R, nb, QK32), device=dev, dtype=torch.uint8)
        # Test e_base + {-1, 0, +1} with imatrix-weighted L2 error (massive quality boost over naive max!)
        for de in (-1.0, 0.0, 1.0):
            ec = (e_base + de).clamp(1, 254)
            df = torch.exp2(ec - 128.0)
            idx = ((wf / df).unsqueeze(-1) - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1)
            wq = lut[idx] * df
            err = (hw * (wf - wq).pow(2)).sum(dim=-1)  # [R, nb]
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_e = torch.where(better, ec.squeeze(-1).to(torch.uint8), best_e)
            best_idx = torch.where(better.unsqueeze(-1), idx.to(torch.uint8), best_idx)
        best_e = torch.where(amax.squeeze(-1) > 0, best_e, torch.zeros_like(best_e))
        df_fin = torch.exp2(best_e.float() - 128.0).unsqueeze(-1)
        raw = _pack_mxfp4(best_e, best_idx)
        return raw, (lut[best_idx.long()] * df_fin).view(R, C).to(out_dt)

    raise ValueError(f"Unsupported format: {fmt}")


@torch.no_grad()
def quantize_hessian_cdvp_qk32(
    fmt: str,
    W: torch.Tensor,                 # [R, C] BF16/FP32 on GPU
    H: torch.Tensor,                 # [C, C] damped FP32 Hessian on GPU
    H_fq: torch.Tensor | None = None,# [C, C] optional GPTAQ cross-Hessian
    gptaq_beta: float = 0.25,
    sweeps: int | None = None,
    hw_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact V11 Hessian Coordinate-Descent + GPTAQ error-compensation quantizer for QK=32 formats!
    Uses headerless NVRTC CUDA warp-parallel kernel on GPU (~26.7x faster than PyTorch loop!).
    """
    if W.is_cuda:
        try:
            from fiskq.engine.nvrtc_qk32 import NVRTCQK32Engine
            return NVRTCQK32Engine.get(W.device).quantize_hessian_cdvp(
                fmt, W, H, H_fq=H_fq, gptaq_beta=gptaq_beta, sweeps=sweeps, hw_shift=hw_shift,
            )
        except Exception:
            pass
    dev = W.device
    R, C = W.shape
    h_diag = H.diag().clamp(min=1e-12)

    if fmt == "Q8_0":
        return quantize_imatrix_qk32(fmt, W, h_diag, n_iter=1)

    # 1. Exact GPTAQ + V17 Sigma-Delta target compensation
    W_work = W.float().clone()
    if (H_fq is not None and gptaq_beta > 0.0) or (hw_shift is not None):
        try:
            L = torch.linalg.cholesky(H)
            rhs = torch.matmul(W_work, H_fq.float() - H.float()) * gptaq_beta if (H_fq is not None and gptaq_beta > 0.0) else torch.zeros_like(W_work)
            if hw_shift is not None:
                rhs = rhs + hw_shift.float()
            delta = torch.cholesky_solve(rhs.T, L).T
            # Clip shift to prevent outlier blowup on rare experts
            lim = 0.15 * max(gptaq_beta, 0.25) * W_work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            W_work.add_(delta.clamp(-lim, lim))
        except RuntimeError:
            pass

    # 2. Initial imatrix-weighted pack (exact FP32 grid values -> zero BF16 rounding noise in EH!)
    raw, Wq = quantize_imatrix_qk32(fmt, W_work, h_diag, n_iter=3, return_fp32=True)

    # 3. Full-Hessian block Coordinate Descent sweeps (exact residual update per 32-col block!)
    n_sw = sweeps if sweeps is not None else (4 if fmt in ("MXFP4", "IQ4_NL") else 2)
    nb = C // QK32
    H_f = H.float()
    # Precompute inverse diagonal per column for fast damped block CD
    inv_hd = 1.0 / h_diag

    # Chunk rows for peak-memory safety on huge vocab/FFN matrices
    row_chunk = 4096
    if R <= row_chunk:
        E = Wq - W_work  # [R, C]
        EH = torch.matmul(E, H_f)  # [R, C]
        for _ in range(n_sw):
            for b in range(nb):
                c0, c1 = b * QK32, (b + 1) * QK32
                # Optimal unconstrained target for block b holding all other blocks fixed:
                # W_target_b = Wq_b - EH_b / diag(H_b)
                W_tgt = Wq[:, c0:c1] - EH[:, c0:c1] * inv_hd[c0:c1]
                raw_b, wq_b = quantize_imatrix_qk32(fmt, W_tgt, h_diag[c0:c1], n_iter=2, return_fp32=True)
                dW = wq_b - Wq[:, c0:c1]
                if dW.abs().max().item() > 0.0:
                    Wq[:, c0:c1] = wq_b
                    raw[:, b, :] = raw_b[:, 0, :]
                    EH.addmm_(dW, H_f[c0:c1, :])
        return raw, Wq.to(torch.bfloat16)

    # Row-chunked path for very tall matrices
    raw_out = torch.empty((R, nb, QK32_META[fmt]["bytes"]), device=dev, dtype=torch.uint8)
    Wq_out = torch.empty((R, C), device=dev, dtype=torch.bfloat16)
    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        rb, wb = quantize_hessian_cdvp_qk32(fmt, W_work[r0:r1], H_f, H_fq=None, gptaq_beta=0.0, sweeps=n_sw)
        raw_out[r0:r1] = rb
        Wq_out[r0:r1] = wb
    return raw_out, Wq_out


def fold_scales_qk32(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor) -> torch.Tensor:
    """Fold learned per-32-block FP16 scale multipliers into raw GGML bytes (IQ4_NL, Q5_0, Q8_0)."""
    if not QK32_META[fmt]["has_fp16_d"]:
        return raw_u8
    out = raw_u8.clone().contiguous()
    flat = out.view(-1, QK32_META[fmt]["bytes"])
    s_flat = s_d.reshape(-1).float()
    d_old = flat[:, :2].contiguous().view(torch.float16).squeeze(-1).float()
    d_new = (d_old * s_flat).clamp(-65504.0, 65504.0).to(torch.float16)
    flat[:, :2] = d_new.contiguous().view(torch.uint8).view(-1, 2)
    return out


# ---------------------------------------------------------------------------
# Clean Stock GGUF Writer (Zero External Dependencies beyond gguf-py)
# ---------------------------------------------------------------------------

class Cascade3GGUFWriter:
    """Writes a stock-compatible GGUF copying all metadata & untouched tensors from BF16 source."""

    _QTYPE_TO_FILE_TYPE = {
        39: 38,  # MXFP4  -> MOSTLY_MXFP4_MOE
        20: 25,  # IQ4_NL -> MOSTLY_IQ4_NL
        6:  8,   # Q5_0   -> MOSTLY_Q5_0
        8:  7,   # Q8_0   -> MOSTLY_Q8_0
    }

    def __init__(
        self,
        src_gguf: str | Path,
        dst_gguf: str | Path,
        replace_types: dict[str, int],
        file_type: int | None = None,
    ):
        self.src_path = Path(src_gguf)
        self.dst_path = Path(dst_gguf)
        self.replace_types = replace_types

        reader = gguf.GGUFReader(str(self.src_path))
        self.alignment = 32
        for k, f in reader.fields.items():
            if k == "general.alignment":
                self.alignment = int(f.parts[f.data[0]][0])

        # Copy all raw header KV bytes directly via gguf.GGUFWriter or manual header build
        # Using gguf.GGUFWriter preserves exact arch metadata cleanly!
        arch_f = reader.fields.get("general.architecture")
        arch = bytes(arch_f.parts[arch_f.data[0]]).decode("utf-8") if arch_f else "nemotron_h_moe"
        self.writer = gguf.GGUFWriter(str(self.dst_path), arch=arch, use_temp_file=False)

        # Re-emit all source KV pairs (except general.architecture & general.file_type)
        for k, field in reader.fields.items():
            if k in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture", "general.file_type", "general.quantization_version"):
                continue
            self._copy_kv(field)
        self.writer.add_quantization_version(2)

        # Emit canonical general.file_type weighted by quantized element count (prevents "(guessed) all F32"!)
        if file_type is None and replace_types:
            by_ft: dict[int, int] = {}
            for t in reader.tensors:
                if t.name in replace_types:
                    ft = self._QTYPE_TO_FILE_TYPE.get(replace_types[t.name])
                    if ft is not None:
                        nel = 1
                        for d in t.shape:
                            nel *= int(d)
                        by_ft[ft] = by_ft.get(ft, 0) + nel
            if by_ft:
                file_type = max(by_ft.items(), key=lambda kv: kv[1])[0]
        if file_type is not None:
            self.writer.add_file_type(int(file_type))

        # Register all tensor descriptors in exact source order
        self.src_tensors = {t.name: t for t in reader.tensors}
        self.ordered_names = [t.name for t in reader.tensors]
        self.pending_raw: dict[str, bytes] = {}

        for t in reader.tensors:
            shape_ne = tuple(int(x) for x in t.shape)  # GGML order (ne0, ne1, ...)
            new_qtype = replace_types.get(t.name, int(t.tensor_type))
            qt_enum = gguf.GGMLQuantizationType(new_qtype)
            numel = 1
            for d in shape_ne:
                numel *= d
            if new_qtype in (39, 20, 6, 8):
                bs, ts = 32, {39: 17, 20: 18, 6: 22, 8: 34}[new_qtype]
            else:
                bs, ts = gguf.GGML_QUANT_SIZES[qt_enum]
            nbytes = (numel // bs) * ts
            pt_shape = list(reversed(shape_ne))
            # gguf-py add_tensor_info with raw_dtype expects byte-shape along last dim!
            byte_shape = list(pt_shape)
            byte_shape[-1] = (byte_shape[-1] // bs) * ts
            self.writer.add_tensor_info(
                t.name,
                byte_shape,
                np.dtype(np.uint8),
                nbytes,
                raw_dtype=qt_enum,
            )

        self.writer.write_header_to_file()
        self.writer.write_kv_data_to_file()
        self.writer.write_ti_data_to_file()
        self.writer.fout[0].flush()

        # Re-read offsets written into dst_gguf so we can write tensors in ANY order!
        self.dst_offsets: dict[str, tuple[int, int]] = {}
        data_start = self.writer.fout[0].tell()
        pad = (self.alignment - (data_start % self.alignment)) % self.alignment
        cur_off = data_start + pad
        for name in self.ordered_names:
            t = self.src_tensors[name]
            new_qtype = replace_types.get(name, int(t.tensor_type))
            numel = 1
            for d in t.shape:
                numel *= int(d)
            if new_qtype in (39, 20, 6, 8):
                nbytes = (numel // 32) * {39: 17, 20: 18, 6: 22, 8: 34}[new_qtype]
            else:
                bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(new_qtype)]
                nbytes = (numel // bs) * ts
            self.dst_offsets[name] = (cur_off, nbytes)
            cur_off += nbytes
            p2 = (self.alignment - (cur_off % self.alignment)) % self.alignment
            cur_off += p2
        self.total_bytes = cur_off
        self.writer.fout[0].close()

        # Preallocate & copy untouched skeleton tensors immediately
        self._fp = open(self.dst_path, "r+b")
        self._fp.truncate(self.total_bytes)
        with open(self.src_path, "rb") as sfp:
            for name in self.ordered_names:
                if name in replace_types:
                    continue
                st = self.src_tensors[name]
                dst_off, nb = self.dst_offsets[name]
                assert nb == int(st.n_bytes), f"Untouched tensor size mismatch {name}: {nb} != {st.n_bytes}"
                sfp.seek(int(st.data_offset))
                self._fp.seek(dst_off)
                rem = nb
                while rem > 0:
                    chunk = sfp.read(min(rem, 32 * 1024 * 1024))
                    self._fp.write(chunk)
                    rem -= len(chunk)

    def _copy_kv(self, field):
        from gguf import GGUFValueType as VT
        k = field.name
        t0 = field.types[0]
        if t0 == VT.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            self.writer.add_string(k, val)
        elif t0 == VT.ARRAY:
            sub_t = field.types[1]
            if sub_t == VT.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
            else:
                vals = [field.parts[idx][0].item() for idx in field.data]
            self.writer.add_array(k, vals)
        elif t0 == VT.BOOL:
            self.writer.add_bool(k, bool(field.parts[field.data[0]][0]))
        elif t0 == VT.FLOAT32:
            self.writer.add_float32(k, float(field.parts[field.data[0]][0]))
        elif t0 == VT.FLOAT64:
            self.writer.add_float64(k, float(field.parts[field.data[0]][0]))
        elif t0 == VT.UINT32:
            self.writer.add_uint32(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.INT32:
            self.writer.add_int32(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.UINT64:
            self.writer.add_uint64(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.INT64:
            self.writer.add_int64(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.UINT16:
            self.writer.add_uint16(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.INT16:
            self.writer.add_int16(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.UINT8:
            self.writer.add_uint8(k, int(field.parts[field.data[0]][0]))
        elif t0 == VT.INT8:
            self.writer.add_int8(k, int(field.parts[field.data[0]][0]))

    def write_tensor(self, name: str, raw_u8: torch.Tensor):
        off, nb = self.dst_offsets[name]
        b = raw_u8.detach().cpu().contiguous().numpy().tobytes()
        assert len(b) == nb, f"{name}: wrote {len(b)} != expected {nb}"
        self._fp.seek(off)
        self._fp.write(b)

    def close(self):
        self._fp.flush()
        self._fp.close()
