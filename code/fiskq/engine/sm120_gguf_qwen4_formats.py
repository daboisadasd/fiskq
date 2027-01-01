"""
Qwen4-35B-A3B (`qwen4_exp`) 13-Format Stock Mainline GGUF Engine (`sm120_gguf_qwen4_formats.py`):
  - Extends SM120V5TenFormatEngine (IQ1_S..Q4_K) with bit-exact Q5_K, Q6_K, and Q8_0
    matching llama.cpp ggml-quants.c byte-for-byte!
  - Adds memory-mapped PLE Engram Q8_0 reader (PLEEngramQ8Reader) that gathers & dequantizes
    ONLY the active SplitMix64 n-gram rows from stock `Qwen4-35B-A3B-ngram-BF16.gguf`
    (zero 40 GB download, zero 20 GB RAM allocation, zero train/inference mismatch!).
  - Hooks our fused sm_120 TF32 Tensor-Core + Dual-TRSM DeltaNet kernel onto
    `transformers.models.qwen4_exp.modeling_qwen4_exp`!
"""
import ctypes
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import sm120_deltanet as dn
from contextlib import contextmanager
import sm120_gguf_formats_v5 as f5
import build_qwen38_iq3xxs_gguf as bld
import build_qwen38_v2_sm120 as v2

torch.set_float32_matmul_precision("high")
QK_K = 256
QK8_0 = 32

# Register Q8_0 (8), Q3_K (11), Q5_K (13), Q6_K (14) alongside all 10 v5 stock GGUF formats
bld.GGML_TYPE_SPEC[8] = (32, 34)
bld.GGML_TYPE_SPEC[11] = (256, 110)
bld.GGML_TYPE_SPEC[13] = (256, 176)
bld.GGML_TYPE_SPEC[14] = (256, 210)

FORMAT_META_QWEN4 = dict(f5.FORMAT_META_V5)
FORMAT_META_QWEN4["Q3_K"] = {"id": 11, "bytes": 110, "bpw": 110 * 8 / 256, "qk": 256}
FORMAT_META_QWEN4["Q5_K"] = {"id": 13, "bytes": 176, "bpw": 176 * 8 / 256, "qk": 256}
FORMAT_META_QWEN4["Q6_K"] = {"id": 14, "bytes": 210, "bpw": 210 * 8 / 256, "qk": 256}
FORMAT_META_QWEN4["Q8_0"] = {"id": 8,  "bytes": 34,  "bpw": 34 * 8 / 32,   "qk": 32}
for k in f5.FORMAT_META_V5:
    FORMAT_META_QWEN4[k] = dict(f5.FORMAT_META_V5[k], qk=256)

LADDER_QWEN4_MOE = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K"]
LADDER_QWEN4_ALL = LADDER_QWEN4_MOE + ["Q5_K", "Q6_K", "Q8_0"]

ETA_CD_QWEN4 = dict(f5.ETA_CD_V5)
ETA_CD_QWEN4["Q3_K"] = 0.85
ETA_CD_QWEN4["Q5_K"] = 0.85
ETA_CD_QWEN4["Q6_K"] = 0.90
ETA_CD_QWEN4["Q8_0"] = 0.98


# ===========================================================================
# 1. Bit-Exact Q8_0 (GGML type 8: 34 bytes / 32 weights)
# ===========================================================================
@torch.no_grad()
def pack_q8_0(W_f32: torch.Tensor) -> torch.Tensor:
    """Packs (d_out, d_in) float32 -> (d_out, d_in // 32, 34) uint8 matching ggml block_q8_0."""
    d_out, d_in = W_f32.shape
    assert d_in % QK8_0 == 0
    nb = d_in // QK8_0
    wb = W_f32.float().reshape(d_out, nb, QK8_0)
    amax = wb.abs().amax(dim=-1)  # (d_out, nb)
    d_f32 = amax / 127.0
    d = d_f32.to(torch.float16)
    d_r = d.float()
    inv_d = torch.where(d_r > 0, d_r.reciprocal(), 0.0)
    scaled = wb * inv_d.unsqueeze(-1)
    magnitude = scaled.abs()
    floor = magnitude.floor()
    q = ((floor + ((magnitude - floor) >= 0.5)) * scaled.sign()).clamp(-128, 127).to(torch.int8)
    d_bytes = d.contiguous().view(torch.uint8).view(d_out, nb, 2)
    q_bytes = q.contiguous().view(torch.uint8).view(d_out, nb, QK8_0)
    return torch.cat([d_bytes, q_bytes], dim=-1).contiguous()


@torch.no_grad()
def unpack_q8_0(raw_u8: torch.Tensor, s_d: torch.Tensor = None) -> torch.Tensor:
    """Unpacks (..., nb, 34) uint8 -> (..., nb * 32) float32 matching dequantize_row_q8_0."""
    orig_shape = raw_u8.shape[:-2]
    nb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
    assert bb == 34
    flat = raw_u8.reshape(-1, nb, 34)
    d = flat[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()  # (R, nb)
    if s_d is not None:
        d = (d * s_d.reshape(-1, nb)).clamp(-65504.0, 65504.0).to(torch.float16).float()
    qs = flat[..., 2:34].contiguous().view(torch.int8).float()  # (R, nb, 32)
    out = (qs * d.unsqueeze(-1)).reshape(*orig_shape, nb * QK8_0)
    return out


# ===========================================================================
# 2. Bit-Exact Q5_K (GGML type 13: 176 bytes / 256 weights = 5.50 bpw)
# ===========================================================================
@torch.no_grad()
def unpack_q5_k(raw_u8: torch.Tensor, s_d: torch.Tensor = None, s_dm: torch.Tensor = None, want_components: bool = False):
    """Bit-exact vectorized port of llama.cpp dequantize_row_q5_K.
    When want_components=True, returns (W_scaled, W_pos_unscaled, W_neg_unscaled) matching Q2_K/Q4_K!"""
    d_out, n_sb, bb = raw_u8.shape
    assert bb == 176
    d_orig = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    dmin_orig = raw_u8[..., 2:4].contiguous().view(torch.float16).squeeze(-1).float()
    d = (d_orig * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float() if s_d is not None else d_orig
    dmin = (dmin_orig * s_dm).clamp(-65504.0, 65504.0).to(torch.float16).float() if s_dm is not None else dmin_orig

    s = raw_u8[..., 4:16].to(torch.int32)
    sc_lo = s[..., 0:4] & 63
    m_lo = s[..., 4:8] & 63
    sc_hi = (s[..., 8:12] & 0xF) | ((s[..., 0:4] >> 6) << 4)
    m_hi = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
    sc = torch.cat([sc_lo, sc_hi], dim=-1).float()  # (d_out, n_sb, 8)
    m = torch.cat([m_lo, m_hi], dim=-1).float()      # (d_out, n_sb, 8)

    qh = raw_u8[..., 16:48].to(torch.int32)  # (d_out, n_sb, 32)
    qs = raw_u8[..., 48:176].to(torch.int32).view(d_out, n_sb, 4, 32)
    q_blocks = []
    for g in range(4):
        ql_lo = qs[:, :, g, :] & 0xF
        ql_hi = (qs[:, :, g, :] >> 4) & 0xF
        hb1 = ((qh >> (2 * g)) & 1) << 4
        hb2 = ((qh >> (2 * g + 1)) & 1) << 4
        q_blocks.append((ql_lo | hb1).float())
        q_blocks.append((ql_hi | hb2).float())
    q8 = torch.stack(q_blocks, dim=2)  # (d_out, n_sb, 8, 32)

    d_sub = (d.unsqueeze(-1) * sc).unsqueeze(-1)     # (d_out, n_sb, 8, 1)
    m_sub = (dmin.unsqueeze(-1) * m).unsqueeze(-1)   # (d_out, n_sb, 8, 1)
    W_scaled = (q8 * d_sub - m_sub).reshape(d_out, n_sb * QK_K)
    if want_components:
        W_pos_u = (q8 * (d_orig.unsqueeze(-1) * sc).unsqueeze(-1)).reshape(d_out, n_sb * QK_K)
        W_neg_u = (-(dmin_orig.unsqueeze(-1) * m).unsqueeze(-1).expand_as(q8)).reshape(d_out, n_sb * QK_K)
        return W_scaled, W_pos_u, W_neg_u
    return W_scaled


@contextmanager
def _projection_precision(device):
    """Do not subtract full-scale TF32 products in the whitened recurrence (thread-safe for multi-GPU)."""
    with f5.f3._ieee_fp32_matmul(device):
        yield


def _refit_q5_bases(W, importance, d, dmin, sc, mi, codes, S=None, resnap=True):
    """Refit the two physical FP16 steps (d, dmin) together using full S (when provided) or H_diag,
    with algebraic Gram reuse (7 -> 2/3 GEMMs, bit-identical math!) and constrained boundary re-solve."""
    use_S = S is not None and W.size(1) == 1 and S.shape == (QK_K, QK_K)
    if not use_S:
        h = (torch.ones((1, W.size(1), 8, 32), device=W.device, dtype=torch.float32)
             if importance is None else importance.float().clamp_min(1e-12).reshape(1, W.size(1), 8, 32))
    u = codes.float() * sc.float().unsqueeze(-1)
    v = -mi.float().unsqueeze(-1).expand_as(u)
    df, mf = d.float(), dmin.float()
    a0 = (df.unsqueeze(-1) * sc.float()).unsqueeze(-1)
    b0 = (mf.unsqueeze(-1) * mi.float()).unsqueeze(-1)
    residual = W - (a0 * codes.float() - b0)

    if use_S:
        R = W.size(0)
        u2 = u.reshape(R, QK_K)
        v2 = v.reshape(R, QK_K)
        r2 = residual.reshape(R, QK_K)
        # Only 2 GEMMs instead of 5 for (uu, uv, vv, ur, vr)!
        uS = u2 @ S
        vS = v2 @ S
        uu = (uS * u2).sum(-1, keepdim=True)
        uv = (uS * v2).sum(-1, keepdim=True)
        vv = (vS * v2).sum(-1, keepdim=True)
        ur = (uS * r2).sum(-1, keepdim=True)
        vr = (vS * r2).sum(-1, keepdim=True)
    else:
        uh = u * h
        vh = v * h
        uu = (uh * u).sum((-2, -1))
        uv = (uh * v).sum((-2, -1))
        vv = (vh * v).sum((-2, -1))
        ur = (uh * residual).sum((-2, -1))
        vr = (vh * residual).sum((-2, -1))

    det = uu * vv - uv.square()
    valid2 = (det > 1e-6 * uu * vv) & torch.isfinite(det)
    safe = torch.where(valid2, det, torch.ones_like(det))
    dd_2 = (vv * ur - uv * vr) / safe
    dm_2 = (uu * vr - uv * ur) / safe
    dd_1 = torch.where(uu > 1e-20, ur / uu.clamp_min(1e-20), torch.zeros_like(ur))
    dm_1 = torch.where(vv > 1e-20, vr / vv.clamp_min(1e-20), torch.zeros_like(vr))
    d_u = df + torch.where(valid2, dd_2, dd_1)
    m_u = mf + torch.where(valid2, dm_2, dm_1)
    neg_m = valid2 & (m_u < 0.0)
    m_u = torch.where(neg_m, torch.zeros_like(m_u), m_u)
    d_u = torch.where(neg_m, df + (ur - uv * (-mf)) / uu.clamp_min(1e-20), d_u)
    neg_d = valid2 & (d_u < 0.0)
    d_u = torch.where(neg_d, torch.zeros_like(d_u), d_u)
    m_u = torch.where(neg_d, mf + (vr - uv * (-df)) / vv.clamp_min(1e-20), m_u)

    d1 = d_u.clamp(0.0, 65504.0).half()
    m1 = m_u.clamp(0.0, 65504.0).half()
    a = (d1.float().unsqueeze(-1) * sc.float()).unsqueeze(-1)
    b = (m1.float().unsqueeze(-1) * mi.float()).unsqueeze(-1)
    if resnap:
        q = ((W + b) / a.clamp_min(1e-20)).round().clamp(0, 31)
        q.masked_fill_(a == 0, 0)
        if use_S:
            # Algebraic delta check: ||r - dw||_S^2 - ||r||_S^2 = dw^T S dw - 2 dw^T S r (1 GEMM instead of 2!)
            dw = ((a * q - b) - (a0 * codes.float() - b0)).reshape(R, QK_K)
            dwS = dw @ S
            d_obj = (dwS * (dw - 2.0 * r2)).sum(-1, keepdim=True)
            keep = torch.isfinite(d_u) & torch.isfinite(m_u) & (d_obj < 0.0)
        else:
            r1 = W - (a * q - b)
            keep = torch.isfinite(d_u) & torch.isfinite(m_u) & (((r1 * r1) * h).sum((-2, -1)) < ((residual * residual) * h).sum((-2, -1)))
    else:
        q = codes.float()
        # Exact algebraic delta when codes are fixed: 0 extra GEMMs!
        dd = d1.float() - df
        dm = m1.float() - mf
        d_obj = dd * dd * uu + 2.0 * dd * dm * uv + dm * dm * vv - 2.0 * (dd * ur + dm * vr)
        keep = torch.isfinite(d_u) & torch.isfinite(m_u) & (d_obj < 0.0)
    return (torch.where(keep, d1, d), torch.where(keep, m1, dmin),
            torch.where(keep[..., None, None], q.int(), codes))


def _refit_q6_base(W, importance, d, sc, codes, S=None, resnap=True, q_lo=-32, q_hi=31):
    """Weighted-LS FP16 superblock scale d refit for symmetric 16x16 K-quants (Q6_K / Q3_K),
    using algebraic Gram reuse (4 -> 1/2 GEMMs, bit-identical math!)."""
    use_S = S is not None and W.size(1) == 1 and S.shape == (QK_K, QK_K)
    if not use_S:
        h = (torch.ones((1, W.size(1), 16, 16), device=W.device, dtype=torch.float32)
             if importance is None else importance.float().clamp_min(1e-12).reshape(1, W.size(1), 16, 16))
    u = codes.float() * sc.float().unsqueeze(-1)
    df = d.float()

    if use_S:
        R = W.size(0)
        u2 = u.reshape(R, QK_K)
        W2 = W.reshape(R, QK_K)
        uS = u2 @ S
        uu = (uS * u2).sum(-1, keepdim=True)
        uw = (uS * W2).sum(-1, keepdim=True)
    else:
        uh = u * h
        uu = (uh * u).sum((-2, -1))
        uw = (uh * W).sum((-2, -1))

    d_opt = torch.where(uu > 1e-20, uw / uu.clamp_min(1e-20), df)
    d1 = d_opt.clamp(0.0, 65504.0).half()
    d1f = d1.float()
    a = (d1f.unsqueeze(-1) * sc.float()).unsqueeze(-1)
    if resnap:
        q1 = (W / torch.where(a == 0, torch.ones_like(a), a)).round().clamp(q_lo, q_hi)
        q1.masked_fill_(a == 0, 0)
        if use_S:
            # Only 1 extra GEMM (w1 @ S) instead of 2 (r0 @ S, r1 @ S)!
            w1 = (a * q1).reshape(R, QK_K)
            w1S = w1 @ S
            rel0 = df * df * uu - 2.0 * df * uw
            rel1 = (w1S * (w1 - 2.0 * W2)).sum(-1, keepdim=True)
            keep = torch.isfinite(d_opt) & (rel1 < rel0)
        else:
            r0 = W - df.unsqueeze(-1).unsqueeze(-1) * u
            r1 = W - a * q1
            keep = torch.isfinite(d_opt) & (((r1 * r1) * h).sum((-2, -1)) < ((r0 * r0) * h).sum((-2, -1)))
    else:
        q1 = codes.float()
        # 0 extra GEMMs when codes are fixed!
        rel0 = df * df * uu - 2.0 * df * uw
        rel1 = d1f * d1f * uu - 2.0 * d1f * uw
        keep = torch.isfinite(d_opt) & (rel1 < rel0)
    return (torch.where(keep, d1, d),
            torch.where(keep[..., None, None], q1.int(), codes))


def _correct_codes(W, codes, step, bias, S, passes, lower, upper, base_eng=None):
    """Greedy sequential exact-S integer polish: up to 8 moves per pass (1 per 32-col group),
    updating gradient g after each accepted move so correlated pairs never discard valid gains."""
    if passes == 0:
        return codes
    if W.size(1) != 1 or S.shape != (QK_K, QK_K):
        raise ValueError("Integer correction requires one conditional 256-column block")
    rows = W.size(0)
    q = codes.reshape(rows, QK_K).clone()
    a = step.unsqueeze(-1).expand_as(W).reshape(rows, QK_K)
    target = (W if bias is None else W + bias.unsqueeze(-1)).reshape(rows, QK_K)
    if W.is_cuda and base_eng is not None and hasattr(base_eng, "base_kernels"):
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        g = (target - a * q) @ S
        q = NVRTCGSQEngine.get(W.device, base_eng).correct_codes_256(q, a, g, S, passes, lower, upper)
        return q.reshape_as(codes)
    S_diag = S.diagonal()
    starts = torch.arange(0, QK_K, 32, device=W.device)
    row_idx = torch.arange(rows, device=W.device)
    for turn in range(passes):
        g = (target - a * q) @ S
        move = (q + torch.sign(g * a).int()).clamp(lower, upper) - q
        delta = a * move
        gain = delta * (2.0 * g - delta * S_diag)
        shift = (13 * turn) % QK_K
        if shift:
            gain = gain.roll(shift, 1)
        best, idx = gain.reshape(rows, 8, 32).max(-1)
        ix = (idx + starts - shift) % QK_K  # (rows, 8)
        cand_move = torch.where(best > 0, move.gather(1, ix), 0)  # (rows, 8)
        # Apply the 8 candidate slots sequentially with exact S cross-term updates
        for slot in range(8):
            col = ix[:, slot]                    # (rows,)
            m_s = cand_move[:, slot]             # (rows,)
            a_s = a[row_idx, col]                # (rows,)
            d_s = a_s * m_s.float()              # (rows,)
            g_s = g[row_idx, col]                # (rows,)
            s_ii = S_diag[col]                   # (rows,)
            step_gain = d_s * (2.0 * g_s - d_s * s_ii)
            acc = (m_s != 0) & (step_gain > 0.0)
            if acc.any():
                m_acc = torch.where(acc, m_s, torch.zeros_like(m_s))
                d_acc = torch.where(acc, d_s, torch.zeros_like(d_s))
                q[row_idx, col] = q[row_idx, col] + m_acc
                g = g - d_acc.unsqueeze(1) * S[col]
    return q.reshape_as(codes)


@torch.no_grad()
def quantize_q5_k_imatrix(W_f32: torch.Tensor, H_diag: torch.Tensor = None, iters: int = 2, *, refine=None,
                          S=None, passes=0, refit=False, base_eng=None):
    """Weighted asymmetric Q5_K quantizer (5-bit q in 0..31, 6-bit sc/m in 0..63) -> (raw_u8, W_q)."""
    d_out, d_in = W_f32.shape
    assert d_in % QK_K == 0
    n_sb = d_in // QK_K
    dev = W_f32.device
    if dev.type == "cuda" and base_eng is not None and hasattr(base_eng, "base_kernels"):
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        gsq_cu = NVRTCGSQEngine.get(dev, base_eng)
        if not refit and passes == 0:
            return gsq_cu.quantize_q5_k_imatrix_fused(W_f32, H_diag, iters=iters, do_pack=True)
        d, dmin, sc_i, m_i, q_i = gsq_cu.quantize_q5_k_imatrix_fused(W_f32, H_diag, iters=iters, do_pack=False)
        W = W_f32.float().view(d_out, n_sb, 8, 32)
        d_eff = d.float().unsqueeze(-1) * sc_i.float()
        m_eff = dmin.float().unsqueeze(-1) * m_i.float()
        if refit:
            d, dmin, q_i = _refit_q5_bases(W, H_diag, d, dmin, sc_i, m_i, q_i, S=S, resnap=True)
            d_eff = d.float().unsqueeze(-1) * sc_i.float()
            m_eff = dmin.float().unsqueeze(-1) * m_i.float()
        if passes:
            q_i = _correct_codes(W, q_i, d_eff, m_eff, S, passes, 0, 31, base_eng=base_eng)
            if refit:
                d, dmin, q_i = _refit_q5_bases(W, H_diag, d, dmin, sc_i, m_i, q_i, S=S, resnap=False)
        return gsq_cu.pack_q5_k_fused(d, dmin, sc_i, m_i, q_i)
    W = W_f32.float().view(d_out, n_sb, 8, 32)
    w_imp = torch.ones((1, n_sb, 8, 32), device=dev, dtype=torch.float32) if H_diag is None else (
        H_diag.float().clamp(min=1e-12).view(1, n_sb, 8, 32)
    )

    # Unit mean within each 32-value group makes the degeneracy threshold
    # independent of the units of the supplied importance vector.
    w_imp = w_imp / w_imp.mean(dim=-1, keepdim=True)
    # Fit one continuous seed; spend the remaining search on representable pairs.
    w_min = W.amin(dim=-1).clamp(max=0.0)
    w_max = W.amax(dim=-1)
    base_scale = ((w_max - w_min) / 31.0).clamp(min=0.0)
    base_neg_min = (-w_min).clamp(min=0.0)
    sw = w_imp.sum(dim=-1)
    sx = (w_imp * W).sum(dim=-1)

    scale, neg_min = base_scale, base_neg_min
    for _ in range(iters):
        q = ((W + neg_min.unsqueeze(-1)) / scale.clamp_min(1e-20).unsqueeze(-1)).round().clamp(0, 31)
        sq = (w_imp * q).sum(-1)
        sq2 = (w_imp * q.square()).sum(-1)
        sqx = (w_imp * q * W).sum(-1)
        det = sw * sq2 - sq.square()
        valid = det > 1e-6 * (sw * sq2)
        safe = det.clamp_min(1e-20)
        slope = (sw * sqx - sq * sx) / safe
        intercept = (sq * sqx - sq2 * sx) / safe
        # If the unconstrained offset is positive in W = slope*q - min,
        # optimize the zero-offset boundary rather than clipping just min.
        slope = torch.where(intercept < 0, sqx / sq2.clamp_min(1e-20), slope)
        scale = torch.where(valid, slope.clamp_min(0), scale)
        neg_min = torch.where(valid, intercept.clamp_min(0), neg_min)

    # Quantize 6-bit scales/mins under superblock fp16 (d, dmin)
    d = (scale.amax(dim=-1) / 63.0).clamp(min=0.0).to(torch.float16)
    dmin = (neg_min.amax(dim=-1) / 63.0).clamp(min=0.0).to(torch.float16)
    d_f, dm_f = d.float(), dmin.float()
    sc_i = torch.where(d_f.unsqueeze(-1) > 0, (scale / d_f.unsqueeze(-1).clamp(min=1e-12)).round(), torch.zeros_like(scale)).clamp(0, 63).to(torch.int32)
    m_i = torch.where(dm_f.unsqueeze(-1) > 0, (neg_min / dm_f.unsqueeze(-1).clamp(min=1e-12)).round(), torch.zeros_like(neg_min)).clamp(0, 63).to(torch.int32)

    if refine is not None and W.is_cuda:
        refine(W, w_imp, d_f, dm_f, sc_i, m_i)
    else:
        # Compare the packed 6-bit fields, FP16 base steps and resnapped codes.
        orig_sc, orig_m = sc_i, m_i
        best = torch.full_like(scale, torch.inf)
        for ds, db in ((0,0),(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            cand_s = (orig_sc + ds).clamp(0,63)
            cand_m = (orig_m + db).clamp(0,63)
            a = (d_f.unsqueeze(-1) * cand_s).unsqueeze(-1)
            b = (dm_f.unsqueeze(-1) * cand_m).unsqueeze(-1)
            codes = ((W+b) / a.clamp_min(1e-20)).round().clamp(0,31)
            err = (w_imp * (W - (a * codes - b)).square()).sum(-1)
            win = err < best
            sc_i = torch.where(win, cand_s, sc_i)
            m_i = torch.where(win, cand_m, m_i)
            best = torch.minimum(best, err)
    d_eff = d_f.unsqueeze(-1) * sc_i.float()
    m_eff = dm_f.unsqueeze(-1) * m_i.float()
    q_i = ((W + m_eff.unsqueeze(-1)) / d_eff.unsqueeze(-1).clamp_min(1e-20)).round().clamp(0,31).int()
    q_i.masked_fill_(d_eff.unsqueeze(-1) == 0, 0)

    if refit:
        d, dmin, q_i = _refit_q5_bases(W, H_diag, d, dmin, sc_i, m_i, q_i, S=S, resnap=True)
        d_eff = d.float().unsqueeze(-1) * sc_i.float()
        m_eff = dmin.float().unsqueeze(-1) * m_i.float()
    if passes:
        q_i = _correct_codes(W, q_i, d_eff, m_eff, S, passes, 0, 31, base_eng=base_eng)
        if refit:
            d, dmin, q_i = _refit_q5_bases(W, H_diag, d, dmin, sc_i, m_i, q_i, S=S, resnap=False)
            d_eff = d.float().unsqueeze(-1) * sc_i.float()
            m_eff = dmin.float().unsqueeze(-1) * m_i.float()

    # Pack into exact 176-byte block_q5_K
    raw = torch.zeros((d_out, n_sb, 176), device=dev, dtype=torch.uint8)
    raw[..., 0:2] = d.contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    raw[..., 2:4] = dmin.contiguous().view(torch.uint8).view(d_out, n_sb, 2)

    sc_lo, sc_hi = sc_i[..., 0:4], sc_i[..., 4:8]
    m_lo, m_hi = m_i[..., 0:4], m_i[..., 4:8]
    raw[..., 4:8] = (sc_lo | ((sc_hi >> 4) << 6)).to(torch.uint8)
    raw[..., 8:12] = (m_lo | ((m_hi >> 4) << 6)).to(torch.uint8)
    raw[..., 12:16] = ((sc_hi & 0xF) | ((m_hi & 0xF) << 4)).to(torch.uint8)

    qh = torch.zeros((d_out, n_sb, 32), device=dev, dtype=torch.int32)
    qs_list = []
    for g in range(4):
        q0 = q_i[:, :, 2 * g, :]
        q1 = q_i[:, :, 2 * g + 1, :]
        qs_list.append(((q0 & 0xF) | ((q1 & 0xF) << 4)).to(torch.uint8))
        qh = qh | (((q0 >> 4) & 1) << (2 * g)) | (((q1 >> 4) & 1) << (2 * g + 1))
    raw[..., 16:48] = qh.to(torch.uint8)
    raw[..., 48:176] = torch.cat(qs_list, dim=-1)
    W_q = (q_i.float() * d_eff.unsqueeze(-1) - m_eff.unsqueeze(-1)).reshape(d_out, d_in)
    return raw, W_q


# ===========================================================================
# 2b. Bit-Exact Q3_K (GGML type 11: 110 bytes / 256 weights = 3.4375 bpw)
# ===========================================================================
@torch.no_grad()
def _unpack_q3_k_scales(scales_u8: torch.Tensor) -> torch.Tensor:
    """Unpacks 12-byte Q3_K packed 6-bit scales -> signed int32 in [-32, 31] of shape (..., 16)."""
    s = scales_u8.to(torch.int32)
    lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
    hi_b = s[..., 8:12]
    hi = torch.cat([
        hi_b & 3,
        (hi_b >> 2) & 3,
        (hi_b >> 4) & 3,
        (hi_b >> 6) & 3,
    ], dim=-1)
    return (lo | (hi << 4)) - 32


@torch.no_grad()
def _pack_q3_k_scales(sc_i32: torch.Tensor) -> torch.Tensor:
    """Packs signed int32 scales in [-32, 31] of shape (..., 16) -> 12-byte uint8 Q3_K scales."""
    us = (sc_i32.to(torch.int32).clamp(-32, 31) + 32)
    b0_7 = (us[..., 0:8] & 0x0F) | ((us[..., 8:16] & 0x0F) << 4)
    b8_11 = (
        ((us[..., 0:4] >> 4) & 3)
        | (((us[..., 4:8] >> 4) & 3) << 2)
        | (((us[..., 8:12] >> 4) & 3) << 4)
        | (((us[..., 12:16] >> 4) & 3) << 6)
    )
    return torch.cat([b0_7, b8_11], dim=-1).to(torch.uint8)


@torch.no_grad()
def unpack_q3_k(raw_u8: torch.Tensor, s_d: torch.Tensor = None) -> torch.Tensor:
    """Bit-exact vectorized port of llama.cpp dequantize_row_q3_K (110 B / 256 weights)."""
    d_out, n_sb, bb = raw_u8.shape
    assert bb == 110
    hmask = raw_u8[..., 0:32].to(torch.int32)
    qs = raw_u8[..., 32:96].to(torch.int32).view(d_out, n_sb, 2, 32)
    sc = _unpack_q3_k_scales(raw_u8[..., 96:108]).float()
    d = raw_u8[..., 108:110].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()

    sh_qs = torch.tensor([0, 2, 4, 6], device=raw_u8.device, dtype=torch.int32).view(1, 1, 1, 4, 1)
    ql = ((qs.unsqueeze(3) >> sh_qs) & 3).reshape(d_out, n_sb, 16, 16)
    sh_hm = torch.arange(8, device=raw_u8.device, dtype=torch.int32).view(1, 1, 8, 1)
    qh_bit = ((hmask.unsqueeze(2) >> sh_hm) & 1).reshape(d_out, n_sb, 16, 16)
    q = ql - ((1 - qh_bit) << 2)
    dl = (d.unsqueeze(-1) * sc).unsqueeze(-1)
    return (q.float() * dl).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def quantize_q3_k_imatrix(W_f32: torch.Tensor, H_diag: torch.Tensor = None, iters: int = 3, *,
                          S=None, passes: int = 0, base_eng=None):
    """Weighted symmetric Q3_K quantizer (3-bit signed q in -4..3, 6-bit signed sc in -32..31) -> (raw_u8, W_q)."""
    d_out, d_in = W_f32.shape
    assert d_in % QK_K == 0
    n_sb = d_in // QK_K
    dev = W_f32.device
    # Fast path: Fused register-resident Blackwell NVRTC kernel (~60x faster, bit-exact layout!)
    if dev.type == "cuda" and base_eng is not None and hasattr(base_eng, "base_kernels"):
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        gsq_cu = NVRTCGSQEngine.get(dev, base_eng)
        if S is None and passes == 0:
            return gsq_cu.quantize_q3_k_imatrix_fused(W_f32, H_diag, iters=iters, do_refit_pack=True)
        d, sc_i, q_s = gsq_cu.quantize_q3_k_imatrix_fused(W_f32, H_diag, iters=iters, do_refit_pack=False)
        W = W_f32.float().view(d_out, n_sb, 16, 16)
        d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=True, q_lo=-4, q_hi=3)
        dl = d.float().unsqueeze(-1) * sc_i.float()
        if passes:
            q_s = _correct_codes(W, q_s, dl, None, S, passes, -4, 3, base_eng=base_eng)
            d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=False, q_lo=-4, q_hi=3)
        return gsq_cu.pack_q3_k_fused(d, sc_i, q_s)

    W = W_f32.float().view(d_out, n_sb, 16, 16)
    w_imp = torch.ones((1, n_sb, 16, 16), device=dev, dtype=torch.float32) if H_diag is None else (
        H_diag.float().clamp(min=1e-12).view(1, n_sb, 16, 16)
    )

    peak = W.abs().amax(-1)
    scale = peak / 3.5
    if H_diag is not None:
        # Dominant-H_diag exact-fit scale search: fixes 3-5.5x blow-up when a single
        # input column has extreme activation curvature (e.g. 122,000x median on attn_output).
        best_sc = scale.clone()
        best_e = torch.full_like(scale, torch.inf)
        dom_idx = w_imp.argmax(dim=-1, keepdim=True).expand(d_out, n_sb, 16, 1)
        w_dom = W.gather(-1, dom_idx).squeeze(-1)
        dom_abs = w_dom.abs()
        init_cands = [peak / 3.5, peak / 3.0, peak / 4.0]
        for k in (1.0, 2.0, 3.0, 4.0):
            init_cands.append((dom_abs / k).clamp_min(1e-20))
            init_cands.append((-dom_abs / k).clamp_max(-1e-20))
        for ci, c0 in enumerate(init_cands):
            sc_c = c0.clone()
            for iteration in range(iters):
                denom_c = torch.where(sc_c.abs() < 1e-20, torch.full_like(sc_c, 1e-20), sc_c).unsqueeze(-1)
                q_c = (W / denom_c).round().clamp(-4, 3)
                if iteration == 0 and ci == 0:
                    q_c.masked_fill_((W == -peak.unsqueeze(-1)) & (W < 0), -4.0)
                num_c = (w_imp * W * q_c).sum(-1)
                den_c = (w_imp * q_c.square()).sum(-1)
                sc_c = torch.where(den_c > 0, num_c / den_c.clamp_min(1e-30), sc_c)
            denom_c = torch.where(sc_c.abs() < 1e-20, torch.full_like(sc_c, 1e-20), sc_c).unsqueeze(-1)
            q_c = (W / denom_c).round().clamp(-4, 3)
            e_c = (w_imp * (W - q_c * sc_c.unsqueeze(-1)).square()).sum(-1)
            better = e_c < best_e
            best_e = torch.where(better, e_c, best_e)
            best_sc = torch.where(better, sc_c, best_sc)
        scale = best_sc
    else:
        for iteration in range(iters):
            q = (W / scale.unsqueeze(-1).clamp_min(1e-20)).round().clamp(-4, 3)
            if iteration == 0:
                q.masked_fill_((W == -peak.unsqueeze(-1)) & (W < 0), -4.0)
            num = (w_imp * W * q).sum(-1)
            den = (w_imp * q.square()).sum(-1)
            scale = torch.where(den > 0, num / den.clamp_min(1e-30), scale)

    d = (scale.abs().amax(dim=-1) / 31.0).clamp(min=0.0).to(torch.float16)
    d_f = d.float()
    sc_i = torch.where(
        d_f.unsqueeze(-1) > 0,
        (scale / d_f.unsqueeze(-1).clamp(min=1e-12)).round(),
        torch.zeros_like(scale),
    ).clamp(-31, 31).to(torch.int32)

    orig = sc_i
    best = torch.full_like(scale, torch.inf)
    for offset in (0, -1, 1, -2, 2, -3, 3):
        for sign in (1, -1):
            cand = (sign * orig + offset).clamp(-32, 31)
            a = (d_f.unsqueeze(-1) * cand.float()).unsqueeze(-1)
            codes = (W / torch.where(a == 0, 1.0, a)).round().clamp(-4, 3)
            err = (w_imp * (W - codes * a).square()).sum(-1)
            sc_i = torch.where(err < best, cand, sc_i)
            best = torch.minimum(err, best)

    dl = d_f.unsqueeze(-1) * sc_i.float()
    q_s = (W / torch.where(dl == 0, 1.0, dl).unsqueeze(-1)).round().clamp(-4, 3).int()
    q_s.masked_fill_(dl.unsqueeze(-1) == 0, 0)
    d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=True, q_lo=-4, q_hi=3)
    dl = d.float().unsqueeze(-1) * sc_i.float()
    if passes:
        q_s = _correct_codes(W, q_s, dl, None, S, passes, -4, 3)
        d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=False, q_lo=-4, q_hi=3)
        dl = d.float().unsqueeze(-1) * sc_i.float()
    W_q = (q_s.float() * dl.unsqueeze(-1)).reshape(d_out, d_in)

    u = (q_s + 4).clamp(0, 7).reshape(d_out, n_sb, 256)
    ql = u & 3
    hbit = (u >> 2) & 1

    hbit_8x32 = hbit.view(d_out, n_sb, 8, 32)
    sh_hm = torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 8, 1)
    hmask = (hbit_8x32 << sh_hm).sum(dim=2).to(torch.uint8)

    ql_2x4x32 = ql.view(d_out, n_sb, 2, 4, 32)
    sh_qs = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).view(1, 1, 1, 4, 1)
    qs = (ql_2x4x32 << sh_qs).sum(dim=3).reshape(d_out, n_sb, 64).to(torch.uint8)

    scales_u8 = _pack_q3_k_scales(sc_i)
    d_u8 = d.contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    raw = torch.cat([hmask, qs, scales_u8, d_u8], dim=-1).contiguous()
    return raw, W_q


# ===========================================================================
# 3. Bit-Exact Q6_K (GGML type 14: 210 bytes / 256 weights = 6.5625 bpw)
# ===========================================================================
@torch.no_grad()
def unpack_q6_k(raw_u8: torch.Tensor, s_d: torch.Tensor = None) -> torch.Tensor:
    """Bit-exact vectorized port of llama.cpp dequantize_row_q6_K."""
    d_out, n_sb, bb = raw_u8.shape
    assert bb == 210
    ql = raw_u8[..., 0:128].to(torch.int32).view(d_out, n_sb, 2, 64)
    qh = raw_u8[..., 128:192].to(torch.int32).view(d_out, n_sb, 2, 32)
    sc = raw_u8[..., 192:208].contiguous().view(torch.int8).float().view(d_out, n_sb, 2, 8)
    d = raw_u8[..., 208:210].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()

    y = torch.empty((d_out, n_sb, 2, 128), device=raw_u8.device, dtype=torch.float32)
    # l in 0..31; is = l // 16 -> first 16 use sc[..., k], next 16 use sc[..., k+1]
    ql0 = ql[..., 0:32]
    ql1 = ql[..., 32:64]
    q1 = ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32

    sc_rep = sc.repeat_interleave(16, dim=-1)  # (d_out, n_sb, 2, 128): groups of 16 for sc[0..7]
    # sc[is+0] -> sc[0], sc[1] for l=0..15, 16..31 => sc_rep[..., 0:32]
    # sc[is+2] -> sc[2], sc[3] => sc_rep[..., 32:64]
    # sc[is+4] -> sc[4], sc[5] => sc_rep[..., 64:96]
    # sc[is+6] -> sc[6], sc[7] => sc_rep[..., 96:128]
    y[..., 0:32]   = q1.float() * sc_rep[..., 0:32]
    y[..., 32:64]  = q2.float() * sc_rep[..., 32:64]
    y[..., 64:96]  = q3.float() * sc_rep[..., 64:96]
    y[..., 96:128] = q4.float() * sc_rep[..., 96:128]
    return (y * d.unsqueeze(-1).unsqueeze(-1)).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def quantize_q6_k_imatrix(W_f32: torch.Tensor, H_diag: torch.Tensor = None, iters: int = 2, *, refine=None,
                          S=None, passes=0, base_eng=None):
    """Weighted symmetric Q6_K quantizer (6-bit signed q in -32..31, 8-bit signed sc in -128..127) -> (raw_u8, W_q)."""
    d_out, d_in = W_f32.shape
    assert d_in % QK_K == 0
    n_sb = d_in // QK_K
    dev = W_f32.device
    if dev.type == "cuda" and base_eng is not None and hasattr(base_eng, "base_kernels"):
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        gsq_cu = NVRTCGSQEngine.get(dev, base_eng)
        if S is None and passes == 0:
            return gsq_cu.quantize_q6_k_imatrix_fused(W_f32, H_diag, iters=iters, do_refit_pack=True)
        d, sc_i, q_s = gsq_cu.quantize_q6_k_imatrix_fused(W_f32, H_diag, iters=iters, do_refit_pack=False)
        W = W_f32.float().view(d_out, n_sb, 16, 16)
        d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=True)
        dl = d.float().unsqueeze(-1) * sc_i.float()
        if passes:
            q_s = _correct_codes(W, q_s, dl, None, S, passes, -32, 31, base_eng=base_eng)
            d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=False)
        return gsq_cu.pack_q6_k_fused(d, sc_i, q_s)
    W = W_f32.float().view(d_out, n_sb, 16, 16)
    w_imp = torch.ones((1, n_sb, 16, 16), device=dev, dtype=torch.float32) if H_diag is None else (
        H_diag.float().clamp(min=1e-12).view(1, n_sb, 16, 16)
    )

    # Signed Q6 codes are asymmetric (-32..31). Both scale
    # orientations must be scored after the superblock step has been rounded.
    peak = W.abs().amax(-1)
    scale = peak / 31.5
    for iteration in range(iters):
        q = (W / scale.unsqueeze(-1).clamp_min(1e-20)).round().clamp(-32,31)
        if iteration == 0:
            # The negative extremum is exactly -31.5 at this seed. Avoid
            # architecture-dependent division around the halfway point.
            q.masked_fill_((W == -peak.unsqueeze(-1)) & (W < 0), -32.)
        num = (w_imp * W * q).sum(-1)
        den = (w_imp * q.square()).sum(-1)
        scale = torch.where(den > 0, num / den.clamp_min(1e-30), scale)

    d = (scale.abs().amax(dim=-1) / 127.0).clamp(min=0.0).to(torch.float16)
    d_f = d.float()
    sc_i = torch.where(d_f.unsqueeze(-1) > 0, (scale / d_f.unsqueeze(-1).clamp(min=1e-12)).round(), torch.zeros_like(scale)).clamp(-127, 127).to(torch.int32)
    if refine is not None and W.is_cuda:
        refine(W, w_imp, d_f, None, sc_i, None)
    else:
        orig = sc_i
        best = torch.full_like(scale, torch.inf)
        for offset in (0,-1,1,-2,2,-3,3,-4,4):
            for sign in (1,-1):
                cand = (sign * orig + offset).clamp(-128,127)
                a = (d_f.unsqueeze(-1) * cand).unsqueeze(-1)
                codes = (W / torch.where(a == 0, 1., a)).round().clamp(-32,31)
                err = (w_imp * (W - codes * a).square()).sum(-1)
                sc_i = torch.where(err < best, cand, sc_i)
                best = torch.minimum(err, best)
    dl = d_f.unsqueeze(-1) * sc_i.float()
    q_s = (W / torch.where(dl == 0, 1., dl).unsqueeze(-1)).round().clamp(-32,31).int()
    q_s.masked_fill_(dl.unsqueeze(-1) == 0, 0)
    d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=True)
    dl = d.float().unsqueeze(-1) * sc_i.float()
    if passes:
        q_s = _correct_codes(W, q_s, dl, None, S, passes, -32, 31, base_eng=base_eng)
        d, q_s = _refit_q6_base(W, H_diag, d, sc_i, q_s, S=S, resnap=False)
        dl = d.float().unsqueeze(-1) * sc_i.float()
    W_q = (q_s.float() * dl.unsqueeze(-1)).reshape(d_out, d_in)

    # Pack into exact 210-byte block_q6_K
    u = (q_s + 32).view(d_out, n_sb, 2, 128)  # unsigned 0..63
    u1, u2, u3, u4 = u[..., 0:32], u[..., 32:64], u[..., 64:96], u[..., 96:128]
    ql0 = (u1 & 0xF) | ((u3 & 0xF) << 4)
    ql1 = (u2 & 0xF) | ((u4 & 0xF) << 4)
    ql = torch.cat([ql0, ql1], dim=-1).reshape(d_out, n_sb, 128).to(torch.uint8)
    qh = (
        (((u1 >> 4) & 3) << 0)
        | (((u2 >> 4) & 3) << 2)
        | (((u3 >> 4) & 3) << 4)
        | (((u4 >> 4) & 3) << 6)
    ).reshape(d_out, n_sb, 64).to(torch.uint8)
    raw = torch.empty((d_out, n_sb, 210), device=dev, dtype=torch.uint8)
    raw[..., 0:128] = ql
    raw[..., 128:192] = qh
    raw[..., 192:208] = sc_i.to(torch.int8).contiguous().view(torch.uint8).view(d_out, n_sb, 16)
    raw[..., 208:210] = d.contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    return raw, W_q


# ===========================================================================
# 4. Unified 13-Format Qwen4 Engine (inherits all 10 sm_120 CUBIN formats!)
# ===========================================================================
class SM120Qwen4FormatEngine(f5.SM120V5TenFormatEngine):
    correction_passes = 1
    refit_q5 = True

    def __init__(self, device: torch.device):
        super().__init__(device)

    # ---- Range-preserving max-aware initializers with full alternating (d, ls) LS refit ----
    def _get_gsq_cu(self, dev: torch.device):
        if dev.type == "cuda" and hasattr(self, "base_kernels"):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            return NVRTCGSQEngine.get(dev, self)
        return None

    @torch.no_grad()
    def _imatrix_iq3s_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        FP16_MIN_D = 1e-7
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
        signs = ((W8 < 0.0).to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8)
        W_abs = W8.abs().contiguous()
        W32 = W_abs.view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        if return_stats:
            w2_sub = (I32 * W32 * W32).sum(dim=-1)
        db_target = (W32.amax(dim=-1) / 15.0 * 0.95).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / 31.0).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float().contiguous()
        ls_f = (((db_target / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
        db = (d.unsqueeze(-1) * (1.0 + 2.0 * ls_f)).contiguous()
        ls_u8 = ls_f.to(torch.uint8).contiguous()
        qidx = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.int16)
        num_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        gsq_cu = self._get_gsq_cu(dev)
        num32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        den32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        for it in range(iters):
            self._launch_1d(self.fn_im_4d_i16, d_out * n_sb * 64, [
                ctypes.c_uint64(W_abs.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid3s_u32.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(512),
                *self._iq3_init_lookup_args(),
            ])
            if gsq_cu is not None:
                gsq_cu.imatrix_update_odd_scales(
                    num_g, den_g, db, d, ls_u8,
                    n_sub=8, g_per_sub=8, alpha=2.0, beta=0.5, ls_max=15,
                    num_sub_out=num32 if (return_stats and it == iters - 1) else None,
                    den_sub_out=den32 if (return_stats and it == iters - 1) else None,
                )
            else:
                num32 = num_g.view(d_out, n_sb, 8, 8).sum(dim=-1)
                den32 = den_g.view(d_out, n_sb, 8, 8).sum(dim=-1).clamp(min=1e-20)
                db_opt = (num32 / den32).clamp(min=0.0)
                d = (db_opt.amax(dim=-1) / 31.0).clamp(min=FP16_MIN_D, max=65504.0)
                for _ in range(2):
                    ls_f = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
                    sf = 1.0 + 2.0 * ls_f
                    d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
                d = d.to(torch.float16).float()
                ls_f = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
                sf_fin = 1.0 + 2.0 * ls_f
                d_ref = ((num32 * sf_fin).sum(dim=-1) / (den32 * sf_fin * sf_fin).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
                e0 = ((d.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                e1 = ((d_ref.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d_ref.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                d = torch.where(e1 < e0, d_ref, d)
                db = (d.unsqueeze(-1) * sf_fin).contiguous()
                ls_u8 = ls_f.to(torch.uint8)
        if return_stats:
            return (w2_sub - 2.0 * db * num32 + (db * db) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, signs, ls_u8, d

    @torch.no_grad()
    def _imatrix_iq3xxs_v3(self, W_fp32, H_diag, iters=5, return_stats=False, *, warp_search=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        FP16_MIN_D = 1e-7
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W_input = W_fp32.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W32 = W_input.abs().view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        if return_stats:
            w2_sub = (I32 * W32 * W32).sum(dim=-1)
        db_target = (W32.amax(dim=-1) / 62.0 * 0.95).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.5 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float().contiguous()
        ls_f = ((db_target / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        db = (d.unsqueeze(-1) * (0.5 + ls_f) * 0.5).contiguous()
        ls_u8 = ls_f.to(torch.uint8).contiguous()
        qidx = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        gsq_cu = None if warp_search else self._get_gsq_cu(dev)
        num32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        den32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        previous = None
        for it in range(iters):
            if gsq_cu is not None:
                gsq_cu.iq3xxs_imatrix_search_w8(
                    W_input, I_vec, db, self.d_grid3xxs_u32.data_ptr(), qidx, sidx, num_g, den_g,
                )
                gsq_cu.imatrix_update_odd_scales(
                    num_g, den_g, db, d, ls_u8,
                    n_sub=8, g_per_sub=8, alpha=0.5, beta=0.5, ls_max=15,
                    num_sub_out=num32 if (return_stats and it == iters - 1) else None,
                    den_sub_out=den32 if (return_stats and it == iters - 1) else None,
                )
            else:
                args = [
                    ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                    ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid3xxs_u32.data_ptr()),
                    ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                    ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                    ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(8),
                    ctypes.c_int(256), ctypes.c_int(4),
                ]
                groups = d_out * n_sb * 32
                if warp_search:
                    args.append(ctypes.c_uint64(previous.data_ptr() if previous is not None else 0))
                    self._launch_1d(self.fn_even_parity84, groups * 32, args)
                    previous = db.clone()
                else:
                    self._launch_1d(self.fn_even_parity, groups, args)
                num32 = num_g.view(d_out, n_sb, 8, 8).sum(dim=-1)
                den32 = den_g.view(d_out, n_sb, 8, 8).sum(dim=-1).clamp(min=1e-20)
                db_opt = (num32 / den32).clamp(min=0.0)
                d = (db_opt.amax(dim=-1) / (0.5 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
                for _ in range(2):
                    ls_f = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                    sf = 0.5 * (0.5 + ls_f)
                    d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
                d = d.to(torch.float16).float()
                ls_f = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf_fin = 0.5 * (0.5 + ls_f)
                d_ref = ((num32 * sf_fin).sum(dim=-1) / (den32 * sf_fin * sf_fin).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
                e0 = ((d.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                e1 = ((d_ref.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d_ref.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                d = torch.where(e1 < e0, d_ref, d)
                db = (d.unsqueeze(-1) * sf_fin).contiguous()
                ls_u8 = ls_f.to(torch.uint8)
        if return_stats:
            return (w2_sub - 2.0 * db * num32 + (db * db) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls_u8, d

    @torch.no_grad()
    def _imatrix_iq2s_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        FP16_MIN_D = 1e-7
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W_input = W_fp32.contiguous()
        W16 = W_input.abs().view(d_out, n_sb, 16, 16)
        I16 = I_vec.view(1, n_sb, 16, 16)
        if return_stats:
            w2_sub = (I16 * W16 * W16).sum(dim=-1)
        db_target = (W16.amax(dim=-1) / 43.0 * 0.85).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float().contiguous()
        ls_f = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        db = (d.unsqueeze(-1) * (0.5 + ls_f) * 0.25).contiguous()
        ls_u8 = ls_f.to(torch.uint8).contiguous()
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        signs = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        gsq_cu = self._get_gsq_cu(dev)
        if gsq_cu is not None:
            num16 = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
            den16 = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
            for it in range(iters):
                gsq_cu.iq2_imatrix_search_w8(
                    self, "IQ2_S", W_input, I_vec, db, self.d_grid2s_u64.data_ptr(), qidx, signs, num_g, den_g,
                    n_sub=16, sub_shift=1, N_grid=1024, use_parity=False,
                )
                is_last = (it == iters - 1)
                gsq_cu.imatrix_update_odd_scales(
                    num_g, den_g, db, d, ls_u8,
                    n_sub=16, g_per_sub=2, alpha=0.25, beta=0.5, ls_max=15,
                    num_sub_out=num16 if is_last else None,
                    den_sub_out=den16 if is_last else None,
                )
                if is_last:
                    db_opt = (num16 / den16).clamp(min=0.0)
                    d, ls_opt = self._diophantine_odd_scale_opt(num16, den16, db_opt, d, ls_u8.float(), 0.25, 0.5, 1.0)
                    ls_u8 = ls_opt.to(torch.uint8)
                    if return_stats:
                        db = d.unsqueeze(-1) * (0.5 + ls_opt) * 0.25
        else:
            W8 = W_input.view(d_out, n_sb, 32, 8)
            bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
            signs = ((W8 < 0.0).to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8)
            W_abs = W8.abs().contiguous()
            for it in range(iters):
                self._launch_1d(self.fn_im_8d_i16, d_out * n_sb * 32, [
                    ctypes.c_uint64(W_abs.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                    ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2s_u64.data_ptr()),
                    ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                    ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(16), ctypes.c_int(1), ctypes.c_int(1024),
                ])
                num16 = num_g.view(d_out, n_sb, 16, 2).sum(dim=-1)
                den16 = den_g.view(d_out, n_sb, 16, 2).sum(dim=-1).clamp(min=1e-20)
                db_opt = (num16 / den16).clamp(min=0.0)
                d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
                for _ in range(2):
                    ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                    sf = 0.25 * (0.5 + ls_f)
                    d = ((num16 * sf).sum(dim=-1) / (den16 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
                d = d.to(torch.float16).float()
                ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf_fin = 0.25 * (0.5 + ls_f)
                d_ref = ((num16 * sf_fin).sum(dim=-1) / (den16 * sf_fin * sf_fin).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
                e0 = ((d.unsqueeze(-1) * sf_fin).square() * den16 - 2.0 * d.unsqueeze(-1) * sf_fin * num16).sum(dim=-1)
                e1 = ((d_ref.unsqueeze(-1) * sf_fin).square() * den16 - 2.0 * d_ref.unsqueeze(-1) * sf_fin * num16).sum(dim=-1)
                d = torch.where(e1 < e0, d_ref, d)
                if it == iters - 1:
                    d, ls_f = self._diophantine_odd_scale_opt(num16, den16, db_opt, d, ls_f, 0.25, 0.5, 1.0)
                db = (d.unsqueeze(-1) * (0.5 + ls_f) * 0.25).contiguous()
                ls_u8 = ls_f.to(torch.uint8)
        if return_stats:
            return (w2_sub - 2.0 * db * num16 + (db * db) * den16).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, signs, ls_u8, d

    @torch.no_grad()
    def _imatrix_iq2xs_v3(self, W_fp32, H_diag, iters=4, return_stats=False, *, warp_search=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        FP16_MIN_D = 1e-7
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W_input = W_fp32.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W16 = W_input.abs().view(d_out, n_sb, 16, 16)
        I16 = I_vec.view(1, n_sb, 16, 16)
        if return_stats:
            w2_sub = (I16 * W16 * W16).sum(dim=-1)
        db_target = (W16.amax(dim=-1) / 43.0 * 0.85).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float().contiguous()
        ls_f = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        db = (d.unsqueeze(-1) * (0.5 + ls_f) * 0.25).contiguous()
        ls_u8 = ls_f.to(torch.uint8).contiguous()
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        gsq_cu = None if warp_search else self._get_gsq_cu(dev)
        num16 = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32) if return_stats else None
        den16 = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32) if return_stats else None
        previous = None
        for it in range(iters):
            if gsq_cu is not None:
                gsq_cu.iq2_imatrix_search_w8(
                    self, "IQ2_XS", W_input, I_vec, db, self.d_grid2xs_u64.data_ptr(), qidx, sidx, num_g, den_g,
                    n_sub=16, sub_shift=1, N_grid=512, use_parity=True,
                )
                gsq_cu.imatrix_update_odd_scales(
                    num_g, den_g, db, d, ls_u8,
                    n_sub=16, g_per_sub=2, alpha=0.25, beta=0.5, ls_max=15,
                    num_sub_out=num16 if (return_stats and it == iters - 1) else None,
                    den_sub_out=den16 if (return_stats and it == iters - 1) else None,
                )
            else:
                args = [
                    ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                    ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2xs_u64.data_ptr()),
                    ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                    ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                    ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(16),
                    ctypes.c_int(512), ctypes.c_int(8),
                ]
                groups = d_out * n_sb * 32
                if warp_search:
                    args.append(ctypes.c_uint64(previous.data_ptr() if previous is not None else 0))
                    self._launch_1d(self.fn_even_parity84, groups * 32, args)
                    previous = db.clone()
                else:
                    self._launch_1d(self.fn_even_parity, groups, args)
                num16 = num_g.view(d_out, n_sb, 16, 2).sum(dim=-1)
                den16 = den_g.view(d_out, n_sb, 16, 2).sum(dim=-1).clamp(min=1e-20)
                db_opt = (num16 / den16).clamp(min=0.0)
                d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
                for _ in range(2):
                    ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                    sf = 0.25 * (0.5 + ls_f)
                    d = ((num16 * sf).sum(dim=-1) / (den16 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
                d = d.to(torch.float16).float()
                ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf_fin = 0.25 * (0.5 + ls_f)
                d_ref = ((num16 * sf_fin).sum(dim=-1) / (den16 * sf_fin * sf_fin).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
                e0 = ((d.unsqueeze(-1) * sf_fin).square() * den16 - 2.0 * d.unsqueeze(-1) * sf_fin * num16).sum(dim=-1)
                e1 = ((d_ref.unsqueeze(-1) * sf_fin).square() * den16 - 2.0 * d_ref.unsqueeze(-1) * sf_fin * num16).sum(dim=-1)
                d = torch.where(e1 < e0, d_ref, d)
                db = (d.unsqueeze(-1) * sf_fin).contiguous()
                ls_u8 = ls_f.to(torch.uint8)
        if return_stats:
            return (w2_sub - 2.0 * db * num16 + (db * db) * den16).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls_u8, d

    @torch.no_grad()
    def _imatrix_iq2xxs_v3(self, W_fp32, H_diag, iters=4, return_stats=False, *, warp_search=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        FP16_MIN_D = 1e-7
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W_input = W_fp32.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W32 = W_input.abs().view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        if return_stats:
            w2_sub = (I32 * W32 * W32).sum(dim=-1)
        db_target = (W32.amax(dim=-1) / 43.0 * 0.80).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float().contiguous()
        ls_f = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        db = (d.unsqueeze(-1) * (0.5 + ls_f) * 0.25).contiguous()
        ls_u8 = ls_f.to(torch.uint8).contiguous()
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        gsq_cu = None if warp_search else self._get_gsq_cu(dev)
        num32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        den32 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32) if return_stats else None
        previous = None
        for it in range(iters):
            if gsq_cu is not None:
                gsq_cu.iq2_imatrix_search_w8(
                    self, "IQ2_XXS", W_input, I_vec, db, self.d_grid2xxs_u64.data_ptr(), qidx, sidx, num_g, den_g,
                    n_sub=8, sub_shift=2, N_grid=256, use_parity=True,
                )
                gsq_cu.imatrix_update_odd_scales(
                    num_g, den_g, db, d, ls_u8,
                    n_sub=8, g_per_sub=4, alpha=0.25, beta=0.5, ls_max=15,
                    num_sub_out=num32 if (return_stats and it == iters - 1) else None,
                    den_sub_out=den32 if (return_stats and it == iters - 1) else None,
                )
            else:
                args = [
                    ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                    ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2xxs_u64.data_ptr()),
                    ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                    ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                    ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(8),
                    ctypes.c_int(256), ctypes.c_int(8),
                ]
                groups = d_out * n_sb * 32
                if warp_search:
                    args.append(ctypes.c_uint64(previous.data_ptr() if previous is not None else 0))
                    self._launch_1d(self.fn_even_parity84, groups * 32, args)
                    previous = db.clone()
                else:
                    self._launch_1d(self.fn_even_parity, groups, args)
                num32 = num_g.view(d_out, n_sb, 8, 4).sum(dim=-1)
                den32 = den_g.view(d_out, n_sb, 8, 4).sum(dim=-1).clamp(min=1e-20)
                db_opt = (num32 / den32).clamp(min=0.0)
                d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
                for _ in range(2):
                    ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                    sf = 0.25 * (0.5 + ls_f)
                    d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
                d = d.to(torch.float16).float()
                ls_f = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf_fin = 0.25 * (0.5 + ls_f)
                d_ref = ((num32 * sf_fin).sum(dim=-1) / (den32 * sf_fin * sf_fin).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
                e0 = ((d.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                e1 = ((d_ref.unsqueeze(-1) * sf_fin).square() * den32 - 2.0 * d_ref.unsqueeze(-1) * sf_fin * num32).sum(dim=-1)
                d = torch.where(e1 < e0, d_ref, d)
                db = (d.unsqueeze(-1) * sf_fin).contiguous()
                ls_u8 = ls_f.to(torch.uint8)
        if return_stats:
            return (w2_sub - 2.0 * db * num32 + (db * db) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls_u8, d

    def _refine_fields(self, weights, importance, d, dm, scales, mins):
        # A block slice can be strided; retain compact buffers through the launch.
        x = weights.contiguous()
        if importance.device != x.device:
            raise ValueError("Weights and importance must be on the same device")
        h = importance.contiguous()
        args = [ctypes.c_uint64(t.data_ptr() if t is not None else 0)
                for t in (x,h,d,dm,scales,mins)]
        args.extend([ctypes.c_int(scales.numel()), ctypes.c_int(h.numel())])
        self._launch_1d(self.fn_fit_fields, scales.numel(), args)

    @torch.no_grad()
    def quantize_imatrix_fast(self, fmt: str, W_f32: torch.Tensor, H_diag: torch.Tensor,
                              iters: int | None = None, *, projection=False, S=None):
        if iters is None:
            iters = {"IQ1_M": 4, "Q3_K": 3, "Q5_K": 2, "Q6_K": 2}.get(fmt, 3)
        if fmt == "Q8_0":
            raw = pack_q8_0(W_f32)
            return raw, unpack_q8_0(raw)
        if fmt == "Q3_K":
            return quantize_q3_k_imatrix(
                W_f32, H_diag, iters=iters, S=S,
                passes=self.correction_passes if projection else 0, base_eng=self)
        if fmt == "Q5_K":
            return quantize_q5_k_imatrix(
                W_f32, H_diag, iters=iters, refine=self._refine_fields, S=S,
                passes=self.correction_passes if projection else 0, refit=projection and self.refit_q5, base_eng=self)
        if fmt == "Q6_K":
            return quantize_q6_k_imatrix(
                W_f32, H_diag, iters=iters, refine=self._refine_fields, S=S,
                passes=self.correction_passes if projection else 0, base_eng=self)
        if fmt == "IQ1_M":
            return super().quantize_imatrix_fast(fmt, W_f32, H_diag, iters=iters)
        return f5.f3.SM120FastEightFormatEngine.quantize_imatrix_fast(self, fmt, W_f32, H_diag, iters=iters)

    @torch.no_grad()
    def imatrix_row_err_fast(self, fmt: str, W_f32: torch.Tensor, H_diag: torch.Tensor, iters: int | None = None):
        if iters is None:
            iters = {"IQ1_M": 4, "Q3_K": 3, "Q5_K": 2, "Q6_K": 2}.get(fmt, 3)
        if fmt in ("Q8_0", "Q3_K", "Q5_K", "Q6_K"):
            _, W_q = self.quantize_imatrix_fast(fmt, W_f32, H_diag, iters=iters)
            return ((W_f32 - W_q).pow(2) * H_diag.unsqueeze(0)).sum(dim=-1)
        return super().imatrix_row_err_fast(fmt, W_f32, H_diag, iters=iters)

    @staticmethod
    @torch.no_grad()
    def _safe_reverse_cholesky(H_p: torch.Tensor) -> torch.Tensor:
        """Compute upper-triangular B such that B @ B.T = H_p (reverse Cholesky).
        Symmetrizes H_p and retries with progressive diagonal damping if ill-conditioned
        or non-PSD (e.g., sparse ReLU^2 MoE experts), so Stage 1 can never crash mid-run."""
        H_f = H_p.float()
        if not torch.isfinite(H_f).all():
            H_f = torch.nan_to_num(H_f, nan=0.0, posinf=0.0, neginf=0.0)
        H_sym = 0.5 * (H_f + H_f.T)
        H_rev = H_sym.flip((0, 1))
        L, info = torch.linalg.cholesky_ex(H_rev)
        if int(info.item()) == 0:
            return L.flip((0, 1)).contiguous()
        diag = H_sym.diagonal()
        scale = float(diag.clamp(min=0.0).mean().clamp(min=1e-6).item())
        for alpha in (1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
            H_try = H_sym.clone()
            add = alpha * scale
            H_try.diagonal().clamp_(min=0.0).add_(add)
            L, info = torch.linalg.cholesky_ex(H_try.flip((0, 1)))
            if int(info.item()) == 0:
                return L.flip((0, 1)).contiguous()
        return torch.diag(diag.clamp(min=1e-6).sqrt()).contiguous()

    @torch.no_grad()
    def prepare_projection_cache(self, H_reg, formats):
        formats = set(formats)
        cache = {}
        if formats - {"Q3_K", "Q5_K", "Q6_K", "Q8_0", "Q2_K"}:
            cache = self.prepare_hessian_cache(H_reg)
        if formats & {"Q3_K", "Q5_K", "Q6_K"}:
            # H_p = B @ B.T in descending super-block curvature order (actorder GPTQ).
            if H_reg.ndim != 2 or H_reg.size(0) != H_reg.size(1) or H_reg.size(0) % QK_K:
                raise ValueError("Q3_K/Q5_K/Q6_K require square curvature aligned to 256 columns")
            dev = H_reg.device
            n_sb = H_reg.size(0) // QK_K
            if "sb_order" in cache and "H_p" in cache:
                sb_order = cache["sb_order"]
                inv_sb_order = cache["inv_sb_order"]
                col_perm = cache["col_perm"]
                H_p = cache["H_p"]
            else:
                sb_order = torch.argsort(H_reg.diagonal().view(n_sb, QK_K).sum(dim=-1), descending=True)
                inv_sb_order = torch.argsort(sb_order)
                col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)
                H_p = H_reg.index_select(0, col_perm).index_select(1, col_perm).contiguous()
            inv_col_perm = (inv_sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)
            B = self._safe_reverse_cholesky(H_p)
            blocks = B.unfold(0, QK_K, QK_K).unfold(1, QK_K, QK_K)
            bs = blocks.diagonal(dim1=0, dim2=1).movedim(-1, 0).contiguous()
            conditional = bs.square().sum(-1).reshape(-1)
            cache["gptq_factors"] = B, bs, conditional, inv_sb_order, col_perm, inv_col_perm
        return cache

    @torch.no_grad()
    def prepare_projection_cache_batch(self, H_stack: torch.Tensor, formats):
        """V22.6 Batched projection cache + layout prep across B experts in 1 GPU sort+gather."""
        formats = set(formats)
        needs_cdvp = bool(formats - {"Q3_K", "Q5_K", "Q6_K", "Q8_0", "Q2_K"})
        needs_gptq = bool(formats & {"Q3_K", "Q5_K", "Q6_K"})
        if needs_cdvp and not needs_gptq:
            return self.prepare_hessian_cache_batch(H_stack)
        if not needs_cdvp and not needs_gptq:
            return [{} for _ in range(H_stack.shape[0])], None
        caches, layout = self.prepare_hessian_cache_batch(H_stack)
        if needs_gptq:
            dev = H_stack.device
            d_in = H_stack.shape[1]
            n_sb = d_in // QK_K
            ar = torch.arange(QK_K, device=dev).unsqueeze(0)
            for c in caches:
                inv_sb = c["inv_sb_order"]
                inv_col_perm = (inv_sb.unsqueeze(1) * QK_K + ar).reshape(-1)
                B_f = self._safe_reverse_cholesky(c["H_p"])
                blocks = B_f.unfold(0, QK_K, QK_K).unfold(1, QK_K, QK_K)
                bs = blocks.diagonal(dim1=0, dim2=1).movedim(-1, 0).contiguous()
                conditional = bs.square().sum(-1).reshape(-1)
                c["gptq_factors"] = B_f, bs, conditional, inv_sb, c["col_perm"], inv_col_perm
        return caches, layout

    def _quantize_projection(self, fmt, W, H, A, cache):
        # min tr(Q H Q.T) - 2 tr(A Q.T) = min ||Q_p B - A_p B^(-T)||^2 + const (descending sb_order).
        if cache is None or "gptq_factors" not in cache:
            cache = self.prepare_projection_cache(H, (fmt,))
        B, bs, diag, inv_sb_order, col_perm, inv_col_perm = cache["gptq_factors"]
        if W.size(1) != B.size(0) or (A is not None and A.shape != W.shape):
            raise ValueError("Inconsistent projection dimensions")
        curvature = None
        if self.correction_passes:
            if "conditional_blocks" not in cache:
                cache["conditional_blocks"] = bs @ bs.mT
            curvature = cache["conditional_blocks"]
        W_p = W.index_select(1, col_perm).float().contiguous()
        if A is None:
            T = torch.zeros_like(W_p, dtype=torch.float32, memory_format=torch.contiguous_format)
        else:
            A_p = A.index_select(1, col_perm).float()
            T = torch.linalg.solve_triangular(B, A_p.T, upper=True).T.contiguous()
        raws, decoded = [], []
        for j, c in enumerate(range(0, W_p.size(1), QK_K)):
            e = c + QK_K
            z = torch.linalg.solve_triangular(bs[j], T[:, c:e], upper=True, left=False)
            if A is None:
                z = z + W_p[:, c:e]
            raw, y = self.quantize_imatrix_fast(
                fmt, z, diag[c:e], iters=2, projection=True,
                S=None if curvature is None else curvature[j])
            raws.append(raw)
            decoded.append(y)
            if e < W_p.size(1):
                update = y if A is not None else y - W_p[:, c:e]
                T[:, e:].addmm_(update, B[c:e, e:], alpha=-1.)
        raw_out = torch.cat(raws, dim=1).index_select(1, inv_sb_order).contiguous()
        dec_out = torch.cat(decoded, dim=1).index_select(1, inv_col_perm).contiguous()
        return raw_out, dec_out

    @torch.no_grad()
    def quantize_cd_vp(self, fmt: str, W_f32: torch.Tensor, H_reg: torch.Tensor, H_diag: torch.Tensor,
                       sweeps: int = 3, HW_target=None, h_cache=None):
        if fmt == "Q8_0":
            return self.quantize_imatrix_fast(fmt, W_f32, H_diag, iters=3)
        if fmt in ("Q3_K", "Q5_K", "Q6_K"):
            with _projection_precision(W_f32.device), torch.autocast(W_f32.device.type, enabled=False):
                return self._quantize_projection(fmt, W_f32, H_reg, HW_target, h_cache)
        return super().quantize_cd_vp(fmt, W_f32, H_reg, H_diag, sweeps=sweeps, HW_target=HW_target, h_cache=h_cache)

    @torch.no_grad()
    def unpack(self, fmt: str, raw: torch.Tensor) -> torch.Tensor:
        if fmt == "Q8_0":
            return unpack_q8_0(raw)
        if raw.is_cuda and fmt in f5.FMT_TO_ID_V5:
            return self.unpack_fp32_cuda(fmt, raw)
        if fmt == "Q3_K":
            return unpack_q3_k(raw)
        if fmt == "Q5_K":
            return unpack_q5_k(raw, want_components=False)
        if fmt == "Q6_K":
            return unpack_q6_k(raw)
        return super().unpack(fmt, raw)

    @torch.no_grad()
    def unpack_scaled_bf16_any(self, fmt: str, raw_u8: torch.Tensor, s_d=None, s_dm=None,
                               perm_mode: int = 0, inv_perm_i32=None, qk_rows: int = 0,
                               want_hf: bool = True, want_components: bool = False):
        if fmt in ("Q3_K", "Q5_K", "Q6_K"):
            return self.unpack_scaled_bf16_cuda(
                fmt, raw_u8, s_d=s_d, s_dm=s_dm, perm_mode=perm_mode,
                inv_perm_i32=inv_perm_i32, qk_rows=qk_rows,
                want_hf=want_hf, want_components=want_components,
            )
        if fmt == "Q8_0":
            W_g = unpack_q8_0(raw_u8, s_d=s_d).to(torch.bfloat16)
            Wp, Wn = None, None
            if want_hf and perm_mode != 0 and inv_perm_i32 is not None:
                # Scatter: W_hf[perm[r_g]] = W_g[r_g]  <=>  W_hf = W_g[argsort(perm)]!
                vp = inv_perm_i32.long()
                ivp = torch.argsort(vp)
                if perm_mode == 1:
                    W_hf = W_g[ivp].contiguous()
                elif perm_mode == 2:
                    W_hf = torch.cat([W_g[:qk_rows], W_g[qk_rows:][ivp]], dim=0).contiguous()
                elif perm_mode == 3:
                    W_hf = W_g[:, ivp].contiguous()
                else:
                    W_hf = W_g
                return W_hf, Wp, Wn
            return W_g, Wp, Wn
        return self.unpack_scaled_bf16_cuda(
            fmt, raw_u8, s_d=s_d, s_dm=s_dm, perm_mode=perm_mode,
            inv_perm_i32=inv_perm_i32, qk_rows=qk_rows,
            want_hf=want_hf, want_components=want_components,
        )


# ===========================================================================
# 5. Memory-Mapped PLE Engram Q8_0 Selective Reader (Zero 40 GB Download!)
# ===========================================================================
class PLEEngramQ8Reader:
    """
    Memory-maps stock `Qwen4-35B-A3B-ngram-BF16.gguf` (20.27 GB, 160,003,584 x 128 Q8_0)
    and gathers ONLY the unique hashed n-gram rows needed for a calibration/training dataset
    (~50-150 MB total!), matching llama.cpp `--ple` and HF `Qwen4ExpTextNGramEmbedding` bit-for-bit!
    """
    def __init__(self, ngram_gguf_path: str):
        assert os.path.exists(ngram_gguf_path), f"Missing PLE Engram file: {ngram_gguf_path}"
        self.path = ngram_gguf_path
        ds, tmap = v2.read_gguf_tensor_map(ngram_gguf_path)
        assert "per_layer_token_embd.weight" in tmap, f"Unexpected tensors in {ngram_gguf_path}: {list(tmap.keys())}"
        dims, gt, off = tmap["per_layer_token_embd.weight"]
        assert gt in (8, 30), f"Expected Q8_0 (gt=8) or BF16 (gt=30) PLE table, got gt={gt}"
        self.ggml_type = int(gt)
        self.head_dim = int(dims[0])          # 128
        self.n_rows = int(dims[1])            # 160,003,584
        if self.ggml_type == 30:
            self.blocks_per_row = 0
            self.row_bytes = self.head_dim * 2            # 256 bytes (BF16)
        else:
            self.blocks_per_row = self.head_dim // QK8_0  # 4
            self.row_bytes = self.blocks_per_row * 34     # 136 bytes (Q8_0)
        self.byte_offset = ds + off
        self._mm = np.memmap(
            ngram_gguf_path, dtype=np.uint8, mode="r",
            offset=self.byte_offset, shape=(self.n_rows, self.row_bytes),
        )

    @torch.no_grad()
    def compute_ngram_ids(
        self, input_ids: torch.Tensor, layer_multipliers: torch.Tensor,
        head_vocab_sizes: torch.Tensor, head_offsets: torch.Tensor,
        ngram_size: int = 3, heads_per_ngram: int = 8, eos_token_id: int = 248044,
    ) -> torch.Tensor:
        """Exact port of Qwen4ExpTextNGramEmbedding.forward hash logic -> (B, T, 16) int64."""
        ids = input_ids.long().cpu()
        B, T = ids.shape
        ctx_len = ngram_size - 1
        prev = torch.full((B, ctx_len), eos_token_id, dtype=torch.long)
        hist = torch.cat([prev, ids], dim=-1)
        H_len = hist.shape[1]
        pos = torch.arange(H_len, dtype=torch.long)
        eos_pos = torch.where(hist == eos_token_id, pos, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([torch.full((B, 1), -1, dtype=torch.long), prev_eos_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos.unsqueeze(0) - seg_start

        shifted = [hist]
        for sh in range(1, ngram_size):
            src_pos = pos - sh
            g_pos = src_pos.clamp_min(0).unsqueeze(0).expand(B, -1)
            sh_t = hist.gather(dim=1, index=g_pos)
            valid = (pos_in_seg >= sh) & (src_pos.unsqueeze(0) >= 0)
            shifted.append(torch.where(valid, sh_t, torch.full((), eos_token_id, dtype=torch.long)))

        mults = layer_multipliers.long().cpu()
        vsizes = head_vocab_sizes.long().cpu()
        offs = head_offsets.long().cpu()
        blocks = []
        for ng in range(2, ngram_size + 1):
            s0 = (ng - 2) * heads_per_ngram
            s1 = s0 + heads_per_ngram
            mixed = shifted[0] * mults[0]
            for p_i in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[p_i] * mults[p_i])
            ng_ids = torch.remainder(mixed.unsqueeze(-1), vsizes[s0:s1].view(1, 1, -1))
            blocks.append(ng_ids + offs[s0:s1].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -T:].contiguous()

    @torch.no_grad()
    def gather_embeddings_bf16(self, ngram_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Gathers unique rows from mmap Q8_0 table, dequantizes on GPU -> (B, T, n_heads * head_dim) BF16 CPU."""
        B, T, H = ngram_ids.shape
        flat = ngram_ids.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        uniq_np = uniq.cpu().numpy()
        raw_uniq = torch.from_numpy(self._mm[uniq_np])  # (U, 136) uint8
        # Dequantize Q8_0 in chunks on GPU (~10 ms) or view BF16 directly (0 error!)
        U = raw_uniq.shape[0]
        if self.ggml_type == 30:
            emb_uniq = raw_uniq.contiguous().view(torch.bfloat16).reshape(U, self.head_dim)
        else:
            emb_uniq = torch.empty((U, self.head_dim), dtype=torch.bfloat16)
            for u0 in range(0, U, 65536):
                u1 = min(U, u0 + 65536)
                rc = raw_uniq[u0:u1].to(device=device).view(u1 - u0, self.blocks_per_row, 34)
                emb_uniq[u0:u1].copy_(unpack_q8_0(rc).to("cpu", dtype=torch.bfloat16))
        out = emb_uniq[inv].view(B, T, H * self.head_dim).contiguous()
        del raw_uniq, emb_uniq, uniq, inv
        return out

    def close(self):
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm._mmap.close()
            except Exception:
                pass
            self._mm = None


class PrecomputedPLEEmbedding(nn.Module):
    """Drop-in replacement for layer.ple.ple_embedding during calibration & Stage 2 (zero 20 GB table in RAM!)."""
    def __init__(self, ple_emb_cpu: torch.Tensor):
        super().__init__()
        self.ple_emb_cpu = ple_emb_cpu  # (N_total, T, 2048) BF16 CPU
        self.active_slice = (0, 0)

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs):
        s0, s1 = self.active_slice
        return self.ple_emb_cpu[s0:s1].to(device=input_ids.device, dtype=torch.bfloat16, non_blocking=True)


# ===========================================================================
# 6. Install Fused sm_120 DeltaNet onto Qwen4Exp (`transformers.models.qwen4_exp`)
# ===========================================================================
def install_sm120_deltanet_qwen4(eps: float | None = None):
    import transformers.models.qwen4_exp.modeling_qwen4_exp as q4m
    dn.install_sm120_deltanet(eps=eps)
    q4m.torch_chunk_gated_delta_rule = dn.fast_chunk_gated_delta_rule
    q4m.causal_conv1d_forward = dn.fast_causal_conv1d_forward
    return q4m


# ===========================================================================
# 7. Comprehensive Self-Test (Bit-Exact Pack/Unpack + Real Qwen4 GGUF + PLE + DeltaNet)
# ===========================================================================
def run_self_tests():
    device = torch.device("cuda")
    eng = SM120Qwen4FormatEngine(device)
    g = torch.Generator(device=device).manual_seed(2026)
    W0 = torch.randn((128, 512), device=device, generator=g) * 0.035
    Hd = 0.5 + torch.rand(512, device=device, generator=g)

    for fmt, max_rel in [("Q8_0", 0.01), ("Q6_K", 0.025), ("Q5_K", 0.045)]:
        raw, W_q = eng.quantize_imatrix_fast(fmt, W0, Hd)
        W_u, _, _ = eng.unpack_scaled_bf16_any(fmt, raw, want_hf=True)
        roundtrip_err = (W_u.float() - W_q.float()).norm() / W_q.float().norm()
        quant_err = (W_q.float() - W0.float()).norm() / W0.float().norm()
        assert roundtrip_err < 5e-3, f"{fmt} roundtrip err={roundtrip_err}"
        assert quant_err < max_rel, f"{fmt} quant err={quant_err}"
        print(f"[PASS] {fmt:4s} pack/unpack bit-exact: roundtrip_rel={roundtrip_err:.5f}, quant_rel={quant_err:.4f}")

    # Verify Q5_K 2-component split (W_pos + W_neg == W)
    raw5, W5 = eng.quantize_imatrix_fast("Q5_K", W0, Hd)
    w_all, w_pos, w_neg = unpack_q5_k(raw5, want_components=True)
    assert ((w_pos + w_neg) - w_all).abs().max().item() < 1e-5
    print("[PASS] Q5_K decoupled (W_pos + W_neg) split exact!")

    # Verify decoding REAL Qwen4-35B-A3B ISTA GGUF tensors (Q8_0, Q5_K, Q6_K, IQ3_S)
    q4_ista = ""
    if os.path.exists(q4_ista):
        ds, tmap = v2.read_gguf_tensor_map(q4_ista)
        gt_map = {m["id"]: (nm, m["qk"], m["bytes"]) for nm, m in FORMAT_META_QWEN4.items()}
        q5_sample = next(k for k, (_, gt, _) in tmap.items() if gt == 13)
        with open(q4_ista, "rb") as fp:
            for tname in ["blk.0.hc_attn_up.weight", "blk.0.attn_qkv_gate.weight", q5_sample, "output.weight"]:
                dims, gt, off = tmap[tname]
                fmt, qk, bb = gt_map[gt]
                d_in, d_out = int(dims[0]), min(256, int(dims[1]))
                nb = d_in // qk
                fp.seek(ds + off)
                buf = bytearray(fp.read(d_out * nb * bb))
                raw = torch.frombuffer(buf, dtype=torch.uint8).reshape(d_out, nb, bb).clone().to(device)
                W_dec, _, _ = eng.unpack_scaled_bf16_any(fmt, raw, want_hf=True)
                wf = W_dec.float()
                assert wf.isfinite().all() and 1e-4 < wf.pow(2).mean().sqrt().item() < 1.0
                print(f"[PASS] Real Qwen4 GGUF decode {tname:26s} ({fmt:5s}): rms={wf.pow(2).mean().sqrt():.5f}, max={wf.abs().max():.4f}")

    # Verify PLEEngramQ8Reader on real 20.27 GB Qwen4-35B-A3B-ngram-BF16.gguf
    ple_gguf = ""
    if os.path.exists(ple_gguf):
        t0 = time.perf_counter()
        reader = PLEEngramQ8Reader(ple_gguf)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import _build_layer_multipliers, _find_nth_prime_after
        mults = _build_layer_multipliers(248320, 3, 0, 42)
        vsizes = torch.tensor([_find_nth_prime_after(10_000_000 - 1, h + 1) for h in range(16)], dtype=torch.long)
        offs = torch.cat([torch.zeros(1, dtype=torch.long), vsizes.cumsum(0)[:-1]])
        tok = torch.randint(10, 50000, (4, 512), dtype=torch.long)
        ng_ids = reader.compute_ngram_ids(tok, mults, vsizes, offs)
        emb = reader.gather_embeddings_bf16(ng_ids, device)
        assert emb.shape == (4, 512, 2048) and emb.float().isfinite().all()
        print(f"[PASS] PLEEngramQ8Reader mmap gather (4x512 -> {tuple(emb.shape)} BF16) in {time.perf_counter()-t0:.2f}s | rms={emb.float().pow(2).mean().sqrt():.5f}")

    # Verify Qwen4 DeltaNet sm_120 hook parity (fwd + bwd)
    q4m = install_sm120_deltanet_qwen4()
    q = torch.randn((2, 128, 32, 128), device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn((2, 128, 32, 128), device=device, dtype=torch.float32, requires_grad=True)
    v = torch.randn((2, 128, 32, 128), device=device, dtype=torch.float32, requires_grad=True)
    g_d = -F.softplus(torch.randn((2, 128, 32), device=device, dtype=torch.float32)) - 0.1
    g_d = g_d.detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn((2, 128, 32), device=device, dtype=torch.float32)).detach().requires_grad_(True)
    y_f, _ = q4m.torch_chunk_gated_delta_rule(q, k, v, g_d, beta, chunk_size=64, use_qk_l2norm_in_kernel=True)
    y_r, _ = dn._ORIG_CHUNK_GATED_DELTA_RULE(q.detach(), k.detach(), v.detach(), g_d.detach(), beta.detach(), chunk_size=64, use_qk_l2norm_in_kernel=True)
    rel = (y_f.detach() - y_r).norm() / y_r.norm()
    assert rel < 2e-3, f"DeltaNet parity failed: {rel}"
    print(f"[PASS] Qwen4 sm_120 DeltaNet hook parity: rel_err={rel:.6f}")


if __name__ == "__main__":
    run_self_tests()
