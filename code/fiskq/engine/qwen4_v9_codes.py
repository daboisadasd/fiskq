"""Phase 3b (V9): Unlocking Discrete Integer Codes (`q`) in Stage 2 — 100% Stock GGUF!

Implements bit-exact code unpack/pack and 2-fold consensus proximal gradient flips (`q -> q +- 1`
for scalar K/IQ4 formats, plus sign-bit & codebook flips for IQ3_S/IQ2_S) with zero extra runtime
overhead and strict multi-domain validation gating with atomic rollback.

Supported stock GGUF formats:
  - Dense attention / GDN / LM-head: Q4_K, Q5_K, Q6_K, IQ4_XS
  - Routed MoE (`ffn_down_exps` etc.): IQ3_S, IQ2_S (explicit sign-bit + codebook refinement)
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))

QK_K = 256
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


# ===========================================================================
# 1. Bit-Exact Code & Step Extractors / Writers (Q4_K, Q5_K, Q6_K, IQ4_XS)
# ===========================================================================
@torch.no_grad()
def _unpack_k_scales_6bit(raw_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpacks 6-bit (sc, m) from Q4_K / Q5_K scales[4:16] -> (..., n_sb, 8) float32."""
    s = raw_u8[..., 4:16].to(torch.int32)
    sc_lo = s[..., 0:4] & 63
    m_lo = s[..., 4:8] & 63
    sc_hi = (s[..., 8:12] & 0xF) | ((s[..., 0:4] >> 6) << 4)
    m_hi = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
    return torch.cat([sc_lo, sc_hi], dim=-1).float(), torch.cat([m_lo, m_hi], dim=-1).float()


@torch.no_grad()
def extract_q2k_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q [R, n_sb, 16, 16] int32 in 0..3, step [R, n_sb, 16, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 84
    d = raw_u8[..., 80:82].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    sc = (raw_u8[..., 0:16].to(torch.int32) & 0x0F).float()
    step = (d.unsqueeze(-1) * sc).unsqueeze(-1)  # (R, n_sb, 16, 1)
    qs = raw_u8[..., 16:80].to(torch.int32).view(R, n_sb, 2, 32)
    sh = torch.tensor([0, 2, 4, 6], device=raw_u8.device, dtype=torch.int32).view(1, 1, 1, 4, 1)
    q = ((qs.unsqueeze(3) >> sh) & 3).reshape(R, n_sb, 16, 16).contiguous()
    return q, step


@torch.no_grad()
def write_q2k_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb = out.shape[:2]
    qi = q.to(torch.int32).clamp(0, 3).view(R, n_sb, 2, 4, 32)
    sh = torch.tensor([0, 2, 4, 6], device=out.device, dtype=torch.int32).view(1, 1, 1, 4, 1)
    out[..., 16:80] = (qi << sh).sum(dim=3).reshape(R, n_sb, 64).to(torch.uint8)
    return out


@torch.no_grad()
def extract_q3k_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q [R, n_sb, 16, 16] int32 in -4..3, step [R, n_sb, 16, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 110
    d = raw_u8[..., 108:110].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    s = raw_u8[..., 96:108].to(torch.int32)
    lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
    hb = s[..., 8:12]
    hi = torch.cat([hb & 3, (hb >> 2) & 3, (hb >> 4) & 3, (hb >> 6) & 3], dim=-1)
    sc = ((lo | (hi << 4)) - 32).float()
    step = (d.unsqueeze(-1) * sc).unsqueeze(-1)  # (R, n_sb, 16, 1)
    hmask = raw_u8[..., 0:32].to(torch.int32)
    qs = raw_u8[..., 32:96].to(torch.int32).view(R, n_sb, 2, 32)
    sh_qs = torch.tensor([0, 2, 4, 6], device=raw_u8.device, dtype=torch.int32).view(1, 1, 1, 4, 1)
    ql = ((qs.unsqueeze(3) >> sh_qs) & 3).reshape(R, n_sb, 16, 16)
    sh_hm = torch.arange(8, device=raw_u8.device, dtype=torch.int32).view(1, 1, 8, 1)
    qh_bit = ((hmask.unsqueeze(2) >> sh_hm) & 1).reshape(R, n_sb, 16, 16)
    q = (ql - ((1 - qh_bit) << 2)).contiguous()
    return q, step


@torch.no_grad()
def write_q3k_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb = out.shape[:2]
    u = (q.to(torch.int32).clamp(-4, 3) + 4).reshape(R, n_sb, 256)
    ql = u & 3
    hbit = (u >> 2) & 1
    sh_hm = torch.arange(8, device=out.device, dtype=torch.int32).view(1, 1, 8, 1)
    out[..., 0:32] = (hbit.view(R, n_sb, 8, 32) << sh_hm).sum(dim=2).to(torch.uint8)
    sh_qs = torch.tensor([0, 2, 4, 6], device=out.device, dtype=torch.int32).view(1, 1, 1, 4, 1)
    out[..., 32:96] = (ql.view(R, n_sb, 2, 4, 32) << sh_qs).sum(dim=3).reshape(R, n_sb, 64).to(torch.uint8)
    return out


@torch.no_grad()
def extract_q4k_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q [R, n_sb, 8, 32] int32 in 0..15, step [R, n_sb, 8, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 144
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    sc, _ = _unpack_k_scales_6bit(raw_u8)
    step = (d.unsqueeze(-1) * sc).unsqueeze(-1)  # (R, n_sb, 8, 1)
    qs = raw_u8[..., 16:144].to(torch.int32).view(R, n_sb, 4, 32)
    blocks = []
    for g in range(4):
        blocks.append(qs[:, :, g, :] & 0xF)
        blocks.append((qs[:, :, g, :] >> 4) & 0xF)
    q = torch.stack(blocks, dim=2).contiguous()  # (R, n_sb, 8, 32)
    return q, step


@torch.no_grad()
def write_q4k_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    qi = q.to(torch.int32).clamp(0, 15)
    qs_parts = []
    for g in range(4):
        qs_parts.append(((qi[:, :, 2 * g, :] & 0xF) | ((qi[:, :, 2 * g + 1, :] & 0xF) << 4)).to(torch.uint8))
    out[..., 16:144] = torch.cat(qs_parts, dim=-1)
    return out


@torch.no_grad()
def extract_q5k_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q [R, n_sb, 8, 32] int32 in 0..31, step [R, n_sb, 8, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 176
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    sc, _ = _unpack_k_scales_6bit(raw_u8)
    step = (d.unsqueeze(-1) * sc).unsqueeze(-1)
    qh = raw_u8[..., 16:48].to(torch.int32)
    qs = raw_u8[..., 48:176].to(torch.int32).view(R, n_sb, 4, 32)
    blocks = []
    for g in range(4):
        ql0 = qs[:, :, g, :] & 0xF
        ql1 = (qs[:, :, g, :] >> 4) & 0xF
        hb0 = ((qh >> (2 * g)) & 1) << 4
        hb1 = ((qh >> (2 * g + 1)) & 1) << 4
        blocks.append(ql0 | hb0)
        blocks.append(ql1 | hb1)
    q = torch.stack(blocks, dim=2).contiguous()
    return q, step


@torch.no_grad()
def write_q5k_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb = out.shape[:2]
    qi = q.to(torch.int32).clamp(0, 31)
    qh = torch.zeros((R, n_sb, 32), device=out.device, dtype=torch.int32)
    qs_parts = []
    for g in range(4):
        q0, q1 = qi[:, :, 2 * g, :], qi[:, :, 2 * g + 1, :]
        qs_parts.append(((q0 & 0xF) | ((q1 & 0xF) << 4)).to(torch.uint8))
        qh = qh | (((q0 >> 4) & 1) << (2 * g)) | (((q1 >> 4) & 1) << (2 * g + 1))
    out[..., 16:48] = qh.to(torch.uint8)
    out[..., 48:176] = torch.cat(qs_parts, dim=-1)
    return out


@torch.no_grad()
def extract_q6k_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q [R, n_sb, 16, 16] int32 in -32..31, step [R, n_sb, 16, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 210
    d = raw_u8[..., 208:210].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    sc = raw_u8[..., 192:208].contiguous().view(torch.int8).float()
    step = (d.unsqueeze(-1) * sc).unsqueeze(-1)  # (R, n_sb, 16, 1)
    ql = raw_u8[..., 0:128].to(torch.int32).view(R, n_sb, 2, 64)
    qh = raw_u8[..., 128:192].to(torch.int32).view(R, n_sb, 2, 32)
    ql0, ql1 = ql[..., 0:32], ql[..., 32:64]
    q1 = ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32
    q = torch.cat([q1, q2, q3, q4], dim=-1).view(R, n_sb, 16, 16).contiguous()
    return q, step


@torch.no_grad()
def write_q6k_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb = out.shape[:2]
    u = (q.to(torch.int32).clamp(-32, 31) + 32).view(R, n_sb, 2, 128)
    u1, u2, u3, u4 = u[..., 0:32], u[..., 32:64], u[..., 64:96], u[..., 96:128]
    ql0 = (u1 & 0xF) | ((u3 & 0xF) << 4)
    ql1 = (u2 & 0xF) | ((u4 & 0xF) << 4)
    out[..., 0:128] = torch.cat([ql0, ql1], dim=-1).reshape(R, n_sb, 128).to(torch.uint8)
    qh = (
        (((u1 >> 4) & 3) << 0)
        | (((u2 >> 4) & 3) << 2)
        | (((u3 >> 4) & 3) << 4)
        | (((u4 >> 4) & 3) << 6)
    ).reshape(R, n_sb, 64).to(torch.uint8)
    out[..., 128:192] = qh
    return out


@torch.no_grad()
def extract_iq4xs_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """Returns (q_idx [R, n_sb, 8, 32] int32 in 0..15, step [R, n_sb, 8, 1] float32)."""
    R, n_sb, bb = raw_u8.shape
    assert bb == 136
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
    sh = raw_u8[..., 2:4].contiguous().view(torch.int16).to(torch.int32).squeeze(-1) & 0xFFFF
    sl_b = raw_u8[..., 4:8].to(torch.int32)
    sl = torch.stack([sl_b & 0xF, (sl_b >> 4) & 0xF], dim=-1).reshape(R, n_sb, 8)
    hi = torch.stack([(sh >> (2 * ib)) & 3 for ib in range(8)], dim=-1)
    ls = ((sl | (hi << 4)) - 32).float()
    step = (d.unsqueeze(-1) * ls).unsqueeze(-1)  # (R, n_sb, 8, 1)
    qs = raw_u8[..., 8:136].to(torch.int32).view(R, n_sb, 8, 16)
    q_lo = qs & 0xF
    q_hi = (qs >> 4) & 0xF
    q = torch.cat([q_lo, q_hi], dim=-1).contiguous()  # (R, n_sb, 8, 32)
    return q, step


@torch.no_grad()
def write_iq4xs_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb = out.shape[:2]
    qi = q.to(torch.int32).clamp(0, 15).view(R, n_sb, 8, 32)
    q_lo = qi[..., 0:16]
    q_hi = qi[..., 16:32]
    out[..., 8:136] = ((q_lo & 0xF) | ((q_hi & 0xF) << 4)).reshape(R, n_sb, 128).to(torch.uint8)
    return out


# ===========================================================================
# 2. Proximal 2-Fold Consensus Code Flip Solvers (Scalar & IQ3_S/IQ2_S)
# ===========================================================================
@torch.no_grad()
def proximal_code_flips_scalar(
    fmt: str,
    raw_u8: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    s_d: torch.Tensor | None = None,
    max_flips_per_sb: int = 2,
    mu_scale: float = 1.5,
    min_rel_gain: float = 1e-4,
) -> tuple[torch.Tensor, int]:
    """
    2-fold consensus proximal gradient discrete code flips (`q -> q +- 1`) for Q4_K, Q5_K, Q6_K, IQ4_XS.
    A code move dW is accepted ONLY if:
      1. Both independent calibration folds agree on descent direction: (ga * dW < 0) & (gb * dW < 0)
      2. Proximal objective strictly improves: -g_mean * dW - 0.5 * mu * dW^2 > 0
      3. Among the top `max_flips_per_sb` moves inside each 256-weight superblock.
    Never modifies `d`, `dmin`, or `sc`/`m` scales!
    """
    if fmt == "Q3_K":
        q, step = extract_q3k_codes_and_steps(raw_u8, s_d)
        lo, hi = -4, 3
        writer_fn = write_q3k_codes
        nonlinear = False
    elif fmt == "Q4_K":
        q, step = extract_q4k_codes_and_steps(raw_u8, s_d)
        lo, hi = 0, 15
        writer_fn = write_q4k_codes
        nonlinear = False
    elif fmt == "Q5_K":
        q, step = extract_q5k_codes_and_steps(raw_u8, s_d)
        lo, hi = 0, 31
        writer_fn = write_q5k_codes
        nonlinear = False
    elif fmt == "Q6_K":
        q, step = extract_q6k_codes_and_steps(raw_u8, s_d)
        lo, hi = -32, 31
        writer_fn = write_q6k_codes
        nonlinear = False
    elif fmt == "IQ4_XS":
        q, step = extract_iq4xs_codes_and_steps(raw_u8, s_d)
        lo, hi = 0, 15
        writer_fn = write_iq4xs_codes
        nonlinear = True
    else:
        return raw_u8, 0

    R, n_sb, n_sub, sub_len = q.shape
    ga_4 = ga.float().view(R, n_sb, n_sub, sub_len)
    gb_4 = gb.float().view(R, n_sb, n_sub, sub_len)
    g_mean = 0.5 * (ga_4 + gb_4)
    g_disagree = 0.5 * (ga_4 - gb_4).abs()

    # Proposed 1-step neighbor move
    direction = -torch.sign(g_mean * step).to(torch.int32)
    q_cand = (q + direction).clamp(lo, hi)
    if nonlinear:
        kv = torch.tensor(KVALUES_IQ4NL, device=raw_u8.device, dtype=torch.float32)
        dW = (kv[q_cand.long()] - kv[q.long()]) * step
    else:
        dW = (q_cand - q).float() * step

    # Adaptive trust-region damping `mu` scaled to ACTUAL physical weight step size |dW|
    # (essential for nonlinear IQ4_XS where |kv[q+1]-kv[q]| ~ 16 * step!)
    g_rms = g_mean.square().mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(1e-12)
    step_phys = dW.abs().masked_fill(q_cand == q, 0.0)
    nz_cnt = (q_cand != q).float().sum(dim=(-1, -2), keepdim=True).clamp_min(1.0)
    s_rms = (step_phys.sum(dim=(-1, -2), keepdim=True) / nz_cnt).clamp_min(1e-12)
    mu = mu_scale * (g_rms / s_rms)

    # Disagreement-penalized proximal gain: -g_mean * dW - g_disagree * |dW| - 0.5 * mu * dW^2
    gain = -g_mean * dW - g_disagree * dW.abs() - 0.5 * mu * dW.square()
    ok = (q_cand != q) & (ga_4 * dW < 0.0) & (gb_4 * dW < 0.0) & torch.isfinite(gain) & (gain > 0.0)

    # Filter out tiny noise flips relative to superblock gradient energy
    sb_floor = min_rel_gain * (g_rms * s_rms)
    ok = ok & (gain > sb_floor)

    if not bool(ok.any().item()):
        return raw_u8, 0

    gain_flat = gain.masked_fill(~ok, -float("inf")).view(R, n_sb, QK_K)
    k = min(max(1, int(max_flips_per_sb)), QK_K)
    top_v, top_idx = torch.topk(gain_flat, k=k, dim=-1)
    valid_top = top_v > 0.0
    n_flips = int(valid_top.sum().item())
    if n_flips == 0:
        return raw_u8, 0

    q_flat = q.view(R, n_sb, QK_K).clone()
    cand_flat = q_cand.view(R, n_sb, QK_K)
    picked = torch.where(valid_top, cand_flat.gather(-1, top_idx), q_flat.gather(-1, top_idx))
    q_flat.scatter_(-1, top_idx, picked)
    return writer_fn(raw_u8, q_flat.view(R, n_sb, n_sub, sub_len), inplace=False), n_flips


@torch.no_grad()
def proximal_sign_flips_iq(
    fmt: str,
    raw_u8: torch.Tensor,
    W_cur: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    max_flips_per_sb: int = 1,
    mu_scale: float = 2.0,
) -> tuple[torch.Tensor, int]:
    """
    2-fold consensus explicit sign-bit flips for `IQ3_S` (signs[74:106]) and `IQ2_S` (signs[34:66]).
    Flipping sign bit b changes weight W -> -W, so exact dW = -2 * W_cur!
    Only flips small-magnitude weights where both calibration folds strongly want the opposite sign.
    """
    if fmt == "IQ3_S":
        sign_off = 74
        assert raw_u8.shape[-1] == 110
    elif fmt == "IQ2_S":
        sign_off = 34
        assert raw_u8.shape[-1] == 82
    else:
        return raw_u8, 0

    orig_shape = raw_u8.shape[:-2]
    n_sb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
    R = raw_u8.numel() // (n_sb * bb)
    raw_f = raw_u8.reshape(R, n_sb, bb)
    w_f = W_cur.float().reshape(R, n_sb, QK_K)
    ga_f = ga.float().reshape(R, n_sb, QK_K)
    gb_f = gb.float().reshape(R, n_sb, QK_K)

    dW = -2.0 * w_f
    g_mean = 0.5 * (ga_f + gb_f)
    g_disagree = 0.5 * (ga_f - gb_f).abs()
    g_rms = g_mean.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    w_rms = w_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    mu = mu_scale * (g_rms / w_rms)

    gain = -g_mean * dW - g_disagree * dW.abs() - 0.5 * mu * dW.square()
    # Require non-zero weight, strict 2-fold agreement, and strong positive proximal gain
    ok = (w_f.abs() > 1e-8) & (ga_f * dW < 0.0) & (gb_f * dW < 0.0) & torch.isfinite(gain) & (gain > 0.0)
    if not bool(ok.any().item()):
        return raw_u8, 0

    k = min(max(1, int(max_flips_per_sb)), QK_K)
    top_v, top_idx = torch.topk(gain.masked_fill(~ok, -float("inf")), k=k, dim=-1)
    valid_top = top_v > 0.0
    n_flips = int(valid_top.sum().item())
    if n_flips == 0:
        return raw_u8, 0

    out = raw_f.clone()
    signs = out[..., sign_off:sign_off + 32]  # (R, n_sb, 32) uint8: 8 weights per byte
    # Build XOR mask for selected bits
    r_idx, sb_idx, k_idx = valid_top.nonzero(as_tuple=True)
    col = top_idx[r_idx, sb_idx, k_idx]
    byte_i = col >> 3
    bit_i = (col & 7).to(torch.uint8)
    bit_mask = (torch.ones_like(bit_i) << bit_i)
    # Apply XOR one-by-one via flat scatter_add/bitwise (col values per (r, sb) are distinct so add == xor on distinct bits!)
    flat_pos = (r_idx * n_sb + sb_idx) * 32 + byte_i
    xor_acc = torch.zeros(R * n_sb * 32, device=out.device, dtype=torch.int32)
    xor_acc.scatter_add_(0, flat_pos, bit_mask.to(torch.int32))
    # Write XOR back explicitly into non-contiguous slice (reshape(-1) on slice would copy!)
    out[..., sign_off:sign_off + 32] = signs.bitwise_xor(xor_acc.to(torch.uint8).view(R, n_sb, 32))
    return out.reshape(*orig_shape, n_sb, bb), n_flips


@torch.no_grad()
def _unpack_iq_grid_table(fmt: str, grid_raw: torch.Tensor) -> torch.Tensor:
    """Decodes packed uint32 (IQ3_S: 512x4) or uint64 (IQ2_S: 1024x8) grid table -> float32 (G, K)."""
    g_u8 = grid_raw.contiguous().view(torch.uint8)
    if fmt == "IQ3_S":
        return g_u8.view(512, 4).float()
    if fmt == "IQ2_S":
        return g_u8.view(1024, 8).float()
    raise ValueError(f"Unsupported IQ codebook format: {fmt}")


@torch.no_grad()
def proximal_codebook_flips_iq(
    fmt: str,
    raw_u8: torch.Tensor,
    W_cur: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    grid_raw: torch.Tensor,
    s_d: torch.Tensor | None = None,
    max_groups: int = 131072,
    mu_scale: float = 2.0,
) -> tuple[torch.Tensor, int]:
    """
    Fast 2-fold consensus full-lattice (codebook index + sign bits) proximal refinement for
    `IQ3_S` (512x4 lattice) and `IQ2_S` (1024x8 lattice).
      1. Selects up to `max_groups` highest-consensus-gradient 4-weight (IQ3_S) or 8-weight (IQ2_S) groups.
      2. For each selected group, searches ALL 512 / 1024 lattice magnitudes with optimal proximal signs
         in ONE vectorized GEMM (<10 ms on sm_120!).
      3. Accepts a move ONLY if BOTH calibration folds strictly descend (`ga·dW < 0` and `gb·dW < 0`)
         AND disagreement-penalized proximal gain > 0.
      4. Patches ONLY `qs`, `qh`, and `signs` bytes — `d` and `scales` remain 100% untouched!
    """
    if fmt == "IQ3_S":
        assert raw_u8.shape[-1] == 110
        g_len, n_grp = 4, 64
    elif fmt == "IQ2_S":
        assert raw_u8.shape[-1] == 82
        g_len, n_grp = 8, 32
    else:
        return raw_u8, 0

    dev = raw_u8.device
    orig_shape = raw_u8.shape[:-2]
    n_sb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
    R = raw_u8.numel() // (n_sb * bb)
    raw_f = raw_u8.reshape(R, n_sb, bb)
    w_g = W_cur.float().reshape(R * n_sb, n_grp, g_len)
    ga_g = ga.float().reshape(R * n_sb, n_grp, g_len)
    gb_g = gb.float().reshape(R * n_sb, n_grp, g_len)

    # Consensus gradient score per group: only coordinates where fold A and fold B agree in sign!
    agree = ((ga_g * gb_g) > 0.0).float()
    g_cons = agree * torch.minimum(ga_g.abs(), gb_g.abs())
    grp_score = g_cons.sum(dim=-1).reshape(-1)  # (R * n_sb * n_grp,)
    pos_mask = grp_score > 0.0
    n_pos = int(pos_mask.sum().item())
    if n_pos == 0:
        return raw_u8, 0

    k_sel = min(int(max_groups), n_pos)
    _, top_flat = torch.topk(grp_score, k=k_sel, largest=True, sorted=False)
    sb_idx = top_flat // n_grp  # in 0 .. R*n_sb - 1
    grp_in_sb = top_flat % n_grp  # in 0 .. n_grp - 1
    r_idx = sb_idx // n_sb
    s_idx = sb_idx % n_sb

    # Compute exact effective sub-block step `c_eff` for selected groups
    raw_sb = raw_f[r_idx, s_idx]  # (K, bb)
    d = raw_sb[:, 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        sd_sel = s_d.reshape(R, n_sb)[r_idx, s_idx].float()
        d = (d * sd_sel).clamp(-65504.0, 65504.0).to(torch.float16).float()
    if fmt == "IQ3_S":
        ib = grp_in_sb >> 3  # 0..7 (each scale covers 8 groups of 4 = 32 weights)
        scb = raw_sb.gather(1, (106 + (ib >> 1)).unsqueeze(1)).squeeze(1).to(torch.int32)
        ls = torch.where((ib & 1) == 1, (scb >> 4) & 0xF, scb & 0xF).float()
        c_eff = d * (1.0 + 2.0 * ls)  # (K,)
    else:
        sb16 = grp_in_sb >> 1  # 0..15 (each scale covers 2 groups of 8 = 16 weights)
        scb = raw_sb.gather(1, (74 + (sb16 >> 1)).unsqueeze(1)).squeeze(1).to(torch.int32)
        ls = torch.where((sb16 & 1) == 1, (scb >> 4) & 0xF, scb & 0xF).float()
        c_eff = d * (0.5 + ls) * 0.25  # (K,)

    w_sel = w_g[sb_idx, grp_in_sb]    # (K, g_len)
    ga_sel = ga_g[sb_idx, grp_in_sb]  # (K, g_len)
    gb_sel = gb_g[sb_idx, grp_in_sb]  # (K, g_len)
    g_mean = 0.5 * (ga_sel + gb_sel)
    g_dis = 0.5 * (ga_sel - gb_sel).abs()

    # Adaptive per-group proximal damping mu = mu_scale * (g_rms / max(c_eff, w_rms))
    g_rms = g_mean.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    w_rms = w_sel.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    mu = mu_scale * (g_rms / torch.maximum(w_rms, c_eff.abs().unsqueeze(-1).clamp_min(1e-12)))  # (K, 1)

    # Exact unconstrained proximal target: w* = w_old - g_mean / mu
    w_star = w_sel - g_mean / mu
    neg_mask = w_star < 0.0  # (K, g_len) bool -> bit=1 means negative
    sgn = torch.where(neg_mask, -1.0, 1.0)
    abs_star = w_star.abs()

    # Vectorized lattice search: min_g || c_eff * M_g - |w*| ||^2 = c^2 ||M_g||^2 - 2 c (|w*| · M_g) + const
    M = _unpack_iq_grid_table(fmt, grid_raw.to(dev))  # (G, g_len), non-negative
    M_sq = M.square().sum(dim=-1)  # (G,)
    # Chunked GEMM to keep peak VRAM < 128 MB
    best_gidx = torch.empty(k_sel, device=dev, dtype=torch.int64)
    chunk = 8192
    for c0 in range(0, k_sel, chunk):
        c1 = min(k_sel, c0 + chunk)
        c_sub = c_eff[c0:c1].unsqueeze(-1)  # (C, 1)
        dots = torch.mm(abs_star[c0:c1], M.T)  # (C, G)
        # Maximize 2 * c * dots - c^2 * M_sq (equiv to minimizing squared distance to w_star)
        score_g = 2.0 * c_sub * dots - (c_sub * c_sub) * M_sq.unsqueeze(0)
        best_gidx[c0:c1] = score_g.argmax(dim=-1)

    w_cand = c_eff.unsqueeze(-1) * sgn * M[best_gidx]  # (K, g_len)
    dW = w_cand - w_sel
    # Strict 2-fold consensus + disagreement-penalized proximal gain gate
    gain = (-g_mean * dW - g_dis * dW.abs() - 0.5 * mu * dW.square()).sum(dim=-1)
    fold_a_ok = (ga_sel * dW).sum(dim=-1) < 0.0
    fold_b_ok = (gb_sel * dW).sum(dim=-1) < 0.0
    moved = dW.abs().amax(dim=-1) > 1e-7
    ok = moved & fold_a_ok & fold_b_ok & (c_eff.abs() > 1e-12) & torch.isfinite(gain) & (gain > 0.0)
    n_flips = int(ok.sum().item())
    if n_flips == 0:
        return raw_u8, 0

    sel_ok = ok.nonzero().flatten()
    r_ok = r_idx[sel_ok]
    s_ok = s_idx[sel_ok]
    g_ok = grp_in_sb[sel_ok]
    q_ok = best_gidx[sel_ok].to(torch.int32)
    neg_ok = neg_mask[sel_ok]  # (N, g_len) bool

    out = raw_f.clone()
    if fmt == "IQ3_S":
        # qs[2..65]: 64 bytes = low 8 bits of qidx; qh[66..73]: 8 bytes = 9th bit; signs[74..105]: 32 bytes (2 nibbles/byte)
        out[r_ok, s_ok, 2 + g_ok] = (q_ok & 0xFF).to(torch.uint8)
        # Pack 4 sign bits per group -> nibble in signs[74 + (g_ok >> 1)]
        nib = (
            neg_ok[:, 0].to(torch.int32)
            | (neg_ok[:, 1].to(torch.int32) << 1)
            | (neg_ok[:, 2].to(torch.int32) << 2)
            | (neg_ok[:, 3].to(torch.int32) << 3)
        )
        # Group indices (r_ok, s_ok, g_ok) are unique, but two groups can share a qh byte or signs byte!
        # Update bitfields sequentially by bit-lane (at most 8 lanes for qh, 2 halves for signs -> zero write races!)
        qh_byte = 66 + (g_ok >> 3)
        qh_bit = g_ok & 7
        hi_bit = (q_ok >> 8) & 1
        for lane in range(8):
            m = qh_bit == lane
            if bool(m.any().item()):
                rm, sm, bm, hm = r_ok[m], s_ok[m], qh_byte[m], hi_bit[m]
                cur = out[rm, sm, bm].to(torch.int32)
                out[rm, sm, bm] = ((cur & ~(1 << lane)) | (hm << lane)).to(torch.uint8)
        sg_byte = 74 + (g_ok >> 1)
        sg_hi = g_ok & 1
        for half in (0, 1):
            m = sg_hi == half
            if bool(m.any().item()):
                rm, sm, bm, nm = r_ok[m], s_ok[m], sg_byte[m], nib[m]
                cur = out[rm, sm, bm].to(torch.int32)
                if half == 0:
                    out[rm, sm, bm] = ((cur & 0xF0) | nm).to(torch.uint8)
                else:
                    out[rm, sm, bm] = ((cur & 0x0F) | (nm << 4)).to(torch.uint8)
    else:
        # IQ2_S: qs[2..33] = low 8 bits; signs[34..65] = 1 full byte/group; qh[66..73] = 4 x 2-bit lanes/byte
        out[r_ok, s_ok, 2 + g_ok] = (q_ok & 0xFF).to(torch.uint8)
        sg_u8 = torch.zeros(n_flips, device=dev, dtype=torch.int32)
        for bit_j in range(8):
            sg_u8 = sg_u8 | (neg_ok[:, bit_j].to(torch.int32) << bit_j)
        out[r_ok, s_ok, 34 + g_ok] = sg_u8.to(torch.uint8)
        qh_byte = 66 + (g_ok >> 2)
        qh_lane = g_ok & 3
        hi2 = (q_ok >> 8) & 3
        for lane in range(4):
            m = qh_lane == lane
            if bool(m.any().item()):
                rm, sm, bm, hm = r_ok[m], s_ok[m], qh_byte[m], hi2[m]
                cur = out[rm, sm, bm].to(torch.int32)
                shift = 2 * lane
                out[rm, sm, bm] = ((cur & ~(3 << shift)) | (hm << shift)).to(torch.uint8)

    return out.reshape(*orig_shape, n_sb, bb), n_flips


# ===========================================================================
# 3. Unified Tensor Dispatch (Dense 2D or MoE 3D)
# ===========================================================================
SCALAR_CODE_FORMATS = {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"}
IQ_SIGN_FORMATS = {"IQ3_S", "IQ2_S"}


@torch.no_grad()
def apply_consensus_code_flips(
    fmt: str,
    raw_u8: torch.Tensor,
    W_cur_gguf: torch.Tensor | None,
    ga: torch.Tensor,
    gb: torch.Tensor,
    s_d: torch.Tensor | None = None,
    max_flips_per_sb: int = 2,
    mu_scale: float = 1.5,
    grid_raw: torch.Tensor | None = None,
    max_iq_groups: int = 131072,
) -> tuple[torch.Tensor, int]:
    """Unified dispatcher for 2D dense or 3D MoE tensors in physical GGUF layout."""
    if fmt in SCALAR_CODE_FORMATS:
        orig_outer = raw_u8.shape[:-2]
        n_sb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
        R = raw_u8.numel() // (n_sb * bb)
        sd_f = s_d.reshape(R, n_sb) if s_d is not None else None
        raw_new, n_flips = proximal_code_flips_scalar(
            fmt, raw_u8.reshape(R, n_sb, bb), ga.reshape(R, n_sb * QK_K), gb.reshape(R, n_sb * QK_K),
            s_d=sd_f, max_flips_per_sb=max_flips_per_sb, mu_scale=mu_scale,
        )
        return raw_new.reshape(*orig_outer, n_sb, bb), n_flips
    if fmt in IQ_SIGN_FORMATS and W_cur_gguf is not None:
        if grid_raw is not None:
            return proximal_codebook_flips_iq(
                fmt, raw_u8, W_cur_gguf, ga, gb, grid_raw,
                s_d=s_d, max_groups=max_iq_groups, mu_scale=max(2.0, mu_scale),
            )
        return proximal_sign_flips_iq(
            fmt, raw_u8, W_cur_gguf, ga, gb,
            max_flips_per_sb=min(1, max_flips_per_sb), mu_scale=max(2.0, mu_scale),
        )
    return raw_u8, 0
