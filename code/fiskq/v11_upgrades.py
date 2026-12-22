"""
FiskQ V11+ Shared Upgrades Library (Model-Agnostic).

Propagates all five Qwen4 V9/V11 breakthroughs cleanly across every model family
(Cascade-3 / Nemotron-H, Muse-Glimmer-1.5, NemoChonk, MiniCPM5, and future models)
with zero copy-paste drift:

  1. Offline Lossless RMSNorm Channel Smoothing (V9 Phase 1)
     - Folds optimal per-channel scale `s` into RMSNorm (`norm /= s`, `W *= s`,
       `H *= diag(1/s) H diag(1/s)`) before Stage 1 quantization. Zero bytes, zero
       runtime cost, exact mathematical invariance (<1e-5 FP32 diff).

  2. Empirical-Bayes Split-Half Off-Diagonal Hessian Shrinkage (`SplitHessianAccumulator`)
     - Contiguous-half correlation-space shrinkage (Ledoit-Wolf style) + tiny `1e-4`
       diagonal floor, replacing blunt fixed `0.01 * mean_diag` damping.

  3. 16-Bucket Conditional Tail KL + Reasoning Chat Stage 2 Builder (V8.5)
     - Exact FP32 `id % 16` conditional tail supervision (`compute_tail16` +
       `partitioned_kl_loss`) and automatic OpenThoughts reasoning-chat builder
       with 3x think-close & EOS boundary weighting.

  4. Universal Stage 2 Discrete Integer Code Flips (`q -> q +- 1`) (V9 Phase 3b)
     - 2-fold consensus proximal gradient flips with disagreement penalty for BOTH
       `QK_K=256` (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ2_S`) AND
       `QK=32` (`IQ4_NL`, `Q5_0`, `Q8_0`), always val-gated with atomic rollback.

  5. Exact Measured Per-Format Fisher Distortion + Pass-2 Cross-Layer Audit (V9 Phase 4)
     - Measures true GGML grid RTN distortion on GPU instead of analytical heuristics,
       plus bounded budget-neutral cross-layer amplification repair swaps.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

_ENGINE_DIR = Path(__file__).resolve().parent / "engine"
if _ENGINE_DIR.exists() and str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

QK_K = 256
QK32 = 32
TAIL_BUCKETS = 16
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


# ===========================================================================
# Helper: Pack Unquantized Tensor (F32/F16/BF16) to Exact GGUF Raw uint8 Bytes
# ===========================================================================
def pack_unquantized_u8(tensor: torch.Tensor, qtype: int) -> torch.Tensor:
    """Pack a continuous tensor to exact raw uint8 matching GGUF qtype (0=F32, 1=F16, 30=BF16)."""
    tc = tensor.detach().to(device="cpu").contiguous()
    if qtype == 0:  # F32
        return tc.float().view(torch.uint8).reshape(-1)
    if qtype == 1:  # F16
        return tc.half().view(torch.uint8).reshape(-1)
    if qtype == 30:  # BF16
        return tc.to(torch.bfloat16).view(torch.uint8).reshape(-1)
    raise ValueError(f"pack_unquantized_u8 only supports F32(0)/F16(1)/BF16(30), got qtype={qtype}")


# ===========================================================================
# 1. Offline Lossless RMSNorm Channel Smoothing (V9 Phase 1)
# ===========================================================================
@torch.no_grad()
def _compute_smooth_scale(
    act_rms: torch.Tensor,
    alpha: float,
    clamp_range: tuple[float, float] = (0.40, 2.50),
    power_of_2: bool = False,
) -> torch.Tensor:
    if alpha <= 0.0:
        return torch.ones_like(act_rms, dtype=torch.float32)
    a = act_rms.float().clamp_min(1e-6)
    a_n = a / a.median().clamp_min(1e-6)
    s = a_n.pow(alpha)
    s = s / s.log().mean().exp().clamp_min(1e-6)
    s = s.clamp(clamp_range[0], clamp_range[1])
    if power_of_2:
        k_lo = math.ceil(math.log2(max(clamp_range[0], 1e-6)))
        k_hi = math.floor(math.log2(max(clamp_range[1], 1e-6)))
        if k_lo <= k_hi:
            s = torch.pow(2.0, s.log2().round().clamp(float(k_lo), float(k_hi)))
        else:
            s = torch.ones_like(s)
    return s.contiguous()


@torch.no_grad()
def _group_amax_qerror_proxy(
    weights_2d: list[torch.Tensor],
    act_var: torch.Tensor,
    s: torch.Tensor,
    group_size: int = 32,
    row_chunk: int = 32768,
) -> float:
    """Exact chunked group-amax Hessian distortion proxy across one or more downstream matrices."""
    dev = act_var.device
    d_in = act_var.numel()
    ng = d_in // group_size
    s_dev = s.to(device=dev, dtype=torch.float32)
    hsum = (act_var.float() / s_dev.square().clamp_min(1e-12)).view(1, ng, group_size).sum(dim=-1)
    tot = 0.0
    for W in weights_2d:
        W2 = W.reshape(-1, d_in)
        d_out = W2.shape[0]
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            Ws = W2[r0:r1].to(device=dev, dtype=torch.float32) * s_dev[None, :]
            amax2 = Ws.view(r1 - r0, ng, group_size).abs().amax(dim=-1).square()
            tot += float((amax2 * hsum).sum().item())
    return tot


@torch.no_grad()
def select_rmsnorm_smooth_scale(
    act_var: torch.Tensor,
    downstream_weights: list[torch.Tensor],
    *,
    alpha_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
    clamp_range: tuple[float, float] = (0.40, 2.50),
    group_size: int = 32,
    power_of_2: bool = False,
    min_rel_gain: float = 0.005,
) -> tuple[torch.Tensor, float, float]:
    """
    Search optimal AWQ/SmoothQuant channel scale `s` minimizing group-amax Hessian error
    across all downstream matrices consuming a shared RMSNorm output.
    Returns (s [D] FP32, best_alpha, err_ratio).
    """
    act_rms = act_var.float().clamp_min(1e-12).sqrt()
    best_s = torch.ones_like(act_rms, dtype=torch.float32)
    base_err = _group_amax_qerror_proxy(downstream_weights, act_var, best_s, group_size=group_size)
    best_err = base_err
    best_alpha = 0.0
    thresh = 1.0 - min_rel_gain
    for alpha in alpha_grid:
        if alpha <= 0.0:
            continue
        s_cand = _compute_smooth_scale(act_rms, alpha, clamp_range=clamp_range, power_of_2=power_of_2)
        err = _group_amax_qerror_proxy(downstream_weights, act_var, s_cand, group_size=group_size)
        if err < best_err * thresh:
            best_err = err
            best_s = s_cand
            best_alpha = alpha
    return best_s, best_alpha, (best_err / max(base_err, 1e-20))


@torch.no_grad()
def apply_smooth_to_weights_and_norm(
    norm_w: torch.Tensor,
    s: torch.Tensor,
    weights: list[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    Apply mathematically invariant channel smoothing:
      norm_new = norm_w / s
      W_new    = W * s (along last dimension)
    Works on 2D [out, in] and 3D [E, out, in] tensors, CPU or GPU.
    """
    sf = s.float().reshape(-1)
    if norm_w.numel() != sf.numel():
        raise ValueError(f"apply_smooth_to_weights_and_norm: norm_w.numel()={norm_w.numel()} != s.numel()={sf.numel()}")
    norm_new = (norm_w.float() / sf.to(norm_w.device).view_as(norm_w)).to(norm_w.dtype)
    scaled_w: list[torch.Tensor] = []
    for W in weights:
        sw = sf.to(W.device).view(*([1] * (W.ndim - 1)), -1)
        scaled_w.append((W.float() * sw).to(W.dtype))
    return norm_new, scaled_w


@torch.no_grad()
def scale_hessian_pair(
    H: torch.Tensor,
    H_fq: torch.Tensor | None,
    s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transform pre-accumulated Hessians (H, H_fq) for smoothed input `x_smooth = x / s`."""
    inv_s = (1.0 / s.to(device=H.device, dtype=torch.float32).clamp_min(1e-12))
    Hs = (H.float() * inv_s[:, None]) * inv_s[None, :]
    if H_fq is None:
        return Hs, None
    Hfq_s = (H_fq.float() * inv_s[:, None]) * inv_s[None, :]
    return Hs, Hfq_s


# ===========================================================================
# 2. Empirical-Bayes Split-Half Off-Diagonal Hessian Shrinkage (V9/V11)
# ===========================================================================
class SplitHessianAccumulator:
    """
    Accumulates input Hessian in two contiguous calibration halves (H_a, H_b) plus
    GPTAQ cross-Hessian H_fq, then computes exact correlation-space Empirical-Bayes
    off-diagonal shrinkage before Stage 1 CD-VP quantization.
    """

    def __init__(self, d_in: int, device: torch.device | str):
        self.d_in = int(d_in)
        self.device = torch.device(device)
        self.H_a = torch.zeros((self.d_in, self.d_in), device=self.device, dtype=torch.float32)
        self.H_b = torch.zeros((self.d_in, self.d_in), device=self.device, dtype=torch.float32)
        self.H_fq = torch.zeros((self.d_in, self.d_in), device=self.device, dtype=torch.float32)
        self.fp_diag = torch.zeros((self.d_in,), device=self.device, dtype=torch.float32)
        self.n_a = 0
        self.n_b = 0

    @torch.no_grad()
    def update(self, x_q: torch.Tensor, x_fp: torch.Tensor | None, is_second_half: bool) -> None:
        xq = x_q.reshape(-1, self.d_in).float()
        n = xq.shape[0]
        if is_second_half:
            self.H_b.addmm_(xq.T, xq)
            self.n_b += n
        else:
            self.H_a.addmm_(xq.T, xq)
            self.n_a += n
        if x_fp is not None:
            xf = x_fp.reshape(-1, self.d_in).float()
            self.H_fq.addmm_(xf.T, xq)
            self.fp_diag.add_(xf.square().sum(dim=0))

    @torch.no_grad()
    def act_var(self) -> torch.Tensor:
        n_tot = max(1, self.n_a + self.n_b)
        return (self.H_a.diagonal() + self.H_b.diagonal()).clamp_min(0.0) / float(n_tot)

    @torch.no_grad()
    def h_fq_norm(self) -> torch.Tensor:
        return self.H_fq * (1.0 / float(max(1, self.n_a + self.n_b)))

    @torch.no_grad()
    def apply_channel_scale(self, s: torch.Tensor) -> None:
        """Transform accumulated Hessians in-place for RMSNorm smoothing `x_smooth = x / s`."""
        inv_s = 1.0 / s.to(device=self.device, dtype=torch.float32).clamp_min(1e-12)
        self.H_a.mul_(inv_s[:, None]).mul_(inv_s[None, :])
        self.H_b.mul_(inv_s[:, None]).mul_(inv_s[None, :])
        self.H_fq.mul_(inv_s[:, None]).mul_(inv_s[None, :])
        self.fp_diag.mul_(inv_s.square())

    @torch.no_grad()
    def finalize(
        self,
        *,
        gptaq_beta: float = 0.25,
        min_damp: float = 0.01,
        fallback_damp: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Gold Qwen4-matched Empirical-Bayes + GPTAQ H_eff solver:
          1. Computes split-half correlation-space EB shrinkage `alpha` on (H_a, H_b).
          2. Forms raw GPTAQ residual `Delta = H_fq/n_tot - H_qq` BEFORE shrinking.
          3. Shrinks off-diagonals of BOTH `H_qq` AND `Delta` by the EXACT same `(1 - alpha)`
             and adds diagonal floor `min_damp * mean(H_diag)`.
          4. Sets `H_eff = H_reg + gptaq_beta * Delta_shrunk` so when `X_q == X_fp`
             we have `Delta == 0` -> `H_eff == H_reg` identically (zero `_quantize_projection`
             triangular-solve amplification on Q5_K/Q6_K!).
        """
        n_tot = max(1, self.n_a + self.n_b)
        inv_n = 1.0 / float(n_tot)
        H_diag = (self.H_a.diagonal() + self.H_b.diagonal()) * inv_n

        # Row-chunked EB shrinkage variance calculation BEFORE in-place mutation (saves ~10 GB VRAM on D=19968!)
        if self.n_a >= 32 and self.n_b >= 32:
            inv_sqrt = H_diag.clamp_min(1e-12).rsqrt()
            inv_na = 1.0 / float(self.n_a)
            inv_nb = 1.0 / float(self.n_b)
            off_var2 = 0.0
            off_tot2 = 0.0
            for r0 in range(0, self.d_in, 1024):
                r1 = min(self.d_in, r0 + 1024)
                s_row = inv_sqrt[r0:r1, None]
                ha_r = self.H_a[r0:r1]
                hb_r = self.H_b[r0:r1]
                d_blk = (ha_r * inv_na - hb_r * inv_nb) * s_row * inv_sqrt[None, :]
                off_var2 += float((d_blk * d_blk).sum().item())
                h_blk = ((ha_r + hb_r) * inv_n) * s_row * inv_sqrt[None, :]
                off_tot2 += float((h_blk * h_blk).sum().item())
                del d_blk, h_blk
            diag_diff = (self.H_a.diagonal() * inv_na - self.H_b.diagonal() * inv_nb) * (inv_sqrt * inv_sqrt)
            off_var2 = 0.25 * max(0.0, off_var2 - float((diag_diff * diag_diff).sum().item()))
            diag_hat = H_diag * (inv_sqrt * inv_sqrt)
            off_tot2 = max(0.0, off_tot2 - float((diag_hat * diag_hat).sum().item()))
            alpha = max(0.0, min(1.0, off_var2 / max(off_tot2, 1e-12)))
            damp = min_damp * float(H_diag.mean().clamp_min(1e-8).item())
        else:
            alpha = 0.0
            damp = fallback_damp * float(H_diag.mean().clamp_min(1e-8).item())

        # Reuse self.H_a in-place as H_full, immediately freeing self.H_b!
        H_full = self.H_a
        H_full.add_(self.H_b).mul_(inv_n)
        self.H_b = torch.empty(0, device=self.device, dtype=torch.float32)

        # Reuse self.H_fq in-place as Delta -> H_eff (zero extra D x D copies!)
        has_fq = (gptaq_beta > 0.0 and float(self.H_fq.abs().max().item()) > 0.0)
        if has_fq:
            Delta = self.H_fq
            Delta.mul_(inv_n)
            # Gold Qwen4 De-Wiener cosine normalization (eliminates deep-layer Wiener norm shrinkage!)
            norm2_fp = float(self.fp_diag.sum().item()) * inv_n
            if norm2_fp > 1e-12:
                tr_qq = float(H_diag.sum().item())
                tr_fq = float(Delta.diagonal().sum().item())
                cos_fq = tr_fq / max((norm2_fp * max(tr_qq, 1e-12)) ** 0.5, 1e-12)
                if 0.50 < cos_fq < 1.0:
                    Delta.mul_(1.0 / max(cos_fq, 0.85))
            Delta.sub_(H_full)
        else:
            Delta = None
            self.H_fq = torch.empty(0, device=self.device, dtype=torch.float32)

        if self.n_a >= 32 and self.n_b >= 32:
            H_full.mul_(1.0 - alpha)
            H_full.diagonal().copy_(H_diag)
        H_full.diagonal().add_(damp)

        H_diag_reg = H_full.diagonal().clamp_min(1e-12).clone()
        if Delta is not None:
            d_diag = Delta.diagonal().clone()
            Delta.mul_(1.0 - alpha)
            Delta.diagonal().copy_(d_diag)
            del d_diag
            Delta.mul_(gptaq_beta).add_(H_full)
            H_eff = Delta
        else:
            H_eff = H_full
        return H_full, H_diag_reg, H_eff, alpha


# ===========================================================================
# 2b. Exact Lossless FFN up<->down Equalization (SwiGLU & Unclamped ReLU^2)
#     + Gold Qwen4 Router-Weighted MoE Moments & EB Shrinkage
# ===========================================================================
@torch.no_grad()
def equalize_swiglu_up_down(
    act_rms: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    beta: float = -0.25,
    clamp_range: tuple[float, float] = (0.35, 3.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 0-error SwiGLU up<->down channel equalization (`f(x) = W_dn @ (silu(W_g x) * (W_u x))`):
      s = (act_rms / median(act_rms))^beta
      W_up' = diag(s) @ W_up,   W_down' = W_down @ diag(1 / s)
    Returns (s [inter] FP32, w_up_scaled, w_down_scaled).
    """
    rms = act_rms.float().clamp_min(1e-6)
    med = rms.median().clamp_min(1e-6)
    s = (rms / med).pow(beta).clamp(clamp_range[0], clamp_range[1])
    wu_s = (w_up.float() * s.to(w_up.device)[:, None]).to(w_up.dtype)
    wd_s = (w_down.float() * (1.0 / s.to(w_down.device))[None, :]).to(w_down.dtype)
    return s, wu_s, wd_s


@torch.no_grad()
def equalize_relu2_up_down(
    act_rms: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    beta: float = -0.125,
    clamp_range: tuple[float, float] = (0.50, 2.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 0-error UNCLAMPED ReLU^2 up<->down channel equalization (`f(x) = W_dn @ relu(W_u x)^2`):
      Because relu(s * u)^2 == s^2 * relu(u)^2 for s > 0:
        W_up' = diag(s) @ W_up,   W_down' = W_down @ diag(1 / s^2)
      NOTE: Only valid for unclamped ReLU^2 (e.g. Cascade-3). Do NOT apply to clamped ReLU^2!
    Returns (s [inter] FP32, w_up_scaled, w_down_scaled).
    """
    rms = act_rms.float().clamp_min(1e-6)
    med = rms.median().clamp_min(1e-6)
    s = (rms / med).pow(beta).clamp(clamp_range[0], clamp_range[1])
    wu_s = (w_up.float() * s.to(w_up.device)[:, None]).to(w_up.dtype)
    wd_s = (w_down.float() * (1.0 / s.to(w_down.device).square())[None, :]).to(w_down.dtype)
    return s, wu_s, wd_s


@torch.no_grad()
def affinity_weights(prob: torch.Tensor, gamma: int = 2) -> tuple[torch.Tensor, float]:
    """Gold Qwen4 self-normalized router affinity weights (prob^gamma) and Kish effective sample size."""
    if not prob.numel():
        return prob.float(), 0.0
    w = prob.float().clamp_min(1e-12)
    if gamma == 2:
        w = w * w
    elif gamma == 0:
        w = torch.ones_like(w)
    s = float(w.sum().item())
    if s <= 1e-12:
        p = torch.full_like(w, 1.0 / float(w.numel()))
        return p, float(w.numel())
    p = w / s
    ess = 1.0 / max(float((p * p).sum().item()), 1e-12)
    return p, ess


@torch.no_grad()
def moe_eb_blend(
    H_exp: torch.Tensor,
    H_fq_exp: torch.Tensor | None,
    H_global: torch.Tensor,
    H_fq_global: torch.Tensor | None,
    ess: float,
    *,
    tau: float = 256.0,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Gold Qwen4 MoE Empirical-Bayes shrinkage: smoothly blends rare experts' noisy Hessians
    toward the layer's global Hessian with weight w = ess / (ess + tau), then adds `damp * mean_diag`.
    """
    w = float(ess) / (float(ess) + float(tau)) if (tau > 0.0 and ess > 0.0) else (1.0 if ess > 0.0 else 0.0)
    H_b = w * H_exp.float() + (1.0 - w) * H_global.float()
    H_b = 0.5 * (H_b + H_b.T)
    d_add = damp * float(H_b.diagonal().clamp(min=0.0).mean().clamp_min(1e-8).item())
    H_b.diagonal().clamp_(min=0.0).add_(d_add)
    if H_fq_exp is None or H_fq_global is None:
        return H_b, None
    Hfq_b = w * H_fq_exp.float() + (1.0 - w) * H_fq_global.float()
    Hfq_b.diagonal().add_(d_add)
    return H_b, Hfq_b


# ===========================================================================
# 3. 16-Bucket Conditional Tail KL + Hybrid FKL/RKL + Reasoning Chat (V8.5/V11)
# ===========================================================================
@torch.no_grad()
def compute_tail16(log_probs_f32: torch.Tensor, top_ids: torch.Tensor) -> torch.Tensor | None:
    """
    Exact FP32 conditional 16-bucket tail distribution (`id % 16`) for V8.5 KL supervision.
    Returns [..., 16] float32 or None if vocab size is not divisible by 16.
    """
    V = log_probs_f32.shape[-1]
    if V % TAIL_BUCKETS != 0:
        return None
    rest = log_probs_f32.float().exp()
    rest.scatter_(-1, top_ids.long(), 0.0)
    buckets = rest.view(*rest.shape[:-1], -1, TAIL_BUCKETS).sum(dim=-2)
    return buckets / buckets.sum(dim=-1, keepdim=True).clamp_min(1e-30)


def partitioned_kl_loss(
    logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_lp: torch.Tensor,
    *,
    tail16: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    rkl_weight: float = 0.0,
) -> torch.Tensor:
    """
    Differentiable exact 65-way (+ optional 16-bucket conditional tail + optional Hybrid RKL) FP32 KL loss.
    Matches V8.5/V11 mathematically while integrating natively with PyTorch autograd:
      FKL_base = sum_k p_k (log p_k - log q_k) + p_tail (log p_tail - log q_tail)
      RKL_base = sum_k q_k (log q_k - log p_k) + q_tail (log q_tail - log p_tail)  [when rkl_weight > 0]
      KL_extra = alpha * p_tail * sum_{b=0}^{15} P(b|tail) log(P(b|tail) / Q(b|tail))
                 where alpha = p_tail / (p_tail + 0.05)
    """
    z = logits.float()
    z_max = z.amax(dim=-1, keepdim=True)
    z_shift = z - z_max
    exp_z = z_shift.exp()

    idx = top_idx.long()
    lp_p = top_lp.float()
    p = lp_p.exp()
    p_norm = p.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p = p / p_norm
    lp_p_norm = lp_p - p_norm.log()
    p_tail = (1.0 - p.sum(dim=-1, keepdim=True)).clamp_min(0.0)

    z_top = z_shift.gather(-1, idx)
    exp_top = z_top.exp()
    total_Z = exp_z.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    logZ = total_Z.log()
    exp_tail_sum = (total_Z - exp_top.sum(dim=-1, keepdim=True)).clamp_min(1e-30)

    lq_top = z_top - logZ
    lq_tail = exp_tail_sum.squeeze(-1).log() - logZ.squeeze(-1)
    pt = p_tail.squeeze(-1)

    fkl = (p * (lp_p_norm - lq_top)).sum(dim=-1)
    fkl = fkl + torch.where(
        pt > 1e-12,
        pt * (pt.clamp_min(1e-30).log() - lq_tail),
        torch.zeros_like(fkl),
    )

    if rkl_weight > 0.0:
        q_top = exp_top / total_Z
        q_tail = (exp_tail_sum / total_Z).squeeze(-1).clamp_min(1e-30)
        rkl = (q_top * (lq_top - lp_p_norm)).sum(dim=-1)
        rkl = rkl + torch.where(
            pt > 1e-12,
            q_tail * (lq_tail - pt.clamp_min(1e-30).log()),
            torch.zeros_like(rkl),
        )
        kl = (1.0 - rkl_weight) * fkl + rkl_weight * rkl
    else:
        kl = fkl

    if tail16 is not None and z.shape[-1] % TAIL_BUCKETS == 0:
        # Zero out top-k entries before summing mod-16 buckets (differentiable via scatter!)
        exp_rest = exp_z.scatter(-1, idx, 0.0)
        bz = exp_rest.view(z.shape[0], -1, TAIL_BUCKETS).sum(dim=1).clamp_min(1e-30)
        mt = tail16.float()
        mt_sum = mt.sum(dim=-1, keepdim=True)
        mt_norm = mt / mt_sum.clamp_min(1e-30)
        alpha = torch.where(mt_sum.squeeze(-1) > 0.0, pt / (pt + 0.05), torch.zeros_like(pt))
        extra = (mt_norm * (mt_norm.clamp_min(1e-30).log() - (bz.log() - exp_tail_sum.log()))).sum(dim=-1)
        kl = kl + (1.0 - rkl_weight) * alpha * pt * extra

    if weights is not None:
        w = weights.float()
        return (kl * w).sum() / w.sum().clamp_min(1e-6)
    return kl.mean()


def detect_think_close_token_id(tokenizer) -> int | None:
    """Auto-detect the reasoning close token ID (`</think>`, `[/THINK]`, etc.) for any HF tokenizer."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for cand in ("</think>", "[/THINK]", "<|end_of_thought|>", "<|/think|>"):
        if cand in vocab:
            return int(vocab[cand])
        try:
            ids = tokenizer.encode(cand, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
    return None


def build_reasoning_chat_splits(
    tokenizer,
    *,
    n_train: int = 48,
    n_val: int = 16,
    max_len: int = 1024,
    boundary_weight: float = 3.0,
) -> dict | None:
    """
    Build leak-free OpenThoughts reasoning chat splits formatted with `tokenizer.apply_chat_template`,
    recording exact assistant mask, `close_pos` (predicting `</think>` / `[/THINK]`), `end_pos` (EOS),
    and 3x boundary weights for Stage 2 protection. Returns None if tokenizer has no chat template.
    """
    if not hasattr(tokenizer, "apply_chat_template") or not getattr(tokenizer, "chat_template", None):
        return None
    from datasets import load_dataset

    close_id = detect_think_close_token_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    ds = load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True)
    items: list[dict] = []
    need = n_train + n_val
    for row in ds:
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        prob = (convs[0].get("value") or "").strip()
        gen = (convs[1].get("value") or "").strip()
        if not prob or not gen:
            continue
        if "<|end_of_thought|>" in gen:
            think_part, ans_part = gen.split("<|end_of_thought|>", 1)
            think_part = think_part.replace("<|begin_of_thought|>", "").strip()
            ans_part = ans_part.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
        elif "</think>" in gen:
            think_part, ans_part = gen.split("</think>", 1)
            think_part = think_part.replace("<think>", "").strip()
            ans_part = ans_part.strip()
        else:
            continue
        if len(think_part) < 80 or len(ans_part) < 10:
            continue
        try:
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prob}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if not isinstance(prompt_ids, list):
                prompt_ids = list(prompt_ids["input_ids"])
        except Exception:
            continue
        ans_ids = tokenizer.encode(ans_part, add_special_tokens=False)
        think_ids = tokenizer.encode(think_part, add_special_tokens=False)
        close_tok = [close_id] if close_id is not None else tokenizer.encode("\n</think>\n", add_special_tokens=False)
        eos_tok = [int(eos_id)] if eos_id is not None else []
        avail_think = max_len - len(prompt_ids) - len(ans_ids) - len(close_tok) - len(eos_tok)
        if avail_think < 64 or len(ans_ids) > 256:
            continue
        if len(think_ids) > avail_think:
            ha = avail_think // 2
            hb = avail_think - ha
            think_ids = think_ids[:ha] + think_ids[-hb:]
        full_ids = prompt_ids + think_ids + close_tok + ans_ids + eos_tok
        if len(full_ids) > max_len:
            continue
        p_len = len(prompt_ids)
        close_pos = (p_len + len(think_ids) - 1) if close_id is not None else -1
        end_pos = (len(full_ids) - 2) if eos_tok else -1
        items.append({
            "ids": full_ids,
            "prompt_len": p_len,
            "close_pos": close_pos,
            "end_pos": end_pos,
        })
        if len(items) >= need:
            break

    if len(items) < need:
        return None

    def _pack(sub: list[dict]) -> dict:
        max_t = ((max(len(x["ids"]) for x in sub) + 63) // 64) * 64
        B = len(sub)
        ids = torch.full((B, max_t), int(pad_id), dtype=torch.long)
        mask = torch.zeros((B, max_t), dtype=torch.bool)
        weights = torch.zeros((B, max_t), dtype=torch.float32)
        lens, cpos, epos = [], [], []
        for i, x in enumerate(sub):
            L = len(x["ids"])
            ids[i, :L] = torch.tensor(x["ids"], dtype=torch.long)
            mask[i, x["prompt_len"] - 1 : L - 1] = True
            weights[i, x["prompt_len"] - 1 : L - 1] = 1.0
            if 0 <= x["close_pos"] < max_t:
                weights[i, x["close_pos"]] = boundary_weight
            if 0 <= x["end_pos"] < max_t:
                weights[i, x["end_pos"]] = boundary_weight
            lens.append(L)
            cpos.append(x["close_pos"])
            epos.append(x["end_pos"])
        return {"ids": ids, "mask": mask, "weights": weights, "lens": lens, "close_pos": cpos, "end_pos": epos}

    return {
        "train": _pack(items[:n_train]),
        "val": _pack(items[n_train:need]),
        "close_id": close_id,
        "eos_id": eos_id,
    }


# ===========================================================================
# 4. Universal Stage 2 Discrete Integer Code Flips (QK_K=256 AND QK=32!)
# ===========================================================================
@torch.no_grad()
def extract_iq4nl_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """QK=32 IQ4_NL (18 B/block): returns (q_idx [R, n_blk, 32] int32 in 0..15, step [R, n_blk, 1] float32)."""
    R, n_blk, bb = raw_u8.shape
    assert bb == 18, f"Expected IQ4_NL block_bytes=18, got {bb}"
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d.reshape(R, n_blk)).clamp(-65504.0, 65504.0).to(torch.float16).float()
    qs = raw_u8[..., 2:18].to(torch.int32)
    q = torch.cat([qs & 0xF, (qs >> 4) & 0xF], dim=-1).contiguous()  # [R, n_blk, 32]
    return q, d.unsqueeze(-1)


@torch.no_grad()
def write_iq4nl_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    qi = q.to(torch.int32).clamp(0, 15)
    out[..., 2:18] = ((qi[..., :16] & 0xF) | ((qi[..., 16:32] & 0xF) << 4)).to(torch.uint8)
    return out


@torch.no_grad()
def extract_q5_0_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """QK=32 Q5_0 (22 B/block): returns (q [R, n_blk, 32] int32 in -16..15, step [R, n_blk, 1] float32)."""
    R, n_blk, bb = raw_u8.shape
    assert bb == 22, f"Expected Q5_0 block_bytes=22, got {bb}"
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d.reshape(R, n_blk)).clamp(-65504.0, 65504.0).to(torch.float16).float()
    qh_b = raw_u8[..., 2:6].to(torch.int32)
    qh = qh_b[..., 0] | (qh_b[..., 1] << 8) | (qh_b[..., 2] << 16) | (qh_b[..., 3] << 24)  # [R, n_blk]
    qs = raw_u8[..., 6:22].to(torch.int32)
    shifts_lo = torch.arange(16, device=raw_u8.device, dtype=torch.int32).view(1, 1, 16)
    shifts_hi = torch.arange(16, 32, device=raw_u8.device, dtype=torch.int32).view(1, 1, 16)
    hb_lo = ((qh.unsqueeze(-1) >> shifts_lo) & 1) << 4
    hb_hi = ((qh.unsqueeze(-1) >> shifts_hi) & 1) << 4
    q_lo = ((qs & 0xF) | hb_lo) - 16
    q_hi = (((qs >> 4) & 0xF) | hb_hi) - 16
    q = torch.cat([q_lo, q_hi], dim=-1).contiguous()
    return q, d.unsqueeze(-1)


@torch.no_grad()
def write_q5_0_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    u = q.to(torch.int32).clamp(-16, 15) + 16
    u_lo, u_hi = u[..., :16], u[..., 16:32]
    out[..., 6:22] = ((u_lo & 0xF) | ((u_hi & 0xF) << 4)).to(torch.uint8)
    shifts = torch.arange(32, device=out.device, dtype=torch.int32).view(1, 1, 32)
    qh = (((u >> 4) & 1) << shifts).sum(dim=-1)
    out[..., 2] = (qh & 0xFF).to(torch.uint8)
    out[..., 3] = ((qh >> 8) & 0xFF).to(torch.uint8)
    out[..., 4] = ((qh >> 16) & 0xFF).to(torch.uint8)
    out[..., 5] = ((qh >> 24) & 0xFF).to(torch.uint8)
    return out


@torch.no_grad()
def extract_q8_0_codes_and_steps(raw_u8: torch.Tensor, s_d: torch.Tensor | None = None):
    """QK=32 Q8_0 (34 B/block): returns (q [R, n_blk, 32] int32 in -127..127, step [R, n_blk, 1] float32)."""
    R, n_blk, bb = raw_u8.shape
    assert bb == 34, f"Expected Q8_0 block_bytes=34, got {bb}"
    d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    if s_d is not None:
        d = (d * s_d.reshape(R, n_blk)).clamp(-65504.0, 65504.0).to(torch.float16).float()
    q = raw_u8[..., 2:34].contiguous().view(torch.int8).to(torch.int32)
    return q, d.unsqueeze(-1)


@torch.no_grad()
def write_q8_0_codes(raw_u8: torch.Tensor, q: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    out = raw_u8 if inplace else raw_u8.clone()
    out[..., 2:34] = q.to(torch.int32).clamp(-127, 127).to(torch.int8).view(torch.uint8)
    return out


@torch.no_grad()
def proximal_code_flips_qk32(
    fmt: str,
    raw_u8: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    s_d: torch.Tensor | None = None,
    max_flips_per_block: int = 1,
    mu_scale: float = 3.0,
    min_rel_gain: float = 1e-2,
    max_frac: float | None = 0.0005,
) -> tuple[torch.Tensor, int]:
    """
    2-fold consensus proximal gradient discrete code flips (`q -> q +- 1`) for QK=32 formats
    (`IQ4_NL`, `Q5_0`, `Q8_0`). Never modifies `d` scales!
    `max_frac` caps total simultaneous flips per tensor to top-gain candidates (default 0.05%)
    to prevent second-order drift on 8x-denser QK=32 blocks.
    """
    if fmt == "IQ4_NL":
        q, step = extract_iq4nl_codes_and_steps(raw_u8, s_d)
        lo, hi = 0, 15
        writer_fn = write_iq4nl_codes
        nonlinear = True
    elif fmt == "Q5_0":
        q, step = extract_q5_0_codes_and_steps(raw_u8, s_d)
        lo, hi = -16, 15
        writer_fn = write_q5_0_codes
        nonlinear = False
    elif fmt == "Q8_0":
        q, step = extract_q8_0_codes_and_steps(raw_u8, s_d)
        lo, hi = -127, 127
        writer_fn = write_q8_0_codes
        nonlinear = False
    else:
        return raw_u8, 0

    R, n_blk, _ = q.shape
    ga_3 = ga.float().reshape(R, n_blk, QK32)
    gb_3 = gb.float().reshape(R, n_blk, QK32)
    g_mean = 0.5 * (ga_3 + gb_3)
    g_disagree = 0.5 * (ga_3 - gb_3).abs()

    direction = -torch.sign(g_mean * step).to(torch.int32)
    q_cand = (q + direction).clamp(lo, hi)
    if nonlinear:
        kv = torch.tensor(KVALUES_IQ4NL, device=raw_u8.device, dtype=torch.float32)
        dW = (kv[q_cand.long()] - kv[q.long()]) * step
    else:
        dW = (q_cand - q).float() * step

    g_rms = g_mean.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    step_phys = dW.abs().masked_fill(q_cand == q, 0.0)
    nz_cnt = (q_cand != q).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    s_rms = (step_phys.sum(dim=-1, keepdim=True) / nz_cnt).clamp_min(1e-12)
    mu = mu_scale * (g_rms / s_rms)

    gain = -g_mean * dW - g_disagree * dW.abs() - 0.5 * mu * dW.square()
    ok = (q_cand != q) & (ga_3 * dW < 0.0) & (gb_3 * dW < 0.0) & torch.isfinite(gain) & (gain > 0.0)
    ok = ok & (gain > min_rel_gain * (g_rms * s_rms))
    if not bool(ok.any().item()):
        return raw_u8, 0

    gain_masked = gain.masked_fill(~ok, -float("inf"))
    k = min(max(1, int(max_flips_per_block)), QK32)
    top_v, top_idx = torch.topk(gain_masked, k=k, dim=-1)
    valid_top = top_v > 0.0
    n_flips = int(valid_top.sum().item())
    if n_flips == 0:
        return raw_u8, 0

    if max_frac is not None and max_frac > 0.0:
        max_total = max(1, int(q.numel() * float(max_frac)))
        if n_flips > max_total:
            flat_v = top_v.masked_fill(~valid_top, -float("inf")).reshape(-1)
            _, keep_flat = torch.topk(flat_v, k=max_total, sorted=False)
            keep_mask = torch.zeros_like(flat_v, dtype=torch.bool)
            keep_mask.scatter_(0, keep_flat, True)
            valid_top = keep_mask.view_as(valid_top)
            n_flips = max_total

    q_new = q.clone()
    picked = torch.where(valid_top, q_cand.gather(-1, top_idx), q_new.gather(-1, top_idx))
    q_new.scatter_(-1, top_idx, picked)
    return writer_fn(raw_u8, q_new, inplace=False), n_flips


@torch.no_grad()
def proximal_code_flips_any(
    fmt: str,
    raw_u8: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    *,
    s_d: torch.Tensor | None = None,
    W_cur: torch.Tensor | None = None,
    max_flips_per_block: int = 1,
    mu_scale: float = 3.0,
    min_rel_gain: float = 1e-2,
    max_frac: float | None = 0.0005,
) -> tuple[torch.Tensor, int]:
    """
    Unified 2-fold consensus discrete code flip dispatcher across compressed GGML formats:
      - QK=32:   IQ4_NL, Q5_0, Q8_0
      - QK_K=256 scalar: Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
      - QK_K=256 sign:   IQ3_S, IQ2_S (requires W_cur)
    """
    if fmt in ("IQ4_NL", "Q5_0", "Q8_0"):
        return proximal_code_flips_qk32(
            fmt, raw_u8, ga, gb, s_d=s_d,
            max_flips_per_block=max(1, min(max_flips_per_block, 1)),
            mu_scale=mu_scale, min_rel_gain=min_rel_gain, max_frac=max_frac,
        )
    import qwen4_v9_codes as v9c
    if fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"):
        return v9c.proximal_code_flips_scalar(
            fmt, raw_u8, ga, gb, s_d=s_d,
            max_flips_per_sb=max_flips_per_block,
            mu_scale=mu_scale, min_rel_gain=min_rel_gain,
        )
    if fmt in ("IQ3_S", "IQ2_S") and W_cur is not None:
        return v9c.proximal_sign_flips_iq(
            fmt, raw_u8, W_cur, ga, gb,
            max_flips_per_sb=1, mu_scale=max(2.0, mu_scale),
        )
    return raw_u8, 0


# ===========================================================================
# 5. Exact Measured Per-Format RTN Fisher Distortion (Replacing Heuristic!)
# ===========================================================================
@torch.no_grad()
def measure_format_dkl_exact(
    eng,
    w_t: torch.Tensor,
    f_sb32: torch.Tensor,
    fmts: list[str],
    *,
    row_chunk: int = 8192,
) -> dict[str, float]:
    """
    Exact measured GGML grid RTN Fisher distortion:
        0.5 * sum_{r, sb} F_sb32[r, sb] * mean_j((W_q(fmt)[r, sb, j] - W[r, sb, j])^2)
    Replaces analytical `_RATE_DIST` heuristics by packing + unpacking through the actual
    SM120 GGML kernels on GPU (0% heuristic drift, ~0.2s/layer!).
    """
    cols = w_t.shape[-1]
    n_sb32 = cols // 32
    lead = w_t.numel() // cols
    w2 = w_t.reshape(lead, cols)
    f2 = f_sb32.reshape(lead, n_sb32)
    dev = eng.device
    ones_c = torch.ones((cols,), device=dev, dtype=torch.float32)

    out: dict[str, float] = {f: 0.0 for f in fmts}
    for r0 in range(0, lead, row_chunk):
        r1 = min(r0 + row_chunk, lead)
        wc = w2[r0:r1].to(device=dev, dtype=torch.float32)
        fc = f2[r0:r1].to(device=dev, dtype=torch.float32)
        for fmt in fmts:
            if fmt == "Q8_0":
                b = wc.view(-1, n_sb32, 32)
                d = (b.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0).to(torch.float16).float()
                wq = (torch.round(b / d.clamp_min(1e-12)).clamp(-127, 127) * d).view_as(wc)
            elif fmt == "BF16":
                wq = wc.to(torch.bfloat16).float()
            else:
                _, wq = eng.quantize_imatrix_fast(fmt, wc, ones_c)
                wq = wq.float()
            mse_sb = (wq - wc).square().view(-1, n_sb32, 32).mean(dim=-1)
            out[fmt] += 0.5 * float((fc * mse_sb).sum().item())
    return out


# ===========================================================================
# 6. Pass-2 Cross-Layer Amplification Repair Helper (A1 -> A2)
# ===========================================================================
def propose_pass2_repairs(
    alloc: dict[str, str],
    layer_amp_ratios: dict[int, float],
    sens_tensors: dict[str, dict],
    *,
    format_ladder: list[str],
    amp_threshold: float = 1.65,
    max_swaps: int = 3,
) -> list[tuple[str, str, str]]:
    """
    Identify up to `max_swaps` budget-neutral 1-tier promotion/demotion pairs where a layer's
    live quantized residual amplification ratio exceeds `amp_threshold` vs median layer.
    Returns list of (tensor_name, old_fmt, new_fmt) changes.
    """
    if not layer_amp_ratios:
        return []
    vals = sorted(layer_amp_ratios.values())
    med = max(1e-6, vals[len(vals) // 2])
    hot_layers = sorted(
        [(il, r / med) for il, r in layer_amp_ratios.items() if (r / med) >= amp_threshold],
        key=lambda x: -x[1],
    )
    cold_layers = sorted(
        [(il, r / med) for il, r in layer_amp_ratios.items() if (r / med) <= 0.85],
        key=lambda x: x[1],
    )
    changes: list[tuple[str, str, str]] = []
    used_cold: set[str] = set()
    for il_hot, _ in hot_layers[:max_swaps]:
        pfx_h = f"blk.{il_hot}."
        cands_h = [n for n in alloc if n.startswith(pfx_h) and n in sens_tensors and alloc[n] in format_ladder[:-1]]
        if not cands_h:
            continue
        # Pick highest-sensitivity tensor in hot layer
        t_up = max(cands_h, key=lambda n: float(sens_tensors[n]["dkl"].get(alloc[n], 0.0)))
        idx_up = format_ladder.index(alloc[t_up])
        new_up = format_ladder[idx_up + 1]
        # Find matching-shape donor in coldest layer to keep total bytes exact
        sh_up = tuple(sens_tensors[t_up]["shape"])
        donor = None
        for il_c, _ in cold_layers:
            pfx_c = f"blk.{il_c}."
            for n in alloc:
                if n.startswith(pfx_c) and n not in used_cold and n in sens_tensors:
                    if tuple(sens_tensors[n]["shape"]) == sh_up and alloc[n] == new_up:
                        donor = n
                        break
            if donor is not None:
                break
        if donor is not None:
            changes.append((t_up, alloc[t_up], new_up))
            changes.append((donor, new_up, alloc[t_up]))
            used_cold.add(donor)
    return changes


# ===========================================================================
# 7. Zero-VRAM 2-Fold Consensus Sub-Block Scale/Min Refinement (Q4_K/Q5_K/Q3_K/Q6_K)
# ===========================================================================
@torch.no_grad()
def _pack_k_scales_6bit(raw_u8: torch.Tensor, sc: torch.Tensor, m: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Bit-exact inverse of `_unpack_k_scales_6bit` for Q4_K / Q5_K scales[4:16]."""
    out = raw_u8 if inplace else raw_u8.clone()
    sci = sc.to(torch.int32).clamp(0, 63)
    mi = m.to(torch.int32).clamp(0, 63)
    sc_lo, sc_hi = sci[..., 0:4], sci[..., 4:8]
    m_lo, m_hi = mi[..., 0:4], mi[..., 4:8]
    out[..., 4:8] = ((sc_lo & 63) | (((sc_hi >> 4) & 3) << 6)).to(torch.uint8)
    out[..., 8:12] = ((m_lo & 63) | (((m_hi >> 4) & 3) << 6)).to(torch.uint8)
    out[..., 12:16] = ((sc_hi & 0xF) | ((m_hi & 0xF) << 4)).to(torch.uint8)
    return out


@torch.no_grad()
def _pack_q3k_scales_6bit(raw_u8: torch.Tensor, sc_signed: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Bit-exact inverse of Q3_K 16x6-bit sub-block scales in bytes [96:108]."""
    out = raw_u8 if inplace else raw_u8.clone()
    u = (sc_signed.to(torch.int32).clamp(-32, 31) + 32)  # [..., 16] in 0..63
    out[..., 96:104] = ((u[..., 0:8] & 0xF) | ((u[..., 8:16] & 0xF) << 4)).to(torch.uint8)
    h = (u >> 4) & 3
    out[..., 104:108] = (
        h[..., 0:4]
        | (h[..., 4:8] << 2)
        | (h[..., 8:12] << 4)
        | (h[..., 12:16] << 6)
    ).to(torch.uint8)
    return out


@torch.no_grad()
def _apply_top_frac_mask(valid: torch.Tensor, gain: torch.Tensor, max_frac: float | None) -> torch.Tensor:
    """Restrict boolean `valid` mask to at most `max_frac` highest-gain entries across the tensor."""
    if max_frac is None or max_frac <= 0.0:
        return valid
    n_valid = int(valid.sum().item())
    max_total = max(1, int(valid.numel() * float(max_frac)))
    if n_valid <= max_total:
        return valid
    flat_g = gain.masked_fill(~valid, -float("inf")).reshape(-1)
    _, keep = torch.topk(flat_g, k=max_total, sorted=False)
    mask = torch.zeros_like(flat_g, dtype=torch.bool)
    mask.scatter_(0, keep, True)
    return mask.view_as(valid)


@torch.no_grad()
def proximal_subblock_updates_k(
    fmt: str,
    raw_u8: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    *,
    mu_scale: float = 3.0,
    min_rel_gain: float = 1e-2,
    max_frac: float | None = 0.02,
) -> tuple[torch.Tensor, int]:
    """
    Zero-persistent-VRAM 2-fold consensus proximal integer refinement on quantized K-quant
    sub-block scales `sc` (and mins `m` for Q4_K/Q5_K):
      - Q4_K / Q5_K: 8x finer 6-bit `sc[0..7]` and `m[0..7]` per 256-weight superblock (0..63)
      - Q3_K:        16x finer 6-bit signed `sc[0..15]` (-32..31)
      - Q6_K:        16x finer 8-bit signed `sc[0..15]` (-128..127)
    Folds 1-to-1 into stock GGML bytes with 0 extra GGUF bytes and fits on 16 GB consumer GPUs!
    """
    import qwen4_v9_codes as v9c

    if fmt in ("Q4_K", "Q5_K"):
        R, n_sb, _ = raw_u8.shape
        q, _ = (v9c.extract_q4k_codes_and_steps(raw_u8) if fmt == "Q4_K" else v9c.extract_q5k_codes_and_steps(raw_u8))
        sc, m = v9c._unpack_k_scales_6bit(raw_u8)  # [R, n_sb, 8] float32
        d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)       # [R, n_sb, 1]
        dmin = raw_u8[..., 2:4].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)    # [R, n_sb, 1]
        ga_b = ga.float().reshape(R, n_sb, 8, 32)
        gb_b = gb.float().reshape(R, n_sb, 8, 32)
        qf = q.float()

        # 1) Sub-block scale `sc` step (+-1 -> dW = dir * d * q)
        dW_sc_unit = d.unsqueeze(-1) * qf
        gsc_a = (ga_b * dW_sc_unit).sum(dim=-1)
        gsc_b = (gb_b * dW_sc_unit).sum(dim=-1)
        gsc_m = 0.5 * (gsc_a + gsc_b)
        gsc_dis = 0.5 * (gsc_a - gsc_b).abs()
        dir_sc = -torch.sign(gsc_m)
        sc_cand = (sc + dir_sc).clamp(0.0, 63.0)
        dsc = sc_cand - sc
        dW2_sc = dW_sc_unit.square().sum(dim=-1).clamp_min(1e-18)
        gsc_rms = gsc_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        dW_rms_sc = dW2_sc.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu_sc = mu_scale * (gsc_rms / dW_rms_sc)
        gain_sc = -gsc_m * dsc - gsc_dis * dsc.abs() - 0.5 * mu_sc * dsc.square() * dW2_sc
        ok_sc = (dsc != 0) & (gsc_a * dsc < 0.0) & (gsc_b * dsc < 0.0) & torch.isfinite(gain_sc) & (gain_sc > min_rel_gain * gsc_rms)
        ok_sc = _apply_top_frac_mask(ok_sc, gain_sc, max_frac)

        # 2) Sub-block min `m` step (+-1 -> dW = -dir * dmin)
        gm_a = -(ga_b.sum(dim=-1) * dmin)
        gm_b = -(gb_b.sum(dim=-1) * dmin)
        gm_m = 0.5 * (gm_a + gm_b)
        gm_dis = 0.5 * (gm_a - gm_b).abs()
        dir_m = -torch.sign(gm_m)
        m_cand = (m + dir_m).clamp(0.0, 63.0)
        dm = m_cand - m
        dW2_m = (32.0 * dmin.square()).expand_as(m).clamp_min(1e-18)
        gm_rms = gm_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        dW_rms_m = dW2_m.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu_m = mu_scale * (gm_rms / dW_rms_m)
        gain_m = -gm_m * dm - gm_dis * dm.abs() - 0.5 * mu_m * dm.square() * dW2_m
        ok_m = (dm != 0) & (gm_a * dm < 0.0) & (gm_b * dm < 0.0) & torch.isfinite(gain_m) & (gain_m > min_rel_gain * gm_rms)
        ok_m = _apply_top_frac_mask(ok_m, gain_m, max_frac)

        n_upd = int(ok_sc.sum().item()) + int(ok_m.sum().item())
        if n_upd == 0:
            return raw_u8, 0
        sc_new = torch.where(ok_sc, sc_cand, sc)
        m_new = torch.where(ok_m, m_cand, m)
        return _pack_k_scales_6bit(raw_u8, sc_new, m_new, inplace=False), n_upd

    if fmt in ("Q3_K", "Q6_K"):
        R, n_sb, _ = raw_u8.shape
        if fmt == "Q3_K":
            q, _ = v9c.extract_q3k_codes_and_steps(raw_u8)
            d = raw_u8[..., 108:110].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)
            s = raw_u8[..., 96:108].to(torch.int32)
            lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
            hb = s[..., 8:12]
            hi = torch.cat([hb & 3, (hb >> 2) & 3, (hb >> 4) & 3, (hb >> 6) & 3], dim=-1)
            sc = ((lo | (hi << 4)) - 32).float()
            lo_b, hi_b = -32.0, 31.0
        else:
            q, _ = v9c.extract_q6k_codes_and_steps(raw_u8)
            d = raw_u8[..., 208:210].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)
            sc = raw_u8[..., 192:208].contiguous().view(torch.int8).float()
            lo_b, hi_b = -128.0, 127.0

        ga_b = ga.float().reshape(R, n_sb, 16, 16)
        gb_b = gb.float().reshape(R, n_sb, 16, 16)
        dW_sc_unit = d.unsqueeze(-1) * q.float()
        gsc_a = (ga_b * dW_sc_unit).sum(dim=-1)
        gsc_b = (gb_b * dW_sc_unit).sum(dim=-1)
        gsc_m = 0.5 * (gsc_a + gsc_b)
        gsc_dis = 0.5 * (gsc_a - gsc_b).abs()
        dir_sc = -torch.sign(gsc_m)
        sc_cand = (sc + dir_sc).clamp(lo_b, hi_b)
        dsc = sc_cand - sc
        dW2_sc = dW_sc_unit.square().sum(dim=-1).clamp_min(1e-18)
        gsc_rms = gsc_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        dW_rms_sc = dW2_sc.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu_sc = mu_scale * (gsc_rms / dW_rms_sc)
        gain_sc = -gsc_m * dsc - gsc_dis * dsc.abs() - 0.5 * mu_sc * dsc.square() * dW2_sc
        ok_sc = (dsc != 0) & (gsc_a * dsc < 0.0) & (gsc_b * dsc < 0.0) & torch.isfinite(gain_sc) & (gain_sc > min_rel_gain * gsc_rms)
        ok_sc = _apply_top_frac_mask(ok_sc, gain_sc, max_frac)
        n_upd = int(ok_sc.sum().item())
        if n_upd == 0:
            return raw_u8, 0
        sc_new = torch.where(ok_sc, sc_cand, sc)
        if fmt == "Q3_K":
            return _pack_q3k_scales_6bit(raw_u8, sc_new, inplace=False), n_upd
        out = raw_u8.clone()
        out[..., 192:208] = sc_new.to(torch.int32).clamp(-128, 127).to(torch.int8).view(torch.uint8)
        return out, n_upd

    return raw_u8, 0


# ===========================================================================
# 8. Diverse Public Calibration (Tool-Calling JSON + Multilingual) & Optional On-Policy
# ===========================================================================
def stream_diverse_calib_chunks(
    tokenizer,
    seq_len: int = 512,
    n_tool: int = 32,
    n_multi: int = 32,
) -> torch.Tensor | None:
    """
    Stream public, leak-free Tool-Calling JSON + Multilingual text chunks for calibration breadth
    (zero BF16 generation compute — runs on any 16 GB consumer GPU in ~5-10s!).
    Returns [N, seq_len] int64 tensor, or None if datasets are unreachable.
    """
    from datasets import load_dataset

    seqs: list[list[int]] = []

    def _collect(ds_iter, text_fn, want: int):
        got = 0
        for row in ds_iter:
            txt = text_fn(row)
            if not txt or len(txt) < seq_len * 2:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=True)
            if len(ids) < seq_len:
                continue
            seqs.append(ids[:seq_len])
            got += 1
            if got >= want:
                break

    if n_tool > 0:
        for repo, cfg, text_fn in [
            ("Salesforce/xlam-function-calling-60k", None, lambda r: f"Tools:\n{r.get('tools','')}\n\nQuery:\n{r.get('query','')}\n\nCall:\n{r.get('answers','')}"),
            ("glaiveai/glaive-function-calling-v2", None, lambda r: f"{r.get('system','')}\n\n{r.get('chat','')}"),
        ]:
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                before = len(seqs)
                _collect(iter(ds), text_fn, n_tool)
                if len(seqs) - before >= n_tool // 2:
                    break
            except Exception:
                continue

    if n_multi > 0:
        for repo, cfg in [
            ("wikimedia/wikipedia", "20231101.de"),
            ("wikimedia/wikipedia", "20231101.fr"),
            ("wikimedia/wikipedia", "20231101.es"),
            ("wikimedia/wikipedia", "20231101.ja"),
        ]:
            per_lang = max(4, n_multi // 4)
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True)
                _collect(iter(ds), lambda r: r.get("text") or "", per_lang)
            except Exception:
                continue

    if not seqs:
        return None
    return torch.tensor(seqs, dtype=torch.long)


@torch.no_grad()
def generate_on_policy_sequences(
    next_token_logits_fn,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 256,
    seq_len: int = 512,
    temperature: float = 0.8,
) -> torch.Tensor | None:
    """
    Strictly OPT-IN on-policy BF16 teacher rollout sampler (`--on-policy-samples N`, default 0).
    Samples short greedy/temperature rollouts directly from the base model so Stage 1 Hessians
    and Stage 2 KL match the target model's own generation trajectory.
    """
    if not prompts:
        return None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    rows: list[list[int]] = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=True)[: max(16, seq_len - max_new_tokens)]
        for _ in range(max_new_tokens):
            if len(ids) >= seq_len:
                break
            logits = next_token_logits_fn(ids).float()
            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())
            ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
        if len(ids) < seq_len:
            ids = ids + [int(pad_id)] * (seq_len - len(ids))
        rows.append(ids[:seq_len])
    return torch.tensor(rows, dtype=torch.long) if rows else None


# ===========================================================================
# 10. V16 Proving-Ground Winners:
#     (A) SwiGLU Multiplicative Anti-Phase Co-Quantization
#     (B) Train-Gated Softmax-Shift Nullspace Centering (-u_pi) on output.weight
# ===========================================================================

@torch.no_grad()
def compute_swiglu_antiphase_scales(
    w_gate_fp: torch.Tensor,
    w_gate_q: torch.Tensor,
    w_up_fp: torch.Tensor,
    x_calib_batches: list[torch.Tensor],
    *,
    clamp_range: tuple[float, float] = (0.80, 1.25),
) -> torch.Tensor:
    """
    Compute exact per-neuron radial anti-phase multiplier `alpha_i` for `ffn_up.weight`
    after `ffn_gate.weight` has already been quantized:
        alpha_i = E[a_q * a_fp * u_fp^2] / (E[a_q^2 * u_fp^2] + eps)
    where a_fp = SiLU(W_gate x), a_q = SiLU(W_gate_q x), u_fp = W_up x.
    Quantizing `W_up * alpha[:, None]` causes `ffn_up`'s rounding to destructively cancel
    `ffn_gate`'s quantized SiLU error inside the SwiGLU product (-1.5% to -5.3% post-down MSE,
    zero extra bytes, zero runtime overhead).
    """
    dev = w_gate_fp.device
    wg_f = w_gate_fp.float()
    wg_q = w_gate_q.float()
    wu_f = w_up_fp.float()
    num = torch.zeros(wg_f.shape[0], device=dev, dtype=torch.float32)
    den = torch.zeros(wg_f.shape[0], device=dev, dtype=torch.float32)
    for xb in x_calib_batches:
        xf = xb.to(dev, dtype=torch.float32).reshape(-1, wg_f.shape[1])
        af = F.silu(F.linear(xf, wg_f))
        aq = F.silu(F.linear(xf, wg_q))
        uf = F.linear(xf, wu_f)
        u2 = uf * uf
        num.add_((aq * af * u2).sum(dim=0))
        den.add_((aq * aq * u2).sum(dim=0))
    alpha = (num / den.clamp_min(1e-8)).clamp(clamp_range[0], clamp_range[1])
    # Neutralize near-zero inactive neurons so we never distort dead channels
    alpha = torch.where(den > 1e-6, alpha, torch.ones_like(alpha))
    return alpha


@torch.no_grad()
def eval_swiglu_mse(
    w_gate_fp: torch.Tensor,
    w_gate_q: torch.Tensor,
    w_up_fp: torch.Tensor,
    w_up_q: torch.Tensor,
    x_calib_batches: list[torch.Tensor],
) -> float:
    """Fast SwiGLU product MSE check for strict monotonic per-layer anti-phase gating."""
    dev = w_gate_fp.device
    wg_f, wg_q = w_gate_fp.float(), w_gate_q.float()
    wu_f, wu_q = w_up_fp.float(), w_up_q.float()
    tot_err = 0.0
    tot_n = 0
    for xb in x_calib_batches:
        xf = xb.to(dev, dtype=torch.float32).reshape(-1, wg_f.shape[1])
        zf = F.silu(F.linear(xf, wg_f)) * F.linear(xf, wu_f)
        zq = F.silu(F.linear(xf, wg_q)) * F.linear(xf, wu_q)
        tot_err += float((zq - zf).square().sum().item())
        tot_n += zf.numel()
    return tot_err / max(1, tot_n)


@torch.no_grad()
def select_softmax_nullspace_shift(
    lm_w_cpu: torch.Tensor,
    h_train_samples: torch.Tensor,
    quant_fn,
    *,
    train_cache_path=None,
    row_chunk: int = 16384,
) -> tuple[torch.Tensor, bool, float]:
    """
    Strictly TRAIN-gated Softmax-Shift Nullspace Centering for untied `output.weight`!
    Because `softmax(W h - c * 1) == softmax(W h)` is an exact mathematical identity,
    subtracting the train-probability-weighted mean row `u_pi = sum_v pi_v * W[v]` from
    every row of `output.weight` produces 0.000000 exact-precision KL change while cutting
    quantized LM-head KL by up to -8.7% to -9.2% on symmetric/non-linear formats (IQ4_XS, Q5_K, Q6_K).

    Strictly monotonic gate: compares full-vocab KL on `h_train_samples` (train-only!)
    between plain `W` and shifted `W - u_pi` and ONLY accepts `-u_pi` when it strictly
    reduces train LM-head KL by > 0.5%.
    Returns (chosen_W_cpu_f32, accepted_bool, rel_delta_pct).
    """
    dev = h_train_samples.device
    H = h_train_samples.float().reshape(-1, lm_w_cpu.shape[1])
    V = lm_w_cpu.shape[0]
    W_f32 = lm_w_cpu.float()

    # Build strict TRAIN probability vector pi_tr (from train cache if available, else BF16 logits on H)
    pi_tr = torch.zeros(V, dtype=torch.float64)
    used_cache = False
    if train_cache_path is not None:
        from pathlib import Path as _P
        cp = _P(train_cache_path)
        if cp.exists():
            tc = torch.load(cp, map_location="cpu", weights_only=False)
            for dom in ("fineweb", "code_math"):
                if dom in tc and "top_idx" in tc[dom] and "top_lp" in tc[dom]:
                    ti = tc[dom]["top_idx"].reshape(-1).long()
                    tp = tc[dom]["top_lp"].reshape(-1).exp().double()
                    pi_tr.index_add_(0, ti, tp)
                    used_cache = True
            del tc

    # Compute exact FP32 reference logits on H (only ~512-1024 train tokens -> <0.3s!)
    def _full_logits(W_c: torch.Tensor) -> torch.Tensor:
        out = torch.empty((H.shape[0], V), device="cpu", dtype=torch.float32)
        for r0 in range(0, V, 32768):
            r1 = min(r0 + 32768, V)
            out[:, r0:r1] = F.linear(H, W_c[r0:r1].to(dev)).cpu()
        return out

    log_fp = _full_logits(W_f32)
    p_fp = F.softmax(log_fp, dim=-1)
    lp_fp = F.log_softmax(log_fp, dim=-1)
    if not used_cache or float(pi_tr.sum().item()) <= 0.0:
        pi_tr = p_fp.double().mean(dim=0)
    pi_tr = (pi_tr / pi_tr.sum().clamp_min(1e-12)).float()

    u_pi = (pi_tr.unsqueeze(1) * W_f32).sum(dim=0, keepdim=True)
    W_shift = W_f32 - u_pi

    def _quant_kl(W_in: torch.Tensor) -> float:
        Wq = torch.empty_like(W_in)
        for r0 in range(0, V, row_chunk):
            r1 = min(r0 + row_chunk, V)
            Wq[r0:r1] = quant_fn(W_in[r0:r1].to(dev)).cpu()
        lq = F.log_softmax(_full_logits(Wq), dim=-1)
        return float((p_fp * (lp_fp - lq)).sum(dim=-1).mean().item())

    kl_plain = _quant_kl(W_f32)
    kl_shift = _quant_kl(W_shift)
    rel_pct = (kl_shift / max(kl_plain, 1e-12) - 1.0) * 100.0
    if kl_shift < kl_plain * 0.995:
        return W_shift, True, rel_pct
    return W_f32, False, rel_pct


# ===========================================================================
# 8. V17 Depth-Wise Sigma-Delta Residual Noise Shaping (Breaker #1)
#    & Exact GL(head_dim) V <-> O Head-Space Hadamard Rotation (Breaker #3C)
# ===========================================================================
class SigmaDeltaAccumulator:
    """
    V17 Depth-Wise Sigma-Delta Residual Noise Shaping (100% stock GGUF, 0 extra bytes/ops).

    Accumulates split-half cross-covariance E[e_res * z_q^T] between the incoming
    residual-stream error `e_res = x_q - x_fp` and the quantized inputs `z_q` to a
    residual-writing projection (`attn_output` or `ffn_down`). Uses split-half
    Empirical-Bayes consensus (`sign agreement * geom_mean * cos_ab`) so ONLY
    systematic residual drift (never calibration noise) is cancelled via the exact
    normal-equation target shift `HW_target = W_fp @ Heff + hw_shift(beta)`.

    Supports both standard Pre-Norm residuals (`x' = x + W z`) and Post-Norm residuals
    (`x' = x + RMSNorm(W z, w_post)`, e.g. Muse-Glimmer-1.5) via bounded inverse-RMSNorm Jacobian.
    """

    def __init__(self, d_out: int, d_in: int, device: torch.device):
        self.d_out = int(d_out)
        self.d_in = int(d_in)
        self.device = device
        self.c_a = torch.zeros((self.d_out, self.d_in), device=device, dtype=torch.float32)
        self.c_b = torch.zeros((self.d_out, self.d_in), device=device, dtype=torch.float32)
        self.n_a = 0
        self.n_b = 0

    @torch.no_grad()
    def update(
        self,
        e_res: torch.Tensor,
        z_q: torch.Tensor,
        is_second_half: bool,
        *,
        post_norm_w: torch.Tensor | None = None,
        pre_postnorm_fp: torch.Tensor | None = None,
        post_norm_eps: float = 1e-8,
    ) -> None:
        e = e_res.reshape(-1, self.d_out).to(device=self.device, dtype=torch.float32)
        z = z_q.reshape(-1, self.d_in).to(device=self.device, dtype=torch.float32)
        if post_norm_w is not None and pre_postnorm_fp is not None:
            u = pre_postnorm_fp.reshape(-1, self.d_out).to(device=self.device, dtype=torch.float32)
            r = u.pow(2).mean(dim=-1, keepdim=True).add(post_norm_eps).sqrt()
            w = post_norm_w.to(device=self.device, dtype=torch.float32).view(1, -1)
            w_floor = float(w.abs().median().clamp_min(1e-3).item()) * 0.25
            w_safe = torch.where(w >= 0.0, w.clamp_min(w_floor), w.clamp_max(-w_floor))
            e = (e * (r / w_safe)).clamp(-2.0 * r, 2.0 * r)
        prod = e.T @ z
        if is_second_half:
            self.c_b.add_(prod)
            self.n_b += int(e.shape[0])
        else:
            self.c_a.add_(prod)
            self.n_a += int(e.shape[0])

    @torch.no_grad()
    def hw_shift(self, beta: float = 0.25) -> torch.Tensor | None:
        if beta <= 0.0 or self.n_a == 0 or self.n_b == 0:
            return None
        ca = self.c_a / float(self.n_a)
        cb = self.c_b / float(self.n_b)
        na = ca.norm()
        nb = cb.norm()
        if float(na.item()) < 1e-12 or float(nb.item()) < 1e-12:
            return None
        cos_ab = float(((ca * cb).sum() / (na * nb).clamp_min(1e-12)).clamp(0.0, 1.0).item())
        if cos_ab <= 0.0:
            return None
        same = (ca.sign() == cb.sign()).float()
        c_eff = same * ca.sign() * (ca.abs() * cb.abs()).sqrt() * cos_ab
        return (-float(beta)) * c_eff


@torch.no_grad()
def normalized_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthogonal Walsh-Hadamard matrix H_n (H_n @ H_n = I_n) for power-of-2 n."""
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}"
    H = torch.ones((1, 1), device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


@torch.no_grad()
def apply_vo_hadamard(
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact GL(head_dim) V <-> O Head-Space Hadamard Gauge Rotation (Breaker #3C).
    For standard GQA attention WITHOUT an elementwise per-dim output gate between V and O:
      W_V_h' = H_d @ W_V_h,  W_O_h' = W_O_h @ H_d  (since H_d^T = H_d and H_d^2 = I_d).
    Exact mathematical invariance (0 extra bytes, 0 runtime ops, 100% stock llama.cpp GGUF).
    """
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        return w_v, w_o
    H = normalized_hadamard(head_dim, w_v.device, dtype=torch.float32)
    wv_f = w_v.float().view(n_head_kv, head_dim, -1)
    wo_f = w_o.float().view(w_o.shape[0], n_head, head_dim)
    wv_new = torch.einsum("ij,hjk->hik", H, wv_f).reshape_as(w_v).to(w_v.dtype).contiguous()
    wo_new = torch.einsum("ohj,jk->ohk", wo_f, H).reshape_as(w_o).to(w_o.dtype).contiguous()
    return wv_new, wo_new

