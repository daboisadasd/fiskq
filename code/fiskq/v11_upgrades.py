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


class _FusedPartitionedKLOp(torch.autograd.Function):
    """Zero-VRAM Blackwell NVRTC autograd op for Top-K + 16-Bucket Tail + Hybrid RKL."""

    @staticmethod
    def forward(ctx, logits, top_idx, top_lp, tail16, tok_scale, rkl_weight: float, gsq_cu):
        need_grad = bool(logits.requires_grad)
        loss, grad_out = gsq_cu.partitioned_kl_fwd_bwd(
            logits.detach(), top_idx, top_lp, tail16, tok_scale, float(rkl_weight), need_grad,
        )
        ctx.save_for_backward(grad_out)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        (grad_out,) = ctx.saved_tensors
        if grad_out is None:
            return None, None, None, None, None, None, None
        go = grad_output.to(device=grad_out.device, dtype=grad_out.dtype)
        return grad_out.mul_(go), None, None, None, None, None, None


def partitioned_kl_loss(
    logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_lp: torch.Tensor,
    *,
    tail16: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    rkl_weight: float = 0.0,
    use_cuda_fused: bool = True,
) -> torch.Tensor:
    """
    Differentiable exact 65-way (+ optional 16-bucket conditional tail + optional Hybrid RKL) FP32 KL loss.
    Uses Zero-VRAM Fused Blackwell NVRTC kernel on CUDA when V % 16 == 0 and K <= 128 (saves ~4-8 GB
    FP32 vocab VRAM & ~15x faster, exact FP32 parity!), with seamless PyTorch fallback on CPU.
    """
    if (
        use_cuda_fused
        and logits.is_cuda
        and logits.ndim == 2
        and logits.dtype in (torch.bfloat16, torch.float32)
        and (logits.shape[-1] % TAIL_BUCKETS == 0)
        and int(top_idx.shape[-1]) <= 128
        and logits.shape[0] > 0
    ):
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        gsq_cu = NVRTCGSQEngine.get_standalone(logits.device)
        if weights is not None:
            w = weights.float()
            tok_scale = w / w.sum().clamp_min(1e-6)
        else:
            tok_scale = torch.full((logits.shape[0],), 1.0 / float(logits.shape[0]), device=logits.device, dtype=torch.float32)
        return _FusedPartitionedKLOp.apply(logits, top_idx, top_lp, tail16, tok_scale, float(rkl_weight), gsq_cu)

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
# 5b. FiskQ V20 Model-Agnostic Allocator Core (H_diag + Pre-Smooth + CLG-MCKP)
# ===========================================================================
@torch.no_grad()
def measure_format_dkl_v20(
    eng,
    w_t: torch.Tensor,
    f_out: torch.Tensor,
    h_diag: torch.Tensor,
    fmts: list[str],
    *,
    row_chunk: int = 8192,
) -> dict[str, float]:
    """
    FiskQ V20 exact activation-weighted Gauss-Newton KL sensitivity:
        dKL(fmt) = 0.5 * sum_{r, c} f_out[r] * h_diag[c] * (W_q(fmt, h_diag)[r, c] - W[r, c])^2
    Fixes two systemic V11 allocator biases simultaneously:
      1. Quantizes every candidate format with real input activation variance `h_diag`
         (instead of unweighted `ones_c`), so heavy-tailed projections like `ffn_down`
         and `attn_output` are scored accurately rather than as isotropic Gaussian RTN.
      2. Eliminates 32-element sub-block averaging drift AND cross-token micro-batch
         gradient squaring variance by pairing exact per-token `f_out[r]` with `h_diag[c]`.
    Expects `w_t` and `h_diag` to ALREADY reflect offline RMSNorm/SwiGLU smoothing so
    the allocator sees the exact post-smoothing distribution Stage 1 will quantize.
    """
    cols = int(w_t.shape[-1])
    lead = int(w_t.numel() // cols)
    w2 = w_t.reshape(lead, cols)
    fo = f_out.reshape(lead).float()
    hd = h_diag.reshape(cols).float().clamp_min(1e-12)
    dev = eng.device
    hd_dev = hd.to(device=dev, dtype=torch.float32)

    out: dict[str, float] = {f: 0.0 for f in fmts}
    for r0 in range(0, lead, row_chunk):
        r1 = min(r0 + row_chunk, lead)
        wc = w2[r0:r1].to(device=dev, dtype=torch.float32)
        fc = fo[r0:r1].to(device=dev, dtype=torch.float32)
        for fmt in fmts:
            if fmt == "Q8_0":
                b = wc.view(-1, cols // 32, 32)
                d = (b.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0).to(torch.float16).float()
                wq = (torch.round(b / d.clamp_min(1e-12)).clamp(-127, 127) * d).view_as(wc)
            elif fmt == "BF16":
                wq = wc.to(torch.bfloat16).float()
            else:
                _, wq = eng.quantize_imatrix_fast(fmt, wc, hd_dev)
                wq = wq.float()
            row_err = ((wq - wc).square() * hd_dev.unsqueeze(0)).sum(dim=-1)
            out[fmt] += 0.5 * float((fc * row_err).sum().item())
    return out


def solve_mckp_dp_v20(
    tensors: dict[str, dict],
    base_bytes: int,
    target_bytes: int,
    tensor_nbytes_fn: Callable[[tuple[int, ...], str], int],
    *,
    k_only: bool = False,
    mults: dict[str, float] | None = None,
    fmt_mults: dict[tuple[str, str], float] | None = None,
    unit_bytes: int = 1024 * 1024,
    fixed_alloc: dict[str, str] | None = None,
) -> tuple[dict[str, str], int, float]:
    """
    Model-agnostic exact Multiple-Choice Knapsack DP solver (`total_bytes <= target_bytes`)
    supporting per-tensor closed-loop sensitivity multipliers `mults`.
    Returns `(alloc, total_bytes, pred_kl)`.
    """
    names = sorted(tensors.keys())
    avail_b = max(1, int(target_bytes) - int(base_bytes))
    eff_unit = min(int(unit_bytes), max(1024, avail_b // 2000))
    budget_u = max(1, avail_b // eff_unit)
    items: list[tuple[str, list[tuple[str, int, int, float]]]] = []
    max_u = 0
    for n in names:
        t = tensors[n]
        sh = tuple(t["shape"])
        avail = list(t["dkl"].keys())
        if k_only:
            k_avail = [f for f in avail if not f.startswith("IQ")]
            if k_avail:
                avail = k_avail
        m = float(mults.get(n, 1.0)) if mults is not None else 1.0
        raw_opts = [
            (
                f,
                int(tensor_nbytes_fn(sh, f)),
                int(round(tensor_nbytes_fn(sh, f) / float(eff_unit))),
                float(t["dkl"][f]) * m * (float(fmt_mults.get((n, f), 1.0)) if fmt_mults is not None else 1.0),
            )
            for f in avail
        ]
        # Prune strictly dominated options by EXACT byte size (never drop small formats due to DP unit rounding!)
        raw_opts.sort(key=lambda z: (z[1], z[3]))
        opts: list[tuple[str, int, int, float]] = []
        best_c = float("inf")
        for opt in raw_opts:
            if not opts or opt[1] > opts[-1][1]:
                if opt[3] < best_c + 1e-15:
                    opts.append(opt)
                    best_c = min(best_c, opt[3])
            elif opt[3] < opts[-1][3]:
                opts[-1] = opt
                best_c = min(best_c, opt[3])
        max_u += opts[-1][2]
        items.append((n, opts))

    B_cap = min(budget_u, max_u)
    INF = 1e30
    dp = [INF] * (B_cap + 1)
    dp[0] = 0.0
    choice: list[list[int]] = []
    for _, opts in items:
        ndp = [INF] * (B_cap + 1)
        ch = [-1] * (B_cap + 1)
        for oi, (_, _, u, cost) in enumerate(opts):
            if u > B_cap:
                continue
            for b in range(B_cap - u + 1):
                v = dp[b]
                if v < INF and v + cost < ndp[b + u]:
                    ndp[b + u] = v + cost
                    ch[b + u] = oi
        dp = ndp
        choice.append(ch)

    best_b = min(range(B_cap + 1), key=lambda b: dp[b])
    if dp[best_b] >= INF:
        raise ValueError(f"MCKP infeasible: minimum tensor bytes exceed target_bytes={target_bytes}")

    alloc = dict(fixed_alloc) if fixed_alloc else {}
    cur = best_b
    tot_q = 0
    pos_map: dict[str, int] = {}
    opts_by_name: dict[str, list[tuple[str, int, int, float]]] = {}
    for i in range(len(items) - 1, -1, -1):
        n, opts = items[i]
        oi = choice[i][cur]
        f, nb, u, _ = opts[oi]
        alloc[n] = f
        tot_q += nb
        cur -= u
        pos_map[n] = oi
        opts_by_name[n] = opts

    # Exact-byte slack-fill + over-budget trim (eliminates 1 MB DP rounding slack!)
    tot_b = int(base_bytes) + tot_q
    cur_kl = float(dp[best_b])

    # If 1 MB rounding caused a slight byte overrun, trim lowest-KL-cost/byte steps first
    while tot_b > int(target_bytes):
        best_dn = None
        for n, opts in opts_by_name.items():
            pi = pos_map[n]
            if pi <= 0:
                continue
            _, b0, _, k0 = opts[pi]
            for pj in range(pi - 1, -1, -1):
                f1, b1, _, k1 = opts[pj]
                db = b0 - b1
                if db <= 0:
                    continue
                dk = k1 - k0
                pen = dk / float(db)
                if best_dn is None or pen < best_dn[0]:
                    best_dn = (pen, n, pj, f1, db, dk)
        if best_dn is None:
            break
        _, n, pj, f1, db, dk = best_dn
        pos_map[n] = pj
        alloc[n] = f1
        tot_b -= db
        cur_kl += dk

    # Fill remaining exact byte slack with highest-ROI single-tensor upgrades that fit
    while True:
        slack = int(target_bytes) - tot_b
        if slack <= 0:
            break
        best_up = None
        for n, opts in opts_by_name.items():
            pi = pos_map[n]
            _, b0, _, k0 = opts[pi]
            for pj in range(pi + 1, len(opts)):
                f1, b1, _, k1 = opts[pj]
                db = b1 - b0
                if 0 < db <= slack:
                    dk = k0 - k1
                    if dk > 1e-15:
                        roi = dk / float(db)
                        if best_up is None or roi > best_up[0]:
                            best_up = (roi, n, pj, f1, db, dk)
        if best_up is None:
            break
        _, n, pj, f1, db, dk = best_up
        pos_map[n] = pj
        alloc[n] = f1
        tot_b += db
        cur_kl -= dk

    # Bounded 1-up / 1-down exact-byte local swap refinement
    for _ in range(100):
        slack = int(target_bytes) - tot_b
        ups = []
        downs = []
        for n, opts in opts_by_name.items():
            pi = pos_map[n]
            _, b0, _, k0 = opts[pi]
            if pi + 1 < len(opts):
                f1, b1, _, k1 = opts[pi + 1]
                ups.append((k0 - k1, b1 - b0, n, pi + 1, f1))
            if pi > 0:
                f_1, b_1, _, k_1 = opts[pi - 1]
                downs.append((k_1 - k0, b0 - b_1, n, pi - 1, f_1))
        ups.sort(key=lambda x: -x[0] / max(1.0, float(x[1])))
        downs.sort(key=lambda x: x[0] / max(1.0, float(x[1])))
        best_sw = None
        for dk_u, db_u, nu, pu, fu in ups[:40]:
            for dk_d, db_d, nd, pd, fd in downs[:40]:
                if nu == nd:
                    continue
                ndb = db_u - db_d
                ndk = dk_u - dk_d
                if ndb <= slack and ndk > 1e-12:
                    if best_sw is None or ndk > best_sw[0]:
                        best_sw = (ndk, ndb, nu, pu, fu, nd, pd, fd)
        if best_sw is None:
            break
        ndk, ndb, nu, pu, fu, nd, pd, fd = best_sw
        pos_map[nu] = pu; alloc[nu] = fu
        pos_map[nd] = pd; alloc[nd] = fd
        tot_b += ndb
        cur_kl -= ndk

    return alloc, tot_b, max(0.0, cur_kl)


def update_clg_multipliers(
    cur_mults: dict[str, float],
    alloc: dict[str, str],
    base_tensors: dict[str, dict],
    live_grad_attr: dict[str, float],
    *,
    eta: float = 0.60,
    gamma: float = 0.65,
    min_mult: float = 0.25,
    max_mult: float = 4.50,
    min_pred: float = 2e-5,
    fmt_mults: dict[tuple[str, str], float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Closed-Loop Live-Gradient (`CLG-MCKP`) sensitivity calibration (model-agnostic).
    Given exact live quantized Integrated-Gradient attribution on train-only data:
        c_t = 0.5 * <dKL(P_BF16 || Q_draft) / dW_t, W_q(alloc[t]) - W_fp>
    compares `c_t` against the Stage-0 additive prediction `base_tensors[t]["dkl"][alloc[t]]`.
    Since `sum_t c_t ~= KL(P_BF16 || Q_draft)` includes ALL off-diagonal channel correlations
    and cross-layer error compounding, tensors whose live contribution exceeds their clean-BF16
    diagonal prediction get boosted (`m > 1`), while tensors whose error cancels or is absorbed
    by downstream norms/layers get damped (`m < 1`).
    """
    pos_ratios: list[float] = []
    raw_ratios: dict[str, float] = {}
    sum_ig = 0.0
    sum_pred = 0.0
    for n, entry in base_tensors.items():
        if n not in live_grad_attr or n not in alloc:
            continue
        fmt = alloc[n]
        pred = float(entry["dkl"].get(fmt, 0.0))
        ig = float(live_grad_attr[n])
        sum_ig += ig
        sum_pred += pred
        if pred < min_pred:
            continue
        r = ig / pred
        raw_ratios[n] = r
        if r > 0.0:
            pos_ratios.append(r)

    if not pos_ratios:
        return dict(cur_mults), {"sum_ig": sum_ig, "sum_pred": sum_pred, "med_ratio": 1.0, "n_cal": 0}

    pos_ratios.sort()
    med_r = max(1e-6, pos_ratios[len(pos_ratios) // 2])
    new_mults = dict(cur_mults)
    for n, r in raw_ratios.items():
        old_m = float(cur_mults.get(n, 1.0))
        if r <= 0.0:
            # Soft conservative damping on negative/canceling IG (avoids 4x thrashing!)
            target_m = max(float(min_mult), old_m * 0.72)
        else:
            target_m = max(float(min_mult), min(float(max_mult), (r / med_r) ** float(gamma)))
        # Damped geometric update in log-multiplier space for smooth fixed-point convergence
        new_mults[n] = float((old_m ** (1.0 - eta)) * (target_m ** eta))
        if fmt_mults is not None and r > 0.0:
            # Per-(tensor, format) residual captures nonlinear low-bit cliffs (e.g. attn_q at IQ1_M)
            key = (n, alloc[n])
            rel_err = (r / med_r) / max(new_mults[n], 1e-4)
            old_fm = float(fmt_mults.get(key, 1.0))
            tgt_fm = max(0.50, min(2.50, rel_err ** (0.45 * float(gamma))))
            fmt_mults[key] = float((old_fm ** (1.0 - 0.5 * eta)) * (tgt_fm ** (0.5 * eta)))

    # Normalize geometric mean of calibrated multipliers to 1.0 so uncalibrated tiny/lossless
    # tensors stay on the exact same KL scale!
    if raw_ratios:
        log_mean = sum(math.log(max(new_mults[n], 1e-6)) for n in raw_ratios) / float(len(raw_ratios))
        scale = math.exp(-log_mean)
        for n in raw_ratios:
            new_mults[n] = max(float(min_mult), min(float(max_mult), new_mults[n] * scale))

    stats = {
        "sum_ig": round(sum_ig, 5),
        "sum_pred": round(sum_pred, 5),
        "med_ratio": round(med_r, 4),
        "n_cal": len(raw_ratios),
    }
    return new_mults, stats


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
def proximal_iq1_delta_flips(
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
    2-fold consensus discrete neg_delta (+0.125 <-> -0.125) bit flips for stock IQ1_S / IQ1_M.
    Flipping neg_delta shifts every weight in the group by exact constant dW = (+-0.25) * d * (2*ls + 1).
    Zero extra GGUF bytes, 100% stock llama.cpp compatible!
    """
    R, n_sb, bb = raw_u8.shape
    if fmt == "IQ1_S" and bb == 50:
        d = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)
        qh = raw_u8[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ls = ((qh >> 12) & 7).float()
        neg = ((qh >> 15) & 1).bool()
        dl = d * (2.0 * ls + 1.0)  # [R, n_sb, 8]
        # Flipping neg=0 (+0.125->-0.125): dW = -0.25*dl; neg=1 (-0.125->+0.125): dW = +0.25*dl
        dW = torch.where(neg, 0.25 * dl, -0.25 * dl)
        ga_sum = ga.float().reshape(R, n_sb, 8, 32).sum(dim=-1)
        gb_sum = gb.float().reshape(R, n_sb, 8, 32).sum(dim=-1)
        g_a, g_b = ga_sum * dW, gb_sum * dW
        g_m = 0.5 * (g_a + g_b)
        g_dis = 0.5 * (g_a - g_b).abs()
        dW2 = (32.0 * dW.square()).clamp_min(1e-18)
        g_rms = g_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu = mu_scale * (g_rms / dW2.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12))
        gain = -g_m - g_dis - 0.5 * mu * dW2
        ok = (g_a < 0.0) & (g_b < 0.0) & torch.isfinite(gain) & (gain > min_rel_gain * g_rms)
        ok = _apply_top_frac_mask(ok, gain, max_frac)
        n_upd = int(ok.sum().item())
        if n_upd == 0:
            return raw_u8, 0
        out = raw_u8.clone().contiguous()
        qh_new = qh ^ (ok.to(torch.int32) << 15)
        out[..., 34:50] = qh_new.to(torch.int16).contiguous().view(torch.uint8).view(R, n_sb, 16)
        return out, n_upd
    if fmt == "IQ1_M" and bb == 56:
        sc = raw_u8[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        d_u16 = ((sc[..., 0] >> 12) & 0xF) | ((sc[..., 1] >> 8) & 0xF0) | ((sc[..., 2] >> 4) & 0xF00) | (sc[..., 3] & 0xF000)
        d = d_u16.to(torch.int16).contiguous().view(torch.float16).float().unsqueeze(-1)
        ls16, _ = unpack_subblock_scales_v19("IQ1_M", raw_u8)
        dl32 = (d * (2.0 * ls16.float() + 1.0)).repeat_interleave(2, dim=-1)  # [R, n_sb, 32]
        qhb = raw_u8[..., 32:48].to(torch.int32)
        neg_lo = (qhb & 0x08) != 0
        neg_hi = (qhb & 0x80) != 0
        neg = torch.stack([neg_lo, neg_hi], dim=-1).reshape(R, n_sb, 32)
        dW = torch.where(neg, 0.25 * dl32, -0.25 * dl32)
        ga_sum = ga.float().reshape(R, n_sb, 32, 8).sum(dim=-1)
        gb_sum = gb.float().reshape(R, n_sb, 32, 8).sum(dim=-1)
        g_a, g_b = ga_sum * dW, gb_sum * dW
        g_m = 0.5 * (g_a + g_b)
        g_dis = 0.5 * (g_a - g_b).abs()
        dW2 = (8.0 * dW.square()).clamp_min(1e-18)
        g_rms = g_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu = mu_scale * (g_rms / dW2.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12))
        gain = -g_m - g_dis - 0.5 * mu * dW2
        ok = (g_a < 0.0) & (g_b < 0.0) & torch.isfinite(gain) & (gain > min_rel_gain * g_rms)
        ok = _apply_top_frac_mask(ok, gain, max_frac)
        n_upd = int(ok.sum().item())
        if n_upd == 0:
            return raw_u8, 0
        out = raw_u8.clone().contiguous()
        ok2 = ok.reshape(R, n_sb, 16, 2).to(torch.int32)
        qhb_new = qhb ^ (ok2[..., 0] << 3) ^ (ok2[..., 1] << 7)
        out[..., 32:48] = qhb_new.to(torch.uint8)
        return out, n_upd
    return raw_u8, 0


@torch.no_grad()
def proximal_subblock_updates_any(
    fmt: str,
    raw_u8: torch.Tensor,
    w_q_cur: torch.Tensor,
    ga: torch.Tensor,
    gb: torch.Tensor,
    *,
    mu_scale: float = 3.0,
    min_rel_gain: float = 1e-2,
    max_frac: float | None = 0.02,
) -> tuple[torch.Tensor, int]:
    """2-fold consensus proximal integer sub-block scale step across all 13 QK_K=256 formats."""
    if fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
        return proximal_subblock_updates_k(fmt, raw_u8, ga, gb, mu_scale=mu_scale, min_rel_gain=min_rel_gain, max_frac=max_frac)
    if fmt == "Q2_K":
        if int(raw_u8.shape[-1]) != 84:
            return raw_u8, 0
        R, n_sb, _ = raw_u8.shape
        sc_i, m_i = unpack_subblock_scales_v19("Q2_K", raw_u8)
        sc, m = sc_i.float(), m_i.float()
        d = raw_u8[..., 80:82].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)
        dmin = raw_u8[..., 82:84].contiguous().view(torch.float16).squeeze(-1).float().unsqueeze(-1)
        ga_b = ga.float().reshape(R, n_sb, 16, 16)
        gb_b = gb.float().reshape(R, n_sb, 16, 16)
        wq_b = w_q_cur.float().reshape(R, n_sb, 16, 16)
        # Extract positive component w_pos = w_q + dmin*m -> dW/d(sc) = w_pos / sc (when sc > 0)
        w_pos = wq_b + (dmin * m).unsqueeze(-1)
        valid_sc = sc > 0.5
        dW_sc = torch.where(valid_sc.unsqueeze(-1), w_pos / sc.clamp_min(1.0).unsqueeze(-1), torch.zeros_like(w_pos))
        gsc_a = (ga_b * dW_sc).sum(dim=-1)
        gsc_b = (gb_b * dW_sc).sum(dim=-1)
        gsc_m = 0.5 * (gsc_a + gsc_b)
        gsc_dis = 0.5 * (gsc_a - gsc_b).abs()
        dsc = (sc - torch.sign(gsc_m)).clamp(0.0, 15.0) - sc
        dW2_sc = dW_sc.square().sum(dim=-1).clamp_min(1e-18)
        gsc_rms = gsc_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu_sc = mu_scale * (gsc_rms / dW2_sc.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12))
        gain_sc = -gsc_m * dsc - gsc_dis * dsc.abs() - 0.5 * mu_sc * dsc.square() * dW2_sc
        ok_sc = valid_sc & (dsc != 0) & (gsc_a * dsc < 0.0) & (gsc_b * dsc < 0.0) & torch.isfinite(gain_sc) & (gain_sc > min_rel_gain * gsc_rms)
        ok_sc = _apply_top_frac_mask(ok_sc, gain_sc, max_frac)
        gm_a = -(ga_b.sum(dim=-1) * dmin)
        gm_b = -(gb_b.sum(dim=-1) * dmin)
        gm_m = 0.5 * (gm_a + gm_b)
        gm_dis = 0.5 * (gm_a - gm_b).abs()
        dm = (m - torch.sign(gm_m)).clamp(0.0, 15.0) - m
        dW2_m = (16.0 * dmin.square()).expand_as(m).clamp_min(1e-18)
        gm_rms = gm_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        mu_m = mu_scale * (gm_rms / dW2_m.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12))
        gain_m = -gm_m * dm - gm_dis * dm.abs() - 0.5 * mu_m * dm.square() * dW2_m
        ok_m = (dm != 0) & (gm_a * dm < 0.0) & (gm_b * dm < 0.0) & torch.isfinite(gain_m) & (gain_m > min_rel_gain * gm_rms)
        ok_m = _apply_top_frac_mask(ok_m, gain_m, max_frac)
        n_upd = int(ok_sc.sum().item()) + int(ok_m.sum().item())
        if n_upd == 0:
            return raw_u8, 0
        sc_new = torch.where(ok_sc, sc + dsc, sc).round().to(torch.int32)
        m_new = torch.where(ok_m, m + dm, m).round().to(torch.int32)
        return pack_subblock_scales_v19("Q2_K", raw_u8, sc_new, m_new, inplace=False), n_upd

    spec = SUBBLOCK_SCALE_SPECS_V19.get(fmt)
    if spec is None or bool(spec.get("has_m", False)):
        return raw_u8, 0
    if int(raw_u8.shape[-1]) != int(spec["blk_bytes"]):
        return raw_u8, 0
    unpacked = unpack_subblock_scales_v19(fmt, raw_u8)
    if unpacked is None:
        return raw_u8, 0
    ls_i, _ = unpacked
    R, n_sb, _ = raw_u8.shape
    n_sub = int(spec["n_sub"])
    qk_sub = int(spec["qk_sub"])
    lo_b = float(spec["lo"])
    hi_b = float(spec["hi"])
    offset = float(spec["offset"])
    slope = float(spec["slope"])
    ls = ls_i.float()
    eff = slope * ls + offset
    valid = eff.abs() > 1e-6
    ratio = torch.where(valid, slope / torch.where(valid, eff, torch.ones_like(eff)), torch.zeros_like(eff))
    wq_b = w_q_cur.float().reshape(R, n_sb, n_sub, qk_sub)
    ga_b = ga.float().reshape(R, n_sb, n_sub, qk_sub)
    gb_b = gb.float().reshape(R, n_sb, n_sub, qk_sub)
    dW_unit = wq_b * ratio.unsqueeze(-1)
    g_a = (ga_b * dW_unit).sum(dim=-1)
    g_b = (gb_b * dW_unit).sum(dim=-1)
    g_m = 0.5 * (g_a + g_b)
    g_dis = 0.5 * (g_a - g_b).abs()
    step = -torch.sign(g_m)
    ls_cand = (ls + step).clamp(lo_b, hi_b)
    dls = ls_cand - ls
    dW2 = dW_unit.square().sum(dim=-1).clamp_min(1e-18)
    g_rms = g_m.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    dW_rms = dW2.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    mu = mu_scale * (g_rms / dW_rms)
    gain = -g_m * dls - g_dis * dls.abs() - 0.5 * mu * dls.square() * dW2
    ok = valid & (dls != 0) & (g_a * dls < 0.0) & (g_b * dls < 0.0) & torch.isfinite(gain) & (gain > min_rel_gain * g_rms)
    ok = _apply_top_frac_mask(ok, gain, max_frac)
    n_upd = int(ok.sum().item())
    if n_upd == 0:
        return raw_u8, 0
    ls_new = torch.where(ok, ls_cand, ls).round().to(torch.int32)
    out = pack_subblock_scales_v19(fmt, raw_u8, ls_new, None, inplace=False)
    return out, n_upd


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
# 8. Diverse Public Calibration (Agentic Tool-Calls + JSON + Non-Thinking + 10-Lang)
# ===========================================================================
def _render_ud35_chat(tokenizer, messages: list[dict], tools: list | None = None) -> str:
    """Format multi-turn messages (+ optional tool schemas) via the target model's native chat template,
    falling back gracefully to clean structured text if the tokenizer lacks a chat/tools template."""
    norm_msgs: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "user").lower()
        if role == "human":
            role = "user"
        elif role in ("gpt", "model"):
            role = "assistant"
        elif role == "tool_response":
            role = "tool"
        content = m.get("content")
        if content is None:
            content = m.get("value") or ""
        entry: dict = {"role": role, "content": str(content)}
        if m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            entry["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            entry["name"] = m["name"]
        norm_msgs.append(entry)
    if not norm_msgs:
        return ""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        if tools:
            try:
                return str(tokenizer.apply_chat_template(norm_msgs, tools=tools, tokenize=False, add_generation_prompt=False))
            except Exception:
                pass
        try:
            simple_msgs = [{"role": m["role"] if m["role"] in ("system", "user", "assistant") else "user", "content": m["content"] + (f"\n<tool_call>{m['tool_calls']}</tool_call>" if m.get("tool_calls") else "")} for m in norm_msgs]
            return str(tokenizer.apply_chat_template(simple_msgs, tokenize=False, add_generation_prompt=False))
        except Exception:
            pass
    parts = []
    if tools:
        parts.append(f"<tools>\n{tools}\n</tools>")
    for m in norm_msgs:
        tc = f"\n<tool_call>{m['tool_calls']}</tool_call>" if m.get("tool_calls") else ""
        parts.append(f"{m['role'].upper()}:\n{m['content']}{tc}")
    return "\n\n".join(parts)


def stream_diverse_calib_chunks(
    tokenizer,
    seq_len: int = 512,
    n_tool: int = 32,
    n_multi: int = 32,
    n_chat_direct: int = 16,
) -> torch.Tensor | None:
    """
    UD3.5-grade leak-free (`split="train"` only) public calibration diversity slice:
      1. Multi-turn Agentic Coding & Tool-Calling (`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`
         + `aimar00/OpenFrontier-10K` Opus/Fable/Neon traces + `NousResearch/hermes-function-calling-v1`)
      2. Strict Structured JSON Schema adherence (`NousResearch/hermes-function-calling-v1` `json_mode_singleturn`)
      3. Multi-turn Non-Thinking direct instruction chat (`HuggingFaceH4/no_robots` `train`)
         so GSQ / Stage 2 KL never drifts reasoning length or `preserve_thinking=False` behavior
      4. 10-Language Multilingual Wikipedia (`de, fr, es, ja, zh, ko, ru, ar, pt, hi`)
    Formatted through the target tokenizer's native `apply_chat_template` when available!
    Returns [N, seq_len] int64 tensor, or None if datasets are unreachable.
    """
    from concurrent.futures import ThreadPoolExecutor
    from datasets import load_dataset

    def _collect_from(repo: str, cfg: str | None, sp: str, text_fn, want: int, max_scan: int = 600) -> list[list[int]]:
        out: list[list[int]] = []
        try:
            ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
            scanned = 0
            for row in ds:
                scanned += 1
                if scanned > max_scan:
                    break
                txt = text_fn(row)
                if not txt or len(txt) < max(128, seq_len):
                    continue
                ids = tokenizer.encode(txt, add_special_tokens=True)
                if len(ids) < seq_len:
                    continue
                out.append(ids[:seq_len])
                if len(out) >= want:
                    break
        except Exception:
            pass
        return out

    jobs: list[tuple[str, str | None, str, object, int]] = []
    if n_tool > 0:
        n_agent = max(4, n_tool // 3)
        n_front = max(4, n_tool // 4)
        n_json = max(4, n_tool // 4)
        n_func = max(4, n_tool - n_agent - n_front - n_json)
        jobs.extend([
            (
                "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x",
                None,
                "train",
                lambda r: _render_ud35_chat(tokenizer, (r.get("messages") or [])[:12], tools=r.get("tools")),
                n_agent,
            ),
            (
                "aimar00/OpenFrontier-10K",
                None,
                "train",
                lambda r: _render_ud35_chat(
                    tokenizer,
                    r.get("messages")
                    or [
                        {"role": "user", "content": str(r.get("prompt") or "")},
                        {
                            "role": "assistant",
                            "content": (
                                f"<think>\n{r.get('reasoning')}\n</think>\n{r.get('solution') or ''}"
                                if r.get("reasoning")
                                else str(r.get("solution") or "")
                            ),
                        },
                    ],
                ),
                n_front,
            ),
            (
                "NousResearch/hermes-function-calling-v1",
                "json_mode_singleturn",
                "train",
                lambda r: _render_ud35_chat(tokenizer, r.get("conversations") or []),
                n_json,
            ),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                lambda r: _render_ud35_chat(tokenizer, r.get("conversations") or []),
                n_func,
            ),
        ])

    if n_chat_direct > 0:
        jobs.append((
            "HuggingFaceH4/no_robots",
            None,
            "train",
            lambda r: _render_ud35_chat(tokenizer, (r.get("messages") or [])[:8]),
            n_chat_direct,
        ))

    if n_multi > 0:
        langs = ("de", "fr", "es", "ja", "zh", "ko", "ru", "ar", "pt", "hi")
        per_lang = max(2, (n_multi + len(langs) - 1) // len(langs))
        for lang in langs:
            jobs.append(("wikimedia/wikipedia", f"20231101.{lang}", "train", lambda r: r.get("text") or "", per_lang))

    if not jobs:
        return None
    # Parallel HF Hub parquet fetches (capped at 4 workers to avoid Hub throttling, deterministic slot order!)
    seqs: list[list[int]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:
        futs = [ex.submit(_collect_from, repo, cfg, sp, fn, want) for repo, cfg, sp, fn, want in jobs]
        for fut in futs:
            seqs.extend(fut.result())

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


# ===========================================================================
# 9. V18/V19 Nonlinear Block-Wise Reconstruction (BRECQ-S1) &
#    All-Format STE Sub-Block Scale Optimization (FiskQ V19)
#    Proving-ground verified on Qwen3-1.7B IQ2_XS (100% blind OOD KL, strict 3-way split):
#      - V18 (2-Layer BRECQ-S1 MSE + 256-seq S2): -11.17% S1 / -2.60% S2 vs V17
#      - V19A (Anti-Sink RMS-Norm + Best-Step)  : -3.03% S2 vs V17 (-0.44% vs V18)
#      - V19C (+ STE 16x4-bit Sub-Block Scales) : -7.65% S2 vs V17 (-5.18% vs V18, -8.93% WT2 OOD!)
#    100% stock llama.cpp GGUF, 0 extra bytes, 0 extra runtime ops!
# ===========================================================================
SB_SCALE_LAYOUT_V18: dict[str, tuple[int, int | None, int]] = {
    # fmt: (off_d_bytes, off_dm_bytes_or_None, block_qk); -1 = IQ1_M packed FP16 d in scales[0:8]
    "IQ1_S":   (0,   None, QK_K),
    "IQ1_S":   (0,   None, QK_K),
    "IQ1_M":   (-1,  None, QK_K),
    "IQ2_XXS": (0,   None, QK_K),
    "IQ2_XS":  (0,   None, QK_K),
    "IQ2_S":   (0,   None, QK_K),
    "IQ3_XXS": (0,   None, QK_K),
    "IQ3_S":   (0,   None, QK_K),
    "IQ4_XS":  (0,   None, QK_K),
    "Q2_K":    (80,  82,   QK_K),
    "Q3_K":    (108, None, QK_K),
    "Q4_K":    (0,   2,    QK_K),
    "Q5_K":    (0,   2,    QK_K),
    "Q6_K":    (208, None, QK_K),
    "Q8_0":    (0,   None, QK32),
    "IQ4_NL":  (0,   None, QK32),
    "Q5_0":    (0,   None, QK32),
}

# Bit-exact stock GGML sub-block integer scale specs across all 12 QK_K=256 formats (incl. IQ1_M).
# Each entry maps fmt -> dict(blk_bytes, n_sub, qk_sub, has_m, lo, hi, offset, slope, lr).
SUBBLOCK_SCALE_SPECS_V19: dict[str, dict[str, Any]] = {
    "IQ1_S":   {"blk_bytes": 50,  "n_sub": 8,  "qk_sub": 32, "has_m": False, "lo": 0.0,    "hi": 7.0,   "offset": 1.0, "slope": 2.0, "lr": 0.03},
    "IQ1_M":   {"blk_bytes": 56,  "n_sub": 16, "qk_sub": 16, "has_m": False, "lo": 0.0,    "hi": 7.0,   "offset": 1.0, "slope": 2.0, "lr": 0.03},
    "IQ2_XXS": {"blk_bytes": 66,  "n_sub": 8,  "qk_sub": 32, "has_m": False, "lo": 0.0,    "hi": 15.0,  "offset": 0.5, "slope": 1.0, "lr": 0.04},
    "IQ2_XS":  {"blk_bytes": 74,  "n_sub": 16, "qk_sub": 16, "has_m": False, "lo": 0.0,    "hi": 15.0,  "offset": 0.5, "slope": 1.0, "lr": 0.04},
    "IQ2_S":   {"blk_bytes": 82,  "n_sub": 16, "qk_sub": 16, "has_m": False, "lo": 0.0,    "hi": 15.0,  "offset": 0.5, "slope": 1.0, "lr": 0.04},
    "IQ3_XXS": {"blk_bytes": 98,  "n_sub": 8,  "qk_sub": 32, "has_m": False, "lo": 0.0,    "hi": 15.0,  "offset": 0.5, "slope": 1.0, "lr": 0.04},
    "IQ3_S":   {"blk_bytes": 110, "n_sub": 8,  "qk_sub": 32, "has_m": False, "lo": 0.0,    "hi": 15.0,  "offset": 1.0, "slope": 2.0, "lr": 0.04},
    "IQ4_XS":  {"blk_bytes": 136, "n_sub": 8,  "qk_sub": 32, "has_m": False, "lo": -32.0,  "hi": 31.0,  "offset": 0.0, "slope": 1.0, "lr": 0.05},
    "Q2_K":    {"blk_bytes": 84,  "n_sub": 16, "qk_sub": 16, "has_m": True,  "lo": 0.0,    "hi": 15.0,  "offset": 0.0, "slope": 1.0, "lr": 0.04},
    "Q3_K":    {"blk_bytes": 110, "n_sub": 16, "qk_sub": 16, "has_m": False, "lo": -32.0,  "hi": 31.0,  "offset": 0.0, "slope": 1.0, "lr": 0.05},
    "Q4_K":    {"blk_bytes": 144, "n_sub": 8,  "qk_sub": 32, "has_m": True,  "lo": 0.0,    "hi": 63.0,  "offset": 0.0, "slope": 1.0, "lr": 0.06},
    "Q5_K":    {"blk_bytes": 176, "n_sub": 8,  "qk_sub": 32, "has_m": True,  "lo": 0.0,    "hi": 63.0,  "offset": 0.0, "slope": 1.0, "lr": 0.06},
    "Q6_K":    {"blk_bytes": 210, "n_sub": 16, "qk_sub": 16, "has_m": False, "lo": -128.0, "hi": 127.0, "offset": 0.0, "slope": 1.0, "lr": 0.08},
}


@torch.no_grad()
def unpack_subblock_scales_v19(fmt: str, raw_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """
    Bit-exact extraction of stock GGML integer sub-block scales (and optional mins `m`)
    across all 11 QK_K=256 formats. Returns `(ls_int32, ms_int32_or_None)` of shape
    `(*raw_u8.shape[:-1], n_sub)` on `raw_u8.device`, or `None` if unsupported / non-stock block size.
    """
    spec = SUBBLOCK_SCALE_SPECS_V19.get(fmt)
    if spec is None or int(raw_u8.shape[-1]) != int(spec["blk_bytes"]):
        return None
    lead = raw_u8.shape[:-1]
    if fmt == "IQ1_S":
        qh = raw_u8[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return ((qh >> 12) & 7).contiguous(), None
    if fmt == "IQ1_M":
        # 4 x uint16 words at bytes [48:56]; low 12 bits hold 4 x 3-bit scales (top 4 bits hold FP16 d)
        sc = raw_u8[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ls_list = []
        for w in range(4):
            sw = sc[..., w]
            ls_list.extend([(sw >> 0) & 7, (sw >> 3) & 7, (sw >> 6) & 7, (sw >> 9) & 7])
        return torch.stack(ls_list, dim=-1).contiguous(), None
    if fmt == "IQ2_XXS":
        # 8 x 8B groups at bytes [2..65]; top 4 bits of byte (2 + ib*8 + 7) = byte (9 + ib*8)
        ls = (raw_u8[..., 9:66:8].to(torch.int32) >> 4) & 0xF
        return ls.contiguous(), None
    if fmt == "IQ2_XS":
        scb = raw_u8[..., 66:74].to(torch.int32)
        ls = torch.stack([scb & 0xF, (scb >> 4) & 0xF], dim=-1).reshape(*lead, 16)
        return ls.contiguous(), None
    if fmt == "IQ2_S":
        scb = raw_u8[..., 74:82].to(torch.int32)
        ls = torch.stack([scb & 0xF, (scb >> 4) & 0xF], dim=-1).reshape(*lead, 16)
        return ls.contiguous(), None
    if fmt == "IQ3_XXS":
        # 8 x uint32 aux at bytes [66..97]; top 4 bits of byte (66 + ib*4 + 3) = byte (69 + ib*4)
        ls = (raw_u8[..., 69:98:4].to(torch.int32) >> 4) & 0xF
        return ls.contiguous(), None
    if fmt == "IQ3_S":
        scb = raw_u8[..., 106:110].to(torch.int32)
        ls = torch.stack([scb & 0xF, (scb >> 4) & 0xF], dim=-1).reshape(*lead, 8)
        return ls.contiguous(), None
    if fmt == "IQ4_XS":
        sh = raw_u8[..., 2:4].contiguous().view(torch.uint16).to(torch.int32).squeeze(-1)
        slb = raw_u8[..., 4:8].to(torch.int32)
        sl = torch.stack([slb & 0xF, (slb >> 4) & 0xF], dim=-1).reshape(*lead, 8)
        shifts = torch.arange(0, 16, 2, device=raw_u8.device, dtype=torch.int32)
        hi = (sh.unsqueeze(-1) >> shifts) & 3
        ls = (sl | (hi << 4)) - 32
        return ls.contiguous(), None
    if fmt == "Q2_K":
        scb = raw_u8[..., 0:16].to(torch.int32)
        return (scb & 0xF).contiguous(), ((scb >> 4) & 0xF).contiguous()
    if fmt == "Q3_K":
        s = raw_u8[..., 96:108].to(torch.int32)
        lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
        hb = s[..., 8:12]
        hi = torch.cat([hb & 3, (hb >> 2) & 3, (hb >> 4) & 3, (hb >> 6) & 3], dim=-1)
        ls = (lo | (hi << 4)) - 32
        return ls.contiguous(), None
    if fmt in ("Q4_K", "Q5_K"):
        s = raw_u8[..., 4:16].to(torch.int32)
        sc_lo = s[..., 0:4] & 63
        m_lo = s[..., 4:8] & 63
        sc_hi = (s[..., 8:12] & 0xF) | ((s[..., 0:4] >> 6) << 4)
        m_hi = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
        sc = torch.cat([sc_lo, sc_hi], dim=-1)
        m = torch.cat([m_lo, m_hi], dim=-1)
        return sc.contiguous(), m.contiguous()
    if fmt == "Q6_K":
        ls = raw_u8[..., 192:208].contiguous().view(torch.int8).to(torch.int32)
        return ls.contiguous(), None
    return None


@torch.no_grad()
def pack_subblock_scales_v19(
    fmt: str,
    raw_u8: torch.Tensor,
    ls: torch.Tensor,
    ms: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Bit-exact inverse of `unpack_subblock_scales_v19` across all 11 QK_K=256 formats."""
    spec = SUBBLOCK_SCALE_SPECS_V19.get(fmt)
    if spec is None or int(raw_u8.shape[-1]) != int(spec["blk_bytes"]):
        return raw_u8
    out = raw_u8 if inplace else raw_u8.clone().contiguous()
    dev = out.device
    lo_b, hi_b = int(spec["lo"]), int(spec["hi"])
    li = ls.to(device=dev, dtype=torch.int32).clamp(lo_b, hi_b)

    if fmt == "IQ1_S":
        qh = out[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        qh_new = (qh & ~(7 << 12)) | ((li & 7) << 12)
        out[..., 34:50] = qh_new.to(torch.int16).contiguous().view(torch.uint8).view(*out.shape[:-1], 16)
        return out
    if fmt == "IQ1_M":
        sc_top = out[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xF000
        lv = li.view(*out.shape[:-1], 4, 4) & 7
        sc_lo = lv[..., 0] | (lv[..., 1] << 3) | (lv[..., 2] << 6) | (lv[..., 3] << 9)
        out[..., 48:56] = (sc_top | sc_lo).to(torch.int16).contiguous().view(torch.uint8).view(*out.shape[:-1], 8)
        return out
    if fmt == "IQ2_XXS":
        prev = out[..., 9:66:8].to(torch.int32)
        out[..., 9:66:8] = ((prev & 0x0F) | ((li & 0xF) << 4)).to(torch.uint8)
        return out
    if fmt == "IQ2_XS":
        lv = li.view(*out.shape[:-1], 8, 2)
        out[..., 66:74] = (lv[..., 0] | (lv[..., 1] << 4)).to(torch.uint8)
        return out
    if fmt == "IQ2_S":
        lv = li.view(*out.shape[:-1], 8, 2)
        out[..., 74:82] = (lv[..., 0] | (lv[..., 1] << 4)).to(torch.uint8)
        return out
    if fmt == "IQ3_XXS":
        prev = out[..., 69:98:4].to(torch.int32)
        out[..., 69:98:4] = ((prev & 0x0F) | ((li & 0xF) << 4)).to(torch.uint8)
        return out
    if fmt == "IQ3_S":
        lv = li.view(*out.shape[:-1], 4, 2)
        out[..., 106:110] = (lv[..., 0] | (lv[..., 1] << 4)).to(torch.uint8)
        return out
    if fmt == "IQ4_XS":
        u = (li + 32).clamp(0, 63)
        sl = (u & 0xF).view(*out.shape[:-1], 4, 2)
        out[..., 4:8] = (sl[..., 0] | (sl[..., 1] << 4)).to(torch.uint8)
        shifts = torch.arange(0, 16, 2, device=dev, dtype=torch.int32)
        sh = (((u >> 4) & 3) << shifts).sum(dim=-1).to(torch.uint16)
        out[..., 2:4] = sh.unsqueeze(-1).contiguous().view(torch.uint8)
        return out
    if fmt == "Q2_K":
        mi = (ms.to(device=dev, dtype=torch.int32).clamp(0, 15) if ms is not None else ((out[..., 0:16].to(torch.int32) >> 4) & 0xF))
        out[..., 0:16] = ((li & 0xF) | ((mi & 0xF) << 4)).to(torch.uint8)
        return out
    if fmt == "Q3_K":
        return _pack_q3k_scales_6bit(out, li, inplace=True)
    if fmt in ("Q4_K", "Q5_K"):
        if ms is None:
            _, ms_cur = unpack_subblock_scales_v19(fmt, out)
            mi = ms_cur
        else:
            mi = ms.to(device=dev, dtype=torch.int32).clamp(0, 63)
        return _pack_k_scales_6bit(out, li, mi, inplace=True)
    if fmt == "Q6_K":
        out[..., 192:208] = li.to(torch.int8).contiguous().view(torch.uint8)
        return out
    return out


class SubblockSTEState:
    """
    Memory-lean V19 Straight-Through Estimator (STE) container for stock GGML integer
    sub-block scales (`ls` and optional `ms`) across all 11 QK_K=256 formats.

    Stores ZERO duplicate weight tensors — only the tiny `(R, n_sb, n_sub)` continuous
    scale parameters + precomputed `inv_f0` ratios (optionally in CPU pinned memory
    for 30B+ models on 16 GB consumer GPUs so VRAM stays completely flat!).
    """

    def __init__(self, fmt: str, raw_cpu: torch.Tensor, param_device: torch.device | str = "cuda"):
        self.fmt = fmt
        spec = SUBBLOCK_SCALE_SPECS_V19.get(fmt)
        self.enabled = False
        self.has_m = False
        self.n_sub = 1
        self.qk_sub = QK_K
        self.lo = 0.0
        self.hi = 15.0
        self.offset = 0.0
        self.slope = 1.0
        self.default_lr = 0.04
        self.ls_cont: torch.nn.Parameter | None = None
        self.ms_cont: torch.nn.Parameter | None = None
        self.inv_f0: torch.Tensor | None = None
        self.inv_m0: torch.Tensor | None = None
        self.active_d: torch.Tensor | None = None
        self.active_m: torch.Tensor | None = None
        self.param_device = torch.device(param_device)

        if spec is None or int(raw_cpu.shape[-1]) != int(spec["blk_bytes"]):
            return
        unpacked = unpack_subblock_scales_v19(fmt, raw_cpu)
        if unpacked is None:
            return
        ls0_i, ms0_i = unpacked
        self.enabled = True
        self.has_m = bool(spec["has_m"])
        self.n_sub = int(spec["n_sub"])
        self.qk_sub = int(spec["qk_sub"])
        self.lo = float(spec["lo"])
        self.hi = float(spec["hi"])
        self.offset = float(spec["offset"])
        self.slope = float(spec["slope"])
        self.default_lr = float(spec["lr"])

        p_dev = self.param_device
        ls0 = ls0_i.to(device=p_dev, dtype=torch.float32)
        f0 = self.offset + self.slope * ls0
        self.active_d = (f0.abs() > 1e-6)
        safe_f0 = torch.where(self.active_d, f0, torch.ones_like(f0))
        self.inv_f0 = torch.where(self.active_d, 1.0 / safe_f0, torch.zeros_like(f0))
        self.ls_cont = torch.nn.Parameter(ls0.clone())

        if self.has_m and ms0_i is not None:
            ms0 = ms0_i.to(device=p_dev, dtype=torch.float32)
            self.active_m = (ms0.abs() > 1e-6)
            safe_m0 = torch.where(self.active_m, ms0, torch.ones_like(ms0))
            self.inv_m0 = torch.where(self.active_m, 1.0 / safe_m0, torch.zeros_like(ms0))
            self.ms_cont = torch.nn.Parameter(ms0.clone())

    def parameters(self) -> list[torch.nn.Parameter]:
        out: list[torch.nn.Parameter] = []
        if self.ls_cont is not None:
            out.append(self.ls_cont)
        if self.ms_cont is not None:
            out.append(self.ms_cont)
        return out

    def _ste_factor_ratio_d(
        self, r0: int, r1: int, device: torch.device, *, detached: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ls_c = (self.ls_cont.detach() if detached else self.ls_cont)[r0:r1].to(device=device, non_blocking=True)
        inv_c = self.inv_f0[r0:r1].to(device=device, non_blocking=True)
        act_c = self.active_d[r0:r1].to(device=device, non_blocking=True)
        # Clamp to [lo - 0.49, hi + 0.49] so round() stays strictly in [lo, hi] while boundary integers can still move inward!
        ls_cl = ls_c.clamp(self.lo - 0.49, self.hi + 0.49)
        ls_q = ls_cl.round().clamp(self.lo, self.hi)
        ls_ste = ls_q if detached else (ls_cl + (ls_q - ls_cl).detach())
        f_ste = self.offset + self.slope * ls_ste
        ratio = torch.where(act_c, f_ste * inv_c, torch.ones_like(f_ste))
        return ratio, inv_c, act_c

    def _ste_factor_ratio_m(
        self, r0: int, r1: int, device: torch.device, *, detached: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ms_c = (self.ms_cont.detach() if detached else self.ms_cont)[r0:r1].to(device=device, non_blocking=True)
        inv_c = self.inv_m0[r0:r1].to(device=device, non_blocking=True)
        act_c = self.active_m[r0:r1].to(device=device, non_blocking=True)
        ms_cl = ms_c.clamp(self.lo - 0.49, self.hi + 0.49)
        ms_q = ms_cl.round().clamp(self.lo, self.hi)
        ms_ste = ms_q if detached else (ms_cl + (ms_q - ms_cl).detach())
        ratio = torch.where(act_c, ms_ste * inv_c, torch.ones_like(ms_ste))
        return ratio, inv_c, act_c

    def apply_chunk(
        self,
        w_or_wp: torch.Tensor,
        wn: torch.Tensor | None,
        sd_chunk: torch.Tensor | None,
        sm_chunk: torch.Tensor | None,
        r0: int,
        r1: int,
        *,
        detached: bool = False,
        eng=None,
    ) -> torch.Tensor:
        """Apply combined super-block `(s_d, s_dm)` + STE sub-block `(ls, ms)` to unpacked BF16 chunk."""
        dev = w_or_wp.device
        nr = r1 - r0
        n_sb = w_or_wp.numel() // (nr * QK_K)
        rd, _, _ = self._ste_factor_ratio_d(r0, r1, dev, detached=detached)
        if sd_chunk is not None:
            sd_v = (sd_chunk.detach() if detached else sd_chunk).clamp(0.5, 2.0).view(nr, n_sb, 1)
            eff_d_3 = rd * sd_v
        else:
            eff_d_3 = rd
        want_m = bool(self.has_m and wn is not None and self.ms_cont is not None)
        eff_m_3 = None
        if want_m:
            rm, _, _ = self._ste_factor_ratio_m(r0, r1, dev, detached=detached)
            if sm_chunk is not None:
                sm_v = (sm_chunk.detach() if detached else sm_chunk).clamp(0.5, 2.0).view(nr, n_sb, 1)
                eff_m_3 = rm * sm_v
            else:
                eff_m_3 = rm
        if (
            detached
            and eng is not None
            and hasattr(eng, "base_kernels")
            and dev.type == "cuda"
            and w_or_wp.dtype == torch.bfloat16
            and self.n_sub in (8, 16)
            and (not want_m or wn.dtype == torch.bfloat16)
        ):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            return NVRTCGSQEngine.get(dev, eng).apply_subblock_ste_bf16(
                w_or_wp.view(nr, n_sb * QK_K), eff_d_3,
                (wn.view(nr, n_sb * QK_K) if want_m else None),
                eff_m_3,
            )
        wp4 = w_or_wp.view(nr, n_sb, self.n_sub, self.qk_sub).float()
        if want_m:
            wn4 = wn.view(nr, n_sb, self.n_sub, self.qk_sub).float()
            return (wp4 * eff_d_3.unsqueeze(-1) + wn4 * eff_m_3.unsqueeze(-1)).to(torch.bfloat16).view(nr, n_sb * QK_K)
        return (wp4 * eff_d_3.unsqueeze(-1)).to(torch.bfloat16).view(nr, n_sb * QK_K)

    @torch.no_grad()
    def accumulate_grads_chunk(
        self,
        dw_chunk: torch.Tensor,
        w_or_wp: torch.Tensor,
        wn: torch.Tensor | None,
        s_d: torch.Tensor | None,
        s_dm: torch.Tensor | None,
        r0: int,
        r1: int,
        g_sd_out: torch.Tensor | None = None,
        g_sm_out: torch.Tensor | None = None,
        eng=None,
    ) -> None:
        """
        Single-pass exact analytical gradient accumulation for BOTH super-block `(s_d, s_dm)`
        AND STE sub-block `(ls_cont, ms_cont)` from ONE unpacked weight chunk (zero extra unpack,
        zero autograd graph!). Works identically whether `ls_cont` lives on GPU or CPU!
        """
        dev = dw_chunk.device
        nr = r1 - r0
        n_sb = dw_chunk.numel() // (nr * QK_K)
        use_cu = (
            eng is not None
            and hasattr(eng, "scale_grad_bf16_sub")
            and dw_chunk.is_cuda
            and dw_chunk.dtype == torch.bfloat16
            and w_or_wp.dtype == torch.bfloat16
            and self.n_sub in (8, 16)
        )
        g_sub_m_pre = None
        if use_cu:
            want_m = bool(self.has_m and wn is not None and self.ms_cont is not None and wn.dtype == torch.bfloat16)
            g_sub_d, g_sub_m_pre = eng.scale_grad_bf16_sub(dw_chunk, w_or_wp, self.n_sub, base_b=(wn if want_m else None))
        else:
            dw4 = dw_chunk.view(nr, n_sb, self.n_sub, self.qk_sub).float()
            wp4 = w_or_wp.view(nr, n_sb, self.n_sub, self.qk_sub).float()
            g_sub_d = (dw4 * wp4).sum(dim=-1)

        rd, inv_d, act_d = self._ste_factor_ratio_d(r0, r1, dev, detached=True)
        sd_val = s_d.detach().reshape(-1, n_sb)[r0:r1].to(dev).clamp(0.5, 2.0) if s_d is not None else torch.ones((nr, n_sb), device=dev)
        if g_sd_out is not None:
            g_sd_out[r0:r1] = (g_sub_d * rd).sum(dim=-1)

        ls_c = self.ls_cont.detach()[r0:r1].to(dev)
        in_rng_d = act_d & (ls_c > self.lo - 0.49) & (ls_c < self.hi + 0.49)
        g_ls = g_sub_d * (sd_val.unsqueeze(-1) * (self.slope * inv_d)) * in_rng_d.float()
        if self.ls_cont.grad is None:
            self.ls_cont.grad = torch.zeros_like(self.ls_cont)
        self.ls_cont.grad[r0:r1].add_(g_ls.to(device=self.ls_cont.device))

        if self.has_m and wn is not None and self.ms_cont is not None:
            if g_sub_m_pre is not None:
                g_sub_m = g_sub_m_pre
            else:
                dw4 = dw_chunk.view(nr, n_sb, self.n_sub, self.qk_sub).float()
                wn4 = wn.view(nr, n_sb, self.n_sub, self.qk_sub).float()
                g_sub_m = (dw4 * wn4).sum(dim=-1)
            rm, inv_m, act_m = self._ste_factor_ratio_m(r0, r1, dev, detached=True)
            sm_val = s_dm.detach().reshape(-1, n_sb)[r0:r1].to(dev).clamp(0.5, 2.0) if s_dm is not None else torch.ones((nr, n_sb), device=dev)
            if g_sm_out is not None:
                g_sm_out[r0:r1] = (g_sub_m * rm).sum(dim=-1)
            ms_c = self.ms_cont.detach()[r0:r1].to(dev)
            in_rng_m = act_m & (ms_c > self.lo - 0.49) & (ms_c < self.hi + 0.49)
            g_ms = g_sub_m * (sm_val.unsqueeze(-1) * inv_m) * in_rng_m.float()
            if self.ms_cont.grad is None:
                self.ms_cont.grad = torch.zeros_like(self.ms_cont)
            self.ms_cont.grad[r0:r1].add_(g_ms.to(device=self.ms_cont.device))

    @torch.no_grad()
    def fold_into_raw(
        self,
        raw_u8: torch.Tensor,
        s_d: torch.Tensor | None = None,
        s_dm: torch.Tensor | None = None,
        *,
        ls_override: torch.Tensor | None = None,
        ms_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bit-exact pack of rounded `(ls, ms)` + FP16 super-block `(s_d, s_dm)` into stock GGML bytes."""
        out = raw_u8.clone().contiguous()
        if self.enabled and self.ls_cont is not None:
            ls_src = (ls_override if ls_override is not None else self.ls_cont.detach()).clamp(self.lo, self.hi).round().to(torch.int32)
            ls_orig, ms_orig = unpack_subblock_scales_v19(self.fmt, out)
            act_d = self.active_d.to(device=ls_src.device)
            ls_final = torch.where(act_d, ls_src, ls_orig.to(device=ls_src.device))
            ms_final = None
            if self.has_m and self.ms_cont is not None and ms_orig is not None:
                ms_src = (ms_override if ms_override is not None else self.ms_cont.detach()).clamp(self.lo, self.hi).round().to(torch.int32)
                act_m = self.active_m.to(device=ms_src.device)
                ms_final = torch.where(act_m, ms_src, ms_orig.to(device=ms_src.device))
            out = pack_subblock_scales_v19(self.fmt, out, ls_final, ms_final, inplace=True)
        if s_d is not None:
            out = fold_scales_into_raw_v18(
                out, self.fmt, s_d.detach().clamp(0.5, 2.0),
                (s_dm.detach().clamp(0.5, 2.0) if s_dm is not None else None),
            )
        return out


@torch.no_grad()
def fold_scales_into_raw_v18(
    raw_u8: torch.Tensor,
    fmt: str,
    s_d: torch.Tensor,
    s_dm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact FP16 super-block scale fold (s_d and optional s_dm) into stock GGML uint8 bytes."""
    spec = SB_SCALE_LAYOUT_V18.get(fmt)
    if spec is None:
        return raw_u8
    off_d, off_dm, _ = spec
    if fmt == "IQ1_M":
        out = raw_u8.clone().contiguous()
        sc = out[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        scale_u16 = (
            ((sc[..., 0] >> 12) & 0x000F)
            | ((sc[..., 1] >> 8) & 0x00F0)
            | ((sc[..., 2] >> 4) & 0x0F00)
            | (sc[..., 3] & 0xF000)
        )
        d_old = scale_u16.to(torch.int16).contiguous().view(torch.float16).float()
        sf = s_d.to(device=out.device, dtype=torch.float32).view_as(d_old)
        d_u16 = (d_old * sf).clamp(-65504.0, 65504.0).to(torch.float16).contiguous().view(torch.uint16).to(torch.int32)
        sc_lo = sc & 0x0FFF
        for w in range(4):
            sc_lo[..., w] = sc_lo[..., w] | (((d_u16 >> (4 * w)) & 0xF) << 12)
        out[..., 48:56] = sc_lo.to(torch.int16).contiguous().view(torch.uint8).view(*out.shape[:-1], 8)
        return out
    out = raw_u8.clone().contiguous()
    flat = out.view(-1, out.shape[-1])
    sf = s_d.to(device=out.device, dtype=torch.float32).reshape(-1)

    d_old = flat[:, off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
    d_new = (d_old * sf).clamp(-65504.0, 65504.0).to(torch.float16)
    flat[:, off_d : off_d + 2] = d_new.contiguous().view(torch.uint8).view(-1, 2)

    if off_dm is not None:
        sm = s_dm.to(device=out.device, dtype=torch.float32).reshape(-1) if s_dm is not None else sf
        dm_old = flat[:, off_dm : off_dm + 2].contiguous().view(torch.float16).squeeze(-1).float()
        dm_new = (dm_old * sm).clamp(-65504.0, 65504.0).to(torch.float16)
        flat[:, off_dm : off_dm + 2] = dm_new.contiguous().view(torch.uint8).view(-1, 2)
    return out


def _unpack_any_v18(eng, fmt: str, raw_dev: torch.Tensor, want_components: bool = False):
    """Unified fast GPU unpack helper across QK_K=256 and QK=32 formats."""
    if fmt == "Q8_0":
        import sm120_gguf_qwen4_formats as q4f
        w = q4f.unpack_q8_0(raw_dev).to(torch.bfloat16)
        return (w, None, None) if want_components else w
    if fmt in ("IQ4_NL", "Q5_0"):
        from fiskq.engine.nvrtc_qk32 import NVRTCQK32Engine
        sh_pt = (int(raw_dev.shape[0]), int(raw_dev.shape[1]) * QK32)
        w = NVRTCQK32Engine.get(raw_dev.device).unpack_bf16(fmt, raw_dev, sh_pt)
        return (w, None, None) if want_components else w
    if hasattr(eng, "unpack_scaled_bf16_any"):
        res = eng.unpack_scaled_bf16_any(fmt, raw_dev, want_components=want_components)
    else:
        res = eng.unpack_scaled_bf16_cuda(fmt, raw_dev, want_hf=True, want_components=want_components)
    if want_components:
        return res[0], res[1], res[2]
    return res[0]


def _brecq_block_loss_v19(yp: torch.Tensor, yt: torch.Tensor, loss_mode: str = "rel") -> torch.Tensor:
    """V19A anti-sink token-RMS-normalized relative MSE (or raw MSE when `loss_mode='mse'`)."""
    diff2 = (yp.float() - yt.float()).square()
    if loss_mode == "rel":
        denom = yt.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        return (diff2 / denom).mean()
    return diff2.mean()


class _BrecqSubblockSTEFn(torch.autograd.Function):
    """Chunked BF16-saved STE forward/backward for _BrecqWeightWrap (saves ~8 GB FP32 VRAM on 30B 2-layer BRECQ-S1!)."""

    @staticmethod
    def forward(ctx, w_base: torch.Tensor, wn: torch.Tensor | None, s_d: torch.Tensor, s_dm: torch.Tensor | None, sub_ste: SubblockSTEState, R: int, D: int, eng=None):
        w_2d = w_base.reshape(R, D)
        wn_2d = wn.reshape(R, D) if wn is not None else None
        out = torch.empty((R, D), device=w_base.device, dtype=torch.bfloat16)
        chunk = 4096
        for r0 in range(0, R, chunk):
            r1 = min(r0 + chunk, R)
            out[r0:r1] = sub_ste.apply_chunk(
                w_2d[r0:r1], (wn_2d[r0:r1] if wn_2d is not None else None),
                s_d[r0:r1], (s_dm[r0:r1] if s_dm is not None else None),
                r0, r1, detached=True, eng=eng,
            )
        ctx.save_for_backward(w_2d, (wn_2d if wn_2d is not None else torch.empty(0, device=w_base.device)), s_d, (s_dm if s_dm is not None else torch.empty(0, device=w_base.device)))
        ctx.has_wn = (wn_2d is not None and s_dm is not None)
        ctx.sub_ste = sub_ste
        ctx.R = R
        ctx.D = D
        ctx.eng = eng
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_2d, wn_2d, s_d, s_dm = ctx.saved_tensors
        has_wn = ctx.has_wn
        sub_ste = ctx.sub_ste
        R, D = ctx.R, ctx.D
        n_sb = D // QK_K
        g_2d = grad_out.reshape(R, D)
        g_sd = torch.empty((R, n_sb), device=s_d.device, dtype=torch.float32)
        g_sm = torch.empty((R, n_sb), device=s_dm.device, dtype=torch.float32) if has_wn else None
        chunk = 4096
        for r0 in range(0, R, chunk):
            r1 = min(r0 + chunk, R)
            sub_ste.accumulate_grads_chunk(
                g_2d[r0:r1], w_2d[r0:r1], (wn_2d[r0:r1] if has_wn else None),
                s_d, (s_dm if has_wn else None), r0, r1, g_sd, g_sm, eng=ctx.eng,
            )
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        if has_wn and g_sm is not None:
            g_sm.mul_((s_dm >= 0.5) & (s_dm <= 2.0))
        return None, None, g_sd, g_sm, None, None, None, None


class _BrecqWeightWrap:
    """Memory-lean V19 BF16 scale + STE sub-block wrapper for BRECQ-S1 nonlinear block reconstruction."""

    def __init__(self, eng, fmt: str, raw_cpu: torch.Tensor, device: torch.device, tune_subblock: bool = True):
        self.eng = eng
        self.fmt = fmt
        self.device = device
        self.raw_cpu = raw_cpu.detach().cpu().contiguous()
        spec = SB_SCALE_LAYOUT_V18.get(fmt)
        self.trainable = (spec is not None)
        self.has_dm = (spec is not None and spec[1] is not None)
        self.qk = spec[2] if spec is not None else QK_K
        self.R = int(self.raw_cpu.shape[0])
        self.n_sb = int(self.raw_cpu.shape[1])
        self.D = self.n_sb * self.qk

        raw_dev = self.raw_cpu.to(device=device)
        with torch.no_grad():
            if self.has_dm:
                _, wp, wn = _unpack_any_v18(eng, fmt, raw_dev, want_components=True)
                self.wp = wp.view(self.R, self.n_sb, self.qk)
                self.wn = wn.view(self.R, self.n_sb, self.qk)
                self.w0 = None
            else:
                w0 = _unpack_any_v18(eng, fmt, raw_dev, want_components=False)
                self.w0 = w0.view(self.R, self.n_sb, self.qk)
                self.wp = None
                self.wn = None
        del raw_dev

        self.s_d = torch.nn.Parameter(torch.ones((self.R, self.n_sb), device=device, dtype=torch.float32)) if self.trainable else None
        self.s_dm = torch.nn.Parameter(torch.ones((self.R, self.n_sb), device=device, dtype=torch.float32)) if self.has_dm else None
        self.sub_ste = SubblockSTEState(fmt, self.raw_cpu, param_device=device) if (tune_subblock and self.trainable) else None
        if self.sub_ste is not None and not self.sub_ste.enabled:
            self.sub_ste = None

    def materialize(self) -> torch.Tensor:
        if self.sub_ste is not None and self.sub_ste.enabled and self.s_d is not None:
            w_base = self.wp if self.has_dm else self.w0
            return _BrecqSubblockSTEFn.apply(w_base, (self.wn if self.has_dm else None), self.s_d, (self.s_dm if self.has_dm else None), self.sub_ste, self.R, self.D, self.eng)
        if self.has_dm and self.s_d is not None and self.s_dm is not None:
            sd = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
            sm = self.s_dm.clamp(0.5, 2.0).unsqueeze(-1)
            return (self.wp.float() * sd + self.wn.float() * sm).to(torch.bfloat16).view(self.R, self.D)
        if self.s_d is not None:
            sd = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
            return (self.w0.float() * sd).to(torch.bfloat16).view(self.R, self.D)
        return self.w0.view(self.R, self.D)

    @torch.no_grad()
    def fold_to_raw_and_bf16(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.trainable or self.s_d is None:
            raw_dev = self.raw_cpu.to(self.device)
            w_dec = _unpack_any_v18(self.eng, self.fmt, raw_dev, want_components=False).to(torch.bfloat16)
            return self.raw_cpu, w_dec
        raw_dev = self.raw_cpu.to(self.device)
        if self.sub_ste is not None and self.sub_ste.enabled:
            raw_new = self.sub_ste.fold_into_raw(raw_dev, self.s_d, self.s_dm)
        else:
            raw_new = fold_scales_into_raw_v18(
                raw_dev,
                self.fmt,
                self.s_d.detach().clamp(0.5, 2.0),
                (self.s_dm.detach().clamp(0.5, 2.0) if self.s_dm is not None else None),
            )
        w_dec = _unpack_any_v18(self.eng, self.fmt, raw_new, want_components=False).to(torch.bfloat16)
        return raw_new.cpu(), w_dec


def brecq_reconstruct_block_s1(
    eng,
    forward_fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    raw_map: dict[str, torch.Tensor],
    fmt_map: dict[str, str],
    w_fixed_and_norms: dict[str, torch.Tensor],
    norm_keys: tuple[str, ...] | list[str],
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_chk: torch.Tensor,
    y_chk: torch.Tensor,
    *,
    device: torch.device | str = "cuda",
    steps: int = 20,
    lr_scale: float = 3e-3,
    lr_norm: float = 1e-3,
    lr_subblock: float = 0.06,
    micro_bs: int = 4,
    prox_anchor: float = 0.05,
    loss_mode: str = "rel",
    tune_subblock: bool = True,
    best_ckpt: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], bool, float, float]:
    """
    V19 1-Layer Nonlinear Block Reconstruction inside Stage 1 (BRECQ-S1).

    Immediately after Stage 1 quantizes a transformer block's linear projections, tunes
    the block's super-block scales (s_d, s_dm), stock GGML integer sub-block scales (via STE),
    and unquantized FP32 norms for `steps` iterations against the exact nonlinear FP teacher
    block output `y_fit` using anti-sink token-RMS-normalized relative loss (`loss_mode='rel'`),
    tracking the best bit-exact folded checkpoint on a disjoint calibration holdout `(x_chk, y_chk)`.

    ZERO blind-eval leakage, ZERO extra bytes, ZERO extra runtime ops, < 3 GB peak VRAM!

    Returns:
      (best_raw_cpu_map, best_w_bf16_dev_map, best_norms_dev_map, accepted, mse_before, mse_after)
    """
    dev = torch.device(device)
    wraps: dict[str, _BrecqWeightWrap] = {
        k: _BrecqWeightWrap(eng, fmt_map[k], raw_map[k], dev, tune_subblock=tune_subblock) for k in raw_map
    }
    base_norms_dev: dict[str, torch.Tensor] = {}
    fixed_dev: dict[str, torch.Tensor] = {}
    norm_set = set(norm_keys)
    for k, v in w_fixed_and_norms.items():
        if k in norm_set:
            base_norms_dev[k] = v.detach().to(dev).clone()
        elif k not in raw_map:
            fixed_dev[k] = v.detach().to(dev)

    @torch.no_grad()
    def _eval_holdout(w_q_map: dict[str, torch.Tensor], n_map: dict[str, torch.Tensor]) -> float:
        wd = {**fixed_dev, **n_map, **w_q_map}
        tot = 0.0
        n_c = int(x_chk.shape[0])
        for s0 in range(0, n_c, micro_bs):
            s1 = min(s0 + micro_bs, n_c)
            yp = forward_fn(x_chk[s0:s1].to(dev, non_blocking=True), wd)
            yt = y_chk[s0:s1].to(dev, non_blocking=True)
            tot += float(_brecq_block_loss_v19(yp, yt, loss_mode=loss_mode).item()) * (s1 - s0)
        return tot / max(1, n_c)

    with torch.no_grad():
        base_w_dev = {k: wr.materialize().detach() for k, wr in wraps.items()}
    mse_before = _eval_holdout(base_w_dev, base_norms_dev)
    del base_w_dev

    scale_params: list[torch.nn.Parameter] = []
    sub_params: list[torch.nn.Parameter] = []
    for wr in wraps.values():
        if wr.s_d is not None:
            scale_params.append(wr.s_d)
        if wr.s_dm is not None:
            scale_params.append(wr.s_dm)
        if wr.sub_ste is not None:
            sub_params.extend(wr.sub_ste.parameters())
    norm_params_map: dict[str, torch.nn.Parameter] = {
        k: torch.nn.Parameter(v.float().clone()) for k, v in base_norms_dev.items()
    }
    norm_params = list(norm_params_map.values())

    if not scale_params and not norm_params and not sub_params:
        orig_raw_cpu = {k: wr.raw_cpu for k, wr in wraps.items()}
        out_w = {k: _unpack_any_v18(eng, fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in orig_raw_cpu.items()}
        del wraps
        return orig_raw_cpu, out_w, base_norms_dev, False, mse_before, mse_before

    pgs = []
    if scale_params:
        pgs.append({"params": scale_params, "lr": lr_scale, "weight_decay": 0.0})
    if norm_params:
        pgs.append({"params": norm_params, "lr": lr_norm, "weight_decay": 0.0})
    if sub_params:
        pgs.append({"params": sub_params, "lr": lr_subblock, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr_scale * 0.1)

    chk_steps = {max(1, steps // 2), max(1, (3 * steps) // 4), steps} if best_ckpt else {steps}
    best_mse = mse_before
    best_snap_cpu = None  # stores ONLY tiny CPU raw + norms (never keeps GBs of BF16 weights on GPU!)

    def _eval_folded_checkpoint():
        cand_raw_cpu: dict[str, torch.Tensor] = {}
        cand_w_dev: dict[str, torch.Tensor] = {}
        cand_norms_dev: dict[str, torch.Tensor] = {
            nk: np_t.detach().to(base_norms_dev[nk].dtype).clone() for nk, np_t in norm_params_map.items()
        }
        with torch.no_grad():
            for k, wr in wraps.items():
                rc, wc = wr.fold_to_raw_and_bf16()
                cand_raw_cpu[k] = rc
                cand_w_dev[k] = wc
        ms = _eval_holdout(cand_w_dev, cand_norms_dev)
        del cand_w_dev
        return ms, cand_raw_cpu, {nk: v.cpu() for nk, v in cand_norms_dev.items()}

    n_fit = int(x_fit.shape[0])
    with torch.enable_grad():
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, n_fit, micro_bs):
                s1 = min(s0 + micro_bs, n_fit)
                wd = {**fixed_dev}
                for nk, np_t in norm_params_map.items():
                    wd[nk] = np_t.to(base_norms_dev[nk].dtype)
                for qk, wr in wraps.items():
                    wd[qk] = wr.materialize()
                yp = forward_fn(x_fit[s0:s1].to(dev, non_blocking=True), wd)
                yt = y_fit[s0:s1].to(dev, non_blocking=True)
                loss = _brecq_block_loss_v19(yp, yt, loss_mode=loss_mode) * (float(s1 - s0) / float(n_fit))
                loss.backward()
                del wd, yp, yt, loss
            torch.nn.utils.clip_grad_norm_(scale_params + norm_params + sub_params, 1.0)
            opt.step()
            if prox_anchor > 0.0 and scale_params:
                lr_c = opt.param_groups[0]["lr"]
                with torch.no_grad():
                    for p in scale_params:
                        p.add_(1.0 - p, alpha=lr_c * prox_anchor)
            sched.step()
            if st in chk_steps:
                ms, c_raw, c_norms_cpu = _eval_folded_checkpoint()
                if ms < best_mse and math.isfinite(ms):
                    best_mse = ms
                    best_snap_cpu = (c_raw, c_norms_cpu)
                else:
                    del c_raw, c_norms_cpu

    orig_raw_cpu = {k: wr.raw_cpu for k, wr in wraps.items()}
    del opt, sched, norm_params_map, wraps, scale_params, sub_params, norm_params
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if best_snap_cpu is not None:
        del base_norms_dev
        b_raw, b_norms_cpu = best_snap_cpu
        b_w_dev = {k: _unpack_any_v18(eng, fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in b_raw.items()}
        b_norms_dev = {k: v.to(dev) for k, v in b_norms_cpu.items()}
        return b_raw, b_w_dev, b_norms_dev, True, mse_before, best_mse
    b_w_dev = {k: _unpack_any_v18(eng, fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in orig_raw_cpu.items()}
    return orig_raw_cpu, b_w_dev, base_norms_dev, False, mse_before, best_mse


def brecq_reconstruct_2layer_s1(
    eng,
    forward_prev_fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    forward_cur_fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
    prev_raw_map: dict[str, torch.Tensor],
    prev_fmt_map: dict[str, str],
    prev_fixed_and_norms: dict[str, torch.Tensor],
    prev_norm_keys: tuple[str, ...] | list[str],
    cur_raw_map: dict[str, torch.Tensor],
    cur_fmt_map: dict[str, str],
    cur_fixed_and_norms: dict[str, torch.Tensor],
    cur_norm_keys: tuple[str, ...] | list[str],
    x_prev_fit: torch.Tensor,
    y_cur_fit: torch.Tensor,
    x_prev_chk: torch.Tensor,
    y_cur_chk: torch.Tensor,
    *,
    device: torch.device | str = "cuda",
    steps: int = 16,
    lr_scale: float = 2.5e-3,
    lr_norm: float = 8e-4,
    lr_subblock: float = 0.05,
    micro_bs: int = 4,
    prox_anchor: float = 0.05,
    loss_mode: str = "rel",
    tune_subblock: bool = True,
    best_ckpt: bool = True,
) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor],
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor],
    bool, float, float,
]:
    """
    V19 2-Layer Sliding Window Joint Nonlinear Block Reconstruction `[l-1, l]` inside Stage 1
    with anti-sink relative loss, best-step holdout tracking, and STE sub-block scale tuning!
    Strictly monotonic on disjoint calib holdout `(x_prev_chk, y_cur_chk)`.
    """
    dev = torch.device(device)
    wraps_p = {k: _BrecqWeightWrap(eng, prev_fmt_map[k], prev_raw_map[k], dev, tune_subblock=tune_subblock) for k in prev_raw_map}
    wraps_c = {k: _BrecqWeightWrap(eng, cur_fmt_map[k], cur_raw_map[k], dev, tune_subblock=tune_subblock) for k in cur_raw_map}

    p_nset, c_nset = set(prev_norm_keys), set(cur_norm_keys)
    base_np = {k: v.detach().to(dev).clone() for k, v in prev_fixed_and_norms.items() if k in p_nset}
    fixed_p = {k: v.detach().to(dev) for k, v in prev_fixed_and_norms.items() if k not in p_nset and k not in prev_raw_map}
    base_nc = {k: v.detach().to(dev).clone() for k, v in cur_fixed_and_norms.items() if k in c_nset}
    fixed_c = {k: v.detach().to(dev) for k, v in cur_fixed_and_norms.items() if k not in c_nset and k not in cur_raw_map}

    @torch.no_grad()
    def _eval2(wp_q, np_m, wc_q, nc_m) -> float:
        wdp = {**fixed_p, **np_m, **wp_q}
        wdc = {**fixed_c, **nc_m, **wc_q}
        tot = 0.0
        n_c = int(x_prev_chk.shape[0])
        for s0 in range(0, n_c, micro_bs):
            s1 = min(s0 + micro_bs, n_c)
            mid = forward_prev_fn(x_prev_chk[s0:s1].to(dev, non_blocking=True), wdp)
            yp = forward_cur_fn(mid, wdc)
            yt = y_cur_chk[s0:s1].to(dev, non_blocking=True)
            tot += float(_brecq_block_loss_v19(yp, yt, loss_mode=loss_mode).item()) * (s1 - s0)
        return tot / max(1, n_c)

    with torch.no_grad():
        base_wp = {k: wr.materialize().detach() for k, wr in wraps_p.items()}
        base_wc = {k: wr.materialize().detach() for k, wr in wraps_c.items()}
    mse_before = _eval2(base_wp, base_np, base_wc, base_nc)
    del base_wp, base_wc

    scale_params: list[torch.nn.Parameter] = []
    sub_params: list[torch.nn.Parameter] = []
    for wr in list(wraps_p.values()) + list(wraps_c.values()):
        if wr.s_d is not None:
            scale_params.append(wr.s_d)
        if wr.s_dm is not None:
            scale_params.append(wr.s_dm)
        if wr.sub_ste is not None:
            sub_params.extend(wr.sub_ste.parameters())
    np_map = {k: torch.nn.Parameter(v.float().clone()) for k, v in base_np.items()}
    nc_map = {k: torch.nn.Parameter(v.float().clone()) for k, v in base_nc.items()}
    norm_params = list(np_map.values()) + list(nc_map.values())

    pgs = []
    if scale_params:
        pgs.append({"params": scale_params, "lr": lr_scale, "weight_decay": 0.0})
    if norm_params:
        pgs.append({"params": norm_params, "lr": lr_norm, "weight_decay": 0.0})
    if sub_params:
        pgs.append({"params": sub_params, "lr": lr_subblock, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr_scale * 0.1)

    chk_steps = {max(1, steps // 2), max(1, (3 * steps) // 4), steps} if best_ckpt else {steps}
    best_mse = mse_before
    best_snap_cpu = None  # stores ONLY tiny CPU raw + norms (~4 GB GPU VRAM saved on 30B!)

    def _eval_folded_checkpoint2():
        cand_rp, cand_wp, cand_rc, cand_wc = {}, {}, {}, {}
        cand_np = {k: p.detach().to(base_np[k].dtype).clone() for k, p in np_map.items()}
        cand_nc = {k: p.detach().to(base_nc[k].dtype).clone() for k, p in nc_map.items()}
        with torch.no_grad():
            for k, wr in wraps_p.items():
                cand_rp[k], cand_wp[k] = wr.fold_to_raw_and_bf16()
            for k, wr in wraps_c.items():
                cand_rc[k], cand_wc[k] = wr.fold_to_raw_and_bf16()
        ms = _eval2(cand_wp, cand_np, cand_wc, cand_nc)
        del cand_wp, cand_wc
        return ms, cand_rp, {k: v.cpu() for k, v in cand_np.items()}, cand_rc, {k: v.cpu() for k, v in cand_nc.items()}

    n_fit = int(x_prev_fit.shape[0])
    with torch.enable_grad():
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, n_fit, micro_bs):
                s1 = min(s0 + micro_bs, n_fit)
                wdp = {**fixed_p, **{k: p.to(base_np[k].dtype) for k, p in np_map.items()}, **{k: wr.materialize() for k, wr in wraps_p.items()}}
                wdc = {**fixed_c, **{k: p.to(base_nc[k].dtype) for k, p in nc_map.items()}, **{k: wr.materialize() for k, wr in wraps_c.items()}}
                mid = forward_prev_fn(x_prev_fit[s0:s1].to(dev, non_blocking=True), wdp)
                yp = forward_cur_fn(mid, wdc)
                yt = y_cur_fit[s0:s1].to(dev, non_blocking=True)
                loss = _brecq_block_loss_v19(yp, yt, loss_mode=loss_mode) * (float(s1 - s0) / float(n_fit))
                loss.backward()
                del wdp, wdc, mid, yp, yt, loss
            torch.nn.utils.clip_grad_norm_(scale_params + norm_params + sub_params, 1.0)
            opt.step()
            if prox_anchor > 0.0 and scale_params:
                lr_c = opt.param_groups[0]["lr"]
                with torch.no_grad():
                    for p in scale_params:
                        p.add_(1.0 - p, alpha=lr_c * prox_anchor)
            sched.step()
            if st in chk_steps:
                ms, c_rp, c_np_cpu, c_rc, c_nc_cpu = _eval_folded_checkpoint2()
                if ms < best_mse and math.isfinite(ms):
                    best_mse = ms
                    best_snap_cpu = (c_rp, c_np_cpu, c_rc, c_nc_cpu)
                else:
                    del c_rp, c_np_cpu, c_rc, c_nc_cpu

    orig_rp = {k: wr.raw_cpu for k, wr in wraps_p.items()}
    orig_rc = {k: wr.raw_cpu for k, wr in wraps_c.items()}
    del opt, sched, np_map, nc_map, wraps_p, wraps_c, scale_params, sub_params, norm_params
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if best_snap_cpu is not None:
        del base_np, base_nc
        b_rp, b_np_cpu, b_rc, b_nc_cpu = best_snap_cpu
        b_wp = {k: _unpack_any_v18(eng, prev_fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in b_rp.items()}
        b_wc = {k: _unpack_any_v18(eng, cur_fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in b_rc.items()}
        b_np = {k: v.to(dev) for k, v in b_np_cpu.items()}
        b_nc = {k: v.to(dev) for k, v in b_nc_cpu.items()}
        return b_rp, b_wp, b_np, b_rc, b_wc, b_nc, True, mse_before, best_mse
    b_wp = {k: _unpack_any_v18(eng, prev_fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in orig_rp.items()}
    b_wc = {k: _unpack_any_v18(eng, cur_fmt_map[k], r.to(dev)).to(torch.bfloat16) for k, r in orig_rc.items()}
    return orig_rp, b_wp, base_np, orig_rc, b_wc, base_nc, False, mse_before, best_mse


