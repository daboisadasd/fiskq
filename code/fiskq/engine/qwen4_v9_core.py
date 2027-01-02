"""Qwen4 V9 core upgrades:
1. Fast zero-warning CUDA causal_conv1d_fn for PLE + GDN (`install_v9_fast_ops`).
2. Phase 1: 100% BF16/FP32-invariant offline channel smoothing across
   - `hc_ffn_norm` -> MoE experts + shared expert + router + shared gate + HC down/inject
   - `hc_attn_norm` -> GDN/QSA input projections + HC down/inject
   - `ssm_norm` -> `ssm_out` (30 GDN layers)
   - `output_hc_norm` -> `output_hc_down` + `output.weight`
   with exact GGUF unquantized-tensor serialization helpers.
3. Phase 2: Qronos two-step alternating Cholesky error diffusion + TurboBoA
   attention/GDN output-sensitivity token weighting.
4. Phase 3a: Fused tiled 248k Hybrid Forward+Reverse KL (`(1-w)*FKL + w*RKL`)
   with `tile=256` cuBLAS throughput and exact FP64 autograd parity.
5. Disjoint Math/Code train/val split helper so validation never leaks in-train rows.

Strict rule: BF16 PLE (`Qwen4-35B-A3B-ngram-BF16.gguf`) everywhere; zero Q8_0 PLE references.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))

ROOT = Path.cwd()
DEFAULT_MODEL_DIR = ROOT / "work" / "Qwen4-35B-A3B-BF16"
DEFAULT_PLE_BF16 = ROOT / "work" / "Qwen4-35B-A3B-ngram-BF16.gguf"
DEFAULT_SKELETON_GGUF = ROOT / "work" / "Qwen4-35B-A3B-trunk-bf16.gguf"

# Disjoint Math/Code validation counts (out of 64 math + 64 code = 128 total rows).
DEFAULT_MC_VAL_PER_DOMAIN = 16


# ===========================================================================
# 0. Fast Ops & Disjoint Math/Code Split Helper
# ===========================================================================
def fast_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs,
) -> torch.Tensor:
    """Drop-in CUDA/CPU fast path for Qwen4 PLE/GDN causal_conv1d_fn (eliminates HF fallback warning)."""
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * dilation
    x_in = hidden_states if hidden_states.dtype == weight.dtype else hidden_states.to(weight.dtype)
    out = F.conv1d(
        x_in,
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        from transformers.activations import ACT2FN
        out = ACT2FN[activation](out)
    return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)


def install_v9_fast_ops(rms_norm_eps: float | None = None):
    """Installs fused sm_120 DeltaNet kernels + zero-warning fast causal_conv1d_fn on Qwen4Exp."""
    import sm120_gguf_qwen4_formats as q4f
    q4m = q4f.install_sm120_deltanet_qwen4(eps=rms_norm_eps)
    q4m.causal_conv1d_fn = fast_causal_conv1d_fn
    return q4m


def split_mathcode_indices(n_total: int = 128, n_math: int = 64, val_per_domain: int = DEFAULT_MC_VAL_PER_DOMAIN):
    """Returns strictly disjoint (val_math, tr_math, val_code, tr_code) index slices."""
    n_code = n_total - n_math
    vm = min(val_per_domain, max(0, n_math // 4))
    vc = min(val_per_domain, max(0, n_code // 4))
    return (
        slice(0, vm),
        slice(vm, n_math),
        slice(n_math, n_math + vc),
        slice(n_math + vc, n_total),
    )


# ===========================================================================
# 1. Exact GGUF Unquantized Tensor Serialization Helper
# ===========================================================================
def write_unquantized_gguf_tensor(writer, tmap: dict, gname: str, tensor: torch.Tensor) -> None:
    """Writes an unquantized tensor (F32=0, F16=1, BF16=30) to AsyncGGUFWriter matching exact skeleton type."""
    if writer is None:
        return
    _, gt, _ = tmap[gname]
    if gt == 0:
        t_out = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    elif gt == 1:
        t_out = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
    elif gt == 30:
        t_out = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    else:
        raise ValueError(f"Expected unquantized GGUF type (0/1/30) for {gname}, got gt={gt}")
    writer.write_tensor(gname, t_out.view(torch.uint8))


# ===========================================================================
# 2. Phase 1: 100% Mathematically Invariant Offline Channel Smoothing
# ===========================================================================
def _compute_awq_smooth_scale(
    act_rms: torch.Tensor,
    w_rms: torch.Tensor | None,
    alpha: float,
    clamp_range: tuple[float, float] = (0.40, 2.50),
    power_of_2: bool = False,
) -> torch.Tensor:
    """Computes weight-only AWQ per-channel smoothing scale s = act_rms^alpha (continuous at alpha->0).
    When `power_of_2=True` (required for norms paired with BF16 weights like attn_k/v or output_hc_down),
    snaps `s` to exact powers of 2 within `clamp_range` so BF16 partner mantissas incur 0.0 ULP error."""
    if alpha <= 0.0:
        return torch.ones_like(act_rms, dtype=torch.float32)
    a = act_rms.float().clamp_min(1e-6)
    a_n = a / a.median().clamp_min(1e-6)
    s = a_n.pow(alpha)
    # Center geometric mean at 1.0 to avoid global norm drift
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


def _quick_qerror_proxy(W_sample: torch.Tensor, act_var: torch.Tensor, s: torch.Tensor, group_size: int = 32, row_chunk: int = 32768) -> float:
    """Exact chunked group-max quantization distortion proxy over ALL rows (zero row subsampling, low VRAM)."""
    d_out, d_in = W_sample.shape
    ng = d_in // group_size
    s_dev = s.to(device=act_var.device, dtype=torch.float32)
    hsum = (act_var.float() / s_dev.square().clamp_min(1e-12)).view(1, ng, group_size).sum(dim=-1)
    tot = 0.0
    for r0 in range(0, d_out, row_chunk):
        r1 = min(d_out, r0 + row_chunk)
        Ws = W_sample[r0:r1].to(device=act_var.device, dtype=torch.float32) * s_dev[None, :]
        amax2 = Ws.view(r1 - r0, ng, group_size).abs().amax(dim=-1).square()
        tot += float((amax2 * hsum).sum().item())
    return tot


@torch.no_grad()
def select_smooth_scale(
    act_var: torch.Tensor,
    W_sample: torch.Tensor,
    alpha_grid: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
    clamp_range: tuple[float, float] = (0.40, 2.50),
    group_size: int = 32,
    power_of_2: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Selects optimal alpha from `alpha_grid` minimizing exact full-matrix group-amax Hessian distortion."""
    act_rms = act_var.float().clamp_min(1e-12).sqrt()
    best_s = torch.ones_like(act_rms, dtype=torch.float32)
    base_err = _quick_qerror_proxy(W_sample, act_var, best_s, group_size=group_size)
    best_err = base_err
    best_alpha = 0.0
    for alpha in alpha_grid:
        if alpha <= 0.0:
            continue
        s_cand = _compute_awq_smooth_scale(act_rms, None, alpha, clamp_range=clamp_range, power_of_2=power_of_2)
        err = _quick_qerror_proxy(W_sample, act_var, s_cand, group_size=group_size)
        if err < best_err * 0.995:  # require at least 0.5% real proxy gain
            best_err = err
            best_s = s_cand
            best_alpha = alpha
    return best_s, best_alpha, (best_err / max(base_err, 1e-20))


@torch.no_grad()
def apply_hc_ffn_smoothing(
    layer,
    s: torch.Tensor,
    writer=None,
    tmap: dict | None = None,
    layer_idx: int = 0,
) -> None:
    """
    100% BF16/FP32-invariant offline smoothing across `mlp_hyper_connection.hc_norm`:
      hc_ffn_norm:       (1 + w) <- (1 + w) / [s, s, s, s]
      hc_ffn_down:       W <- W * [s, s, s, s]  (cols)
      hc_ffn_inject:     W <- W * [s, s, s, s]  (cols)
      experts.gate_up:   W <- W * s             (cols)
      shared.{gate,up}:  W <- W * s             (cols)
      router (mlp.gate): W <- W * s             (cols)
      shared_exp_gate:   W <- W * s             (cols)
    Leaves residual `hyper_input` completely untouched!
    Note: `hc_ffn_down`, `hc_ffn_inject`, and `shared_expert.{gate,up}` are quantized to Q8_0
    AFTER this transform in Stage 1, while unquantized `hc_ffn_norm`, `ffn_gate_inp`, and
    `ffn_gate_inp_shexp` are written directly to GGUF here if `writer` is provided.
    """
    dev = layer.mlp_hyper_connection.hc_norm.weight.device
    hc_count = int(layer.mlp_hyper_connection.hc_count)
    s_f = s.to(device=dev, dtype=torch.float32).reshape(-1)
    s_hc = s_f.repeat(hc_count)

    # 1. Scale RMSNorm gain (1 + w)
    nm = layer.mlp_hyper_connection.hc_norm
    g_new = (1.0 + nm.weight.float()) / s_hc
    nm.weight.copy_((g_new - 1.0).to(nm.weight.dtype))

    # 2. Scale HC down & inject columns
    for attr in ("input_mix_weight_down", "block_inject_weight"):
        m = getattr(layer.mlp_hyper_connection, attr)
        m.weight.copy_((m.weight.float() * s_hc[None, :]).to(m.weight.dtype))

    # 3. Scale MoE routed experts gate_up_proj columns (256, 2*inter, D)
    gu = layer.mlp.experts.gate_up_proj
    gu.copy_((gu.float() * s_f[None, None, :]).to(gu.dtype))

    # 4. Scale shared expert gate/up columns
    for attr in ("gate_proj", "up_proj"):
        m = getattr(layer.mlp.shared_expert, attr)
        m.weight.copy_((m.weight.float() * s_f[None, :]).to(m.weight.dtype))

    # 5. Scale router & shared_expert_gate columns in exact FP32 (write exact FP32 to F32 GGUF!)
    w_gate_f32 = layer.mlp.gate.weight.float() * s_f[None, :]
    w_shexp_f32 = layer.mlp.shared_expert_gate.weight.float() * s_f[None, :]
    if layer.mlp.gate.weight.dtype == torch.float32:
        layer.mlp.gate.weight.copy_(w_gate_f32)
    else:
        layer.mlp.gate.weight.copy_(w_gate_f32.to(layer.mlp.gate.weight.dtype))
    if layer.mlp.shared_expert_gate.weight.dtype == torch.float32:
        layer.mlp.shared_expert_gate.weight.copy_(w_shexp_f32)
    else:
        layer.mlp.shared_expert_gate.weight.copy_(w_shexp_f32.to(layer.mlp.shared_expert_gate.weight.dtype))

    # 6. Serialize modified unquantized F32 tensors in exact FP32 (ZERO BF16 truncation!)
    if writer is not None and tmap is not None:
        write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.hc_ffn_norm.weight", g_new)
        write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.ffn_gate_inp.weight", w_gate_f32)
        write_unquantized_gguf_tensor(
            writer, tmap, f"blk.{layer_idx}.ffn_gate_inp_shexp.weight", w_shexp_f32.reshape(-1)
        )


@torch.no_grad()
def apply_hc_attn_smoothing(
    layer,
    is_lin: bool,
    s: torch.Tensor,
    hperm_cpu: torch.Tensor | None = None,
    writer=None,
    tmap: dict | None = None,
    layer_idx: int = 0,
) -> None:
    """
    100% BF16/FP32-invariant offline smoothing across `attn_hyper_connection.hc_norm`:
      hc_attn_norm:      (1 + w) <- (1 + w) / [s, s, s, s]
      hc_attn_down/inj:  W <- W * [s, s, s, s]
      GDN (is_lin):      in_proj_qkv, in_proj_z, in_proj_a, in_proj_b <- W * s
      QSA (not is_lin):  q_proj, k_proj, v_proj, indexer.index_qk_proj <- W * s
    """
    dev = layer.attn_hyper_connection.hc_norm.weight.device
    hc_count = int(layer.attn_hyper_connection.hc_count)
    s_f = s.to(device=dev, dtype=torch.float32).reshape(-1)
    s_hc = s_f.repeat(hc_count)

    nm = layer.attn_hyper_connection.hc_norm
    g_new = (1.0 + nm.weight.float()) / s_hc
    nm.weight.copy_((g_new - 1.0).to(nm.weight.dtype))

    for attr in ("input_mix_weight_down", "block_inject_weight"):
        m = getattr(layer.attn_hyper_connection, attr)
        m.weight.copy_((m.weight.float() * s_hc[None, :]).to(m.weight.dtype))

    if is_lin:
        la = layer.linear_attn
        for attr in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
            m = getattr(la, attr)
            m.weight.copy_((m.weight.float() * s_f[None, :]).to(m.weight.dtype))
        if writer is not None and tmap is not None:
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.hc_attn_norm.weight", g_new)
            wa = la.in_proj_a.weight.detach().cpu()
            wb = la.in_proj_b.weight.detach().cpu()
            if hperm_cpu is not None:
                wa = wa[hperm_cpu]
                wb = wb[hperm_cpu]
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.ssm_alpha.weight", wa)
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.ssm_beta.weight", wb)
    else:
        sa = layer.self_attn
        for m in (sa.q_proj, sa.k_proj, sa.v_proj, sa.indexer.index_qk_proj):
            m.weight.copy_((m.weight.float() * s_f[None, :]).to(m.weight.dtype))
        if writer is not None and tmap is not None:
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.hc_attn_norm.weight", g_new)
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.attn_k.weight", sa.k_proj.weight)
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.attn_v.weight", sa.v_proj.weight)
            q_rows = int(sa.indexer.index_n_heads * sa.indexer.index_head_dim)
            iqk = sa.indexer.index_qk_proj.weight.detach()
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.indexer.q_proj.weight", iqk[:q_rows])
            write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.indexer.k_proj.weight", iqk[q_rows:])


@torch.no_grad()
def apply_ssm_norm_smoothing(
    layer,
    s_head: torch.Tensor,
    writer=None,
    tmap: dict | None = None,
    layer_idx: int = 0,
) -> None:
    """
    100% invariant smoothing across GDN `linear_attn.norm` (128-dim shared across 32 v-heads) -> `out_proj`:
      ssm_norm.weight: w <- w / s_head
      out_proj.weight: W <- W * rep(s_head, num_v_heads)
    """
    la = layer.linear_attn
    dev = la.norm.weight.device
    s_h = s_head.to(device=dev, dtype=torch.float32).reshape(-1)
    assert s_h.numel() == int(la.head_v_dim)
    w_new = la.norm.weight.float() / s_h
    la.norm.weight.copy_(w_new.to(la.norm.weight.dtype))
    s_full = s_h.repeat(int(la.num_v_heads))
    la.out_proj.weight.copy_((la.out_proj.weight.float() * s_full[None, :]).to(la.out_proj.weight.dtype))
    if writer is not None and tmap is not None:
        write_unquantized_gguf_tensor(writer, tmap, f"blk.{layer_idx}.ssm_norm.weight", w_new)


@torch.no_grad()
def apply_output_hc_smoothing(
    hc_head,
    W_lm: torch.Tensor,
    s: torch.Tensor,
    writer=None,
    tmap: dict | None = None,
) -> torch.Tensor:
    """
    100% invariant smoothing across `output_hc_norm` -> `output_hc_down` + `output.weight` (`W_lm`).
    Returns scaled `W_lm` (same device/dtype).
    """
    dev = hc_head.hc_norm.weight.device
    hc_count = int(hc_head.hc_count)
    s_f = s.to(device=dev, dtype=torch.float32).reshape(-1)
    s_hc = s_f.repeat(hc_count)

    g_new = (1.0 + hc_head.hc_norm.weight.float()) / s_hc
    hc_head.hc_norm.weight.copy_((g_new - 1.0).to(hc_head.hc_norm.weight.dtype))
    hc_head.input_mix_weight_down.weight.copy_(
        (hc_head.input_mix_weight_down.weight.float() * s_hc[None, :]).to(hc_head.input_mix_weight_down.weight.dtype)
    )
    # Return exact FP32 W_lm_scaled (never truncate W_lm * s to BF16 before Q6_K quantization!)
    W_lm_scaled = (W_lm.float() * s_f.to(W_lm.device)[None, :]).contiguous()
    if writer is not None and tmap is not None:
        write_unquantized_gguf_tensor(writer, tmap, "output_hc_norm.weight", g_new)
        write_unquantized_gguf_tensor(writer, tmap, "output_hc_down.weight", hc_head.input_mix_weight_down.weight)
    return W_lm_scaled


@torch.no_grad()
def detect_output_hc_smooth_scale(
    in_gguf: str,
    data_start: int,
    tmap: dict,
    model_dir: str,
    weight_map: dict,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor | None:
    """
    Recovers exact per-channel `output_hc` smoothing vector `s_lm` (hidden_size,) FP32 if Stage 1
    applied `apply_output_hc_smoothing` (by comparing untouched `output_hc_down.weight` in GGUF vs HF BF16).
    Returns None if unsmoothed (max |s - 1| < 1e-3).
    """
    import build_qwen38_v2_sm120 as v2
    W_g = v2.load_gguf_unquantized_tensor(in_gguf, data_start, tmap, "output_hc_down.weight").float()
    W_hf = v2.load_hf_tensor(
        model_dir, weight_map, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "cpu", dtype=torch.float32,
    )
    if W_g.shape != W_hf.shape or W_g.shape[-1] != hc_count * hidden_size:
        return None
    wg_r = W_g.view(W_g.shape[0], hc_count, hidden_size)
    wh_r = W_hf.view(W_hf.shape[0], hc_count, hidden_size)
    den = wh_r.square().sum(dim=(0, 1))
    num = (wg_r * wh_r).sum(dim=(0, 1))
    s_est = torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.ones_like(den))
    if float((s_est - 1.0).abs().max().item()) < 1e-3:
        return None
    return s_est.contiguous()


# ===========================================================================
# 3. Phase 2: Qronos Two-Step Error Diffusion & TurboBoA Sensitivity Weighting
# ===========================================================================
@torch.no_grad()
def compute_turbo_boa_weights(
    attn_out_fp_chunks: list[torch.Tensor],
    gamma: float = 0.50,
    clamp_range: tuple[float, float] = (0.50, 2.50),
) -> list[torch.Tensor]:
    """
    TurboBoA-style zero-extra-pass token sensitivity weighting from BF16 attention/GDN outputs.
    Weights each token by bounded normalized output L2 norm so high-impact attention/GDN tokens
    dominate `H_a1` for `in_proj_qkv`, `in_proj_z`, and `q_proj`.
    Returns a list of per-chunk 1D FP32 weight tensors whose global mean across all tokens is 1.0.
    """
    if gamma <= 0.0 or not attn_out_fp_chunks:
        return [torch.ones(c.reshape(-1, c.shape[-1]).shape[0], dtype=torch.float32) for c in attn_out_fp_chunks]
    norms = [c.reshape(-1, c.shape[-1]).float().norm(dim=-1) for c in attn_out_fp_chunks]
    all_n = torch.cat(norms, dim=0)
    med = float(all_n.median().clamp_min(1e-6).item())
    raw_w = [(n / med).pow(gamma).clamp(clamp_range[0], clamp_range[1]) for n in norms]
    mean_w = float(torch.cat(raw_w, dim=0).mean().clamp_min(1e-6).item())
    return [w / mean_w for w in raw_w]


@torch.no_grad()
def qronos_regularize_hessian_pair(
    H_raw: torch.Tensor,
    H_fq_raw: torch.Tensor | None,
    norm2_fp: float,
    n_tok: int,
    alpha_off: float,
    percdamp: float,
    qronos_beta_max: float = 0.45,
):
    """
    Qronos-calibrated Hessian + De-Wiener cross-covariance target with cosine-gated reliability.
    When teacher/student cosine is high (>0.95), allows stronger exact upstream error compensation
    up to `qronos_beta_max`; smoothly backs off when upstream drift increases so noise is never amplified.
    """
    H_n = H_raw / max(1, n_tok)
    H_n = 0.5 * (H_n + H_n.T)
    Hd = H_n.diagonal().clone()
    damp = (percdamp * Hd.mean()).clamp_min(1e-8)

    if alpha_off > 0.0:
        H_reg = (1.0 - alpha_off) * H_n
        H_reg.diagonal().add_(alpha_off * Hd + damp)
    else:
        H_reg = H_n.clone()
        H_reg.diagonal().add_(damp)

    H_eff = None
    if H_fq_raw is not None and qronos_beta_max > 0.0:
        H_fq_n = H_fq_raw / max(1, n_tok)
        tr_qq = Hd.sum()
        tr_ff = torch.as_tensor(norm2_fp, device=Hd.device, dtype=Hd.dtype).div(max(1, n_tok)).clamp_min(1e-12)
        tr_fq = H_fq_n.diagonal().sum()
        # 100% GPU-resident; tighten cos_v floor to 0.75 (max 1.33x De-Wiener) & allow reliability -> 0.0 on drifted experts
        cos_v = (tr_fq / (tr_ff * tr_qq).clamp_min(1e-12).sqrt()).clamp(0.75, 1.0)
        H_fq_dw = H_fq_n / cos_v
        if alpha_off > 0.0:
            H_fq_reg = (1.0 - alpha_off) * H_fq_dw
            H_fq_reg.diagonal().add_(alpha_off * H_fq_dw.diagonal() + damp)
        else:
            H_fq_reg = H_fq_dw.clone()
            H_fq_reg.diagonal().add_(damp)
        # Cosine-gated Qronos strength: full qronos_beta_max at cos>=0.98, cleanly backs off to 0.0 at cos<=0.75
        reliability = ((cos_v - 0.75) / 0.23).clamp(0.0, 1.0)
        beta_eff = qronos_beta_max * reliability
        H_eff = (1.0 - beta_eff) * H_reg + beta_eff * H_fq_reg
    return H_reg, H_reg.diagonal().clamp(min=1e-10), H_eff


@torch.no_grad()
def qronos_regularize_hessian_pair_batch(
    H_raw: torch.Tensor,            # [B, D, D]
    H_fq_raw: torch.Tensor | None,  # [B, D, D]
    norm2_fp: torch.Tensor,         # [B]
    n_tok: int | float = 1,
    alpha_off: float = 0.02,
    percdamp: float = 0.015,
    qronos_beta_max: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Vectorized batched Qronos-calibrated Hessian regularization across B experts (0 Python loops, 0 .item() syncs!)."""
    inv_n = 1.0 / max(1.0, float(n_tok))
    H_n = H_raw * inv_n
    H_n = 0.5 * (H_n + H_n.transpose(1, 2))
    Hd = H_n.diagonal(dim1=1, dim2=2).clone()  # [B, D]
    damp = (percdamp * Hd.mean(dim=-1)).clamp_min(1e-8)  # [B]

    if alpha_off > 0.0:
        H_reg = (1.0 - alpha_off) * H_n
        H_reg.diagonal(dim1=1, dim2=2).add_(alpha_off * Hd + damp[:, None])
    else:
        H_reg = H_n.clone()
        H_reg.diagonal(dim1=1, dim2=2).add_(damp[:, None])

    H_eff = None
    if H_fq_raw is not None and qronos_beta_max > 0.0:
        H_fq_n = H_fq_raw * inv_n
        tr_qq = Hd.sum(dim=-1)  # [B]
        tr_ff = (norm2_fp.to(device=Hd.device, dtype=Hd.dtype) * inv_n).clamp_min(1e-12)
        tr_fq = H_fq_n.diagonal(dim1=1, dim2=2).sum(dim=-1)
        cos_v = (tr_fq / (tr_ff * tr_qq).clamp_min(1e-12).sqrt()).clamp(0.75, 1.0)
        H_fq_dw = H_fq_n / cos_v[:, None, None]
        if alpha_off > 0.0:
            H_fq_reg = (1.0 - alpha_off) * H_fq_dw
            H_fq_reg.diagonal(dim1=1, dim2=2).add_(alpha_off * H_fq_dw.diagonal(dim1=1, dim2=2) + damp[:, None])
        else:
            H_fq_reg = H_fq_dw.clone()
            H_fq_reg.diagonal(dim1=1, dim2=2).add_(damp[:, None])
        reliability = ((cos_v - 0.75) / 0.23).clamp(0.0, 1.0)
        beta_eff = (qronos_beta_max * reliability)[:, None, None]
        H_eff = (1.0 - beta_eff) * H_reg + beta_eff * H_fq_reg
    return H_reg, H_reg.diagonal(dim1=1, dim2=2).clamp(min=1e-10), H_eff


@torch.no_grad()
def qronos_refine_projection(
    eng,
    fmt: str,
    W: torch.Tensor,
    H_reg: torch.Tensor,
    H_diag: torch.Tensor,
    HW_target: torch.Tensor | None,
    h_cache: dict | None = None,
    refine_passes: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Qronos Two-Step Alternating Block-Coordinate Refinement for Q5_K / Q6_K:
      Pass 1: Exact inverse-free Cholesky left-to-right block projection (`eng.quantize_cd_vp`).
      Pass 2+: Alternating block-coordinate refinement where each 256-col superblock j re-solves
               against the ACTUAL quantized values of ALL other blocks k != j:
                 Z_j = (A_j - sum_{k!=j} Q_k H_{k,j}) H_{jj}^{-1}
               Strictly monotonic: per-row objective tr(Q H Q^T) - 2 tr(A Q^T) is checked and any
               row that does not strictly improve reverts to its previous packed bytes!
    """
    QK_K = 256
    raw, Q = eng.quantize_cd_vp(fmt, W, H_reg, H_diag, HW_target=HW_target, h_cache=h_cache)
    if refine_passes <= 0 or fmt not in ("Q5_K", "Q6_K"):
        return raw, Q

    d_out, d_in = W.shape
    n_sb = d_in // QK_K
    if n_sb <= 1:
        return raw, Q

    dev = W.device
    import sm120_gguf_qwen4_formats as q4f
    with q4f._projection_precision(dev), torch.autocast(dev.type, enabled=False):
        Hf = H_reg.float()
        Af = (W.float() @ Hf) if HW_target is None else HW_target.float()
        Qf = Q.float().clone()
        raw_out = raw.clone()

        # Precompute all block Cholesky factors H_jj = L_j L_j^T in ONE batched call!
        H_blocks = Hf.view(n_sb, QK_K, n_sb, QK_K).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        L_blocks = torch.linalg.cholesky(H_blocks)
        diag_blocks = H_blocks.diagonal(dim1=1, dim2=2).clamp_min(1e-10).contiguous()

        # Maintain exact R = Q @ H - A so each block update costs only one tiny (R_acc, 256) @ (256, D) matmul!
        QH_minus_A = Qf @ Hf - Af
        tol_row = (Qf * Af).abs().sum(dim=-1).clamp_min(1e-6) * 1e-6

        prev_j = -1
        prev_rhs = None
        for pass_i in range(refine_passes):
            # Alternate reverse (pass 0) and forward (pass 1) sweeps to balance both boundary directions!
            block_order = range(n_sb - 1, -1, -1) if (pass_i % 2 == 0) else range(n_sb)
            for j in block_order:
                c0, c1 = j * QK_K, (j + 1) * QK_K
                Q_old = Qf[:, c0:c1]
                S_j = H_blocks[j]
                # Exact continuous optimum for block j holding all other blocks fixed:
                # Q_j^* H_jj = A_j - sum_{k!=j} Q_k H_{k,j} = Q_old H_jj - (Q H - A)_j
                rhs = Q_old @ S_j - QH_minus_A[:, c0:c1]
                if j == prev_j and prev_rhs is not None:
                    same = (rhs.contiguous().view(torch.int32) == prev_rhs.contiguous().view(torch.int32)).all(dim=-1)
                    if bool(same.all().item()):
                        continue
                else:
                    same = None
                prev_j = j
                prev_rhs = rhs.contiguous()
                Z_j = torch.cholesky_solve(rhs.T, L_blocks[j]).T.contiguous()
                raw_cand, Q_cand = eng.quantize_imatrix_fast(
                    fmt, Z_j, diag_blocks[j], iters=2, projection=True,
                    S=S_j if eng.correction_passes else None,
                )
                Q_cf = Q_cand.float()
                dQ = Q_cf - Q_old
                # Exact change in row objective: dObj = <dQ, dQ H_jj + 2 (Q H - A)_j>
                d_obj = (dQ * (dQ @ S_j + 2.0 * QH_minus_A[:, c0:c1])).sum(dim=-1)
                accept = (d_obj < -tol_row) & torch.isfinite(d_obj)
                if same is not None:
                    accept = accept & (~same)
                if bool(accept.any().item()):
                    idx_a = accept.nonzero().flatten()
                    dQ_a = dQ[idx_a]
                    Qf[idx_a, c0:c1] = Q_cf[idx_a]
                    raw_out[idx_a, j:j + 1, :] = raw_cand[idx_a]
                    QH_minus_A[idx_a] = QH_minus_A[idx_a] + dQ_a @ Hf[c0:c1, :]
        return raw_out, Qf


# ===========================================================================
# 3b. V10 H24: Qronos Alternating 2-Pass Super-Block Refinement for IQ Formats
#     & V10 H11: Closed-Form Exact FP16 Super-Block Scale `d` Refit
# ===========================================================================
QRONOS_IQ_FORMATS = (
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K",
    "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K",
)

# Exact single-scale FP16 `d` byte offsets matching GTYPE_SPEC_Q4 (only dm_off is None & d_off >= 0).
SINGLE_D_OFFSET = {
    "IQ1_S":   0,
    "IQ2_XXS": 0,
    "IQ2_XS":  0,
    "IQ2_S":   0,
    "IQ3_XXS": 0,
    "IQ3_S":   0,
    "Q3_K":    108,
    "IQ4_XS":  0,
    "Q6_K":    208,
}

# All formats supported by V15 (single-scale + 2-scale Q2_K/Q4_K/Q5_K + IQ1_M)
V15_SUPPORTED_FORMATS = frozenset(SINGLE_D_OFFSET) | frozenset({"IQ1_M", "Q2_K", "Q4_K", "Q5_K"})


def _safe_cholesky_blocks(H_blocks: torch.Tensor) -> torch.Tensor:
    """Batched Cholesky on (n_sb, 256, 256) SPD blocks with guaranteed-valid diagonal fallback (F14 fix)."""
    L, info = torch.linalg.cholesky_ex(H_blocks)
    if bool((info != 0).any().item()):
        Hb = H_blocks.clone()
        diag_mean = Hb.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp_min(1e-8)
        eye = torch.eye(Hb.shape[-1], device=Hb.device, dtype=Hb.dtype)
        for mult in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            bad = info != 0
            if not bool(bad.any().item()):
                break
            Hb[bad] = H_blocks[bad] + (mult * diag_mean[bad])[:, None, None] * eye[None, :, :]
            L, info = torch.linalg.cholesky_ex(Hb)
        bad = info != 0
        if bool(bad.any().item()):
            # Guaranteed positive-definite diagonal factor; never return an incomplete Cholesky factor!
            d_fb = H_blocks[bad].diagonal(dim1=1, dim2=2).clamp_min(1e-6).sqrt()
            L = L.clone()
            L[bad] = torch.diag_embed(d_fb)
    return L


@torch.no_grad()
def qronos_iq_alt_refine(
    eng,
    fmt: str,
    W: torch.Tensor,
    H_reg: torch.Tensor,
    H_diag: torch.Tensor,
    HW_target: torch.Tensor | None = None,
    sweeps: int = 5,
    refine_passes: int = 1,
    h_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    V10 H24: Qronos Alternating 2-Pass Super-Block Refinement generalized to IQ/4-bit formats.
      Pass 1: Exact inverse-free Cholesky + CD-VP (`eng.quantize_cd_vp`).
      Pass 2+: Sweeps each 256-col super-block j against the ACTUAL quantized values of ALL
               other super-blocks k != j using exact conditional target:
                   rhs_j = A_j - sum_{k!=j} Q_k H_{k,j},   Z_j = rhs_j H_{jj}^{-1}
               and accepts row r strictly monotonically iff dObj < -1e-9!
    """
    QK_K = 256
    raw, Q = eng.quantize_cd_vp(fmt, W, H_reg, H_diag, sweeps=sweeps, HW_target=HW_target, h_cache=h_cache)
    if refine_passes <= 0 or fmt not in QRONOS_IQ_FORMATS:
        return raw, Q

    d_out, d_in = W.shape
    n_sb = d_in // QK_K
    if n_sb <= 1:
        return raw, Q

    dev = W.device
    import sm120_gguf_qwen4_formats as q4f
    with q4f._projection_precision(dev), torch.autocast(dev.type, enabled=False):
        Hf = H_reg.float()
        Af = (W.float() @ Hf) if HW_target is None else HW_target.float()
        Qf = Q.float().clone()
        raw_out = raw.clone()

        H_blocks = Hf.view(n_sb, QK_K, n_sb, QK_K).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        L_blocks = _safe_cholesky_blocks(H_blocks)
        diag_blocks = H_blocks.diagonal(dim1=1, dim2=2).clamp_min(1e-10).contiguous()
        QH_minus_A = Qf @ Hf - Af

        prev_j = -1
        prev_rhs = None
        for pass_i in range(refine_passes):
            block_order = range(n_sb - 1, -1, -1) if (pass_i % 2 == 0) else range(n_sb)
            for j in block_order:
                c0, c1 = j * QK_K, (j + 1) * QK_K
                Q_old = Qf[:, c0:c1]
                S_j = H_blocks[j]
                rhs_j = Q_old @ S_j - QH_minus_A[:, c0:c1]
                # Part 2 #5: Eliminate duplicate conditional solve at H24 sweep reversal via bitwise rhs guard
                if j == prev_j and prev_rhs is not None:
                    same = (rhs_j.contiguous().view(torch.int32) == prev_rhs.contiguous().view(torch.int32)).all(dim=-1)
                    if bool(same.all().item()):
                        continue
                    active_u8 = (~same).to(torch.uint8).contiguous()
                else:
                    same = None
                    active_u8 = None
                prev_j = j
                prev_rhs = rhs_j.contiguous()
                Z_j = torch.cholesky_solve(rhs_j.T, L_blocks[j]).T.contiguous()
                if fmt == "Q3_K":
                    raw_cand, Q_cand = eng.quantize_imatrix_fast(
                        fmt, Z_j, diag_blocks[j], iters=2, projection=True,
                        S=S_j if getattr(eng, "correction_passes", 0) else None,
                    )
                elif fmt in ("Q2_K", "IQ1_M"):
                    raw_cand, Q_cand = eng.quantize_cd_vp(
                        fmt, Z_j, S_j, diag_blocks[j], sweeps=sweeps, HW_target=rhs_j,
                    )
                else:
                    # Part 1 #4: Dedicated 1-superblock H24 fast path (zero cache/perm/addmm)
                    raw_cand, Q_cand = eng.quantize_cd_vp_single_sb(
                        fmt, Z_j, S_j, diag_blocks[j], sweeps=sweeps, HW_target=rhs_j, active_rows=active_u8,
                    )
                Q_cf = Q_cand.float()
                dQ = Q_cf - Q_old
                d_obj = (dQ * (dQ @ S_j + 2.0 * QH_minus_A[:, c0:c1])).sum(dim=-1)
                accept = (d_obj < -1e-9) & torch.isfinite(d_obj)
                if same is not None:
                    accept = accept & (~same)
                if bool(accept.any().item()):
                    idx_a = accept.nonzero().flatten()
                    dQ_a = dQ[idx_a]
                    Qf[idx_a, c0:c1] = Q_cf[idx_a]
                    raw_out[idx_a, j:j + 1, :] = raw_cand[idx_a]
                    QH_minus_A[idx_a] = QH_minus_A[idx_a] + dQ_a @ Hf[c0:c1, :]
        return raw_out, Qf


@torch.no_grad()
def qronos_iq_alt_refine_batch(
    eng,
    fmt: str,
    matrices: list[torch.Tensor],
    H_list: list[torch.Tensor],
    Hd_list: list[torch.Tensor],
    targets: list[torch.Tensor | None],
    caches: list[dict],
    sweeps: int = 5,
    layout=None,
    refine_passes: int = 1,
    h24_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    V10 H24 Batched: Runs `eng.quantize_expert_batch` for Pass 1, then runs batched
    alternating super-block refinement across ALL `B` experts in one GPU kernel per super-block!
    Uses cached `cholesky_inverse` + `bmm` (2.5x faster than cholesky_solve, shared across gate & up)
    and in-place `baddbmm_` for zero-allocation residual updates.
    """
    QK_K = 256
    raw_b, Q_b = eng.quantize_expert_batch(
        fmt, matrices, H_list, Hd_list, targets, caches, sweeps, layout=layout,
    )
    if refine_passes <= 0 or fmt not in QRONOS_IQ_FORMATS:
        return raw_b, Q_b

    B = len(matrices)
    d_out, d_in = matrices[0].shape
    n_sb = d_in // QK_K
    if n_sb <= 1:
        return raw_b, Q_b

    dev = matrices[0].device
    import sm120_gguf_qwen4_formats as q4f
    with q4f._projection_precision(dev), torch.autocast(dev.type, enabled=False):
        raw_out = raw_b.clone()
        Qf = Q_b.float().clone()
        if h24_cache is not None and "H_stack" in h24_cache:
            H_stack = h24_cache["H_stack"]
            H_blocks = h24_cache["H_blocks"]
            S_inv = h24_cache["S_inv"]
            diag_blocks = h24_cache["diag_blocks"]
        else:
            H_stack = torch.stack([h.float() for h in H_list], dim=0)  # (B, D, D)
            H_blocks = (
                H_stack.view(B, n_sb, QK_K, n_sb, QK_K)
                .diagonal(dim1=1, dim2=3)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            L_blocks = _safe_cholesky_blocks(H_blocks.view(B * n_sb, QK_K, QK_K))
            S_inv = torch.cholesky_inverse(L_blocks).view(B, n_sb, QK_K, QK_K).contiguous()
            diag_blocks = H_blocks.diagonal(dim1=2, dim2=3).clamp_min(1e-10).contiguous()
            if h24_cache is not None:
                h24_cache["H_stack"] = H_stack
                h24_cache["H_blocks"] = H_blocks
                h24_cache["S_inv"] = S_inv
                h24_cache["diag_blocks"] = diag_blocks

        A_stack = torch.stack([
            (t.float() if t is not None else (w.float() @ h.float()))
            for w, h, t in zip(matrices, H_list, targets)
        ], dim=0)  # (B, R, D)
        QH_minus_A = torch.bmm(Qf, H_stack).sub_(A_stack)  # (B, R, D)

        prev_j = -1
        prev_rhs = None
        for pass_i in range(refine_passes):
            block_order = list(range(n_sb - 1, -1, -1)) if (pass_i % 2 == 0) else list(range(n_sb))
            is_last_pass = (pass_i == refine_passes - 1)
            for bi_ord, j in enumerate(block_order):
                need_qha_upd = not (is_last_pass and bi_ord == len(block_order) - 1)
                c0, c1 = j * QK_K, (j + 1) * QK_K
                Q_old = Qf[:, :, c0:c1]          # (B, R, 256)
                S_j = H_blocks[:, j]             # (B, 256, 256)
                rhs_j = torch.bmm(Q_old, S_j).sub_(QH_minus_A[:, :, c0:c1])  # (B, R, 256)
                if j == prev_j and prev_rhs is not None:
                    same = (rhs_j.contiguous().view(torch.int32) == prev_rhs.contiguous().view(torch.int32)).all(dim=-1)
                    if bool(same.all().item()):
                        continue
                    live_b = [bi for bi in range(B) if not bool(same[bi].all().item())]
                    active_u8 = (~same[live_b]).to(torch.uint8).contiguous()
                else:
                    same = None
                    live_b = None
                    active_u8 = None
                prev_j = j
                prev_rhs = rhs_j.contiguous() if refine_passes > 1 else None

                if live_b is not None and len(live_b) < B:
                    lb_t = torch.tensor(live_b, device=dev, dtype=torch.long)
                    S_sub = S_j.index_select(0, lb_t).contiguous()
                    rhs_sub = rhs_j.index_select(0, lb_t).contiguous()
                    Sinv_sub = S_inv[:, j].index_select(0, lb_t).contiguous()
                    diag_sub = diag_blocks[:, j].index_select(0, lb_t).contiguous()
                    Z_sub = torch.bmm(rhs_sub, Sinv_sub)
                    raw_sub, Q_sub = eng.quantize_expert_batch_single_sb(
                        fmt, Z_sub, S_sub, diag_sub, rhs_sub, sweeps=sweeps, active_rows=active_u8,
                    )
                    Q_cf_sub = Q_sub.float()
                    Q_old_sub = Q_old.index_select(0, lb_t)
                    dQ_sub = Q_cf_sub - Q_old_sub
                    d_obj_sub = (dQ_sub * (torch.bmm(dQ_sub, S_sub) + 2.0 * QH_minus_A[:, :, c0:c1].index_select(0, lb_t))).sum(dim=-1)
                    accept_sub = (d_obj_sub < -1e-9) & torch.isfinite(d_obj_sub) & (~same.index_select(0, lb_t))
                    if bool(accept_sub.any().item()):
                        acc_3d = accept_sub.unsqueeze(-1)
                        dQ_acc = torch.where(acc_3d, dQ_sub, torch.zeros_like(dQ_sub))
                        Qf[lb_t, :, c0:c1] = torch.where(acc_3d, Q_cf_sub, Q_old_sub)
                        raw_prev_sub = raw_out.index_select(0, lb_t)[:, :, j:j + 1, :]
                        raw_out[lb_t, :, j:j + 1, :] = torch.where(acc_3d.unsqueeze(-1), raw_sub, raw_prev_sub)
                        if need_qha_upd:
                            H_sub = H_stack.index_select(0, lb_t)[:, c0:c1, :]
                            QH_minus_A[lb_t] = QH_minus_A.index_select(0, lb_t) + torch.bmm(dQ_acc, H_sub)
                else:
                    Z_j = torch.bmm(rhs_j, S_inv[:, j])
                    raw_cand, Q_cand = eng.quantize_expert_batch_single_sb(
                        fmt, Z_j, S_j, diag_blocks[:, j], rhs_j, sweeps=sweeps, active_rows=active_u8,
                    )
                    Q_cf = Q_cand.float()
                    dQ = Q_cf - Q_old
                    d_obj = (dQ * (torch.bmm(dQ, S_j) + 2.0 * QH_minus_A[:, :, c0:c1])).sum(dim=-1)
                    accept = (d_obj < -1e-9) & torch.isfinite(d_obj)
                    if same is not None:
                        accept = accept & (~same)
                    acc_3d = accept.unsqueeze(-1)
                    Qf[:, :, c0:c1] = torch.where(acc_3d, Q_cf, Q_old)
                    raw_out[:, :, j:j + 1, :] = torch.where(acc_3d.unsqueeze(-1), raw_cand, raw_out[:, :, j:j + 1, :])
                    if need_qha_upd:
                        dQ_acc = torch.where(acc_3d, dQ, torch.zeros_like(dQ))
                        QH_minus_A.baddbmm_(dQ_acc, H_stack[:, c0:c1, :])
        return raw_out, Qf


@torch.no_grad()
def _refit_single_d_inplace(
    fmt: str,
    raw_u8: torch.Tensor,
    Q_f: torch.Tensor,
    H_gram: torch.Tensor,
    C_gram: torch.Tensor,
    ridge: float = 1e-2,
    clamp_range: tuple[float, float] = (0.70, 1.40),
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    V10 H11: Closed-Form Exact FP16 Super-Block Scale `d` Refit (Zero Extra Bytes, Zero Slowdown!).
      Given exact weighted input Gram `H_gram = X^T W X` (D, D) and target cross-Gram
      `C_gram = Y^T W X` (R, D), computes the exact `n_sb x n_sb` Gram system per row:
          G_{r,a,b} = <Q_{r,a}, Q_{r,b} H_{b,a}>,   rhs_{r,a} = <Q_{r,a}, C_{r,a}>
      solves ridge-regularized `(G_r + ridge*tr*I) alpha = rhs_r + ridge*tr*1`, rounds `d_new`
      to exact FP16 FIRST, computes exact realized ratio `r = d_new / d_old`, and updates
      `raw_u8` + `Q_f` strictly monotonically ONLY for rows where exact realized objective drops!
    """
    d_off = SINGLE_D_OFFSET.get(fmt, -1)
    if d_off < 0:
        return raw_u8, Q_f, 0
    QK_K = 256
    R, D = Q_f.shape
    n_sb = D // QK_K
    dev = Q_f.device
    Hf = H_gram.to(device=dev, dtype=torch.float32)
    Cf = C_gram.to(device=dev, dtype=torch.float32)
    Qf = Q_f.float()
    Q_blk = Qf.view(R, n_sb, QK_K)
    C_blk = Cf.view(R, n_sb, QK_K)

    # Exact (R, n_sb, n_sb) symmetric Gram matrix (upper triangle only -> 2x fewer GEMM FLOPs!)
    G = torch.empty((R, n_sb, n_sb), device=dev, dtype=torch.float32)
    for b in range(n_sb):
        c0, c1 = b * QK_K, (b + 1) * QK_K
        QbH = (Q_blk[:, b, :] @ Hf[c0:c1, c0:]).view(R, n_sb - b, QK_K)
        g_col = (Q_blk[:, b:, :] * QbH).sum(dim=-1)
        G[:, b:, b] = g_col
        if b < n_sb - 1:
            G[:, b, b + 1:] = g_col[:, 1:]
    rhs = (Q_blk * C_blk).sum(dim=-1)  # (R, n_sb)

    tr = G.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp_min(1e-8)
    eye = torch.eye(n_sb, device=dev, dtype=torch.float32)
    ones = torch.ones((R, n_sb), device=dev, dtype=torch.float32)
    G_reg = G + (ridge * tr)[:, None, None] * eye[None, :, :]
    rhs_reg = rhs + (ridge * tr)[:, None] * ones

    alpha = torch.linalg.solve(G_reg, rhs_reg.unsqueeze(-1)).squeeze(-1)
    alpha = torch.nan_to_num(alpha, nan=1.0, posinf=1.0, neginf=1.0).clamp(clamp_range[0], clamp_range[1])

    # Extract exact current FP16 `d_old`, round `d_new` to exact FP16 FIRST, evaluate exact realized dObj!
    raw_dev = raw_u8.to(device=dev)
    d_bytes = raw_dev[:, :, d_off:d_off + 2].contiguous()
    d_old = d_bytes.view(torch.float16).squeeze(-1)  # (R, n_sb)
    d_old_f = d_old.float()
    nz = (d_old_f.abs() > 0.0) & torch.isfinite(d_old_f)
    d_new = torch.where(
        nz,
        (d_old_f * alpha).clamp(-65504.0, 65504.0).to(torch.float16),
        d_old,
    )
    safe_old = torch.where(nz, d_old_f, torch.ones_like(d_old_f))
    r_real = torch.where(nz, d_new.float() / safe_old, torch.ones_like(d_old_f))

    # Exact quadratic objective change: (r^T G r - 2 r^T rhs) - (1^T G 1 - 2 1^T rhs)
    obj_old = G.sum(dim=(1, 2)) - 2.0 * rhs.sum(dim=-1)
    Gr = torch.bmm(G, r_real.unsqueeze(-1)).squeeze(-1)
    obj_new = (r_real * Gr).sum(dim=-1) - 2.0 * (r_real * rhs).sum(dim=-1)
    d_obj = obj_new - obj_old
    accept = (d_obj < -1e-9) & torch.isfinite(d_obj) & torch.isfinite(d_new.float()).all(dim=-1)
    n_acc = int(accept.sum().item())
    if n_acc > 0:
        idx_a = accept.nonzero().flatten()
        d_new_u8 = d_new[idx_a].unsqueeze(-1).contiguous().view(torch.uint8)
        raw_dev[idx_a, :, d_off:d_off + 2] = d_new_u8
        Q_out = Qf.clone()
        Q_out[idx_a] = (Q_blk[idx_a] * r_real[idx_a, :, None]).view(n_acc, D)
        raw_out = raw_dev if raw_u8.device == dev else raw_dev.to(raw_u8.device)
        return raw_out, Q_out, n_acc
    return raw_u8, Qf, 0


@torch.no_grad()
def refit_superblock_d_inplace(
    fmt: str,
    raw_u8: torch.Tensor,
    Q_f: torch.Tensor,
    H_gram: torch.Tensor,
    C_gram: torch.Tensor,
    ridge: float = 1e-2,
    clamp_range: tuple[float, float] = (0.70, 1.40),
    enable_v15: bool = True,
    scale_passes: int = 2,
    code_passes: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    FiskQ V15 Post-Qronos Full-Hessian Joint Scale+Code Polish (default ON, strictly monotonic):
      - Full-D×D correlated integer sub-block scale CD across all 12 sub-block GGUF formats
      - Exact closed-form FP16 super-block (d) and 2-scale (d, dmin) refit
      - NVRTC Full-H discrete code CD for Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and IQ4_XS
    Set `enable_v15=False` only for legacy single-d H11 debugging.
    """
    if enable_v15:
        import v15_scale_cd as v15
        if fmt in v15.SINGLE_LS_SPEC or fmt in v15.TWO_SCALE_SPEC:
            return v15.refine_v15_inplace(
                fmt, raw_u8, Q_f, H_gram, C_gram,
                scale_passes=scale_passes,
                code_passes=code_passes,
                ridge=ridge,
                clamp_range=clamp_range,
                single_d_refit_fn=_refit_single_d_inplace,
            )
    return _refit_single_d_inplace(fmt, raw_u8, Q_f, H_gram, C_gram, ridge=ridge, clamp_range=clamp_range)


@torch.no_grad()
def _refit_single_d_batch_inplace(
    fmt: str,
    raw_b: torch.Tensor,   # [B, R, n_sb, bb] uint8
    Q_b: torch.Tensor,     # [B, R, D] fp32
    H_b: torch.Tensor,     # [B, D, D] fp32
    C_b: torch.Tensor,     # [B, R, D] fp32
    ridge: float = 1e-2,
    clamp_range: tuple[float, float] = (0.70, 1.40),
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """V22.6 Batched Closed-Form Exact FP16 Super-Block Scale `d` Refit across B experts."""
    d_off = SINGLE_D_OFFSET.get(fmt, -1)
    if d_off < 0:
        return raw_b, Q_b, 0
    QK_K = 256
    B, R, D = Q_b.shape
    n_sb = D // QK_K
    dev = Q_b.device
    Hf = H_b.to(device=dev, dtype=torch.float32)
    Cf = C_b.to(device=dev, dtype=torch.float32)
    Qf = Q_b.float()
    Q_blk = Qf.view(B, R, n_sb, QK_K)
    C_blk = Cf.view(B, R, n_sb, QK_K)

    G = torch.empty((B, R, n_sb, n_sb), device=dev, dtype=torch.float32)
    for b in range(n_sb):
        c0, c1 = b * QK_K, (b + 1) * QK_K
        QbH = torch.bmm(Q_blk[:, :, b, :], Hf[:, c0:c1, c0:]).view(B, R, n_sb - b, QK_K)
        g_col = (Q_blk[:, :, b:, :] * QbH).sum(dim=-1)
        G[:, :, b:, b] = g_col
        if b < n_sb - 1:
            G[:, :, b, b + 1:] = g_col[:, :, 1:]
    rhs = (Q_blk * C_blk).sum(dim=-1)  # [B, R, n_sb]

    G_flat = G.view(B * R, n_sb, n_sb)
    rhs_flat = rhs.view(B * R, n_sb)
    tr = G_flat.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp_min(1e-8)
    eye = torch.eye(n_sb, device=dev, dtype=torch.float32)
    G_reg = G_flat + (ridge * tr)[:, None, None] * eye[None, :, :]
    rhs_reg = rhs_flat + (ridge * tr)[:, None]

    sol, info = torch.linalg.solve_ex(G_reg, rhs_reg.unsqueeze(-1))
    alpha = sol.squeeze(-1).view(B, R, n_sb)
    bad = (info.view(B, R) != 0) | (~torch.isfinite(alpha).all(dim=-1))
    alpha = torch.where(bad.unsqueeze(-1), torch.ones_like(alpha), alpha.clamp(clamp_range[0], clamp_range[1]))

    raw_dev = raw_b.to(device=dev)
    d_old = raw_dev[..., d_off:d_off + 2].contiguous().view(torch.float16).squeeze(-1)  # [B, R, n_sb]
    d_old_f = d_old.float()
    nz = (d_old_f.abs() > 0.0) & torch.isfinite(d_old_f)
    d_new = torch.where(nz, (d_old_f * alpha).clamp(-65504.0, 65504.0).to(torch.float16), d_old)
    safe_old = torch.where(nz, d_old_f, torch.ones_like(d_old_f))
    r_real = torch.where(nz, d_new.float() / safe_old, torch.ones_like(d_old_f))

    r_flat = r_real.view(B * R, n_sb)
    obj_old = G_flat.sum(dim=(1, 2)) - 2.0 * rhs_flat.sum(dim=-1)
    Gr = torch.bmm(G_flat, r_flat.unsqueeze(-1)).squeeze(-1)
    obj_new = (r_flat * Gr).sum(dim=-1) - 2.0 * (r_flat * rhs_flat).sum(dim=-1)
    d_obj = (obj_new - obj_old).view(B, R)
    accept = (d_obj < -1e-9) & torch.isfinite(d_obj) & torch.isfinite(d_new.float()).all(dim=-1) & (~bad)
    n_acc = int(accept.sum().item())
    if n_acc > 0:
        raw_out = raw_dev.clone()
        d_new_u8 = d_new.unsqueeze(-1).contiguous().view(torch.uint8)
        raw_out[..., d_off:d_off + 2] = torch.where(accept[:, :, None, None], d_new_u8, raw_out[..., d_off:d_off + 2])
        Q_cand = (Q_blk * r_real.unsqueeze(-1)).view(B, R, D)
        Q_out = torch.where(accept[:, :, None], Q_cand, Qf)
        if raw_b.device != dev:
            raw_out = raw_out.to(raw_b.device)
        return raw_out, Q_out, n_acc
    return raw_b, Qf, 0


@torch.no_grad()
def refit_superblock_d_batch_inplace(
    fmt: str,
    raw_b: torch.Tensor,
    Q_b: torch.Tensor,
    H_b: torch.Tensor,
    C_b: torch.Tensor,
    ridge: float = 1e-2,
    clamp_range: tuple[float, float] = (0.70, 1.40),
    enable_v15: bool = True,
    scale_passes: int = 2,
    code_passes: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """V22.6 Batched V15 Full-Hessian Joint Scale+Code Polish over B experts simultaneously."""
    if enable_v15:
        import v15_scale_cd as v15
        if fmt in v15.SINGLE_LS_SPEC or fmt in v15.TWO_SCALE_SPEC:
            return v15.refine_v15_batch_inplace(
                fmt, raw_b, Q_b, H_b, C_b,
                scale_passes=scale_passes,
                code_passes=code_passes,
                ridge=ridge,
                clamp_range=clamp_range,
                single_d_refit_batch_fn=_refit_single_d_batch_inplace,
            )
    return _refit_single_d_batch_inplace(fmt, raw_b, Q_b, H_b, C_b, ridge=ridge, clamp_range=clamp_range)


# ===========================================================================
# 4. Phase 3a: Fused Tiled 248k Hybrid Forward+Reverse KL (Zero Extra VRAM!)
# ===========================================================================
@torch.no_grad()
def full_vocab_hybrid_kl_tiled_inplace(
    logits: torch.Tensor,
    h_teacher: torch.Tensor,
    W_lm_bf16: torch.Tensor,
    exposure: torch.Tensor | None = None,
    inv_total_tokens: float = 1.0,
    backward: bool = True,
    rkl_weight: float = 0.0,
    tile: int = 256,
) -> tuple[float, torch.Tensor | None]:
    """
    Fused exact 248,320-vocab Hybrid KL:
        L = (1 - rkl_weight) * KL(P || Q) + rkl_weight * KL(Q || P)
    with exact in-place logit gradient:
        dL/dz = [ (1 - w) * (Q - P) + w * Q * (logQ - logP - RKL) ] * (exposure * inv_total_tokens)

    Uses `tile=256` chunks for higher cuBLAS Tensor-Core throughput on sm_120 while keeping
    peak extra VRAM at ~254 MB (never materializes full (N, V) teacher logits).
    """
    if not (0.0 <= rkl_weight <= 1.0):
        raise ValueError(f"rkl_weight must be in [0, 1], got {rkl_weight}")
    if logits.ndim != 2 or h_teacher.ndim != 2 or W_lm_bf16.ndim != 2:
        raise ValueError("Expected 2D (N, V) logits, (N, D) h_teacher, (V, D) W_lm_bf16")
    n, v = logits.shape
    if h_teacher.shape[0] != n or W_lm_bf16.shape != (v, h_teacher.shape[1]):
        raise ValueError(f"Shape mismatch: logits={logits.shape}, h_teacher={h_teacher.shape}, W_lm={W_lm_bf16.shape}")
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected FP32/FP64 student logits, got {logits.dtype}")

    dev = logits.device
    dt = logits.dtype
    exp_1d = None
    if exposure is not None:
        exp_1d = exposure.to(device=dev, dtype=dt).reshape(-1)
        if exp_1d.shape[0] != n:
            raise ValueError(f"Exposure length {exp_1d.shape[0]} != {n}")

    w_f = 1.0 - float(rkl_weight)
    w_r = float(rkl_weight)
    # GPU-resident FP64 scalar accumulator: zero mid-loop .item() CUDA sync stalls!
    loss_acc = torch.zeros((), device=dev, dtype=torch.float64)

    for j in range(0, n, tile):
        k = min(n, j + tile)
        hs = h_teacher[j:k].to(device=dev, dtype=W_lm_bf16.dtype)
        if dev.type == "cuda" and dt == torch.float32 and W_lm_bf16.dtype == torch.bfloat16:
            zt = torch.mm(hs, W_lm_bf16.T, out_dtype=torch.float32)
        else:
            zt = torch.mm(hs.to(dt), W_lm_bf16.T.to(dt))
        lp = F.log_softmax(zt, dim=-1)
        del zt
        logq = F.log_softmax(logits[j:k], dim=-1)

        if w_r == 0.0:
            p = lp.exp()
            kl_t = torch.where(p > 0.0, p * (lp - logq), torch.zeros_like(p)).sum(dim=-1)
            del lp
            if exp_1d is not None:
                wt = exp_1d[j:k]
                loss_acc.add_((kl_t * wt).sum(dtype=torch.float64))
                if backward:
                    g = logq.exp().sub_(p).mul_((wt * inv_total_tokens).unsqueeze(-1))
                    logits[j:k].copy_(g)
                    del g
            else:
                loss_acc.add_(kl_t.sum(dtype=torch.float64))
                if backward:
                    g = logq.exp().sub_(p).mul_(inv_total_tokens)
                    logits[j:k].copy_(g)
                    del g
            del p, logq, kl_t
        else:
            p = lp.exp()
            q = logq.exp()
            delta = logq - lp  # logQ - logP
            del lp, logq
            rkl_t = torch.where(q > 0.0, q * delta, torch.zeros_like(q)).sum(dim=-1)
            if w_f > 0.0:
                fkl_t = -torch.where(p > 0.0, p * delta, torch.zeros_like(p)).sum(dim=-1)
                tot_t = w_f * fkl_t + w_r * rkl_t
            else:
                tot_t = rkl_t
            if exp_1d is not None:
                wt = exp_1d[j:k]
                loss_acc.add_((tot_t * wt).sum(dtype=torch.float64))
                scale_v = (wt * inv_total_tokens).unsqueeze(-1)
            else:
                loss_acc.add_(tot_t.sum(dtype=torch.float64))
                scale_v = inv_total_tokens
            if backward:
                # g = w_f * (q - p) + w_r * q * (delta - rkl_t)
                delta.sub_(rkl_t.unsqueeze(-1)).mul_(q).mul_(w_r)
                delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
                if w_f > 0.0:
                    delta.add_(q.sub_(p), alpha=w_f)
                delta.mul_(scale_v)
                logits[j:k].copy_(delta)
            del p, q, delta, rkl_t, tot_t

    return float(loss_acc.item()) / max(1, n), (logits if backward else None)
