"""
High-Throughput Grouped-GEMM MoE Dispatcher (`torch._grouped_mm`) for FiskQ.

Eliminates the `for eid in range(n_experts)` Python dispatch loop during:
  - Reverse-mode KL-Fisher sensitivity profiling (forward + backward)
  - Stage 2 end-to-end KL recovery (forward + backward with per-expert `s_exp` scaling)
  - Teacher cache & held-out KL evaluation (forward)

Supports:
  - 2-matrix MoE (`act="relu2"` for Nemotron-H / Cascade-3; `act="softcap_relu2"` for NemoChonk)
  - 3-matrix SwiGLU MoE (`act="swiglu"` for Qwen4 / MiniCPM5)
  - Automatic fallback to `.unbind(0)` per-expert dispatch on CPU or older PyTorch/GPU builds.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _can_use_grouped_mm(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not (x.is_cuda and w.is_cuda and hasattr(torch, "_grouped_mm")):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or w.dtype != x.dtype:
        return False
    # CUTLASS grouped GEMM requires 8-element alignment on inner/outer dims
    if (x.shape[-1] % 8) != 0 or (w.shape[-1] % 8) != 0 or (w.shape[-2] % 8) != 0:
        return False
    maj, _ = torch.cuda.get_device_capability(x.device)
    return maj >= 8


def _apply_act_2mat(h: torch.Tensor, act: str, relu_clamp: float) -> torch.Tensor:
    if act == "relu2":
        return F.relu(h).pow(2)
    if act == "softcap_relu2":
        return F.relu(relu_clamp * torch.tanh(h / relu_clamp)).pow(2)
    raise ValueError(f"Unsupported 2-matrix activation: {act}")


def grouped_moe_ffn(
    x_flat: torch.Tensor,              # [N, D_in] BF16/FP16
    top_idx: torch.Tensor,             # [N, K] int64 expert indices
    top_w: torch.Tensor,               # [N, K] float32 routing weights
    w_up: torch.Tensor,                # [E, I, D_in]
    w_down: torch.Tensor,              # [E, D_out, I]
    *,
    w_gate: torch.Tensor | None = None,# [E, I, D_in] for SwiGLU (None for 2-matrix MoE)
    s_exp: torch.Tensor | None = None, # [E] optional Stage 2 per-expert output scale
    s_up_row: torch.Tensor | None = None,  # [E, I] optional Stage 2 per-expert per-row up scale
    s_dn_row: torch.Tensor | None = None,  # [E, D_out] optional Stage 2 per-expert per-row down scale
    act: str = "relu2",                # "relu2" | "softcap_relu2" | "swiglu"
    relu_clamp: float = 16.0,
    force_fallback: bool = False,
) -> torch.Tensor:
    """Compute routed MoE output [N, D_out] with identical numerics and gradients to per-expert loop."""
    N = x_flat.shape[0]
    K = top_idx.shape[1]
    E = w_up.shape[0]
    D_out = w_down.shape[1]
    dev = x_flat.device

    flat_e = top_idx.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    flat_wt = top_w.reshape(-1).float()
    order = torch.argsort(flat_e)
    e_s = flat_e[order]
    t_s = flat_tok[order]
    w_s = flat_wt[order]

    s_exp_c = s_exp.clamp(0.5, 2.0).float() if s_exp is not None else None
    s_up_c = s_up_row.clamp(0.5, 2.0).float() if s_up_row is not None else None
    s_dn_c = s_dn_row.clamp(0.5, 2.0).float() if s_dn_row is not None else None

    if not force_fallback and _can_use_grouped_mm(x_flat, w_up) and _can_use_grouped_mm(x_flat, w_down):
        try:
            offs = torch.bincount(e_s, minlength=E).cumsum(0, dtype=torch.int32)
            x_perm = x_flat.index_select(0, t_s)

            if act == "swiglu":
                assert w_gate is not None, "w_gate is required for act='swiglu'"
                g = torch._grouped_mm(x_perm, w_gate.transpose(-1, -2), offs=offs)
                u = torch._grouped_mm(x_perm, w_up.transpose(-1, -2), offs=offs)
                if s_up_c is not None:
                    u = (u.float() * s_up_c.index_select(0, e_s)).to(u.dtype)
                h = F.silu(g) * u
            else:
                u = torch._grouped_mm(x_perm, w_up.transpose(-1, -2), offs=offs)
                if s_up_c is not None:
                    u = (u.float() * s_up_c.index_select(0, e_s)).to(u.dtype)
                h = _apply_act_2mat(u, act, relu_clamp)

            y_perm = torch._grouped_mm(h, w_down.transpose(-1, -2), offs=offs).float()
            if s_dn_c is not None:
                y_perm = y_perm * s_dn_c.index_select(0, e_s)
            if s_exp_c is not None:
                y_perm = y_perm * s_exp_c.index_select(0, e_s).unsqueeze(-1)

            acc = torch.zeros((N, D_out), device=dev, dtype=torch.float32)
            acc.index_add_(0, t_s, y_perm * w_s.unsqueeze(-1))
            return acc.to(x_flat.dtype)
        except RuntimeError:
            # Clean fallback if a specific GPU/PyTorch build rejects a grouped_mm shape
            pass

    # Reference .unbind(0) fallback (avoids SelectBackward0 zero-scatter OOM!)
    counts = torch.bincount(e_s, minlength=E).cpu().tolist()
    up_list = w_up.unbind(0)
    dn_list = w_down.unbind(0)
    gt_list = w_gate.unbind(0) if w_gate is not None else None
    acc = torch.zeros((N, D_out), device=dev, dtype=torch.float32)
    pos = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tids = t_s[pos : pos + cnt]
        wts = w_s[pos : pos + cnt]
        pos += cnt
        xe = x_flat.index_select(0, tids)
        if act == "swiglu":
            assert gt_list is not None
            ue = F.linear(xe, up_list[eid])
            if s_up_c is not None:
                ue = (ue.float() * s_up_c[eid]).to(ue.dtype)
            h = F.silu(F.linear(xe, gt_list[eid])) * ue
        else:
            ue = F.linear(xe, up_list[eid])
            if s_up_c is not None:
                ue = (ue.float() * s_up_c[eid]).to(ue.dtype)
            h = _apply_act_2mat(ue, act, relu_clamp)
        ye = F.linear(h, dn_list[eid]).float()
        if s_dn_c is not None:
            ye = ye * s_dn_c[eid]
        if s_exp_c is not None:
            ye = ye * s_exp_c[eid]
        acc.index_add_(0, tids, ye * wts.unsqueeze(-1))
    return acc.to(x_flat.dtype)
