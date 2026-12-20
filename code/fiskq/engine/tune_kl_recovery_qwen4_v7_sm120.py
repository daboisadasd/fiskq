"""
Qwen4-35B-A3B (`qwen4_exp`) Stage 2 v7 End-to-End KL Recovery Tuner (`tune_kl_recovery_qwen4_v7_sm120.py`):
  100% Stock Mainline GGUF drop-in replacement for Strata `trunk40.gguf` (<= 14.02 GiB)
  with untouched 20.27 GB `Qwen4-35B-A3B-ngram-BF16.gguf` PLE Engram sidecar!

  v7 Upgrades over v6:
    1. 2.2x Wider & Diverse Distillation Corpus: 496x512 FineWeb-Edu + 48x512 On-Policy Student GKD
       (80/20 batch mix, 32 steps x 16 seqs = 512 seqs -> eliminates v6 Step-16 overfitting!).
    2. End-to-End Sub-Block Integer Scale `ls` STE (`--tune-ls`) across ALL 10 stock IQ/K formats
       on BOTH 40 dense layers AND all 120 3D MoE expert tensors (~1.05B extra stock-GGUF params,
       0 extra GGUF bytes, 0 extra matmuls in backward!).
    3. Per-Expert Masked AdamW (for both FP16 d/dmin AND sub-block `ls` STE): tracks per-expert hit
       steps, skips anchor decay on unvisited experts, and normalizes per-expert RMS epsilon so
       rare experts converge cleanly without being drowned out by popular experts!
    4. Tunes `shared_expert_gate` alongside HC norms, Q/K norms, DeltaNet `dt_bias`/`A_log`/
       `ssm_norm`/`conv1d`, and `output_hc_norm`, plus Scale Soup EMA gated on held-out `val_FW`.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
import shutil
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import build_qwen38_v2_sm120 as v2
import build_qwen4_v6_sm120 as q4b
import tune_kl_recovery_sm120 as tkr
import tune_kl_recovery_v5_sm120 as tkr5
import tune_kl_recovery_v6_sm120 as tkr6
import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
import v6_subblock_lmhead_tune as v6sub
torch.set_float32_matmul_precision("high")
QK_K = 256


@torch.no_grad()
def read_gguf_quant_v7(path: str, data_start: int, tmap: dict, name: str, fh=None):
    """Reads 2D or 3D quantized GGUF tensor into regular pageable CPU uint8 (no 13.6 GB kernel pin lock!)."""
    dims, gt, off = tmap[name]
    fmt, blk_bytes, d_off, dm_off = tkrq4.GTYPE_SPEC_Q4[gt]
    qk = q4f.FORMAT_META_QWEN4[fmt]["qk"]
    d_in = int(dims[0])
    n_blk = d_in // qk
    outer = [int(d) for d in reversed(dims[1:])]
    nbytes = math.prod(outer) * n_blk * blk_bytes
    if fh is not None:
        fh.seek(data_start + off)
        buf = bytearray(fh.read(nbytes))
    else:
        with open(path, "rb") as f:
            f.seek(data_start + off)
            buf = bytearray(f.read(nbytes))
    raw = torch.frombuffer(buf, dtype=torch.uint8).reshape(*outer, n_blk, blk_bytes).clone()
    return raw, fmt, d_off, dm_off


@torch.no_grad()
def compute_ls_inv_tensor(raw_u8: torch.Tensor, fmt: str, device: torch.device, is_two: bool = False, sd_q=None):
    """Extracts integer ls from 2D or 3D raw_u8 and returns (ls_inv_gpu, n_sub, sub_len)."""
    if fmt not in v6sub.SUBBLOCK_LS_SPEC:
        return None, 0, 0
    n_sub, sub_len, a, b, _, _ = v6sub.SUBBLOCK_LS_SPEC[fmt]
    orig_outer = raw_u8.shape[:-2]
    n_sb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
    ls_i = v6sub.extract_subblock_ls(raw_u8.view(-1, n_sb, bb), fmt).to(device=device, dtype=torch.float32)
    denom = a * ls_i + b
    ls_inv = torch.where(denom.abs() > 1e-6, a / denom, torch.zeros_like(denom)).view(*orig_outer, n_sb, n_sub)
    if is_two and sd_q is not None:
        off = 80 if fmt == "Q2_K" else 0
        d0 = raw_u8[..., off:off+2].contiguous().view(torch.float16).squeeze(-1).float()
        effective = (d0 * sd_q).clamp(-65504, 65504).half().float()
        ls_inv = ls_inv * torch.where(d0 != 0, effective / d0, 0.0).unsqueeze(-1)
    ls_inv = v6sub.add_zero_scale_basis(raw_u8, fmt, ls_i, ls_inv, sd_q)
    return ls_inv, n_sub, sub_len


# ---------------------------------------------------------------------------
# Zero-Extra-Matmul Sparse MoE Scale + Sub-Block `ls` STE Autograd Function!
# ---------------------------------------------------------------------------
class _ScaledMoEExpertsV7Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, top_k_index, top_k_weights,
        Wg, Wu, Wd,
        Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
        sd_g, sdm_g, ls_g, sd_u, sdm_u, ls_u, sd_d, sdm_d, ls_d,
        inv_g, inv_u, inv_d,
        ls_inv_g, ls_inv_u, ls_inv_d,
        sub_g, sub_u, sub_d,
    ):
        T_tot, D = x.shape
        K = top_k_index.shape[1]
        n_exp = Wg.shape[0]
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            flat_tok = torch.arange(T_tot, device=x.device).unsqueeze(1).expand(-1, K).reshape(-1)
            flat_w = top_k_weights.reshape(-1).to(x.dtype)
            order = torch.argsort(flat_e)
            se, stok, sw = flat_e[order], flat_tok[order], flat_w[order]
            counts = torch.bincount(se, minlength=n_exp).cpu().tolist()
            offsets = [0]
            for c in counts:
                offsets.append(offsets[-1] + c)

        out = torch.zeros_like(x)
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids = stok[c0:c1]
            xe = x[t_ids]
            ae = F.silu(F.linear(xe, Wg[ei])) * F.linear(xe, Wu[ei])
            ye = F.linear(ae, Wd[ei]) * sw[c0:c1].unsqueeze(-1)
            out.index_add_(0, t_ids, ye.to(out.dtype))

        ctx.save_for_backward(
            x, stok, sw, order, Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
            inv_g, inv_u, inv_d,
        )
        ctx.ls_bases = ls_inv_g, ls_inv_u, ls_inv_d
        ctx.offsets = offsets
        ctx.route_shape = top_k_weights.shape
        ctx.has_g = (Wg_n is not None and sdm_g is not None)
        ctx.has_u = (Wu_n is not None and sdm_u is not None)
        ctx.has_d = (Wd_n is not None and sdm_d is not None)
        ctx.w_ls_g = (ls_g is not None and ls_inv_g is not None)
        ctx.w_ls_u = (ls_u is not None and ls_inv_u is not None)
        ctx.w_ls_d = (ls_d is not None and ls_inv_d is not None)
        ctx.sub_g, ctx.sub_u, ctx.sub_d = sub_g, sub_u, sub_d
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x, stok, sw, order, Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
         inv_g, inv_u, inv_d) = ctx.saved_tensors
        ls_inv_g, ls_inv_u, ls_inv_d = ctx.ls_bases
        offsets = ctx.offsets
        n_exp, inter, D = Wg.shape
        n_sb_in = D // QK_K
        n_sb_dn = inter // QK_K
        ns_g, sl_g = ctx.sub_g
        ns_u, sl_u = ctx.sub_u
        ns_d, sl_d = ctx.sub_d

        grad_x = torch.zeros_like(x)
        grad_route = torch.empty_like(sw)
        g_sd_g = torch.zeros((n_exp, inter, n_sb_in), device=x.device, dtype=torch.float32)
        g_sdm_g = torch.zeros_like(g_sd_g) if ctx.has_g else None
        g_ls_g = torch.zeros((n_exp, inter, n_sb_in, ns_g), device=x.device, dtype=torch.float32) if ctx.w_ls_g else None

        g_sd_u = torch.zeros((n_exp, inter, n_sb_in), device=x.device, dtype=torch.float32)
        g_sdm_u = torch.zeros_like(g_sd_u) if ctx.has_u else None
        g_ls_u = torch.zeros((n_exp, inter, n_sb_in, ns_u), device=x.device, dtype=torch.float32) if ctx.w_ls_u else None

        g_sd_d = torch.zeros((n_exp, D, n_sb_dn), device=x.device, dtype=torch.float32)
        g_sdm_d = torch.zeros_like(g_sd_d) if ctx.has_d else None
        g_ls_d = torch.zeros((n_exp, D, n_sb_dn, ns_d), device=x.device, dtype=torch.float32) if ctx.w_ls_d else None

        go_bf = grad_out.to(torch.bfloat16)
        x_bf = x.to(torch.bfloat16)
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids = stok[c0:c1]
            we = sw[c0:c1].to(torch.float32).unsqueeze(-1)
            xe = x_bf[t_ids]
            ge = F.linear(xe, Wg[ei])
            ue = F.linear(xe, Wu[ei])
            silu = F.silu(ge)
            ae_bf = silu * ue
            expert_out = F.linear(ae_bf, Wd[ei])
            grad_route[order[c0:c1]] = (go_bf[t_ids] * expert_out).sum(-1)
            gy_e = (go_bf[t_ids].float() * we).to(torch.bfloat16)

            # Down proj backward (zero extra matmul for ls!)
            gWd = torch.mm(gy_e.T, ae_bf, out_dtype=torch.float32)
            if ctx.has_d:
                if ctx.w_ls_d:
                    pp = (gWd.view(D, n_sb_dn, ns_d, sl_d) * Wd_p[ei].view(D, n_sb_dn, ns_d, sl_d)).sum(dim=-1, dtype=torch.float32)
                    g_sd_d[ei] = pp.sum(dim=-1)
                    g_ls_d[ei] = v6sub.subblock_gradient(ls_inv_d, ei * D, pp, gWd)
                else:
                    g_sd_d[ei] = (gWd.view(D, n_sb_dn, QK_K) * Wd_p[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1, dtype=torch.float32)
                g_sdm_d[ei] = (gWd.view(D, n_sb_dn, QK_K) * Wd_n[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1, dtype=torch.float32)
            else:
                if ctx.w_ls_d:
                    pw = (gWd.view(D, n_sb_dn, ns_d, sl_d) * Wd[ei].view(D, n_sb_dn, ns_d, sl_d)).sum(dim=-1, dtype=torch.float32)
                    g_sd_d[ei] = pw.sum(dim=-1) * inv_d[ei]
                    g_ls_d[ei] = v6sub.subblock_gradient(ls_inv_d, ei * D, pw, gWd)
                else:
                    g_sd_d[ei] = (gWd.view(D, n_sb_dn, QK_K) * Wd[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1, dtype=torch.float32) * inv_d[ei]
            del gWd

            ga = torch.mm(gy_e, Wd[ei])
            gu_e = ga * silu
            gg_e = torch.ops.aten.silu_backward(ga * ue, ge)
            # Gate proj backward
            gWg = torch.mm(gg_e.T, xe, out_dtype=torch.float32)
            if ctx.has_g:
                if ctx.w_ls_g:
                    pp = (gWg.view(inter, n_sb_in, ns_g, sl_g) * Wg_p[ei].view(inter, n_sb_in, ns_g, sl_g)).sum(dim=-1, dtype=torch.float32)
                    g_sd_g[ei] = pp.sum(dim=-1)
                    g_ls_g[ei] = v6sub.subblock_gradient(ls_inv_g, ei * inter, pp, gWg)
                else:
                    g_sd_g[ei] = (gWg.view(inter, n_sb_in, QK_K) * Wg_p[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32)
                g_sdm_g[ei] = (gWg.view(inter, n_sb_in, QK_K) * Wg_n[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32)
            else:
                if ctx.w_ls_g:
                    pw = (gWg.view(inter, n_sb_in, ns_g, sl_g) * Wg[ei].view(inter, n_sb_in, ns_g, sl_g)).sum(dim=-1, dtype=torch.float32)
                    g_sd_g[ei] = pw.sum(dim=-1) * inv_g[ei]
                    g_ls_g[ei] = v6sub.subblock_gradient(ls_inv_g, ei * inter, pw, gWg)
                else:
                    g_sd_g[ei] = (gWg.view(inter, n_sb_in, QK_K) * Wg[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32) * inv_g[ei]
            del gWg

            # Up proj backward
            gWu = torch.mm(gu_e.T, xe, out_dtype=torch.float32)
            if ctx.has_u:
                if ctx.w_ls_u:
                    pp = (gWu.view(inter, n_sb_in, ns_u, sl_u) * Wu_p[ei].view(inter, n_sb_in, ns_u, sl_u)).sum(dim=-1, dtype=torch.float32)
                    g_sd_u[ei] = pp.sum(dim=-1)
                    g_ls_u[ei] = v6sub.subblock_gradient(ls_inv_u, ei * inter, pp, gWu)
                else:
                    g_sd_u[ei] = (gWu.view(inter, n_sb_in, QK_K) * Wu_p[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32)
                g_sdm_u[ei] = (gWu.view(inter, n_sb_in, QK_K) * Wu_n[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32)
            else:
                if ctx.w_ls_u:
                    pw = (gWu.view(inter, n_sb_in, ns_u, sl_u) * Wu[ei].view(inter, n_sb_in, ns_u, sl_u)).sum(dim=-1, dtype=torch.float32)
                    g_sd_u[ei] = pw.sum(dim=-1) * inv_u[ei]
                    g_ls_u[ei] = v6sub.subblock_gradient(ls_inv_u, ei * inter, pw, gWu)
                else:
                    g_sd_u[ei] = (gWu.view(inter, n_sb_in, QK_K) * Wu[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1, dtype=torch.float32) * inv_u[ei]
            del gWu

            gx_e = torch.mm(gg_e, Wg[ei]) + torch.mm(gu_e, Wu[ei])
            grad_x.index_add_(0, t_ids, gx_e.to(grad_x.dtype))

        return (
            grad_x, None, grad_route.view(ctx.route_shape),
            None, None, None,
            None, None, None, None, None, None,
            g_sd_g, g_sdm_g, g_ls_g, g_sd_u, g_sdm_u, g_ls_u, g_sd_d, g_sdm_d, g_ls_d,
            None, None, None,
            None, None, None,
            None, None, None,
        )


class QuantScaledMoEExpertsV7(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _ScaledMoEExpertsV7Fn.apply(hidden_states, top_k_index, top_k_weights, *self.args)


# ---------------------------------------------------------------------------
# Per-Expert Masked AdamW for 3D MoE FP16 Scales AND Sub-Block `ls` STE!
# ---------------------------------------------------------------------------
@torch.no_grad()
def masked_moe_adamw_step(
    p_cpu: torch.Tensor, g_gpu: torch.Tensor, m_cpu_bf: torch.Tensor, v_cpu_bf: torch.Tensor,
    exp_steps: torch.Tensor, lr: float, anchor_wd: float = 0.02, anchor_scalar: float = 1.0,
    rms_eps_ratio: float = 0.25, clamp_range=(0.50, 1.50),
):
    """Updates ONLY experts that received non-zero gradients with per-expert step & per-expert RMS eps!"""
    beta1, beta2, eps = 0.85, 0.98, 1e-8
    dev = g_gpu.device
    g = torch.nan_to_num(g_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)
    hit = (g.abs().amax(dim=(1, 2)) > 0.0)
    if not bool(hit.any().item()):
        return
    hit_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
    hit_st = hit_idx.to(exp_steps.device)
    exp_steps[hit_st] += 1
    st = exp_steps[hit_st].to(device=dev, dtype=torch.float32)
    bc1 = (1.0 - (beta1 ** st)).view(-1, 1, 1)
    bc2_s = (1.0 - (beta2 ** st)).sqrt().view(-1, 1, 1)

    hit_p = hit_idx.to(p_cpu.device)
    hit_m = hit_idx.to(m_cpu_bf.device)
    hit_v = hit_idx.to(v_cpu_bf.device)
    p_h = p_cpu[hit_p].to(device=dev, dtype=torch.float32)
    m_h = m_cpu_bf[hit_m].to(device=dev, dtype=torch.float32)
    v_h = v_cpu_bf[hit_v].to(device=dev, dtype=torch.float32)
    g_h = g[hit_idx]

    m_h.mul_(beta1).add_(g_h, alpha=1.0 - beta1)
    v_h.mul_(beta2).addcmul_(g_h, g_h, value=1.0 - beta2)
    vhat = v_h.sqrt().div_(bc2_s)
    # Per-expert RMS floor -> rare experts are never crushed by popular experts!
    v_floor = (rms_eps_ratio * vhat.mean(dim=(1, 2), keepdim=True)).clamp(min=eps)
    denom = vhat.add_(v_floor)
    if anchor_wd > 0.0:
        p_h.sub_(p_h - anchor_scalar, alpha=lr * anchor_wd)
    p_h.sub_((lr / bc1) * (m_h / denom))
    p_h.clamp_(clamp_range[0], clamp_range[1])

    p_cpu[hit_p] = p_h.to(p_cpu.device, dtype=p_cpu.dtype)
    m_cpu_bf[hit_m] = m_h.to(m_cpu_bf.device, dtype=m_cpu_bf.dtype)
    v_cpu_bf[hit_v] = v_h.to(v_cpu_bf.device, dtype=v_cpu_bf.dtype)


@torch.no_grad()
def ls_ste_step_and_write_v7(qm: dict, g_ls_gpu: torch.Tensor, step: int, lr_ls: float, max_ls_shift: float, is_moe: bool):
    """Exact AdamW STE update on sub-block integer `ls` (2D dense or 3D MoE masked per-expert) & bit-exact write into qm['raw']!"""
    beta1, beta2, eps = 0.80, 0.95, 1e-8
    fmt = qm["fmt"]
    _, _, _, _, lmin, lmax = v6sub.SUBBLOCK_LS_SPEC[fmt]
    dev = g_ls_gpu.device
    g = torch.nan_to_num(g_ls_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)

    if is_moe:
        hit = (g.abs().amax(dim=(1, 2, 3)) > 0.0)
        if not bool(hit.any().item()):
            return 0
        hit_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        st_dev = qm["ls_steps"].device
        hit_st = hit_idx.to(st_dev)
        qm["ls_steps"][hit_st] += 1
        st = qm["ls_steps"][hit_st].to(device=dev, dtype=torch.float32)
        bc1 = (1.0 - (beta1 ** st)).view(-1, 1, 1, 1)
        bc2_s = (1.0 - (beta2 ** st)).sqrt().view(-1, 1, 1, 1)

        ls_o = qm["ls_orig"][hit_idx.to(qm["ls_orig"].device)].to(device=dev, dtype=torch.float32)
        ls_d = qm["ls_delta"][hit_idx.to(qm["ls_delta"].device)].to(device=dev, dtype=torch.float32)
        m = qm["m_ls"][hit_idx.to(qm["m_ls"].device)].to(device=dev, dtype=torch.float32)
        v = qm["v_ls"][hit_idx.to(qm["v_ls"].device)].to(device=dev, dtype=torch.float32)
        g_h = g[hit_idx]

        m.mul_(beta1).add_(g_h, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g_h, g_h, value=1.0 - beta2)
        vhat = v.sqrt().div_(bc2_s)
        denom = vhat.add_((0.35 * vhat.mean(dim=(1, 2, 3), keepdim=True)).clamp(min=eps))
        cur_f = (ls_o + ls_d).round().clamp(lmin, lmax)
        # F22 Fix: extract_subblock_ls() already returns signed [-32, 31] for IQ4_XS (physical zero is cur_f == 0 for ALL formats!)
        dist = cur_f.abs()
        step_damp = (dist + 0.5) / (dist + 2.5)
        ls_d.mul_(1.0 - lr_ls * 0.05)
        ls_d.sub_((lr_ls / bc1) * (m / denom) * step_damp)
        lo_b = (float(lmin) - ls_o).clamp(min=-max_ls_shift)
        hi_b = (float(lmax) - ls_o).clamp(max=max_ls_shift)
        ls_d.clamp_(min=lo_b, max=hi_b)
        ls_q = (ls_o + ls_d.to(torch.float16).float()).round().clamp(lmin, lmax).to(torch.int32)

        # Write ONLY hit experts back into raw bytes (CPU or CUDA-resident!)
        raw_dev = qm["raw"].device
        hit_raw = hit_idx.to(raw_dev)
        raw_sub = qm["raw"][hit_raw]
        H_e, R, n_sb, bb = raw_sub.shape
        v6sub.write_subblock_ls(raw_sub.view(H_e * R, n_sb, bb), fmt, ls_q.to(raw_dev).view(H_e * R, n_sb, -1), inplace=True)
        qm["raw"][hit_raw] = raw_sub
        qm["ls_delta"][hit_idx.to(qm["ls_delta"].device)] = ls_d.to(qm["ls_delta"].device, dtype=torch.float16)
        qm["m_ls"][hit_idx.to(qm["m_ls"].device)] = m.to(qm["m_ls"].device, dtype=torch.bfloat16)
        qm["v_ls"][hit_idx.to(qm["v_ls"].device)] = v.to(qm["v_ls"].device, dtype=torch.bfloat16)
        return int((ls_q != ls_o.to(torch.int32)).sum().item())
    else:
        ls_o = qm["ls_orig"].to(device=dev, dtype=torch.float32)
        ls_d = qm["ls_delta"].to(device=dev, dtype=torch.float32)
        m = qm["m_ls"].to(device=dev, dtype=torch.float32)
        v = qm["v_ls"].to(device=dev, dtype=torch.float32)
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        vhat = v.sqrt() / math.sqrt(bc2)
        denom = vhat.add_(torch.clamp(0.35 * vhat.mean(), min=eps))
        cur_f = (ls_o + ls_d).round().clamp(lmin, lmax)
        # F22 Fix: extract_subblock_ls() already returns signed [-32, 31] for IQ4_XS (physical zero is cur_f == 0 for ALL formats!)
        dist = cur_f.abs()
        step_damp = (dist + 0.5) / (dist + 2.5)
        ls_d.mul_(1.0 - lr_ls * 0.05)
        ls_d.sub_((lr_ls / bc1) * (m / denom) * step_damp)
        lo_b = (float(lmin) - ls_o).clamp(min=-max_ls_shift)
        hi_b = (float(lmax) - ls_o).clamp(max=max_ls_shift)
        ls_d.clamp_(min=lo_b, max=hi_b)
        ls_q = (ls_o + ls_d.to(torch.float16).float()).round().clamp(lmin, lmax).to(torch.int32)
        v6sub.write_subblock_ls(qm["raw"], fmt, ls_q.to(qm["raw"].device), inplace=True)
        qm["ls_delta"].copy_(ls_d.to(qm["ls_delta"].device, dtype=torch.float16))
        qm["m_ls"].copy_(m.to(qm["m_ls"].device, dtype=torch.bfloat16))
        qm["v_ls"].copy_(v.to(qm["v_ls"].device, dtype=torch.bfloat16))
        return int((ls_q != ls_o.to(torch.int32)).sum().item())


def _init_ls_state(raw_u8: torch.Tensor, fmt: str, tune_ls: bool, is_moe: bool):
    if (not tune_ls) or (fmt not in v6sub.SUBBLOCK_LS_SPEC):
        return None
    orig_outer = raw_u8.shape[:-2]
    n_sb, bb = raw_u8.shape[-2], raw_u8.shape[-1]
    ls_o = v6sub.extract_subblock_ls(raw_u8.view(-1, n_sb, bb), fmt).to(torch.int8).view(*orig_outer, n_sb, -1).contiguous()
    st = {
        "ls_orig": ls_o,
        "ls_delta": torch.zeros(ls_o.shape, dtype=torch.float16),
        "m_ls": torch.zeros(ls_o.shape, dtype=torch.bfloat16),
        "v_ls": torch.zeros(ls_o.shape, dtype=torch.bfloat16),
    }
    if is_moe:
        st["ls_steps"] = torch.zeros(orig_outer[0], dtype=torch.int32)
    return st
