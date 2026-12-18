import argparse
import math
import os
import shutil
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_deltanet as dn
import sm120_gguf_formats_v3 as f3
import build_qwen38_v2_sm120 as v2

torch.set_float32_matmul_precision("high")
QK_K = 256

# Map GGML type id -> (format_name, block_bytes, d_byte_off, dm_byte_off_or_None)
GTYPE_SCALE_SPEC = {
    19: ("IQ1_S",   50,  0,  None),
    16: ("IQ2_XXS", 66,  0,  None),
    17: ("IQ2_XS",  74,  0,  None),
    22: ("IQ2_S",   82,  0,  None),
    10: ("Q2_K",    84,  80, 82),
    18: ("IQ3_XXS", 98,  0,  None),
    21: ("IQ3_S",   110, 0,  None),
    23: ("IQ4_XS",  136, 0,  None),
    12: ("Q4_K",    144, 0,  2),
}


# ---------------------------------------------------------------------------
# GGUF Raw Block Scale Extraction, Independent d/dmin Split, & Repacking
# ---------------------------------------------------------------------------
@torch.no_grad()
def read_raw_quant_blocks(path: str, data_start: int, tmap: dict, name: str, pin: bool = False, fh=None):
    dims, gt, off = tmap[name]
    fmt, blk_bytes, d_off, dm_off = GTYPE_SCALE_SPEC[gt]
    d_in, d_out = int(dims[0]), int(dims[1])
    n_sb = d_in // QK_K
    nbytes = d_out * n_sb * blk_bytes
    if fh is not None:
        fh.seek(data_start + off)
        buf = bytearray(fh.read(nbytes))
    else:
        with open(path, "rb") as f:
            f.seek(data_start + off)
            buf = bytearray(f.read(nbytes))
    raw = torch.frombuffer(buf, dtype=torch.uint8).reshape(d_out, n_sb, blk_bytes).clone()
    if pin:
        raw = raw.pin_memory()
    return raw, fmt, d_off, dm_off


@torch.no_grad()
def extract_fp16_scales(raw_u8: torch.Tensor, d_off: int, dm_off):
    d_orig = raw_u8[..., d_off:d_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
    dm_orig = None
    if dm_off is not None:
        dm_orig = raw_u8[..., dm_off:dm_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
    return d_orig, dm_orig


@torch.no_grad()
def unpack_components(eng, fmt: str, raw_gpu: torch.Tensor, d_off: int, dm_off):
    """
    Returns (W_pos, W_neg_or_None) in BF16 such that exact dequant is:
      W_base = W_pos (+ W_neg if dm_off is not None),
    where W_pos scales linearly with d and W_neg scales linearly with dmin.
    Uses 1-pass analytic split for Q2_K and Q4_K (zero raw_gpu.clone() / double unpack).
    """
    if dm_off is None:
        return eng.unpack(fmt, raw_gpu).to(torch.bfloat16), None
    d_out, n_sb, _ = raw_gpu.shape
    if fmt == "Q2_K":
        scales_u8 = raw_gpu[..., :16]
        qs = raw_gpu[..., 16:80].view(d_out, n_sb, 2, 32)
        d = raw_gpu[..., 80:82].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
        dm = raw_gpu[..., 82:84].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
        sc = (scales_u8 & 0x0F).float()
        m = (scales_u8 >> 4).float()
        q_all = torch.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], dim=-2).reshape(d_out, n_sb, 16, 16).float()
        W_pos = ((d * sc).unsqueeze(-1) * q_all).reshape(d_out, n_sb * QK_K).to(torch.bfloat16)
        W_neg = (-(dm * m).unsqueeze(-1)).expand(d_out, n_sb, 16, 16).reshape(d_out, n_sb * QK_K).contiguous().to(torch.bfloat16)
        return W_pos, W_neg
    if fmt == "Q4_K":
        d = raw_gpu[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
        dm = raw_gpu[..., 2:4].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
        s = raw_gpu[..., 4:16].long()
        sc_lo = s[..., 0:4] & 63
        m_lo = s[..., 4:8] & 63
        sc_hi = (s[..., 8:12] & 0x0F) | ((s[..., 0:4] >> 6) << 4)
        m_hi = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
        sc = torch.cat([sc_lo, sc_hi], dim=-1).float()
        m = torch.cat([m_lo, m_hi], dim=-1).float()
        qs = raw_gpu[..., 16:144].view(d_out, n_sb, 4, 32)
        q_all = torch.stack([qs & 0x0F, (qs >> 4) & 0x0F], dim=-2).reshape(d_out, n_sb, 8, 32).float()
        W_pos = ((d * sc).unsqueeze(-1) * q_all).reshape(d_out, n_sb * QK_K).to(torch.bfloat16)
        W_neg = (-(dm * m).unsqueeze(-1)).expand(d_out, n_sb, 8, 32).reshape(d_out, n_sb * QK_K).contiguous().to(torch.bfloat16)
        return W_pos, W_neg
    raw_pos = raw_gpu.clone()
    raw_pos[..., dm_off:dm_off + 2] = 0
    W_pos = eng.unpack(fmt, raw_pos)
    del raw_pos
    raw_neg = raw_gpu.clone()
    raw_neg[..., d_off:d_off + 2] = 0
    W_neg = eng.unpack(fmt, raw_neg)
    del raw_neg
    return W_pos.to(torch.bfloat16), W_neg.to(torch.bfloat16)


@torch.no_grad()
def apply_scales_to_raw_blocks(raw_u8: torch.Tensor, s_d: torch.Tensor, s_dm,
                               d_orig: torch.Tensor, dm_orig, d_off: int, dm_off,
                               inplace: bool = False):
    out = raw_u8 if inplace else raw_u8.clone()
    d_new = (d_orig * s_d).clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    out[..., d_off:d_off + 2] = d_new.view(torch.uint8).view(*d_new.shape, 2)
    if dm_off is not None and dm_orig is not None and s_dm is not None:
        dm_new = (dm_orig * s_dm).clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
        out[..., dm_off:dm_off + 2] = dm_new.view(torch.uint8).view(*dm_new.shape, 2)
    return out


@torch.no_grad()
def verify_scale_byte_offsets(eng, path: str, data_start: int, tmap: dict, device: torch.device):
    tested = set()
    for tname, (dims, gt, _) in tmap.items():
        if not tname.startswith("blk.") or gt not in GTYPE_SCALE_SPEC or gt in tested:
            continue
        raw, fmt, d_off, dm_off = read_raw_quant_blocks(path, data_start, tmap, tname)
        raw_sub = raw[:64].to(device)
        d_o, dm_o = extract_fp16_scales(raw_sub, d_off, dm_off)
        w_pos, w_neg = unpack_components(eng, fmt, raw_sub, d_off, dm_off)
        s_d = torch.full_like(d_o, 1.25)
        s_dm = torch.full_like(dm_o, 0.85) if dm_o is not None else None
        raw_scaled = apply_scales_to_raw_blocks(raw_sub, s_d, s_dm, d_o, dm_o, d_off, dm_off)
        w_actual = eng.unpack(fmt, raw_scaled)
        w_exp = 1.25 * w_pos.float() + (0.85 * w_neg.float() if w_neg is not None else 0.0)
        rel = ((w_actual - w_exp).norm() / (w_exp.norm() + 1e-12)).item()
        assert rel < 6e-3, f"Scale split check failed for {fmt} ({tname}): rel_err={rel}"
        tested.add(gt)
    print(f"[SelfTest] Verified independent d/dmin FP16 scale splits across {len(tested)} GGUF formats (max rel err < 6e-3)")


class _FixedLinear(nn.Module):
    def __init__(self, W_hf: torch.Tensor):
        super().__init__()
        self.W_hf = W_hf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.W_hf)


# ---------------------------------------------------------------------------
# Pre-Unpermuted BF16->FP32 Tensor-Core Scaled Linear Autograd Function
# ---------------------------------------------------------------------------
class _ScaledLinearFn(torch.autograd.Function):
    @staticmethod
    def _ste_scale(s_param, d_orig):
        d_cand = (d_orig * s_param).clamp(-65504.0, 65504.0)
        d_q = d_cand.to(torch.float16).float()
        nz = d_orig.abs() > 0.0
        safe_d = torch.where(nz, d_orig, torch.ones_like(d_orig))
        s_q = torch.where(nz, d_q / safe_d, torch.ones_like(s_param))
        return s_param + (s_q - s_param).detach()

    @staticmethod
    def _unperm(W_g, perm_mode, inv_v_perm, qk_rows):
        if perm_mode == 1:
            return W_g[inv_v_perm]
        if perm_mode == 2:
            return torch.cat([W_g[:qk_rows], W_g[qk_rows:][inv_v_perm]], dim=0)
        if perm_mode == 3:
            return W_g[:, inv_v_perm]
        return W_g

    @staticmethod
    def build_w_hf(W_pos_g, W_neg_g, s_d, s_dm, d_orig, dm_orig, perm_mode, inv_v_perm, qk_rows):
        d_out, d_in = W_pos_g.shape
        n_sb = d_in // QK_K
        with torch.no_grad():
            sd_q = _ScaledLinearFn._ste_scale(s_d, d_orig).to(W_pos_g.dtype)
            W_g = (W_pos_g.view(d_out, n_sb, QK_K) * sd_q.unsqueeze(-1)).view(d_out, d_in)
            if W_neg_g is not None and s_dm is not None:
                sdm_q = _ScaledLinearFn._ste_scale(s_dm, dm_orig).to(W_neg_g.dtype)
                W_g = W_g + (W_neg_g.view(d_out, n_sb, QK_K) * sdm_q.unsqueeze(-1)).view(d_out, d_in)
            return _ScaledLinearFn._unperm(W_g, perm_mode, inv_v_perm, qk_rows).contiguous()

    @staticmethod
    def forward(ctx, x, W_hf, W_pos_g, W_neg_g, s_d, s_dm, perm_mode, v_perm, qk_rows):
        y = F.linear(x, W_hf)
        ctx.save_for_backward(x, W_hf, W_pos_g, W_neg_g)
        ctx.has_dm = (W_neg_g is not None and s_dm is not None)
        ctx.perm_mode = perm_mode
        ctx.v_perm = v_perm
        ctx.qk_rows = qk_rows
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, W_hf, W_pos_g, W_neg_g = ctx.saved_tensors
        perm_mode = ctx.perm_mode
        v_perm = ctx.v_perm
        qk_rows = ctx.qk_rows
        d_out, d_in = W_pos_g.shape
        n_sb = d_in // QK_K

        grad_x = torch.matmul(grad_y.to(W_hf.dtype), W_hf)

        gy_bf = grad_y.reshape(-1, d_out).to(torch.bfloat16)
        x_bf = x.reshape(-1, d_in).to(torch.bfloat16)
        if perm_mode == 1:
            grad_W_g = torch.mm(gy_bf[:, v_perm].T.contiguous(), x_bf, out_dtype=torch.float32)
        elif perm_mode == 2:
            gy_g = torch.cat([gy_bf[:, :qk_rows], gy_bf[:, qk_rows:][:, v_perm]], dim=1)
            grad_W_g = torch.mm(gy_g.T.contiguous(), x_bf, out_dtype=torch.float32)
            del gy_g
        elif perm_mode == 3:
            grad_W_g = torch.mm(gy_bf.T.contiguous(), x_bf[:, v_perm].contiguous(), out_dtype=torch.float32)
        else:
            grad_W_g = torch.mm(gy_bf.T.contiguous(), x_bf, out_dtype=torch.float32)
        del gy_bf, x_bf

        gW3 = grad_W_g.view(d_out, n_sb, QK_K)
        grad_sd = (gW3 * W_pos_g.view(d_out, n_sb, QK_K)).sum(dim=-1, dtype=torch.float32)
        grad_sdm = (gW3 * W_neg_g.view(d_out, n_sb, QK_K)).sum(dim=-1, dtype=torch.float32) if ctx.has_dm else None
        del grad_W_g, gW3
        return grad_x, None, None, None, grad_sd, grad_sdm, None, None, None


class QuantScaledLinear(nn.Module):
    def __init__(self, W_pos_g, W_neg_g, s_d, s_dm, d_orig, dm_orig, perm_mode=0, v_perm=None, inv_v_perm=None, qk_rows=0):
        super().__init__()
        self.W_pos_g = W_pos_g
        self.W_neg_g = W_neg_g
        self.s_d = s_d
        self.s_dm = s_dm
        self.perm_mode = perm_mode
        self.v_perm = v_perm
        self.qk_rows = qk_rows
        # Prebuild STE-quantized unpermuted W_hf once per layer mount (reused across all micro-batches)
        self.W_hf = _ScaledLinearFn.build_w_hf(
            W_pos_g, W_neg_g, s_d, s_dm, d_orig, dm_orig, perm_mode, inv_v_perm, qk_rows
        )

    def forward(self, x):
        return _ScaledLinearFn.apply(
            x, self.W_hf, self.W_pos_g, self.W_neg_g, self.s_d, self.s_dm,
            self.perm_mode, self.v_perm, self.qk_rows,
        )


def verify_scaled_linear_autograd(device: torch.device):
    g = torch.Generator(device=device).manual_seed(99)
    for perm_mode in (0, 1, 2, 3):
        for two_comp in (False, True):
            d_out, d_in = 32, 512
            qk = 16 if perm_mode == 2 else 0
            plen = (d_out - qk) if perm_mode in (1, 2) else d_in
            vp = torch.randperm(plen, device=device, generator=g)
            ivp = torch.argsort(vp)
            x = torch.randn((2, 8, d_in), device=device, dtype=torch.bfloat16, generator=g).requires_grad_(True)
            Wp = torch.randn((d_out, d_in), device=device, dtype=torch.bfloat16, generator=g)
            Wn = torch.randn((d_out, d_in), device=device, dtype=torch.bfloat16, generator=g) if two_comp else None
            d0 = torch.full((d_out, d_in // QK_K), 0.5, device=device)
            dm0 = torch.full((d_out, d_in // QK_K), 0.3, device=device) if two_comp else None
            sd1 = (torch.ones_like(d0) + 0.05 * torch.randn(d0.shape, device=device, generator=g)).detach().requires_grad_(True)
            sdm1 = (torch.ones_like(d0) + 0.05 * torch.randn(d0.shape, device=device, generator=g)).detach().requires_grad_(True) if two_comp else None
            sd2 = sd1.detach().clone().requires_grad_(True)
            sdm2 = sdm1.detach().clone().requires_grad_(True) if two_comp else None
            x2 = x.detach().float().requires_grad_(True)

            qlin = QuantScaledLinear(Wp, Wn, sd1, sdm1, d0, dm0, perm_mode, vp, ivp, qk)
            y1 = qlin(x)
            (y1.float() * y1.float()).sum().backward()

            sd_ste = _ScaledLinearFn._ste_scale(sd2, d0)
            Wg = (Wp.float().view(d_out, d_in // QK_K, QK_K) * sd_ste.unsqueeze(-1)).view(d_out, d_in)
            if two_comp:
                sdm_ste = _ScaledLinearFn._ste_scale(sdm2, dm0)
                Wg = Wg + (Wn.float().view(d_out, d_in // QK_K, QK_K) * sdm_ste.unsqueeze(-1)).view(d_out, d_in)
            Wh = _ScaledLinearFn._unperm(Wg, perm_mode, ivp, qk)
            y2 = F.linear(x2, Wh)
            (y2 * y2).sum().backward()

            assert ((y1.float() - y2).norm() / y2.norm()).item() < 1e-2
            assert ((x.grad.float() - x2.grad).norm() / x2.grad.norm()).item() < 1.5e-2
            assert ((sd1.grad - sd2.grad).norm() / sd2.grad.norm()).item() < 1.5e-2
            if two_comp:
                assert ((sdm1.grad - sdm2.grad).norm() / sdm2.grad.norm()).item() < 1.5e-2
    print("[SelfTest] ScaledLinearFn BF16->FP32 Tensor-Core (1-comp & decoupled 2-comp) autograd parity passed!")


def verify_head_kl_partition65(device: torch.device):
    """Verify exact 65-way partitioned (top-K + tail-bucket) KL & in-place analytic gradient against autograd."""
    g = torch.Generator(device=device).manual_seed(123)
    B, V, K = 16, 128, 8
    t_logits = torch.randn((B, V), device=device, dtype=torch.float32, generator=g) * 1.8
    # Make rows 0..3 ultra-peaked (P_tail ~ 0) so zero-tail stability is verified too
    t_logits[:4, 0] += 30.0
    t_logp_full = F.log_softmax(t_logits, dim=-1)
    t_lp_k, idx_k = torch.topk(t_logp_full, k=K, dim=-1)
    # Simulate FP16 teacher cache quantization (including sum > 1.0 edge cases)
    t_lp_k = t_lp_k.to(torch.float16).float()

    s_logits_ref = (torch.randn((B, V), device=device, dtype=torch.float32, generator=g) * 1.5).requires_grad_(True)
    s_logits_fst = s_logits_ref.detach().clone()

    # Autograd reference for 65-way partitioned KL
    t_pk_r = t_lp_k.exp()
    t_scale_r = t_pk_r.sum(dim=-1, keepdim=True).clamp(min=1.0)
    t_pk_r = t_pk_r / t_scale_r
    t_lpe_r = t_lp_k - t_scale_r.log()
    t_ptail_r = (1.0 - t_pk_r.sum(dim=-1, keepdim=True)).clamp(min=0.0)

    s_lp_full = F.log_softmax(s_logits_ref, dim=-1)
    s_lp_top = s_lp_full.gather(-1, idx_k)
    mask_tail = torch.ones((B, V), device=device, dtype=torch.bool).scatter_(-1, idx_k, False)
    s_p_tail = (s_lp_full.exp() * mask_tail.float()).sum(dim=-1, keepdim=True).clamp(min=1e-30)
    kl_top_r = (t_pk_r * (t_lpe_r - s_lp_top)).sum(dim=-1)
    kl_tail_r = torch.where(
        t_ptail_r > 1e-12,
        t_ptail_r * (t_ptail_r.clamp(min=1e-30).log() - s_p_tail.log()),
        torch.zeros_like(t_ptail_r),
    ).squeeze(-1)
    loss_ref = (kl_top_r + kl_tail_r).mean()
    loss_ref.backward()

    # Fast in-place analytic evaluation
    with torch.no_grad():
        kl_fst, g_logits = _eval_partition65_kl_and_grad_inplace(s_logits_fst, idx_k, t_lp_k, inv_total_tokens=1.0 / B, backward=True)

    assert abs(float(loss_ref.item()) - kl_fst) < 1e-5, f"KL65 mismatch: {loss_ref.item()} vs {kl_fst}"
    max_g_err = (s_logits_ref.grad - g_logits).abs().max().item()
    assert max_g_err < 1e-5, f"KL65 analytic grad mismatch: max_err={max_g_err}"
    print("[SelfTest] 65-way partitioned Top-K + Tail-Bucket KL & in-place analytic gradient parity passed!")


@torch.no_grad()
def _eval_partition65_kl_and_grad_inplace(logits: torch.Tensor, idx_c: torch.Tensor, t_lp_c: torch.Tensor,
                                          inv_total_tokens: float, backward: bool, return_per_token: bool = False):
    """
    Computes exact 65-way partitioned KL({y_1..y_64, tail}) in FP32 and overwrites `logits` in-place
    with exact d(KL_mean)/d(logits) when backward=True (1 buffer, zero catastrophic tail cancellation).
    """
    t_p_k = t_lp_c.exp()
    t_scale = t_p_k.sum(dim=-1, keepdim=True).clamp(min=1.0)
    t_p_k = t_p_k / t_scale
    t_lp_eff = t_lp_c - t_scale.log()
    t_p_tail = (1.0 - t_p_k.sum(dim=-1, keepdim=True)).clamp(min=0.0)

    z_max = logits.amax(dim=-1, keepdim=True)
    logits.sub_(z_max)
    z_top = logits.gather(-1, idx_c)
    exp_top = z_top.exp()
    Z_top = exp_top.sum(dim=-1, keepdim=True)

    logits.exp_()
    logits.scatter_(-1, idx_c, 0.0)
    Z_tail = logits.sum(dim=-1, keepdim=True)
    Z_all = (Z_top + Z_tail).clamp(min=1e-20)
    log_Z_all = Z_all.log()

    s_logp_k = z_top - log_Z_all
    s_logp_tail = Z_tail.clamp(min=1e-30).log() - log_Z_all

    kl_top = (t_p_k * (t_lp_eff - s_logp_k)).sum(dim=-1)
    kl_tail = torch.where(
        t_p_tail > 1e-12,
        t_p_tail * (t_p_tail.clamp(min=1e-30).log() - s_logp_tail),
        torch.zeros_like(t_p_tail),
    ).squeeze(-1)
    kl_tok = kl_top + kl_tail
    kl_mean = float(kl_tok.mean().item())

    if not backward:
        return (kl_mean, kl_tok.detach()) if return_per_token else (kl_mean, None)

    tail_mult = ((1.0 / Z_all) - (t_p_tail / Z_tail.clamp(min=1e-30))) * inv_total_tokens
    logits.mul_(tail_mult)
    g_top = ((exp_top / Z_all) - t_p_k) * inv_total_tokens
    logits.scatter_(-1, idx_c, g_top)
    return kl_mean, logits


@torch.no_grad()
def detect_norm_offset(norm_mod: nn.Module) -> float:
    dev = norm_mod.weight.device
    d = norm_mod.weight.numel()
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
    ones = torch.ones((1, 1, d), device=dev, dtype=norm_mod.weight.dtype)
    try:
        out = norm_mod(ones)
        gate_scale = 1.0
    except TypeError:
        out = norm_mod(ones, ones)
        gate_scale = float(F.silu(torch.ones(1, dtype=torch.float32)).item())
    eff = (out.float().reshape(-1) / gate_scale) * math.sqrt(1.0 + eps)
    return float(round(float((eff - norm_mod.weight.detach().float()).mean().item())))


def set_submodule_attr(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def set_param_attr(root: nn.Module, pname: str, new_param: nn.Parameter):
    mod_path, attr = pname.rsplit(".", 1)
    sub = root
    for part in mod_path.split("."):
        sub = getattr(sub, part)
    setattr(sub, attr, new_param)


def get_deltanet_head_perm(text_cfg):
    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    hperm = torch.arange(n_vh, dtype=torch.long).view(n_kh, n_vh // n_kh).permute(1, 0).reshape(-1)
    inv_hperm = torch.argsort(hperm)
    return hperm, inv_hperm


@torch.no_grad()
def compute_norm_offsets(text_cfg) -> dict:
    """Compute RMSNorm weight offsets once (1 linear layer + 1 full-attn layer) instead of 64x."""
    layer_types = text_cfg.layer_types
    idx_lin = next(i for i, lt in enumerate(layer_types) if lt == "linear_attention")
    idx_att = next(i for i, lt in enumerate(layer_types) if lt != "linear_attention")
    blk_lin = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx_lin)
    blk_att = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx_att)
    offsets = {
        "input_layernorm.weight": detect_norm_offset(blk_lin.input_layernorm),
        "post_attention_layernorm.weight": detect_norm_offset(blk_lin.post_attention_layernorm),
        "linear_attn.norm.weight": detect_norm_offset(blk_lin.linear_attn.norm),
        "self_attn.q_norm.weight": detect_norm_offset(blk_att.self_attn.q_norm),
        "self_attn.k_norm.weight": detect_norm_offset(blk_att.self_attn.k_norm),
    }
    del blk_lin, blk_att
    return offsets


@torch.no_grad()
def load_unquantized_layer_params(model_dir, weight_map, gguf_path, data_start, tmap, idx, is_lin, text_cfg,
                                  norm_offsets: dict = None, inv_hperm: torch.Tensor = None,
                                  tune_ssm_gates: bool = False, shard_handles: dict = None):
    if norm_offsets is None:
        norm_offsets = compute_norm_offsets(text_cfg)
    if inv_hperm is None:
        _, inv_hperm = get_deltanet_head_perm(text_cfg)

    off_in = norm_offsets["input_layernorm.weight"]
    off_post = norm_offsets["post_attention_layernorm.weight"]

    fixed_state, train_params, init_params, write_specs = {}, {}, {}, {}

    for pname, g_sfx, off in [
        ("input_layernorm.weight", "attn_norm.weight", off_in),
        ("post_attention_layernorm.weight", "post_attention_norm.weight", off_post),
    ]:
        gname = f"blk.{idx}.{g_sfx}"
        g_val = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float()
        train_params[pname] = (g_val - off).contiguous()
        init_params[pname] = train_params[pname].clone()
        write_specs[pname] = (gname, 0, off, False)

    if is_lin:
        # GGUF stores ssm_alpha, ssm_beta, ssm_dt, and ssm_a in DeltaNet head-permuted order:
        #   gguf = hf[hperm]  <=>  hf = gguf[inv_hperm]
        for pname, g_sfx in [
            ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
            ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
            ("linear_attn.dt_bias", "ssm_dt.bias"),
        ]:
            gname = f"blk.{idx}.{g_sfx}"
            g_val = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float()
            _, gt, _ = tmap[gname]
            val_hf = g_val[inv_hperm].contiguous()
            is_gate_proj = pname in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight")
            if is_gate_proj and not tune_ssm_gates:
                fixed_state[pname] = val_hf
            else:
                train_params[pname] = val_hf
                init_params[pname] = val_hf.clone()
                write_specs[pname] = (gname, gt, 0.0, True)

        # ssm_a (48 exact FP32 decay scalars per DeltaNet layer: gguf ssm_a = -exp(A_log[hperm]))
        gname_a = f"blk.{idx}.ssm_a"
        g_a = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname_a).float()
        _, gt_a, _ = tmap[gname_a]
        val_alog = (-g_a[inv_hperm]).clamp(min=1e-12).log().contiguous()
        train_params["linear_attn.A_log"] = val_alog
        init_params["linear_attn.A_log"] = val_alog.clone()
        write_specs["linear_attn.A_log"] = (gname_a, gt_a, "neg_exp", True)

        # ssm_norm.weight (per-head dim=128, unpermuted, exact FP32)
        pname, g_sfx = "linear_attn.norm.weight", "ssm_norm.weight"
        gname = f"blk.{idx}.{g_sfx}"
        g_v = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float()
        _, gt, _ = tmap[gname]
        off = norm_offsets["linear_attn.norm.weight"]
        train_params[pname] = (g_v - off).contiguous()
        init_params[pname] = train_params[pname].clone()
        write_specs[pname] = (gname, gt, off, False)

        # ssm_conv1d.weight (4-tap depthwise QKV causal conv1d in exact FP32: gguf has v_perm on V rows qk_c:)
        n_kh_c = int(text_cfg.linear_num_key_heads)
        n_vh_c = int(text_cfg.linear_num_value_heads)
        d_k_c = int(text_cfg.linear_key_head_dim)
        d_v_c = int(text_cfg.linear_value_head_dim)
        qk_c = 2 * n_kh_c * d_k_c
        vp_c = torch.arange(n_vh_c * d_v_c, dtype=torch.long).view(n_kh_c, n_vh_c // n_kh_c, d_v_c).permute(1, 0, 2).reshape(-1)
        ivp_c = torch.argsort(vp_c)
        gname_c = f"blk.{idx}.ssm_conv1d.weight"
        g_c = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname_c).float()
        _, gt_c, _ = tmap[gname_c]
        val_conv = torch.cat([g_c[:qk_c], g_c[qk_c:][ivp_c]], dim=0).unsqueeze(1).contiguous()
        train_params["linear_attn.conv1d.weight"] = val_conv
        init_params["linear_attn.conv1d.weight"] = val_conv.clone()
        write_specs["linear_attn.conv1d.weight"] = (gname_c, gt_c, "conv1d_vperm", False)
    else:
        for pname, g_sfx in [
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
        ]:
            gname = f"blk.{idx}.{g_sfx}"
            g_v = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float()
            _, gt, _ = tmap[gname]
            off = norm_offsets[pname]
            train_params[pname] = (g_v - off).contiguous()
            init_params[pname] = train_params[pname].clone()
            write_specs[pname] = (gname, gt, off, False)

    return fixed_state, train_params, init_params, write_specs


@torch.no_grad()
def build_fresh_out_of_sample_teacher_cache(model_dir: str, text_cfg, cache_path: str,
                                            n_seqs: int, seq_len: int, device: torch.device):
    """
    Builds a 100% out-of-sample BF16 teacher top-64 log-prob cache (disjoint from Stage 1 Pass 1/Pass 2
    calibration tokens and 0% WikiText leakage) so Stage 2 optimizes true population KL without GPTAQ overlap.
    """
    t0 = time.perf_counter()
    print(f"[Fresh RCO Cache] Building {n_seqs}x{seq_len} ({n_seqs*seq_len:,} tok) out-of-sample BF16 teacher cache -> {cache_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def _stream_with_skip(ds, text_fn, skip_toks: int, need_seqs: int, min_chars: int = 250, concat_short: bool = False):
        skipped = 0
        chunks = []
        buf, buf_len = [], 0
        for row in ds:
            txt = (text_fn(row) or "").strip()
            if len(txt) < min_chars:
                continue
            ids = tokenizer(txt + ("\n\n" if concat_short else ""), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            if skipped < skip_toks:
                skipped += ids.numel()
                continue
            if concat_short:
                buf.append(ids)
                buf_len += ids.numel()
                if buf_len >= seq_len:
                    cat = torch.cat(buf, dim=0)
                    take = min(cat.numel() // seq_len, need_seqs - len(chunks))
                    for k in range(take):
                        chunks.append(cat[k * seq_len:(k + 1) * seq_len])
                    rem = cat[take * seq_len:]
                    buf = [rem] if rem.numel() > 0 else []
                    buf_len = rem.numel()
            else:
                if ids.numel() < seq_len:
                    continue
                take = min(ids.numel() // seq_len, need_seqs - len(chunks))
                for k in range(take):
                    chunks.append(ids[k * seq_len:(k + 1) * seq_len])
            if len(chunks) >= need_seqs:
                break
        return torch.stack(chunks[:need_seqs], dim=0) if chunks else torch.empty((0, seq_len), dtype=torch.long)

    # Reuse largest existing FineWeb prefix cache if available so only the extra tail sequences need BF16 forward!
    prev_obj = None
    need_new = n_seqs
    skip_start = 160000
    for cand_cache, next_skip in [
        ("", 800000),
        ("", 480000),
        ("", 300000),
    ]:
        if cache_path != cand_cache and os.path.exists(cand_cache):
            po = torch.load(cand_cache, map_location="cpu", weights_only=True)
            if po["input_ids"].shape[1] == seq_len and po["input_ids"].shape[0] < n_seqs:
                prev_obj = po
                need_new = n_seqs - int(po["input_ids"].shape[0])
                skip_start = next_skip
                print(f"  Reusing {po['input_ids'].shape[0]} cached FineWeb sequences from {cand_cache}; streaming +{need_new} new sequences...")
                break

    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    w_ids = _stream_with_skip(ds_fw, lambda r: r.get("text", ""), skip_toks=skip_start, need_seqs=need_new, min_chars=300, concat_short=False)
    all_ids = w_ids[:need_new]
    perm = torch.randperm(all_ids.shape[0], generator=torch.Generator().manual_seed(7777))
    all_ids = all_ids[perm].contiguous()
    print(f"  Streamed {all_ids.shape[0]}x{seq_len} disjoint FineWeb prose tokens in {time.perf_counter() - t0:.1f}s")

    loader = core.ShardedWeightsLoader(model_dir)
    emb_w = v2.load_hf_tensor(model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X = emb_w[all_ids].contiguous()
    del emb_w

    def _load_blk(idx_l):
        with torch.device("meta"):
            b = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx_l)
        loader.load_into_module(b, f"model.language_model.layers.{idx_l}.")
        return b

    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    bs_f = 8
    p_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs_f, -1).contiguous()
    p_emb = rotary(torch.empty((bs_f, seq_len, text_cfg.hidden_size), device=device, dtype=torch.bfloat16), p_ids)
    mk_lin = core.make_layer_mask("linear_attention", bs_f, seq_len, torch.bfloat16, device)
    mk_att = core.make_layer_mask("full_attention", bs_f, seq_len, torch.bfloat16, device)

    n_layers = len(text_cfg.layer_types)
    t_f0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_blk, 0)
        for idx_l in range(n_layers):
            blk = fut.result()
            if idx_l + 1 < n_layers:
                fut = pool.submit(_load_blk, idx_l + 1)
            blk.to(device).eval()
            lt = text_cfg.layer_types[idx_l]
            mk_full = mk_lin if lt == "linear_attention" else mk_att
            out_cpu = torch.empty_like(X)
            for s in range(0, all_ids.shape[0], bs_f):
                e = min(all_ids.shape[0], s + bs_f)
                cur = e - s
                pi = p_ids[:cur]
                pe = (p_emb[0][:cur], p_emb[1][:cur])
                mk = mk_full[:cur] if isinstance(mk_full, torch.Tensor) and mk_full.shape[0] == bs_f else mk_full
                x_g = X[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
                y_g = blk(x_g, attention_mask=mk, position_ids=pi, position_embeddings=pe, use_cache=False)
                if isinstance(y_g, tuple):
                    y_g = y_g[0]
                out_cpu[s:e].copy_(y_g.to("cpu", dtype=torch.bfloat16))
            X = out_cpu
            del blk
            if (idx_l + 1) % 16 == 0:
                print(f"  teacher forward {idx_l + 1:2d}/{n_layers} ({time.perf_counter() - t_f0:.1f}s)")

    norm_mod = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    loader.load_into_module(norm_mod, "model.language_model.norm.")
    norm_mod.to(device).eval()
    lm_key = next(
        cand for cand in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight")
        if cand in loader.weight_map
    )
    W_lm_gpu = v2.load_hf_tensor(model_dir, loader.weight_map, lm_key, device, dtype=torch.bfloat16).contiguous()

    topk_idx = torch.empty((all_ids.shape[0], seq_len, 64), dtype=torch.int32)
    topk_logp = torch.empty((all_ids.shape[0], seq_len, 64), dtype=torch.float16)
    for s0 in range(0, all_ids.shape[0], bs_f):
        s1 = min(all_ids.shape[0], s0 + bs_f)
        cur = s1 - s0
        hn = norm_mod(X[s0:s1].to(device=device, dtype=torch.bfloat16)).reshape(-1, text_cfg.hidden_size)
        tot_t = cur * seq_len
        vb = torch.empty((tot_t, 64), device=device, dtype=torch.float16)
        ib = torch.empty((tot_t, 64), device=device, dtype=torch.int32)
        for c0 in range(0, tot_t, 1024):
            c1 = min(tot_t, c0 + 1024)
            logits = torch.mm(hn[c0:c1], W_lm_gpu.T).float()
            logp = F.log_softmax(logits, dim=-1)
            vals, inds = torch.topk(logp, k=64, dim=-1)
            vb[c0:c1] = vals.to(torch.float16)
            ib[c0:c1] = inds.to(torch.int32)
            del logits, logp, vals, inds
        topk_idx[s0:s1].copy_(ib.view(cur, seq_len, 64).cpu())
        topk_logp[s0:s1].copy_(vb.view(cur, seq_len, 64).cpu())
        del hn, vb, ib

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    out_ids = all_ids.to(torch.int32)
    if prev_obj is not None:
        prev_ids = prev_obj["input_ids"].to(torch.int32)
        dup = (out_ids[:, None, :16] == prev_ids[None, :, :16]).all(dim=-1).any().item()
        assert not dup, "Duplicate sequences detected when extending teacher cache!"
        out_ids = torch.cat([prev_ids, out_ids], dim=0)
        topk_idx = torch.cat([prev_obj["topk_idx"].to(torch.int32), topk_idx], dim=0)
        topk_logp = torch.cat([prev_obj["topk_logp"].to(torch.float16), topk_logp], dim=0)
    torch.save({
        "input_ids": out_ids,
        "topk_idx": topk_idx,
        "topk_logp": topk_logp,
    }, cache_path)
    del W_lm_gpu, norm_mod, X, topk_idx, topk_logp, rotary
    torch.cuda.empty_cache()
    print(f"[Fresh RCO Cache] Saved {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s total")


# ---------------------------------------------------------------------------
# Decoupled Anchored AdamW Step (Zero GPU->CPU .item() syncs!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def adamw_anchored_step_gpu(param_cpu: torch.Tensor, grad_gpu: torch.Tensor,
                            m_cpu: torch.Tensor, v_cpu: torch.Tensor,
                            step: int, lr: float, anchor_wd: float = 0.0,
                            anchor_target_cpu: torch.Tensor = None,
                            anchor_scalar: float = None,
                            beta1=0.80, beta2=0.95, eps=1e-8,
                            rms_eps_ratio: float = 0.0, clamp_range=None):
    dev = grad_gpu.device
    p = param_cpu.to(dev, dtype=torch.float32)
    m = m_cpu.to(dev, dtype=torch.float32)
    v = v_cpu.to(dev, dtype=torch.float32)
    g = torch.nan_to_num(grad_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)

    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    step_size = lr / bc1
    v_hat_sqrt = v.sqrt() / math.sqrt(bc2)
    if rms_eps_ratio > 0.0:
        dyn_eps = torch.clamp(rms_eps_ratio * v_hat_sqrt.mean(), min=eps)
        denom = v_hat_sqrt.add_(dyn_eps)
    else:
        denom = v_hat_sqrt.add_(eps)

    if anchor_wd > 0.0:
        if anchor_target_cpu is not None:
            p.sub_(p - anchor_target_cpu.to(dev, dtype=torch.float32), alpha=lr * anchor_wd)
        elif anchor_scalar is not None:
            p.sub_(p - anchor_scalar, alpha=lr * anchor_wd)

    p.addcdiv_(m, denom, value=-step_size)
    if clamp_range is not None:
        p.clamp_(clamp_range[0], clamp_range[1])

    param_cpu.copy_(p.to(param_cpu.device))
    m_cpu.copy_(m.to(m_cpu.device))
    v_cpu.copy_(v.to(v_cpu.device))


def get_lr_mult(step: int, total_steps: int, warmup: int = 2, min_ratio: float = 0.20) -> float:
    if step <= warmup:
        return float(step) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ---------------------------------------------------------------------------
# Main End-to-End KL Recovery Tuner
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--in-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--fresh-rco-seqs", type=int, default=400, help="Out-of-sample FineWeb prose teacher seqs built if cache missing")
    p.add_argument("--steps", type=int, default=24, help="Single-pass high-SNR steps x 16 seqs = 384 unseen seqs (0 epoch repeat)")
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--train-offset", type=int, default=0, help="Optional offset into training split to guarantee 100% unseen sequences on continuation")
    p.add_argument("--seq-len", type=int, default=512, help="512-tok causal prefix matches llama-perplexity -c 512 & halves step time")
    p.add_argument("--val-seqs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--lr-scale", type=float, default=4.2e-4, help="Sub-ULP RMS-floored RCO scale LR")
    p.add_argument("--lr-norm", type=float, default=2.4e-3, help="Active continuous FP32 RMSNorm + ssm_a calibration LR")
    p.add_argument("--lr-ssm", type=float, default=2.8e-3, help="Active continuous FP32 ssm_dt.bias (rms~2.5) recurrence decay LR")
    p.add_argument("--lr-conv", type=float, default=8.0e-5, help="Relative-norm matched FP32 ssm_conv1d.weight (rms~0.045) QKV denoiser LR")
    p.add_argument("--lr-ssm-gate", type=float, default=2.2e-5, help="Relative-norm matched LR for std~0.015 ssm_alpha/ssm_beta gates (0 freezes)")
    p.add_argument("--scale-anchor", type=float, default=0.02, help="Decoupled AdamW anchor decay toward 1.0")
    p.add_argument("--norm-anchor", type=float, default=0.02, help="Decoupled AdamW anchor decay toward initial norm/dt")
    p.add_argument("--scale-rms-eps", type=float, default=0.30, help="RMS-relative eps floor protecting rare/outlier channels from noisy ULP flips")
    p.add_argument("--tune-ssm-gates", action="store_true", help="Force tuning of dense ssm_alpha/ssm_beta")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | End-to-End KL Recovery Tuning (v3.2-65way-KL)")

    dn.install_sm120_deltanet()
    eng = f3.SM120FastEightFormatEngine(device)
    data_start, tmap = v2.read_gguf_tensor_map(args.in_gguf)
    verify_scale_byte_offsets(eng, args.in_gguf, data_start, tmap, device)
    verify_scaled_linear_autograd(device)
    verify_head_kl_partition65(device)

    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    hidden_size = int(text_cfg.hidden_size)

    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    d_k = int(text_cfg.linear_key_head_dim)
    d_v = int(text_cfg.linear_value_head_dim)
    qk_rows = 2 * n_kh * d_k
    v_dim = n_vh * d_v
    v_perm = torch.arange(v_dim, device=device, dtype=torch.long).view(n_kh, n_vh // n_kh, d_v).permute(1, 0, 2).reshape(-1)
    inv_v_perm = torch.argsort(v_perm)
    v_perm_cpu = v_perm.cpu()
    hperm_cpu, inv_hperm_cpu = get_deltanet_head_perm(text_cfg)

    if not os.path.exists(args.teacher_cache):
        build_fresh_out_of_sample_teacher_cache(
            args.model_dir, text_cfg, args.teacher_cache,
            n_seqs=max(args.fresh_rco_seqs, args.val_seqs + args.steps * args.batch_seqs),
            seq_len=args.seq_len, device=device,
        )
    print(f"[Cache] Loading {args.teacher_cache}...")
    tc = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
    raw_ids = tc["input_ids"].long()
    raw_idx = tc["topk_idx"].long()
    raw_logp = tc["topk_logp"].float()
    del tc

    src_n, src_len = raw_ids.shape
    assert args.seq_len <= src_len, f"Requested seq_len={args.seq_len} > teacher cache src_len={src_len}"
    # Slice exact prefixes [:, :seq_len] so student context & RoPE positions match teacher exactly
    all_ids = raw_ids[:, :args.seq_len].contiguous()
    all_idx = raw_idx[:, :args.seq_len, :].contiguous()
    all_logp = raw_logp[:, :args.seq_len, :].contiguous()
    del raw_ids, raw_idx, raw_logp

    n_total = all_ids.shape[0]
    n_val = min(args.val_seqs, max(2, n_total // 6))
    val_idx, val_logp = all_idx[:n_val], all_logp[:n_val]
    tr_idx, tr_logp = all_idx[n_val + args.train_offset:], all_logp[n_val + args.train_offset:]
    print(f"  Windows (len={args.seq_len}, offset={args.train_offset}): {tr_idx.shape[0]} train ({tr_idx.shape[0]*args.seq_len:,} tok) | "
          f"{val_idx.shape[0]} val ({val_idx.shape[0]*args.seq_len:,} tok)")

    t0 = time.perf_counter()
    raw_emb, emb_fmt, emb_d_off, _ = read_raw_quant_blocks(args.in_gguf, data_start, tmap, "token_embd.weight")
    d_emb_orig, _ = extract_fp16_scales(raw_emb, emb_d_off, None)
    n_emb_sb = raw_emb.shape[1]
    c_emb = torch.ones((1, n_emb_sb), dtype=torch.float32)
    m_cemb = torch.zeros_like(c_emb)
    v_cemb = torch.zeros_like(c_emb)

    uniq_val, inv_val = torch.unique(all_ids[:n_val], return_inverse=True)
    raw_emb_val_sub = raw_emb[uniq_val].clone()
    d_emb_val_sub = d_emb_orig[uniq_val].clone()

    uniq_all, inv_all = torch.unique(all_ids, return_inverse=True)
    with torch.no_grad():
        emb_rows = eng.unpack(emb_fmt, raw_emb[uniq_all].to(device)).to("cpu", dtype=torch.bfloat16)
        all_emb = emb_rows[inv_all].contiguous()
    tr_emb = all_emb[n_val + args.train_offset:]
    del emb_rows, uniq_all, inv_all, all_emb, all_ids
    torch.cuda.empty_cache()

    @torch.no_grad()
    def get_val_emb_exact():
        sc_sub = c_emb.expand(raw_emb_val_sub.shape[0], -1)
        r_sc = apply_scales_to_raw_blocks(raw_emb_val_sub.to(device), sc_sub.to(device), None, d_emb_val_sub.to(device), None, emb_d_off, None)
        rows = eng.unpack(emb_fmt, r_sc).to("cpu", dtype=torch.bfloat16)
        del r_sc
        return rows[inv_val].contiguous()

    raw_lm, lm_fmt, _, _ = read_raw_quant_blocks(args.in_gguf, data_start, tmap, "output.weight")
    W_lm_cpu = torch.empty((raw_lm.shape[0], hidden_size), dtype=torch.bfloat16)
    with torch.no_grad():
        for r0 in range(0, raw_lm.shape[0], 16384):
            r1 = min(raw_lm.shape[0], r0 + 16384)
            W_lm_cpu[r0:r1].copy_(eng.unpack(lm_fmt, raw_lm[r0:r1].to(device)).to("cpu", dtype=torch.bfloat16))
    del raw_lm
    torch.cuda.empty_cache()

    out_norm_shell = Qwen3_5RMSNorm(hidden_size, eps=text_cfg.rms_norm_eps).to(device)
    out_norm_off = detect_norm_offset(out_norm_shell)
    out_norm_w = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_norm.weight").float() - out_norm_off).contiguous()
    out_norm_init = out_norm_w.clone()
    out_norm_m = torch.zeros_like(out_norm_w)
    out_norm_v = torch.zeros_like(out_norm_w)
    print(f"[Load] Active embeddings + lm_head unpacked in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    loader = core.ShardedWeightsLoader(args.model_dir)
    norm_offsets = compute_norm_offsets(text_cfg)
    layers_data = []
    n_scale_params = 0
    n_unq_params = out_norm_w.numel()

    use_ssm_gates = bool(args.tune_ssm_gates or args.lr_ssm_gate > 0.0)
    shard_handles = {}
    with open(args.in_gguf, "rb") as fh_gguf:
        for idx in range(n_layers):
            lt = layer_types[idx]
            is_lin = (lt == "linear_attention")
            fixed_st, train_unq, init_unq, write_sp = load_unquantized_layer_params(
                args.model_dir, loader.weight_map, args.in_gguf, data_start, tmap, idx, is_lin, text_cfg,
                norm_offsets=norm_offsets, inv_hperm=inv_hperm_cpu,
                tune_ssm_gates=use_ssm_gates, shard_handles=shard_handles,
            )
            unq_opt = {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in train_unq.items()}
            for v in train_unq.values():
                n_unq_params += v.numel()

            q_mats = {}
            for grp in core.get_stream_groups(lt):
                for hf_name in grp:
                    gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hf_name]}"
                    raw, fmt, d_off, dm_off = read_raw_quant_blocks(args.in_gguf, data_start, tmap, gname, pin=True, fh=fh_gguf)
                    d_orig, dm_orig = extract_fp16_scales(raw, d_off, dm_off)
                    sd = torch.ones_like(d_orig)
                    n_scale_params += sd.numel()
                    if dm_orig is not None:
                        sdm = torch.ones_like(dm_orig)
                        n_scale_params += sdm.numel()
                    else:
                        sdm = None
                    pmode = 1 if hf_name == "linear_attn.in_proj_z" else (
                        2 if hf_name == "linear_attn.in_proj_qkv" else (
                            3 if hf_name == "linear_attn.out_proj" else 0
                        )
                    )
                    q_mats[hf_name] = {
                        "gname": gname, "fmt": fmt, "raw": raw,
                        "d_off": d_off, "dm_off": dm_off,
                        "d_orig": d_orig, "dm_orig": dm_orig,
                        "s_d": sd, "m_d": torch.zeros_like(sd), "v_d": torch.zeros_like(sd),
                        "s_dm": sdm,
                        "m_dm": torch.zeros_like(sdm) if sdm is not None else None,
                        "v_dm": torch.zeros_like(sdm) if sdm is not None else None,
                        "perm_mode": pmode,
                    }
            layers_data.append({
                "idx": idx, "lt": lt, "is_lin": is_lin,
                "fixed": fixed_st, "unq": train_unq, "unq_init": init_unq,
                "unq_opt": unq_opt, "write_specs": write_sp, "q_mats": q_mats,
            })
    shard_handles.clear()
    print(f"[Load] All 64 layers loaded in host RAM in {time.perf_counter() - t0:.1f}s | "
          f"Trainable: {n_scale_params/1e6:.2f}M FP16 scales (d + decoupled dmin) + {n_unq_params/1e6:.2f}M unquantized params "
          f"(ssm_gates={'TRAIN' if use_ssm_gates else 'FROZEN'})")

    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    fwd_micro_bs = min(10, max(args.batch_seqs, 2))
    bwd_micro_bs = min(10, max(args.batch_seqs, 1))
    max_bs = max(fwd_micro_bs, bwd_micro_bs)
    pos_ids_hoist = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(max_bs, -1).contiguous()
    dummy_h = torch.empty((max_bs, args.seq_len, hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb_hoist = rotary_emb(dummy_h, pos_ids_hoist)
    del dummy_h
    mask_lin_hoist = core.make_layer_mask("linear_attention", max_bs, args.seq_len, torch.bfloat16, device)
    mask_att_hoist = core.make_layer_mask("full_attention", max_bs, args.seq_len, torch.bfloat16, device)

    def _slice_hoist(lt, bs):
        m_full = mask_lin_hoist if lt == "linear_attention" else mask_att_hoist
        if bs == max_bs:
            return pos_ids_hoist, pos_emb_hoist, m_full
        pe = (pos_emb_hoist[0][:bs], pos_emb_hoist[1][:bs])
        mk = m_full[:bs] if isinstance(m_full, torch.Tensor) and m_full.shape[0] == max_bs else m_full
        return pos_ids_hoist[:bs], pe, mk

    @torch.no_grad()
    def forward_layer_fast(blk, X_cpu, lt, micro_bs):
        n_seq = X_cpu.shape[0]
        out_cpu = torch.empty_like(X_cpu)
        for s in range(0, n_seq, micro_bs):
            e = min(n_seq, s + micro_bs)
            p_i, p_e, mk = _slice_hoist(lt, e - s)
            x = X_cpu[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            y = blk(x, attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
            if isinstance(y, tuple):
                y = y[0]
            out_cpu[s:e].copy_(y.to("cpu", dtype=torch.bfloat16))
        return out_cpu

    def mount_layer(ld, requires_grad: bool):
        # Meta-device construction skips allocating ~420M floats on CPU + 850 MB H2D copy
        with torch.device("meta"):
            blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=ld["idx"])

        for pname, val in ld["fixed"].items():
            p_dt = torch.bfloat16 if ("in_proj_a" in pname or "in_proj_b" in pname) else torch.float32
            set_param_attr(blk, pname, nn.Parameter(val.to(device=device, dtype=p_dt), requires_grad=False))

        active_unq = {}
        for pname, val in ld["unq"].items():
            # Keep all gt==0 GGUF tensors (RMSNorms, dt_bias, A_log, conv1d) in exact FP32 matching llama.cpp; BF16 only for gt==30 projections
            p_dt = torch.bfloat16 if ("in_proj_a" in pname or "in_proj_b" in pname) else torch.float32
            p_new = nn.Parameter(
                val.to(device=device, dtype=p_dt).detach(), requires_grad=requires_grad
            )
            set_param_attr(blk, pname, p_new)
            active_unq[pname] = p_new

        active_sd, active_sdm = {}, {}
        for hf_name, qm in ld["q_mats"].items():
            if not requires_grad:
                with torch.no_grad():
                    raw_gpu = qm["raw"].to(device, non_blocking=True)
                    sd_gpu = qm["s_d"].to(device=device, dtype=torch.float32, non_blocking=True)
                    d_gpu = qm["d_orig"].to(device=device, dtype=torch.float32, non_blocking=True)
                    sdm_gpu = qm["s_dm"].to(device=device, dtype=torch.float32, non_blocking=True) if qm["s_dm"] is not None else None
                    dm_gpu = qm["dm_orig"].to(device=device, dtype=torch.float32, non_blocking=True) if qm["dm_orig"] is not None else None
                    raw_sc = apply_scales_to_raw_blocks(
                        raw_gpu, sd_gpu, sdm_gpu, d_gpu, dm_gpu, qm["d_off"], qm["dm_off"], inplace=True
                    )
                    del sd_gpu, d_gpu, sdm_gpu, dm_gpu
                    W_g = eng.unpack(qm["fmt"], raw_sc).to(torch.bfloat16)
                    del raw_sc, raw_gpu
                    W_hf = _ScaledLinearFn._unperm(W_g, qm["perm_mode"], inv_v_perm, qk_rows).contiguous()
                    del W_g
                set_submodule_attr(blk, hf_name, _FixedLinear(W_hf))
                continue

            with torch.no_grad():
                raw_gpu = qm["raw"].to(device, non_blocking=True)
                W_pos, W_neg = unpack_components(eng, qm["fmt"], raw_gpu, qm["d_off"], qm["dm_off"])
                del raw_gpu
            sd_gpu = qm["s_d"].to(device=device, dtype=torch.float32).detach().requires_grad_(True)
            d_gpu = qm["d_orig"].to(device=device, dtype=torch.float32)
            if qm["s_dm"] is not None:
                sdm_gpu = qm["s_dm"].to(device=device, dtype=torch.float32).detach().requires_grad_(True)
                dm_gpu = qm["dm_orig"].to(device=device, dtype=torch.float32)
                active_sdm[hf_name] = sdm_gpu
            else:
                sdm_gpu, dm_gpu = None, None
            slin = QuantScaledLinear(
                W_pos, W_neg, sd_gpu, sdm_gpu, d_gpu, dm_gpu,
                perm_mode=qm["perm_mode"], v_perm=v_perm, inv_v_perm=inv_v_perm, qk_rows=qk_rows,
            )
            del d_gpu, dm_gpu
            set_submodule_attr(blk, hf_name, slin)
            active_sd[hf_name] = sd_gpu
        return blk, active_unq, active_sd, active_sdm

    def compute_head_kl(X_last_cpu, idx_cpu, logp_cpu, backward: bool, return_stats: bool = False):
        n_s, sl, _ = X_last_cpu.shape
        W_lm_gpu = W_lm_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        out_norm_shell.weight = nn.Parameter(
            out_norm_w.to(device=device, dtype=torch.float32).detach(), requires_grad=backward
        )
        G_out = torch.empty((n_s, sl, hidden_size), dtype=torch.float32) if backward else None
        grad_onorm = torch.zeros(hidden_size, device=device, dtype=torch.float32) if backward else None
        tot_kl, tot_toks, tok_chunk = 0.0, 0, 1024
        inv_total = 1.0 / float(max(1, n_s * sl))
        seq_chunk = 4
        per_tok_list = [] if (return_stats and not backward) else None

        for s0 in range(0, n_s, seq_chunk):
            s1 = min(n_s, s0 + seq_chunk)
            cur_s = s1 - s0
            tot_slice = cur_s * sl
            x_seq = X_last_cpu[s0:s1].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(backward)
            h_norm = out_norm_shell(x_seq)
            h_flat = h_norm.detach().reshape(tot_slice, hidden_size)
            idx_flat = idx_cpu[s0:s1].reshape(tot_slice, -1)
            lp_flat = logp_cpu[s0:s1].reshape(tot_slice, -1)
            g_h_flat = torch.empty((tot_slice, hidden_size), device=device, dtype=torch.bfloat16) if backward else None

            with torch.no_grad():
                for c0 in range(0, tot_slice, tok_chunk):
                    c1 = min(tot_slice, c0 + tok_chunk)
                    c_len = c1 - c0
                    logits = torch.mm(h_flat[c0:c1], W_lm_gpu.T).float()
                    idx_c = idx_flat[c0:c1].to(device, non_blocking=True)
                    t_lp_c = lp_flat[c0:c1].to(device, non_blocking=True)
                    kl_c, aux = _eval_partition65_kl_and_grad_inplace(
                        logits, idx_c, t_lp_c, inv_total_tokens=inv_total,
                        backward=backward, return_per_token=(per_tok_list is not None),
                    )
                    tot_kl += kl_c * c_len
                    tot_toks += c_len
                    if backward:
                        g_h_flat[c0:c1] = torch.mm(aux.to(torch.bfloat16), W_lm_gpu)
                    elif per_tok_list is not None:
                        per_tok_list.append(aux)
                    del logits, idx_c, t_lp_c, aux

            if backward:
                g_h_f = g_h_flat.float()
                rms_h = float(g_h_f.pow(2).mean().sqrt().item())
                sc_h = 1.0 / max(rms_h, 1e-12)
                h_norm.backward((g_h_f * sc_h).view_as(h_norm).to(torch.bfloat16))
                G_out[s0:s1] = torch.nan_to_num(x_seq.grad.detach().float() / sc_h, nan=0.0, posinf=0.0, neginf=0.0).cpu()
                if out_norm_shell.weight.grad is not None:
                    grad_onorm.add_(out_norm_shell.weight.grad.detach().float(), alpha=1.0 / sc_h)
                    out_norm_shell.weight.grad = None
                del g_h_f
            del x_seq, h_norm, h_flat, g_h_flat

        stats = None
        if per_tok_list:
            all_k = torch.cat(per_tok_list, dim=0)
            stats = (
                float(torch.quantile(all_k, 0.50).item()),
                float(torch.quantile(all_k, 0.999).item()),
                float(all_k.max().item()),
            )
            del all_k, per_tok_list

        del W_lm_gpu
        if torch.cuda.memory_reserved() > 13 * 1024**3:
            torch.cuda.empty_cache()
        return tot_kl / max(1, tot_toks), G_out, grad_onorm, stats

    @torch.no_grad()
    def eval_val_kl(return_x_last: bool = False):
        X = get_val_emb_exact()
        bs = min(fwd_micro_bs, X.shape[0])
        for ld in layers_data:
            blk, _, _, _ = mount_layer(ld, requires_grad=False)
            X = forward_layer_fast(blk, X, ld["lt"], micro_bs=bs)
            del blk
            if torch.cuda.memory_reserved() > 13 * 1024**3:
                torch.cuda.empty_cache()
        val_kl, _, _, stats = compute_head_kl(X, val_idx, val_logp, backward=False, return_stats=True)
        if return_x_last:
            return val_kl, stats, X
        del X
        return val_kl, stats

    def take_snapshot():
        return {
            "c_emb": c_emb.clone(),
            "out_norm": out_norm_w.clone(),
            "layers": [
                (
                    {k: v.clone() for k, v in ld["unq"].items()},
                    {
                        k: (
                            qm["s_d"].clone(),
                            qm["s_dm"].clone() if qm["s_dm"] is not None else None,
                        )
                        for k, qm in ld["q_mats"].items()
                    },
                )
                for ld in layers_data
            ],
        }

    def restore_snapshot(snap):
        c_emb.copy_(snap["c_emb"])
        out_norm_w.copy_(snap["out_norm"])
        for ld, (unq_s, sc_s) in zip(layers_data, snap["layers"]):
            for k, v in unq_s.items():
                ld["unq"][k].copy_(v)
            for k, (sd_v, sdm_v) in sc_s.items():
                ld["q_mats"][k]["s_d"].copy_(sd_v)
                if sdm_v is not None:
                    ld["q_mats"][k]["s_dm"].copy_(sdm_v)

    t_e0 = time.perf_counter()
    best_val_kl, base_stats = eval_val_kl()
    best_snap = take_snapshot()
    print(f"\n[Baseline] Held-out Val KL = {best_val_kl:.6f} (med={base_stats[0]:.5f}, p99.9={base_stats[1]:.3f}, max={base_stats[2]:.3f}) "
          f"in {time.perf_counter() - t_e0:.1f}s")

    rng = torch.Generator().manual_seed(2026)
    perm_order = torch.randperm(tr_emb.shape[0], generator=rng)
    cursor = 0
    t_train0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        t_st0 = time.perf_counter()
        if cursor + args.batch_seqs > tr_emb.shape[0]:
            perm_order = torch.randperm(tr_emb.shape[0], generator=rng)
            cursor = 0
        b_idx = perm_order[cursor:cursor + args.batch_seqs]
        cursor += args.batch_seqs

        X_base_b = tr_emb[b_idx]
        X_batch = (
            X_base_b.float().view(args.batch_seqs, args.seq_len, n_emb_sb, QK_K)
            * c_emb.view(1, 1, n_emb_sb, 1)
        ).view(args.batch_seqs, args.seq_len, hidden_size).to(torch.bfloat16).contiguous()
        idx_batch = tr_idx[b_idx]
        lp_batch = tr_logp[b_idx]

        lr_mult = get_lr_mult(step, args.steps, warmup=2, min_ratio=0.20)
        lr_sc = args.lr_scale * lr_mult
        lr_nm = args.lr_norm * lr_mult
        lr_sm = args.lr_ssm * lr_mult
        lr_cv = args.lr_conv * lr_mult
        lr_sg = args.lr_ssm_gate * lr_mult

        X_ckpts = [None] * n_layers
        X_cur = X_batch
        with torch.no_grad():
            for ld in layers_data:
                X_ckpts[ld["idx"]] = X_cur
                blk, _, _, _ = mount_layer(ld, requires_grad=False)
                X_cur = forward_layer_fast(blk, X_cur, ld["lt"], micro_bs=min(fwd_micro_bs, args.batch_seqs))
                del blk
                if torch.cuda.memory_reserved() > 13 * 1024**3:
                    torch.cuda.empty_cache()

        tr_kl, G_cur, grad_onorm, _ = compute_head_kl(X_cur, idx_batch, lp_batch, backward=True)
        del X_cur
        g_norm_on = grad_onorm.norm().item()
        if g_norm_on > args.max_grad_norm:
            grad_onorm.mul_(args.max_grad_norm / (g_norm_on + 1e-12))
        adamw_anchored_step_gpu(
            out_norm_w, grad_onorm, out_norm_m, out_norm_v, step, lr_nm,
            anchor_wd=args.norm_anchor, anchor_target_cpu=out_norm_init,
            rms_eps_ratio=0.25,
        )
        del grad_onorm

        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]
            X_in = X_ckpts[idx]
            X_ckpts[idx] = None
            blk, active_unq, active_sd, active_sdm = mount_layer(ld, requires_grad=True)

            mb = bwd_micro_bs
            for s in range(0, args.batch_seqs, mb):
                e = min(args.batch_seqs, s + mb)
                bs = e - s
                x_seq = X_in[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True).detach().requires_grad_(True)
                pos_ids, pos_emb, mask = _slice_hoist(ld["lt"], bs)
                out = blk(x_seq, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                if isinstance(out, tuple):
                    out = out[0]
                g_slice = G_cur[s:e].to(device=device, dtype=torch.float32)
                rms = float(g_slice.pow(2).mean().sqrt().item())
                sc = 1.0 / max(rms, 1e-12)
                out.backward((g_slice * sc).to(torch.bfloat16))
                G_cur[s:e] = torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
                inv_sc = 1.0 / sc
                if s == 0:
                    acc_unq = {k: (p.grad.detach().float() * inv_sc) for k, p in active_unq.items() if p.grad is not None}
                    acc_sd = {k: (t.grad.detach().float() * inv_sc) for k, t in active_sd.items() if t.grad is not None}
                    acc_sdm = {k: (t.grad.detach().float() * inv_sc) for k, t in active_sdm.items() if t.grad is not None}
                else:
                    for k, p in active_unq.items():
                        if p.grad is not None:
                            acc_unq[k].add_(p.grad.detach().float(), alpha=inv_sc)
                    for k, t in active_sd.items():
                        if t.grad is not None:
                            acc_sd[k].add_(t.grad.detach().float(), alpha=inv_sc)
                    for k, t in active_sdm.items():
                        if t.grad is not None:
                            acc_sdm[k].add_(t.grad.detach().float(), alpha=inv_sc)
                for p in active_unq.values():
                    p.grad = None
                for t in active_sd.values():
                    t.grad = None
                for t in active_sdm.values():
                    t.grad = None
                del x_seq, out, g_slice

            sq_gpu = torch.zeros((), device=device, dtype=torch.float32)
            for g in acc_unq.values():
                sq_gpu.add_(g.pow(2).sum())
            for g in acc_sd.values():
                sq_gpu.add_(g.pow(2).sum())
            for g in acc_sdm.values():
                sq_gpu.add_(g.pow(2).sum())
            sq_sum = float(sq_gpu.item())
            clip = min(1.0, args.max_grad_norm / (math.sqrt(max(sq_sum, 1e-24)) + 1e-12))

            for k, g in acc_unq.items():
                m_c, v_c = ld["unq_opt"][k]
                is_gate = ("in_proj_a" in k or "in_proj_b" in k)
                is_conv = ("conv1d" in k)
                lr_u = lr_sg if is_gate else (lr_cv if is_conv else (lr_sm if "dt_bias" in k else lr_nm))
                adamw_anchored_step_gpu(
                    ld["unq"][k], g * clip, m_c, v_c, step, lr_u,
                    anchor_wd=(0.05 if is_gate else args.norm_anchor),
                    anchor_target_cpu=ld["unq_init"][k],
                    rms_eps_ratio=(0.50 if is_gate else (0.30 if is_conv else 0.25)),
                )
            for k, g in acc_sd.items():
                qm = ld["q_mats"][k]
                adamw_anchored_step_gpu(
                    qm["s_d"], g * clip, qm["m_d"], qm["v_d"], step, lr_sc,
                    anchor_wd=args.scale_anchor, anchor_scalar=1.0,
                    rms_eps_ratio=args.scale_rms_eps, clamp_range=(0.80, 1.25),
                )
            for k, g in acc_sdm.items():
                qm = ld["q_mats"][k]
                adamw_anchored_step_gpu(
                    qm["s_dm"], g * clip, qm["m_dm"], qm["v_dm"], step, lr_sc,
                    anchor_wd=args.scale_anchor, anchor_scalar=1.0,
                    rms_eps_ratio=args.scale_rms_eps, clamp_range=(0.80, 1.25),
                )

            del blk, active_unq, active_sd, active_sdm, acc_unq, acc_sd, acc_sdm, X_in
            if torch.cuda.memory_reserved() > 13 * 1024**3:
                torch.cuda.empty_cache()

        # Update token_embd (1, 20) superblock-column scale from exact Layer-0 input gradient G_cur!
        with torch.no_grad():
            grad_cemb = (
                G_cur.float().view(args.batch_seqs, args.seq_len, n_emb_sb, QK_K)
                * X_base_b.float().view(args.batch_seqs, args.seq_len, n_emb_sb, QK_K)
            ).sum(dim=(0, 1, 3)).view(1, n_emb_sb).to(device)
            adamw_anchored_step_gpu(
                c_emb, grad_cemb, m_cemb, v_cemb, step, lr_nm,
                anchor_wd=args.scale_anchor, anchor_scalar=1.0,
                rms_eps_ratio=0.25, clamp_range=(0.88, 1.18),
            )
            del grad_cemb, X_base_b
        del G_cur
        dt_st = time.perf_counter() - t_st0
        el_m = (time.perf_counter() - t_train0) / 60.0
        eta_m = (el_m / step) * (args.steps - step)

        val_msg = ""
        if step % args.eval_every == 0 or step == args.steps:
            v_kl, v_st = eval_val_kl()
            tag = ""
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_snap = take_snapshot()
                tag = " *BEST*"
            val_msg = f" | val_KL={v_kl:.6f} (med={v_st[0]:.5f},p999={v_st[1]:.2f},max={v_st[2]:.2f}){tag}"
        print(f"Step {step:2d}/{args.steps} | tr_KL={tr_kl:.6f}{val_msg} | lr_sc={lr_sc:.2e} | {dt_st:4.1f}s | el={el_m:4.1f}m ETA={eta_m:4.1f}m")

    restore_snapshot(best_snap)
    print(f"\n[Export] Writing {args.out_gguf} from best KL checkpoint (val_KL={best_val_kl:.6f})...")
    t_ex = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_gguf)), exist_ok=True)
    shutil.copy2(args.in_gguf, args.out_gguf)

    with open(args.out_gguf, "r+b") as fout:
        def _patch_bytes(gname: str, data_bytes: bytes):
            _, _, rel_off = tmap[gname]
            fout.seek(data_start + rel_off)
            fout.write(data_bytes)

        out_n_eff = (out_norm_w + out_norm_off).to(torch.float32).contiguous()
        _patch_bytes("output_norm.weight", out_n_eff.view(torch.uint8).numpy().tobytes())

        repacked_emb = apply_scales_to_raw_blocks(
            raw_emb, c_emb.expand_as(d_emb_orig), None, d_emb_orig, None, emb_d_off, None
        )
        _patch_bytes("token_embd.weight", repacked_emb.contiguous().numpy().tobytes())
        del repacked_emb

        for ld in layers_data:
            for pname, (gname, gt, off, reperm_h) in ld["write_specs"].items():
                if off == "neg_exp":
                    val = -ld["unq"][pname].float().clamp(max=20.0).exp()
                elif off == "conv1d_vperm":
                    c2d = ld["unq"][pname].float().squeeze(1)
                    val = torch.cat([c2d[:qk_rows], c2d[qk_rows:][v_perm_cpu]], dim=0).contiguous()
                elif off == "conv1d_raw":
                    val = ld["unq"][pname].float().squeeze(1).contiguous()
                else:
                    val = ld["unq"][pname].float() + float(off)
                if reperm_h:
                    val = val[hperm_cpu]
                if gt == 0:
                    b = val.to(torch.float32).contiguous().view(torch.uint8).numpy().tobytes()
                elif gt == 30:
                    b = val.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
                elif gt == 1:
                    b = val.to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
                else:
                    raise ValueError(f"Unexpected gtype {gt} for {gname}")
                _patch_bytes(gname, b)

            for qm in ld["q_mats"].values():
                repacked = apply_scales_to_raw_blocks(
                    qm["raw"], qm["s_d"], qm["s_dm"], qm["d_orig"], qm["dm_orig"], qm["d_off"], qm["dm_off"]
                )
                _patch_bytes(qm["gname"], repacked.contiguous().numpy().tobytes())
        fout.flush()

    print(f"DONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter() - t_all0)/60:.2f} min total "
          f"(export {time.perf_counter() - t_ex:.1f}s).")


if __name__ == "__main__":
    main()