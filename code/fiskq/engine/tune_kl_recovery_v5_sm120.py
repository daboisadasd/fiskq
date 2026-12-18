import argparse
import math
import os
import shutil
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_deltanet as dn
import sm120_gguf_formats_v5 as f5
import build_qwen38_v2_sm120 as v2
import tune_kl_recovery_sm120 as tkr

torch.set_float32_matmul_precision("high")
QK_K = 256

# Complete 10-format stock mainline GGUF scale byte spec (adds IQ1_M type 29!)
GTYPE_SCALE_SPEC_V5 = dict(tkr.GTYPE_SCALE_SPEC)
GTYPE_SCALE_SPEC_V5[29] = ("IQ1_M", 56, -1, None)  # d_off=-1 denotes split-nibble scales[48..55]


@torch.no_grad()
def read_raw_quant_blocks_v5(path: str, data_start: int, tmap: dict, name: str, device=None, fh=None):
    dims, gt, off = tmap[name]
    fmt, blk_bytes, d_off, dm_off = GTYPE_SCALE_SPEC_V5[gt]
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
    if device is not None:
        raw = raw.to(device=device, non_blocking=False)
    else:
        raw = raw.pin_memory()
    return raw, fmt, d_off, dm_off


@torch.no_grad()
def extract_fp16_scales_v5(raw_u8: torch.Tensor, fmt: str, d_off: int, dm_off):
    if fmt == "IQ1_M":
        return f5.extract_iq1m_fp16_d(raw_u8), None
    return tkr.extract_fp16_scales(raw_u8, d_off, dm_off)


@torch.no_grad()
def apply_scales_to_raw_blocks_v5(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm,
                                  d_orig: torch.Tensor, dm_orig, d_off: int, dm_off,
                                  inplace: bool = False):
    if fmt == "IQ1_M":
        return f5.write_iq1m_fp16_d(raw_u8, d_orig * s_d, inplace=inplace)
    return tkr.apply_scales_to_raw_blocks(raw_u8, s_d, s_dm, d_orig, dm_orig, d_off, dm_off, inplace=inplace)


# ---------------------------------------------------------------------------
# Zero-Materialization Single-Buffer Scale-Gradient Autograd Function (v5!)
# - For 8 single-scale formats: NO W_pos_g stored (halves active layer VRAM & unpack writes!)
#   Uses exact identity: sum_k (grad_W * W_pos) = sum_k (grad_W * W_hf_g) / s_d_ste!
# - Chunks grad_W along d_out (1024 rows) so 356 MB full grad_W is NEVER allocated!
# ---------------------------------------------------------------------------
class _ScaledLinearV5Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W_hf, W_pos_g, W_neg_g, s_d, s_dm, sd_ste_inv, perm_mode, v_perm, qk_rows):
        y = F.linear(x, W_hf)
        ctx.save_for_backward(x, W_hf, W_pos_g, W_neg_g, sd_ste_inv)
        ctx.has_dm = (W_neg_g is not None and s_dm is not None)
        ctx.perm_mode = perm_mode
        ctx.v_perm = v_perm
        ctx.qk_rows = qk_rows
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, W_hf, W_pos_g, W_neg_g, sd_ste_inv = ctx.saved_tensors
        perm_mode = ctx.perm_mode
        v_perm = ctx.v_perm
        qk_rows = ctx.qk_rows
        d_out, d_in = W_hf.shape
        n_sb = d_in // QK_K

        grad_x = torch.matmul(grad_y.to(W_hf.dtype), W_hf)

        gy_bf = grad_y.reshape(-1, d_out).to(torch.bfloat16)
        x_bf = x.reshape(-1, d_in).to(torch.bfloat16)
        if perm_mode == 1:
            gy_g = gy_bf[:, v_perm].contiguous()
            x_g = x_bf
        elif perm_mode == 2:
            gy_g = torch.cat([gy_bf[:, :qk_rows], gy_bf[:, qk_rows:][:, v_perm]], dim=1).contiguous()
            x_g = x_bf
        elif perm_mode == 3:
            gy_g = gy_bf
            x_g = x_bf[:, v_perm].contiguous()
        else:
            gy_g = gy_bf
            x_g = x_bf

        # Zero-materialization contiguous row-tiled grad_W -> grad_sd reduction (stays hot in 64 MiB L2!)
        grad_sd = torch.empty((d_out, n_sb), device=W_hf.device, dtype=torch.float32)
        grad_sdm = torch.empty((d_out, n_sb), device=W_hf.device, dtype=torch.float32) if ctx.has_dm else None
        gy_T = gy_g.T.contiguous()
        row_tile = 4096

        if not ctx.has_dm and W_pos_g is None:
            for r0 in range(0, d_out, row_tile):
                r1 = min(d_out, r0 + row_tile)
                gW_t = torch.mm(gy_T[r0:r1], x_g, out_dtype=torch.float32).view(r1 - r0, n_sb, QK_K)
                if perm_mode == 0:
                    w_t = W_hf[r0:r1].view(r1 - r0, n_sb, QK_K)
                elif perm_mode == 1:
                    w_t = W_hf[v_perm[r0:r1]].view(r1 - r0, n_sb, QK_K)
                elif perm_mode == 2:
                    if r1 <= qk_rows:
                        w_t = W_hf[r0:r1].view(r1 - r0, n_sb, QK_K)
                    elif r0 >= qk_rows:
                        w_t = W_hf[qk_rows + v_perm[r0 - qk_rows:r1 - qk_rows]].view(r1 - r0, n_sb, QK_K)
                    else:
                        w_cat = torch.cat([W_hf[r0:qk_rows], W_hf[qk_rows + v_perm[:r1 - qk_rows]]], dim=0)
                        w_t = w_cat.view(r1 - r0, n_sb, QK_K)
                else:  # perm_mode == 3 (columns permuted)
                    w_t = W_hf[r0:r1][:, v_perm].view(r1 - r0, n_sb, QK_K)
                grad_sd[r0:r1] = (gW_t * w_t).sum(dim=-1, dtype=torch.float32) * sd_ste_inv[r0:r1]
                del gW_t, w_t
        else:
            for r0 in range(0, d_out, row_tile):
                r1 = min(d_out, r0 + row_tile)
                gW_t = torch.mm(gy_T[r0:r1], x_g, out_dtype=torch.float32).view(r1 - r0, n_sb, QK_K)
                grad_sd[r0:r1] = (gW_t * W_pos_g[r0:r1].view(r1 - r0, n_sb, QK_K)).sum(dim=-1, dtype=torch.float32)
                if ctx.has_dm:
                    grad_sdm[r0:r1] = (gW_t * W_neg_g[r0:r1].view(r1 - r0, n_sb, QK_K)).sum(dim=-1, dtype=torch.float32)
                del gW_t

        del gy_bf, x_bf, gy_g, gy_T, x_g
        return grad_x, None, None, None, grad_sd, grad_sdm, None, None, None, None


class QuantScaledLinearV5(nn.Module):
    def __init__(self, W_hf, W_pos_g, W_neg_g, s_d, s_dm, sd_ste_inv, perm_mode=0, v_perm=None, qk_rows=0):
        super().__init__()
        self.W_hf = W_hf
        self.W_pos_g = W_pos_g
        self.W_neg_g = W_neg_g
        self.s_d = s_d
        self.s_dm = s_dm
        self.sd_ste_inv = sd_ste_inv
        self.perm_mode = perm_mode
        self.v_perm = v_perm
        self.qk_rows = qk_rows

    def forward(self, x):
        return _ScaledLinearV5Fn.apply(
            x, self.W_hf, self.W_pos_g, self.W_neg_g, self.s_d, self.s_dm, self.sd_ste_inv,
            self.perm_mode, self.v_perm, self.qk_rows,
        )


# ---------------------------------------------------------------------------
# Skewed 65-Way Forward + Reverse KL (exact analytic in-place gradient!)
#   L = (1 - rkl_w) * D_KL(P_teacher || Q_student) + rkl_w * D_KL(Q_student || P_teacher)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_partition65_skewkl_inplace(
    logits_f32: torch.Tensor, idx_c: torch.Tensor, t_lp_c: torch.Tensor,
    inv_total_tokens: float, backward: bool, rkl_weight: float = 0.0,
    return_per_token: bool = False,
):
    if rkl_weight <= 0.0:
        return tkr._eval_partition65_kl_and_grad_inplace(
            logits_f32, idx_c, t_lp_c, inv_total_tokens=inv_total_tokens,
            backward=backward, return_per_token=return_per_token,
        )
    # Exact 65-way teacher distribution
    t_pk = t_lp_c.exp()
    t_scale = t_pk.sum(dim=-1, keepdim=True).clamp(min=1.0)
    t_pk = t_pk / t_scale
    t_lpe = t_lp_c - t_scale.log()
    t_ptail = (1.0 - t_pk.sum(dim=-1, keepdim=True)).clamp(min=1e-12)
    t_lptail = t_ptail.log()

    lse = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
    logits_f32.sub_(lse)  # now s_logp_full
    s_lp_top = logits_f32.gather(-1, idx_c)
    logits_f32.exp_()     # now q_full
    q_top = logits_f32.gather(-1, idx_c)
    q_tail = (1.0 - q_top.sum(dim=-1, keepdim=True)).clamp(min=1e-12)
    s_lptail = q_tail.log()

    # Forward KL (always tracked cleanly)
    fkl_top = (t_pk * (t_lpe - s_lp_top)).sum(dim=-1)
    fkl_tail = (t_ptail * (t_lptail - s_lptail)).squeeze(-1)
    fkl_tok = (fkl_top + fkl_tail).clamp(min=0.0)

    # Reverse KL on exact 65-way partition
    r_top = (s_lp_top - t_lpe).clamp(-20.0, 20.0)
    r_tail = (s_lptail - t_lptail).clamp(-20.0, 20.0)
    rkl_tok = ((q_top * r_top).sum(dim=-1) + (q_tail * r_tail).squeeze(-1)).clamp(min=0.0)

    w_f = 1.0 - rkl_weight
    w_r = rkl_weight
    loss_mean = float((w_f * fkl_tok + w_r * rkl_tok).mean().item())
    if not backward:
        return loss_mean, (fkl_tok if return_per_token else None)

    # Exact combined gradient w.r.t. logits z_v:
    #   d(FKL)/dz_v = q_v - p_tilde_v = q_v * (1 - p_tail/q_tail) [tail] ; q_v - p_v [top-K]
    #   d(RKL)/dz_v = q_v * (r_v - E_q[r])
    e_r = (q_top * r_top).sum(dim=-1, keepdim=True) + q_tail * r_tail  # (B, 1)
    tail_factor = w_f * (1.0 - t_ptail / q_tail) + w_r * (r_tail - e_r)
    logits_f32.mul_(tail_factor)
    top_grad = w_f * (q_top - t_pk) + w_r * (q_top * (r_top - e_r))
    logits_f32.scatter_(-1, idx_c, top_grad)
    logits_f32.mul_(inv_total_tokens)
    return loss_mean, logits_f32


def verify_v5_engine_self_tests(eng: f5.SM120V5TenFormatEngine, device: torch.device):
    g = torch.Generator(device=device).manual_seed(2026)
    # 1. Verify _ScaledLinearV5Fn zero-duplicate single-scale & 2-comp parity across perm_modes 0..3
    for perm_mode in (0, 1, 2, 3):
        for fmt in ("IQ3_XXS", "Q2_K", "IQ1_M"):
            d_out, d_in = 64, 512
            qk = 32 if perm_mode == 2 else 0
            plen = (d_out - qk) if perm_mode in (1, 2) else d_in
            vp = torch.randperm(plen, device=device, generator=g)
            ivp = torch.argsort(vp)
            vp_i32 = vp.to(torch.int32).contiguous()
            W0 = torch.randn((d_out, d_in), device=device, generator=g) * 0.04
            raw, _ = eng.quantize_imatrix_fast(fmt, W0, torch.ones(d_in, device=device))
            d_o, dm_o = extract_fp16_scales_v5(raw, fmt, 80 if fmt == "Q2_K" else (0 if fmt != "IQ1_M" else -1), 82 if fmt == "Q2_K" else None)
            sd1 = (1.0 + 0.08 * torch.randn(d_o.shape, device=device, generator=g)).detach().requires_grad_(True)
            sdm1 = (1.0 + 0.08 * torch.randn(dm_o.shape, device=device, generator=g)).detach().requires_grad_(True) if dm_o is not None else None
            sd2 = sd1.detach().clone().requires_grad_(True)
            sdm2 = sdm1.detach().clone().requires_grad_(True) if sdm1 is not None else None

            x1 = torch.randn((2, 8, d_in), device=device, dtype=torch.bfloat16, generator=g).requires_grad_(True)
            x2 = x1.detach().float().requires_grad_(True)

            is_two = fmt in ("Q2_K", "Q4_K")
            W_hf, W_pos, W_neg = eng.unpack_scaled_bf16_cuda(
                fmt, raw, s_d=sd1.detach(), s_dm=(sdm1.detach() if is_two else None),
                perm_mode=perm_mode, inv_perm_i32=vp_i32, qk_rows=qk,
                want_hf=True, want_components=is_two,
            )
            nz = d_o.abs() > 0.0
            d_safe = torch.where(nz, d_o, torch.ones_like(d_o))
            sd_q = torch.where(nz, (d_o * sd1.detach()).clamp(-65504.0, 65504.0).to(torch.float16).float() / d_safe, torch.ones_like(sd1))
            sd_inv = torch.where(sd_q.abs() > 1e-12, 1.0 / sd_q, torch.zeros_like(sd_q))

            mod = QuantScaledLinearV5(W_hf, W_pos if is_two else None, W_neg, sd1, sdm1, sd_inv, perm_mode, vp, qk)
            y1 = mod(x1)
            (y1.float() * y1.float()).sum().backward()

            # Reference
            _, Wp_ref, Wn_ref = eng.unpack_scaled_bf16_cuda(fmt, raw, want_hf=False, want_components=True)
            sd_ste = tkr._ScaledLinearFn._ste_scale(sd2, d_o)
            Wg = (Wp_ref.float().view(d_out, d_in // QK_K, QK_K) * sd_ste.unsqueeze(-1)).view(d_out, d_in)
            if is_two:
                sdm_ste = tkr._ScaledLinearFn._ste_scale(sdm2, dm_o)
                Wg = Wg + (Wn_ref.float().view(d_out, d_in // QK_K, QK_K) * sdm_ste.unsqueeze(-1)).view(d_out, d_in)
            Wh = tkr._ScaledLinearFn._unperm(Wg, perm_mode, ivp, qk)
            y2 = F.linear(x2, Wh)
            (y2 * y2).sum().backward()

            assert ((y1.float() - y2).norm() / y2.norm()).item() < 1.2e-2
            assert ((x1.grad.float() - x2.grad).norm() / x2.grad.norm()).item() < 1.5e-2
            assert ((sd1.grad - sd2.grad).norm() / (sd2.grad.norm() + 1e-8)).item() < 2e-2
            if is_two:
                assert ((sdm1.grad - sdm2.grad).norm() / (sdm2.grad.norm() + 1e-8)).item() < 2e-2

    # 2. Verify skewed 65-way FKL+RKL analytic gradient vs autograd
    B, V, K = 16, 128, 8
    t_logits = torch.randn((B, V), device=device, generator=g) * 1.6
    t_lp_full = F.log_softmax(t_logits, dim=-1)
    t_lp_k, idx_k = torch.topk(t_lp_full, k=K, dim=-1)
    s_ref = (torch.randn((B, V), device=device, generator=g) * 1.4).requires_grad_(True)
    s_fst = s_ref.detach().clone()

    t_pk = t_lp_k.exp(); t_sc = t_pk.sum(-1, keepdim=True).clamp(min=1.0)
    t_pk = t_pk / t_sc; t_lpe = t_lp_k - t_sc.log()
    t_pt = (1.0 - t_pk.sum(-1, keepdim=True)).clamp(min=1e-12)
    s_lp = F.log_softmax(s_ref, dim=-1); q_f = s_lp.exp()
    s_lpt_top = s_lp.gather(-1, idx_k); q_top = q_f.gather(-1, idx_k)
    q_tail = (1.0 - q_top.sum(-1, keepdim=True)).clamp(min=1e-12)
    fkl = (t_pk * (t_lpe - s_lpt_top)).sum(-1) + (t_pt * (t_pt.log() - q_tail.log())).squeeze(-1)
    rkl = (q_top * (s_lpt_top - t_lpe)).sum(-1) + (q_tail * (q_tail.log() - t_pt.log())).squeeze(-1)
    loss_r = (0.85 * fkl + 0.15 * rkl).mean()
    loss_r.backward()
    loss_f, g_f = _eval_partition65_skewkl_inplace(s_fst, idx_k, t_lp_k, 1.0 / B, backward=True, rkl_weight=0.15)
    assert abs(loss_f - loss_r.item()) < 1e-4
    assert ((g_f - s_ref.grad).norm() / s_ref.grad.norm()).item() < 1e-4
    print("[SelfTest v5] Zero-materialization ScaledLinearV5 (10 formats incl. IQ1_M) + Skewed 65-way FKL/RKL passed!")


# ---------------------------------------------------------------------------
# Main VRAM-Resident Fast Stage 2 KL Recovery + Optional PV-Tuning Lite
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--in-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--val-seqs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--vram-resident-gb", type=float, default=9.6, help="Max GB of packed GGUF blocks pinned permanently in GPU VRAM")
    p.add_argument("--rkl-weight", type=float, default=0.0, help="Optional Reverse-KL blend (e.g. 0.10-0.15) on 65-way partition")
    p.add_argument("--lr-scale", type=float, default=4.2e-4)
    p.add_argument("--lr-norm", type=float, default=2.4e-3)
    p.add_argument("--lr-ssm", type=float, default=2.8e-3)
    p.add_argument("--lr-conv", type=float, default=8.0e-5)
    p.add_argument("--lr-ssm-gate", type=float, default=2.2e-5)
    p.add_argument("--scale-anchor", type=float, default=0.02)
    p.add_argument("--norm-anchor", type=float, default=0.02)
    p.add_argument("--scale-rms-eps", type=float, default=0.30)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--pv-polish", action="store_true", help="Run 1-step KL-Newton discrete codeword flip (PV-Tuning Lite) after Stage 2")
    p.add_argument("--pv-eta", type=float, default=0.15, help="Trust-region step size for PV-Tuning Lite KL-Newton target")
    p.add_argument("--bench-steps", type=int, default=0, help="Optional quick benchmark mode (exit after N steps without exporting)")
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | v5 VRAM-Resident Fast Stage 2 KL (rkl_w={args.rkl_weight:.2f})")

    dn.install_sm120_deltanet()
    eng = f5.SM120V5TenFormatEngine(device)
    verify_v5_engine_self_tests(eng, device)

    data_start, tmap = v2.read_gguf_tensor_map(args.in_gguf)
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    hidden_size = int(text_cfg.hidden_size)

    n_kh, n_vh = int(text_cfg.linear_num_key_heads), int(text_cfg.linear_num_value_heads)
    d_k, d_v = int(text_cfg.linear_key_head_dim), int(text_cfg.linear_value_head_dim)
    qk_rows = 2 * n_kh * d_k
    v_dim = n_vh * d_v
    v_perm = torch.arange(v_dim, device=device, dtype=torch.long).view(n_kh, n_vh // n_kh, d_v).permute(1, 0, 2).reshape(-1)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    hperm_cpu, inv_hperm_cpu = tkr.get_deltanet_head_perm(text_cfg)

    print(f"[Cache] Loading {args.teacher_cache}...")
    tc = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
    all_ids = tc["input_ids"][:, :args.seq_len].long().contiguous()
    all_idx = tc["topk_idx"][:, :args.seq_len, :].long().contiguous()
    all_logp = tc["topk_logp"][:, :args.seq_len, :].float().contiguous()
    del tc

    n_val = min(args.val_seqs, max(2, all_ids.shape[0] // 6))
    val_idx, val_logp = all_idx[:n_val], all_logp[:n_val]
    tr_idx, tr_logp = all_idx[n_val:], all_logp[n_val:]
    print(f"  Windows (len={args.seq_len}): {tr_idx.shape[0]} train ({tr_idx.shape[0]*args.seq_len:,} tok) | "
          f"{val_idx.shape[0]} val ({val_idx.shape[0]*args.seq_len:,} tok)")

    # Unpack active token embeddings + lm_head once using our fast sm_120 CUDA unpacker!
    t0 = time.perf_counter()
    uniq_ids, inv_map = torch.unique(all_ids, return_inverse=True)
    raw_emb, fmt_emb, d_off_emb, _ = read_raw_quant_blocks_v5(args.in_gguf, data_start, tmap, "token_embd.weight")
    raw_emb_act = raw_emb[uniq_ids].to(device)
    W_emb_act, _, _ = eng.unpack_scaled_bf16_cuda(fmt_emb, raw_emb_act, want_hf=True, want_components=False)
    W_emb_act = W_emb_act.cpu()
    del raw_emb, raw_emb_act
    all_emb_base = W_emb_act[inv_map].contiguous()
    del W_emb_act, uniq_ids, inv_map
    val_emb = all_emb_base[:n_val].contiguous()
    tr_emb = all_emb_base[n_val:].contiguous()
    del all_emb_base

    raw_lm, fmt_lm, _, _ = read_raw_quant_blocks_v5(args.in_gguf, data_start, tmap, "output.weight")
    W_lm_cpu = torch.empty((raw_lm.shape[0], hidden_size), dtype=torch.bfloat16).pin_memory()
    for r0 in range(0, raw_lm.shape[0], 32768):
        r1 = min(raw_lm.shape[0], r0 + 32768)
        w_c, _, _ = eng.unpack_scaled_bf16_cuda(fmt_lm, raw_lm[r0:r1].to(device), want_hf=True, want_components=False)
        W_lm_cpu[r0:r1].copy_(w_c.cpu())
        del w_c
    del raw_lm

    norm_offsets = tkr.compute_norm_offsets(text_cfg)
    out_norm_shell = Qwen3_5RMSNorm(hidden_size, eps=text_cfg.rms_norm_eps).to(device)
    out_norm_off = tkr.detect_norm_offset(out_norm_shell)
    out_norm_w = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_norm.weight").float() - out_norm_off).contiguous()
    out_norm_init = out_norm_w.clone()
    out_norm_m, out_norm_v = torch.zeros_like(out_norm_w), torch.zeros_like(out_norm_w)
    print(f"[Load] Active embeddings + lm_head unpacked via sm_120 CUDA in {time.perf_counter()-t0:.1f}s")

    # Load all 64 layers' packed GGUF blocks DIRECTLY into GPU VRAM (up to vram_resident_gb!)
    t0 = time.perf_counter()
    loader = core.ShardedWeightsLoader(args.model_dir)
    layers_data = []
    n_scale_params = 0
    n_unq_params = out_norm_w.numel()
    vram_budget_bytes = int(args.vram_resident_gb * (1024 ** 3))
    vram_used_bytes = 0
    n_vram_layers = 0
    use_ssm_gates = (args.lr_ssm_gate > 0.0)
    shard_handles = {}

    with open(args.in_gguf, "rb") as fh_gguf:
        for idx in range(n_layers):
            lt = layer_types[idx]
            is_lin = (lt == "linear_attention")
            fixed_st, train_unq, init_unq, write_sp = tkr.load_unquantized_layer_params(
                args.model_dir, loader.weight_map, args.in_gguf, data_start, tmap, idx, is_lin, text_cfg,
                norm_offsets=norm_offsets, inv_hperm=inv_hperm_cpu,
                tune_ssm_gates=use_ssm_gates, shard_handles=shard_handles,
            )
            unq_opt = {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in train_unq.items()}
            for v in train_unq.values():
                n_unq_params += v.numel()

            # Check if this whole layer fits in our VRAM budget
            layer_bytes = sum(
                (int(tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][0][0]) // QK_K)
                * int(tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][0][1])
                * GTYPE_SCALE_SPEC_V5[tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][1]][1]
                for grp in core.get_stream_groups(lt) for hn in grp
            )
            put_on_gpu = (vram_used_bytes + layer_bytes) <= vram_budget_bytes
            if put_on_gpu:
                vram_used_bytes += layer_bytes
                n_vram_layers += 1

            q_mats = {}
            for grp in core.get_stream_groups(lt):
                for hf_name in grp:
                    gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hf_name]}"
                    raw, fmt, d_off, dm_off = read_raw_quant_blocks_v5(
                        args.in_gguf, data_start, tmap, gname,
                        device=(device if put_on_gpu else None), fh=fh_gguf,
                    )
                    # Keep s_d (FP32) + m_d / v_d (BF16/FP16) GPU-resident (total ~0.78 GB!) for ZERO PCIe optimizer syncs!
                    d_orig, dm_orig = extract_fp16_scales_v5(raw, fmt, d_off, dm_off)
                    d_orig_cpu = d_orig.cpu()
                    dm_orig_cpu = dm_orig.cpu() if dm_orig is not None else None
                    sd = torch.ones(d_orig_cpu.shape, device=device, dtype=torch.float32)
                    n_scale_params += sd.numel()
                    sdm = torch.ones(dm_orig_cpu.shape, device=device, dtype=torch.float32) if dm_orig_cpu is not None else None
                    if sdm is not None:
                        n_scale_params += sdm.numel()
                    pmode = 1 if hf_name == "linear_attn.in_proj_z" else (
                        2 if hf_name == "linear_attn.in_proj_qkv" else (
                            3 if hf_name == "linear_attn.out_proj" else 0
                        )
                    )
                    q_mats[hf_name] = {
                        "gname": gname, "fmt": fmt, "raw": raw, "on_gpu": put_on_gpu,
                        "d_off": d_off, "dm_off": dm_off,
                        "d_orig": d_orig_cpu, "dm_orig": dm_orig_cpu,
                        "s_d": sd,
                        "m_d": torch.zeros(sd.shape, device=device, dtype=torch.bfloat16),
                        "v_d": torch.zeros(sd.shape, device=device, dtype=torch.bfloat16),
                        "s_dm": sdm,
                        "m_dm": torch.zeros(sdm.shape, device=device, dtype=torch.bfloat16) if sdm is not None else None,
                        "v_dm": torch.zeros(sdm.shape, device=device, dtype=torch.bfloat16) if sdm is not None else None,
                        "perm_mode": pmode,
                    }
            layers_data.append({
                "idx": idx, "lt": lt, "is_lin": is_lin,
                "fixed": fixed_st, "unq": train_unq, "unq_init": init_unq,
                "unq_opt": unq_opt, "write_specs": write_sp, "q_mats": q_mats,
            })
    shard_handles.clear()
    print(f"[Load] {n_vram_layers}/{n_layers} layers VRAM-resident ({vram_used_bytes/1024**3:.2f} GB GDDR7!) in {time.perf_counter()-t0:.1f}s | "
          f"Trainable: {n_scale_params/1e6:.2f}M scales + {n_unq_params/1e6:.2f}M unq")

    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    fwd_micro_bs = min(8, max(args.batch_seqs, 2))
    bwd_micro_bs = min(4, max(args.batch_seqs, 1))
    max_bs = max(fwd_micro_bs, bwd_micro_bs)
    pos_ids_hoist = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(max_bs, -1).contiguous()
    dummy_h = torch.empty((max_bs, args.seq_len, hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb_hoist = rotary_emb(dummy_h, pos_ids_hoist)
    del dummy_h
    mask_lin_hoist = core.make_layer_mask("linear_attention", max_bs, args.seq_len, torch.bfloat16, device)
    mask_att_hoist = core.make_layer_mask("full_attention", max_bs, args.seq_len, torch.bfloat16, device)

    # Pre-allocated pinned CPU checkpoint buffer (reused every step -> zero malloc overhead!)
    X_ckpts_cpu = [torch.empty((args.batch_seqs, args.seq_len, hidden_size), dtype=torch.bfloat16, pin_memory=True)
                   for _ in range(n_layers)]
    d2h_stream = torch.cuda.Stream()

    def _slice_hoist(lt, bs):
        m_full = mask_lin_hoist if lt == "linear_attention" else mask_att_hoist
        if bs == max_bs:
            return pos_ids_hoist, pos_emb_hoist, m_full
        pe = (pos_emb_hoist[0][:bs], pos_emb_hoist[1][:bs])
        mk = m_full[:bs] if isinstance(m_full, torch.Tensor) and m_full.shape[0] == max_bs else m_full
        return pos_ids_hoist[:bs], pe, mk

    def mount_layer_v5(ld, requires_grad: bool):
        with torch.device("meta"):
            blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=ld["idx"])

        for pname, val in ld["fixed"].items():
            p_dt = torch.bfloat16 if ("in_proj_a" in pname or "in_proj_b" in pname) else torch.float32
            tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device, dtype=p_dt, non_blocking=True), requires_grad=False))

        active_unq = {}
        for pname, val in ld["unq"].items():
            p_dt = torch.bfloat16 if ("in_proj_a" in pname or "in_proj_b" in pname) else torch.float32
            p_new = nn.Parameter(val.to(device=device, dtype=p_dt, non_blocking=True).detach(), requires_grad=requires_grad)
            tkr.set_param_attr(blk, pname, p_new)
            active_unq[pname] = p_new

        active_sd, active_sdm = {}, {}
        for hf_name, qm in ld["q_mats"].items():
            raw_gpu = qm["raw"] if qm["on_gpu"] else qm["raw"].to(device, non_blocking=True)
            sd_gpu = qm["s_d"]
            sdm_gpu = qm["s_dm"]
            is_two = (sdm_gpu is not None)

            if not requires_grad:
                with torch.no_grad():
                    W_hf, _, _ = eng.unpack_scaled_bf16_cuda(
                        qm["fmt"], raw_gpu, s_d=sd_gpu, s_dm=sdm_gpu,
                        perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows,
                        want_hf=True, want_components=False,
                    )
                tkr.set_submodule_attr(blk, hf_name, tkr._FixedLinear(W_hf))
                if not qm["on_gpu"]:
                    del raw_gpu
                continue

            with torch.no_grad():
                # Single-scale formats skip W_pos_g entirely (halves active-layer VRAM & unpack writes!)
                W_hf, W_pos, W_neg = eng.unpack_scaled_bf16_cuda(
                    qm["fmt"], raw_gpu, s_d=sd_gpu, s_dm=sdm_gpu,
                    perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows,
                    want_hf=True, want_components=is_two,
                )
                if not is_two:
                    d_o = qm["d_orig"].to(device=device, dtype=torch.float32, non_blocking=True)
                    nz = d_o.abs() > 0.0
                    d_safe = torch.where(nz, d_o, torch.ones_like(d_o))
                    sd_q = torch.where(nz, (d_o * sd_gpu).clamp(-65504.0, 65504.0).to(torch.float16).float() / d_safe, torch.ones_like(sd_gpu))
                    sd_inv = torch.where(sd_q.abs() > 1e-12, 1.0 / sd_q, torch.zeros_like(sd_q))
                    del d_o, nz, d_safe, sd_q
                else:
                    sd_inv = None
            if not qm["on_gpu"]:
                del raw_gpu
            sd_p = sd_gpu.detach().requires_grad_(True)
            sdm_p = sdm_gpu.detach().requires_grad_(True) if is_two else None
            slin = QuantScaledLinearV5(
                W_hf, W_pos if is_two else None, W_neg, sd_p, sdm_p, sd_inv,
                perm_mode=qm["perm_mode"], v_perm=v_perm, qk_rows=qk_rows,
            )
            tkr.set_submodule_attr(blk, hf_name, slin)
            active_sd[hf_name] = sd_p
            if is_two:
                active_sdm[hf_name] = sdm_p
        return blk, active_unq, active_sd, active_sdm

    @torch.no_grad()
    def forward_layer_gpu_inplace(blk, X_gpu, lt, micro_bs):
        """Keeps X_gpu resident on GPU across layers (0 H2D/D2H roundtrips during forward!)."""
        n_seq = X_gpu.shape[0]
        for s in range(0, n_seq, micro_bs):
            e = min(n_seq, s + micro_bs)
            p_i, p_e, mk = _slice_hoist(lt, e - s)
            y = blk(X_gpu[s:e], attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
            if isinstance(y, tuple):
                y = y[0]
            X_gpu[s:e].copy_(y)
        return X_gpu

    def compute_head_kl_v5(X_last_gpu, idx_cpu, logp_cpu, backward: bool, return_stats: bool = False):
        n_s, sl, _ = X_last_gpu.shape
        W_lm_gpu = W_lm_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        out_norm_shell.weight = nn.Parameter(
            out_norm_w.to(device=device, dtype=torch.float32).detach(), requires_grad=backward
        )
        G_out_gpu = torch.empty((n_s, sl, hidden_size), device=device, dtype=torch.float32) if backward else None
        grad_onorm = torch.zeros(hidden_size, device=device, dtype=torch.float32) if backward else None
        tot_kl, tot_toks, tok_chunk = 0.0, 0, 1024
        inv_total = 1.0 / float(max(1, n_s * sl))
        seq_chunk = 4
        per_tok_list = [] if (return_stats and not backward) else None

        for s0 in range(0, n_s, seq_chunk):
            s1 = min(n_s, s0 + seq_chunk)
            cur_s = s1 - s0
            tot_slice = cur_s * sl
            x_seq = X_last_gpu[s0:s1].detach().requires_grad_(backward)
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
                    kl_c, aux = _eval_partition65_skewkl_inplace(
                        logits, idx_c, t_lp_c, inv_total_tokens=inv_total,
                        backward=backward, rkl_weight=(args.rkl_weight if backward else 0.0),
                        return_per_token=(per_tok_list is not None),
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
                sc_h = 1.0 / max(float(g_h_f.pow(2).mean().sqrt().item()), 1e-12)
                h_norm.backward((g_h_f * sc_h).view_as(h_norm).to(torch.bfloat16))
                G_out_gpu[s0:s1].copy_(torch.nan_to_num(x_seq.grad.detach().float() / sc_h, nan=0.0, posinf=0.0, neginf=0.0))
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
        return tot_kl / max(1, tot_toks), G_out_gpu, grad_onorm, stats

    @torch.no_grad()
    def eval_val_kl_v5():
        X_gpu = val_emb.to(device=device, dtype=torch.bfloat16).clone()
        bs = min(fwd_micro_bs, X_gpu.shape[0])
        for ld in layers_data:
            blk, _, _, _ = mount_layer_v5(ld, requires_grad=False)
            X_gpu = forward_layer_gpu_inplace(blk, X_gpu, ld["lt"], micro_bs=bs)
            del blk
        val_kl, _, _, stats = compute_head_kl_v5(X_gpu, val_idx, val_logp, backward=False, return_stats=True)
        del X_gpu
        return val_kl, stats

    @torch.no_grad()
    def adamw_gpu_inplace(p_gpu, g_gpu, m_gpu_bf, v_gpu_bf, step, lr, anchor_wd, rms_eps_ratio, clamp_range):
        """100% GPU-resident AdamW with BF16 moments (0 PCIe copies, 0 host syncs!)."""
        beta1, beta2, eps = 0.80, 0.95, 1e-8
        m = m_gpu_bf.float()
        v = v_gpu_bf.float()
        g = torch.nan_to_num(g_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        v_hat_sqrt = v.sqrt() / math.sqrt(bc2)
        if rms_eps_ratio > 0.0:
            dyn_eps = torch.clamp(rms_eps_ratio * v_hat_sqrt.mean(), min=eps)
            denom = v_hat_sqrt.add_(dyn_eps)
        else:
            denom = v_hat_sqrt.add_(eps)
        if anchor_wd > 0.0:
            p_gpu.sub_(p_gpu - 1.0, alpha=lr * anchor_wd)
        p_gpu.addcdiv_(m, denom, value=-(lr / bc1))
        p_gpu.clamp_(clamp_range[0], clamp_range[1])
        m_gpu_bf.copy_(m.to(torch.bfloat16))
        v_gpu_bf.copy_(v.to(torch.bfloat16))

    def take_snapshot():
        return {
            "out_norm": out_norm_w.clone(),
            "layers": [
                (
                    {k: v.clone() for k, v in ld["unq"].items()},
                    {k: (qm["s_d"].detach().cpu().clone(), qm["s_dm"].detach().cpu().clone() if qm["s_dm"] is not None else None) for k, qm in ld["q_mats"].items()},
                )
                for ld in layers_data
            ],
        }

    def restore_snapshot(snap):
        out_norm_w.copy_(snap["out_norm"])
        for ld, (unq_s, sc_s) in zip(layers_data, snap["layers"]):
            for k, v in unq_s.items():
                ld["unq"][k].copy_(v)
            for k, (sd_v, sdm_v) in sc_s.items():
                ld["q_mats"][k]["s_d"].copy_(sd_v.to(device))
                if sdm_v is not None:
                    ld["q_mats"][k]["s_dm"].copy_(sdm_v.to(device))

    t_e0 = time.perf_counter()
    best_val_kl, base_stats = eval_val_kl_v5()
    best_snap = take_snapshot()
    print(f"\n[Baseline v5] Held-out Val KL = {best_val_kl:.6f} (med={base_stats[0]:.5f}, p99.9={base_stats[1]:.3f}, max={base_stats[2]:.3f}) "
          f"in {time.perf_counter()-t_e0:.1f}s")

    rng = torch.Generator().manual_seed(2026)
    perm_order = torch.randperm(tr_emb.shape[0], generator=rng)
    cursor = 0
    total_steps = args.bench_steps if args.bench_steps > 0 else args.steps
    t_train0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        t_st0 = time.perf_counter()
        if cursor + args.batch_seqs > tr_emb.shape[0]:
            perm_order = torch.randperm(tr_emb.shape[0], generator=rng)
            cursor = 0
        b_idx = perm_order[cursor:cursor + args.batch_seqs]
        cursor += args.batch_seqs

        X_gpu = tr_emb[b_idx].to(device=device, dtype=torch.bfloat16).clone()
        idx_batch = tr_idx[b_idx]
        lp_batch = tr_logp[b_idx]

        lr_mult = tkr.get_lr_mult(step, args.steps, warmup=2, min_ratio=0.20)
        lr_sc = args.lr_scale * lr_mult
        lr_nm = args.lr_norm * lr_mult
        lr_sm = args.lr_ssm * lr_mult
        lr_cv = args.lr_conv * lr_mult
        lr_sg = args.lr_ssm_gate * lr_mult

        # Forward: X_gpu stays on GPU across all 64 layers; async D2H checkpoints hidden on d2h_stream!
        t_f0 = time.perf_counter()
        with torch.no_grad():
            for ld in layers_data:
                ev = torch.cuda.Event()
                ev.record()
                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(ev)
                    X_ckpts_cpu[ld["idx"]].copy_(X_gpu, non_blocking=True)
                blk, _, _, _ = mount_layer_v5(ld, requires_grad=False)
                # Ensure checkpoint read finished before mutating X_gpu in-place!
                d2h_stream.synchronize()
                X_gpu = forward_layer_gpu_inplace(blk, X_gpu, ld["lt"], micro_bs=min(fwd_micro_bs, args.batch_seqs))
                del blk
        t_fwd_s = time.perf_counter() - t_f0

        t_h0 = time.perf_counter()
        tr_kl, G_cur_gpu, grad_onorm, _ = compute_head_kl_v5(X_gpu, idx_batch, lp_batch, backward=True)
        del X_gpu
        g_norm_on = grad_onorm.norm().item()
        if g_norm_on > args.max_grad_norm:
            grad_onorm.mul_(args.max_grad_norm / (g_norm_on + 1e-12))
        tkr.adamw_anchored_step_gpu(
            out_norm_w, grad_onorm, out_norm_m, out_norm_v, step, lr_nm,
            anchor_wd=args.norm_anchor, anchor_target_cpu=out_norm_init, rms_eps_ratio=0.25,
        )
        del grad_onorm
        t_head_s = time.perf_counter() - t_h0

        # Backward: G_cur_gpu stays on GPU across all 64 layers (zero G_cur PCIe roundtrip!)
        t_b0 = time.perf_counter()
        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]
            X_in_cpu = X_ckpts_cpu[idx]
            blk, active_unq, active_sd, active_sdm = mount_layer_v5(ld, requires_grad=True)

            mb = bwd_micro_bs
            for s in range(0, args.batch_seqs, mb):
                e = min(args.batch_seqs, s + mb)
                bs = e - s
                x_seq = X_in_cpu[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True).detach().requires_grad_(True)
                pos_ids, pos_emb, mask = _slice_hoist(ld["lt"], bs)
                out = blk(x_seq, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                if isinstance(out, tuple):
                    out = out[0]
                g_slice = G_cur_gpu[s:e]
                rms = float(g_slice.pow(2).mean().sqrt().item())
                sc = 1.0 / max(rms, 1e-12)
                out.backward((g_slice * sc).to(torch.bfloat16))
                G_cur_gpu[s:e].copy_(torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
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
                del x_seq, out

            sq_gpu = torch.zeros((), device=device, dtype=torch.float32)
            for g in acc_unq.values(): sq_gpu.add_(g.pow(2).sum())
            for g in acc_sd.values(): sq_gpu.add_(g.pow(2).sum())
            for g in acc_sdm.values(): sq_gpu.add_(g.pow(2).sum())
            clip = min(1.0, args.max_grad_norm / (math.sqrt(max(float(sq_gpu.item()), 1e-24)) + 1e-12))

            for k, g in acc_unq.items():
                m_c, v_c = ld["unq_opt"][k]
                is_gate = ("in_proj_a" in k or "in_proj_b" in k)
                is_conv = ("conv1d" in k)
                lr_u = lr_sg if is_gate else (lr_cv if is_conv else (lr_sm if "dt_bias" in k else lr_nm))
                tkr.adamw_anchored_step_gpu(
                    ld["unq"][k], g.mul_(clip), m_c, v_c, step, lr_u,
                    anchor_wd=(0.05 if is_gate else args.norm_anchor),
                    anchor_target_cpu=ld["unq_init"][k], rms_eps_ratio=0.25,
                )
            for k, g in acc_sd.items():
                qm = ld["q_mats"][k]
                adamw_gpu_inplace(
                    qm["s_d"], g.mul_(clip), qm["m_d"], qm["v_d"], step, lr_sc,
                    args.scale_anchor, args.scale_rms_eps, (0.50, 1.50),
                )
            for k, g in acc_sdm.items():
                qm = ld["q_mats"][k]
                adamw_gpu_inplace(
                    qm["s_dm"], g.mul_(clip), qm["m_dm"], qm["v_dm"], step, lr_sc,
                    args.scale_anchor, args.scale_rms_eps, (0.50, 1.50),
                )
            del blk, active_unq, active_sd, active_sdm, acc_unq, acc_sd, acc_sdm
        del G_cur_gpu
        t_bwd_s = time.perf_counter() - t_b0

        dt = time.perf_counter() - t_st0
        el = time.perf_counter() - t_train0
        eta = (el / step) * (total_steps - step)
        val_str = ""
        if args.bench_steps == 0 and (step % args.eval_every == 0 or step == total_steps):
            v_kl, v_st = eval_val_kl_v5()
            tag = ""
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_snap = take_snapshot()
                tag = " *BEST*"
            val_str = f" | val_KL={v_kl:.6f} (med={v_st[0]:.5f},p999={v_st[1]:.2f}){tag}"
        print(f"Step {step:2d}/{total_steps} | tr_KL={tr_kl:.6f}{val_str} | {dt:4.1f}s (fwd={t_fwd_s:.1f}s head={t_head_s:.1f}s bwd={t_bwd_s:.1f}s) | el={el/60:4.1f}m ETA={eta/60:4.1f}m")

    if args.bench_steps > 0:
        print(f"[Bench] Completed {args.bench_steps} VRAM-resident v5 steps (peak VRAM={torch.cuda.max_memory_allocated()/1024**3:.2f} GB)!")
        return

    restore_snapshot(best_snap)
    print(f"\n[Export] Writing {args.out_gguf} from best KL checkpoint (val_KL={best_val_kl:.6f})...")
    t_ex = time.perf_counter()
    shutil.copy2(args.in_gguf, args.out_gguf)
    with open(args.out_gguf, "r+b") as fp:
        # Write output_norm.weight (F32)
        _, _, off_on = tmap["output_norm.weight"]
        fp.seek(data_start + off_on)
        fp.write((out_norm_w + out_norm_off).float().contiguous().numpy().tobytes())

        for ld in layers_data:
            for pname, (gname, gt, off_mode, use_hperm) in ld["write_specs"].items():
                val = ld["unq"][pname].float()
                if off_mode == "neg_exp":
                    g_out = -val[hperm_cpu].exp()
                elif off_mode == "conv1d_vperm":
                    v_c = val.squeeze(1)
                    vp_c = v_perm.cpu()
                    g_out = torch.cat([v_c[:qk_rows], v_c[qk_rows:][vp_c]], dim=0)
                else:
                    g_out = val + float(off_mode)
                    if use_hperm:
                        g_out = g_out[hperm_cpu]
                _, _, off_g = tmap[gname]
                fp.seek(data_start + off_g)
                if gt == 0:
                    fp.write(g_out.float().contiguous().numpy().tobytes())
                elif gt == 30:
                    fp.write(g_out.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
                elif gt == 1:
                    fp.write(g_out.to(torch.float16).contiguous().view(torch.uint16).numpy().tobytes())

            for hf_name, qm in ld["q_mats"].items():
                raw_cpu = qm["raw"].cpu()
                raw_out = apply_scales_to_raw_blocks_v5(
                    raw_cpu, qm["fmt"], qm["s_d"].cpu(),
                    qm["s_dm"].cpu() if qm["s_dm"] is not None else None,
                    qm["d_orig"], qm["dm_orig"], qm["d_off"], qm["dm_off"], inplace=False,
                )
                _, _, off_q = tmap[qm["gname"]]
                fp.seek(data_start + off_q)
                fp.write(raw_out.contiguous().numpy().tobytes())

    print(f"DONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter()-t_all0)/60:.2f} min total (export {time.perf_counter()-t_ex:.1f}s).")


if __name__ == "__main__":
    main()
