"""
v6 Unified End-to-End KL Recovery Tuner (`tune_kl_recovery_v6_sm120.py`):
  100% Stock Mainline GGUF compatible (Strata / Ollama / LM Studio / llama.cpp out of the box!)

Genuinely Additive v6 Upgrades (all independently toggleable for clean controlled ablations):
  - Addition #1 (--tune-ls): End-to-end STE tuning of ~1.04B sub-block integer scales `ls`
    across ALL 10 stock GGUF formats (0 extra bytes, 0 extra forward latency, 0 persistent VRAM!).
  - Addition #5 (--ema-decay): Continuous-Scale EMA ("Scale Soup") across tail steps,
    strictly gated against best single checkpoint on held-out val_KL.
  - Addition #2a (--gkd-cache): On-Policy Self-Distillation (GKD) mixing student-generated
    rollouts scored by BF16 teacher + held-out `val_gkd_KL` tracking.
  - Addition #2b (--longctx-cache): 2048-token Long-Context DeltaNet recurrence calibration
    every N steps + held-out `val_long_KL` tracking.
  - Addition #2c (--rkl-weight): Exact 65-way Skewed `(1-w)*FKL + w*RKL` distillation loss.
"""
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
import tune_kl_recovery_v5_sm120 as tkr5
import v6_subblock_lmhead_tune as v6sub
torch.set_float32_matmul_precision("high")
QK_K = 256


# ---------------------------------------------------------------------------
# Zero-Extra-Matmul Scale + Sub-Block `ls` STE Autograd Function (v6!)
# Computes grad_sd, grad_sdm, AND grad_ls in ONE fused row-tiled pass!
# ---------------------------------------------------------------------------
class _ScaledLinearV6Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, W_hf, W_pos_g, W_neg_g, s_d, s_dm, ls_dummy,
        sd_ste_inv, ls_inv, n_sub, sub_len, perm_mode, v_perm, qk_rows,
    ):
        y = F.linear(x, W_hf)
        ctx.save_for_backward(x, W_hf, W_pos_g, W_neg_g, sd_ste_inv)
        ctx.ls_basis = ls_inv
        ctx.has_dm = (W_neg_g is not None and s_dm is not None)
        ctx.want_ls = (ls_dummy is not None and ls_inv is not None)
        ctx.n_sub = n_sub
        ctx.sub_len = sub_len
        ctx.perm_mode = perm_mode
        ctx.v_perm = v_perm
        ctx.qk_rows = qk_rows
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, W_hf, W_pos_g, W_neg_g, sd_ste_inv = ctx.saved_tensors
        ls_inv = ctx.ls_basis
        perm_mode = ctx.perm_mode
        v_perm = ctx.v_perm
        qk_rows = ctx.qk_rows
        n_sub, sub_len = ctx.n_sub, ctx.sub_len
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

        grad_sd = torch.empty((d_out, n_sb), device=W_hf.device, dtype=torch.float32)
        grad_sdm = torch.empty((d_out, n_sb), device=W_hf.device, dtype=torch.float32) if ctx.has_dm else None
        grad_ls = torch.empty((d_out, n_sb, n_sub), device=W_hf.device, dtype=torch.float32) if ctx.want_ls else None
        gy_T = gy_g.T.contiguous()
        row_tile = 4096

        if not ctx.has_dm and W_pos_g is None:
            for r0 in range(0, d_out, row_tile):
                r1 = min(d_out, r0 + row_tile)
                gW_t = torch.mm(gy_T[r0:r1], x_g, out_dtype=torch.float32)
                if perm_mode == 0:
                    w_t = W_hf[r0:r1]
                elif perm_mode == 1:
                    w_t = W_hf[v_perm[r0:r1]]
                elif perm_mode == 2:
                    if r1 <= qk_rows:
                        w_t = W_hf[r0:r1]
                    elif r0 >= qk_rows:
                        w_t = W_hf[qk_rows + v_perm[r0 - qk_rows:r1 - qk_rows]]
                    else:
                        w_t = torch.cat([W_hf[r0:qk_rows], W_hf[qk_rows + v_perm[:r1 - qk_rows]]], dim=0)
                else:  # perm_mode == 3
                    w_t = W_hf[r0:r1][:, v_perm]
                if ctx.want_ls:
                    prod_sub = (
                        gW_t.view(r1 - r0, n_sb, n_sub, sub_len) * w_t.view(r1 - r0, n_sb, n_sub, sub_len)
                    ).sum(dim=-1, dtype=torch.float32)
                    grad_sd[r0:r1] = prod_sub.sum(dim=-1) * sd_ste_inv[r0:r1]
                    grad_ls[r0:r1] = v6sub.subblock_gradient(ls_inv, r0, prod_sub, gW_t)
                    del prod_sub
                else:
                    grad_sd[r0:r1] = (
                        gW_t.view(r1 - r0, n_sb, QK_K) * w_t.view(r1 - r0, n_sb, QK_K)
                    ).sum(dim=-1, dtype=torch.float32) * sd_ste_inv[r0:r1]
                del gW_t, w_t
        else:
            for r0 in range(0, d_out, row_tile):
                r1 = min(d_out, r0 + row_tile)
                gW_t = torch.mm(gy_T[r0:r1], x_g, out_dtype=torch.float32)
                if ctx.want_ls:
                    prod_sub = (
                        gW_t.view(r1 - r0, n_sb, n_sub, sub_len) * W_pos_g[r0:r1].view(r1 - r0, n_sb, n_sub, sub_len)
                    ).sum(dim=-1, dtype=torch.float32)
                    grad_sd[r0:r1] = prod_sub.sum(dim=-1)
                    grad_ls[r0:r1] = v6sub.subblock_gradient(ls_inv, r0, prod_sub, gW_t)  # ls_inv already carries sd_q * (a / ls_eff)!
                    del prod_sub
                else:
                    grad_sd[r0:r1] = (
                        gW_t.view(r1 - r0, n_sb, QK_K) * W_pos_g[r0:r1].view(r1 - r0, n_sb, QK_K)
                    ).sum(dim=-1, dtype=torch.float32)
                if ctx.has_dm:
                    grad_sdm[r0:r1] = (
                        gW_t.view(r1 - r0, n_sb, QK_K) * W_neg_g[r0:r1].view(r1 - r0, n_sb, QK_K)
                    ).sum(dim=-1, dtype=torch.float32)
                del gW_t

        del gy_bf, x_bf, gy_g, gy_T, x_g
        return (
            grad_x, None, None, None, grad_sd, grad_sdm, grad_ls,
            None, None, None, None, None, None, None,
        )


class QuantScaledLinearV6(nn.Module):
    def __init__(
        self, W_hf, W_pos_g, W_neg_g, s_d, s_dm, ls_dummy,
        sd_ste_inv, ls_inv, n_sub, sub_len, perm_mode=0, v_perm=None, qk_rows=0,
    ):
        super().__init__()
        self.W_hf = W_hf
        self.W_pos_g = W_pos_g
        self.W_neg_g = W_neg_g
        self.s_d = s_d
        self.s_dm = s_dm
        self.ls_dummy = ls_dummy
        self.sd_ste_inv = sd_ste_inv
        self.ls_inv = ls_inv
        self.n_sub = n_sub
        self.sub_len = sub_len
        self.perm_mode = perm_mode
        self.v_perm = v_perm
        self.qk_rows = qk_rows

    def forward(self, x):
        return _ScaledLinearV6Fn.apply(
            x, self.W_hf, self.W_pos_g, self.W_neg_g, self.s_d, self.s_dm, self.ls_dummy,
            self.sd_ste_inv, self.ls_inv, self.n_sub, self.sub_len,
            self.perm_mode, self.v_perm, self.qk_rows,
        )


def verify_v6_engine_self_tests(eng: f5.SM120V5TenFormatEngine, device: torch.device):
    """Verifies exact grad_sd, grad_sdm, AND grad_ls parity against FP32 autograd across ALL 10 stock GGUF formats!"""
    v6sub.cpu_self_test_all_10_formats()
    g = torch.Generator(device=device).manual_seed(2026)
    all_10 = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K"]
    d_off_map = {"IQ1_M": -1, "Q2_K": 80}
    dm_off_map = {"Q2_K": 82, "Q4_K": 2}

    for idx_f, fmt in enumerate(all_10):
        perm_mode = idx_f % 4
        d_out, d_in = 64, 512
        n_sb = d_in // QK_K
        qk = 32 if perm_mode == 2 else 0
        plen = (d_out - qk) if perm_mode in (1, 2) else d_in
        vp = torch.randperm(plen, device=device, generator=g)
        ivp = torch.argsort(vp)
        vp_i32 = vp.to(torch.int32).contiguous()

        W0 = torch.randn((d_out, d_in), device=device, generator=g) * 0.04
        raw, _ = eng.quantize_imatrix_fast(fmt, W0, torch.ones(d_in, device=device))
        d_o, dm_o = tkr5.extract_fp16_scales_v5(raw, fmt, d_off_map.get(fmt, 0), dm_off_map.get(fmt, None))
        ls_q = v6sub.extract_subblock_ls(raw, fmt)
        n_sub, sub_len, ls_a, ls_b, _, _ = v6sub.SUBBLOCK_LS_SPEC[fmt]

        sd1 = (1.0 + 0.08 * torch.randn(d_o.shape, device=device, generator=g)).detach().requires_grad_(True)
        sdm1 = (1.0 + 0.08 * torch.randn(dm_o.shape, device=device, generator=g)).detach().requires_grad_(True) if dm_o is not None else None
        ls1 = ls_q.float().detach().clone().requires_grad_(True)

        sd2 = sd1.detach().clone().requires_grad_(True)
        sdm2 = sdm1.detach().clone().requires_grad_(True) if sdm1 is not None else None
        ls2 = ls1.detach().clone().requires_grad_(True)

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
        ls_eff = ls_a * ls_q.float() + ls_b
        ls_inv = torch.where(ls_eff.abs() > 1e-6, ls_a / ls_eff, torch.zeros_like(ls_eff))
        if is_two:
            ls_inv = ls_inv * sd_q.unsqueeze(-1)

        mod = QuantScaledLinearV6(
            W_hf, W_pos if is_two else None, W_neg, sd1, sdm1, ls1,
            sd_inv, ls_inv, n_sub, sub_len, perm_mode, vp, qk,
        )
        y1 = mod(x1)
        (y1.float() * y1.float()).sum().backward()

        # Reference FP32 autograd: explicitly factor out (a * ls_q + b) and differentiate wrt continuous ls2!
        _, Wp_ref, Wn_ref = eng.unpack_scaled_bf16_cuda(fmt, raw, want_hf=False, want_components=True)
        ls_eff_q = ls_a * ls_q.float() + ls_b
        ls_nz = ls_eff_q.abs() > 1e-6
        W_base = torch.where(
            ls_nz.unsqueeze(-1),
            Wp_ref.float().view(d_out, n_sb, n_sub, sub_len) / torch.where(ls_nz, ls_eff_q, torch.ones_like(ls_eff_q)).unsqueeze(-1),
            torch.zeros((d_out, n_sb, n_sub, sub_len), device=device),
        )
        sd_ste = tkr._ScaledLinearFn._ste_scale(sd2, d_o)
        ls_ste = (ls_a * (ls_q.float() + (ls2 - ls2.detach())) + ls_b).unsqueeze(-1)
        Wg = (W_base * ls_ste * sd_ste.unsqueeze(-1).unsqueeze(-1)).view(d_out, d_in)
        if is_two:
            sdm_ste = tkr._ScaledLinearFn._ste_scale(sdm2, dm_o)
            Wg = Wg + (Wn_ref.float().view(d_out, n_sb, QK_K) * sdm_ste.unsqueeze(-1)).view(d_out, d_in)
        Wh = tkr._ScaledLinearFn._unperm(Wg, perm_mode, ivp, qk)
        y2 = F.linear(x2, Wh)
        (y2 * y2).sum().backward()

        err_y = ((y1.float() - y2).norm() / (y2.norm() + 1e-8)).item()
        err_x = ((x1.grad.float() - x2.grad).norm() / (x2.grad.norm() + 1e-8)).item()
        err_sd = ((sd1.grad - sd2.grad).norm() / (sd2.grad.norm() + 1e-8)).item()
        err_ls = ((ls1.grad - ls2.grad).norm() / (ls2.grad.norm() + 1e-8)).item()
        assert err_y < 1.5e-2, f"{fmt} y err={err_y}"
        assert err_x < 2.0e-2, f"{fmt} x err={err_x}"
        assert err_sd < 2.5e-2, f"{fmt} sd err={err_sd}"
        assert err_ls < 2.5e-2, f"{fmt} ls err={err_ls}"
        if is_two:
            err_dm = ((sdm1.grad - sdm2.grad).norm() / (sdm2.grad.norm() + 1e-8)).item()
            assert err_dm < 2.5e-2, f"{fmt} sdm err={err_dm}"
    print("[SelfTest v6] Exact grad_sd + grad_sdm + grad_ls STE parity PASSED across ALL 10 stock GGUF formats (perm_modes 0..3)!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--in-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--gkd-cache", type=str, default="", help="Optional On-Policy GKD cache (teacher_top64_onpolicy_gkd_v6.pt)")
    p.add_argument("--gkd-ratio", type=float, default=0.25, help="Fraction of each 512-tok batch drawn from on-policy GKD rollouts")
    p.add_argument("--longctx-cache", type=str, default="", help="Optional 2048-tok Long-Context DeltaNet cache")
    p.add_argument("--longctx-every", type=int, default=4, help="Run 4x2048 long-context step every K steps")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--val-seqs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--vram-resident-gb", type=float, default=9.6)
    p.add_argument("--rkl-weight", type=float, default=0.0, help="Skewed Reverse-KL weight on 65-way partition (e.g. 0.15)")
    p.add_argument("--tune-ls", action="store_true", help="Enable Addition #1: 64-layer sub-block integer scale ls STE (~1.04B params)")
    p.add_argument("--lr-ls", type=float, default=4.5e-2, help="LR for sub-block integer scale ls STE")
    p.add_argument("--max-ls-shift", type=float, default=1.0, help="Trust-region cap |ls_delta| <= max_ls_shift (1.0 -> +-1 int step)")
    p.add_argument("--ema-decay", type=float, default=0.85, help="Addition #5: Continuous-Scale EMA ('Scale Soup'), 0=off")
    p.add_argument("--lr-scale", type=float, default=4.2e-4)
    p.add_argument("--lr-norm", type=float, default=2.4e-3)
    p.add_argument("--lr-ssm", type=float, default=2.8e-3)
    p.add_argument("--lr-conv", type=float, default=8.0e-5)
    p.add_argument("--lr-ssm-gate", type=float, default=2.2e-5)
    p.add_argument("--scale-anchor", type=float, default=0.02)
    p.add_argument("--norm-anchor", type=float, default=0.02)
    p.add_argument("--scale-rms-eps", type=float, default=0.30)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--selftest-only", action="store_true")
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(
        f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | v6 Stage 2 KL "
        f"(tune_ls={args.tune_ls}, ema={args.ema_decay:.2f}, rkl={args.rkl_weight:.2f}, "
        f"gkd={bool(args.gkd_cache)}, longctx={bool(args.longctx_cache)})"
    )

    dn.install_sm120_deltanet()
    eng = f5.SM120V5TenFormatEngine(device)
    verify_v6_engine_self_tests(eng, device)
    if args.selftest_only:
        return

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

    # Load FineWeb teacher cache + optional On-Policy GKD + optional 2048-tok Long-Context cache
    print(f"[Cache] Loading FineWeb: {args.teacher_cache}...")
    tc = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
    fw_ids = tc["input_ids"][:, :args.seq_len].long().contiguous()
    fw_idx = tc["topk_idx"][:, :args.seq_len, :].long().contiguous()
    fw_logp = tc["topk_logp"][:, :args.seq_len, :].float().contiguous()
    del tc
    n_val = min(args.val_seqs, max(2, fw_ids.shape[0] // 6))
    val_ids, val_idx, val_logp = fw_ids[:n_val], fw_idx[:n_val], fw_logp[:n_val]
    tr_ids, tr_idx, tr_logp = fw_ids[n_val:], fw_idx[n_val:], fw_logp[n_val:]

    has_gkd = bool(args.gkd_cache and os.path.exists(args.gkd_cache))
    gkd_tr_ids = gkd_tr_idx = gkd_tr_logp = None
    gkd_val_ids = gkd_val_idx = gkd_val_logp = None
    if has_gkd:
        gc = torch.load(args.gkd_cache, map_location="cpu", weights_only=True)
        g_ids = gc["input_ids"][:, :args.seq_len].long().contiguous()
        g_idx = gc["topk_idx"][:, :args.seq_len, :].long().contiguous()
        g_lp = gc["topk_logp"][:, :args.seq_len, :].float().contiguous()
        del gc
        ng_val = min(8, max(2, g_ids.shape[0] // 8))
        gkd_val_ids, gkd_val_idx, gkd_val_logp = g_ids[:ng_val], g_idx[:ng_val], g_lp[:ng_val]
        gkd_tr_ids, gkd_tr_idx, gkd_tr_logp = g_ids[ng_val:], g_idx[ng_val:], g_lp[ng_val:]
        print(f"[Cache] Loaded On-Policy GKD: {gkd_tr_ids.shape[0]} train + {gkd_val_ids.shape[0]} val (len={args.seq_len})")

    has_long = bool(args.longctx_cache and os.path.exists(args.longctx_cache))
    long_tr_ids = long_tr_idx = long_tr_logp = None
    long_val_ids = long_val_idx = long_val_logp = None
    long_seq_len = 2048
    if has_long:
        lc = torch.load(args.longctx_cache, map_location="cpu", weights_only=True)
        l_ids = lc["input_ids"].long().contiguous()
        l_idx = lc["topk_idx"].long().contiguous()
        l_lp = lc["topk_logp"].float().contiguous()
        del lc
        long_seq_len = int(l_ids.shape[1])
        nl_val = min(4, max(2, l_ids.shape[0] // 6))
        long_val_ids, long_val_idx, long_val_logp = l_ids[:nl_val], l_idx[:nl_val], l_lp[:nl_val]
        long_tr_ids, long_tr_idx, long_tr_logp = l_ids[nl_val:], l_idx[nl_val:], l_lp[nl_val:]
        print(f"[Cache] Loaded Long-Context DeltaNet: {long_tr_ids.shape[0]} train + {long_val_ids.shape[0]} val (len={long_seq_len})")

    # Unpack active token embeddings across ALL loaded caches in ONE pass!
    t0 = time.perf_counter()
    id_chunks = [val_ids.reshape(-1), tr_ids.reshape(-1)]
    if has_gkd:
        id_chunks.extend([gkd_val_ids.reshape(-1), gkd_tr_ids.reshape(-1)])
    if has_long:
        id_chunks.extend([long_val_ids.reshape(-1), long_tr_ids.reshape(-1)])
    all_flat = torch.cat(id_chunks, dim=0)
    uniq_ids, inv_all = torch.unique(all_flat, return_inverse=True)
    raw_emb, fmt_emb, _, _ = tkr5.read_raw_quant_blocks_v5(args.in_gguf, data_start, tmap, "token_embd.weight")
    W_emb_act, _, _ = eng.unpack_scaled_bf16_cuda(fmt_emb, raw_emb[uniq_ids].to(device), want_hf=True)
    W_emb_act = W_emb_act.cpu()
    del raw_emb, uniq_ids, all_flat

    def _slice_emb(ids_t, offset):
        n_el = ids_t.numel()
        emb = W_emb_act[inv_all[offset:offset + n_el]].view(ids_t.shape[0], ids_t.shape[1], hidden_size).contiguous()
        return emb, offset + n_el

    off = 0
    val_emb, off = _slice_emb(val_ids, off)
    tr_emb, off = _slice_emb(tr_ids, off)
    gkd_val_emb = gkd_tr_emb = long_val_emb = long_tr_emb = None
    if has_gkd:
        gkd_val_emb, off = _slice_emb(gkd_val_ids, off)
        gkd_tr_emb, off = _slice_emb(gkd_tr_ids, off)
    if has_long:
        long_val_emb, off = _slice_emb(long_val_ids, off)
        long_tr_emb, off = _slice_emb(long_tr_ids, off)
    del W_emb_act, inv_all

    raw_lm, fmt_lm, _, _ = tkr5.read_raw_quant_blocks_v5(args.in_gguf, data_start, tmap, "output.weight")
    W_lm_cpu = torch.empty((raw_lm.shape[0], hidden_size), dtype=torch.bfloat16).pin_memory()
    for r0 in range(0, raw_lm.shape[0], 32768):
        r1 = min(raw_lm.shape[0], r0 + 32768)
        wc, _, _ = eng.unpack_scaled_bf16_cuda(fmt_lm, raw_lm[r0:r1].to(device), want_hf=True)
        W_lm_cpu[r0:r1].copy_(wc.cpu())
        del wc
    del raw_lm

    norm_offsets = tkr.compute_norm_offsets(text_cfg)
    out_norm_shell = Qwen3_5RMSNorm(hidden_size, eps=text_cfg.rms_norm_eps).to(device)
    out_norm_off = tkr.detect_norm_offset(out_norm_shell)
    out_norm_w = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_norm.weight").float() - out_norm_off).contiguous()
    out_norm_init = out_norm_w.clone()
    out_norm_m, out_norm_v = torch.zeros_like(out_norm_w), torch.zeros_like(out_norm_w)
    print(f"[Load] Embeddings + lm_head unpacked in {time.perf_counter()-t0:.1f}s")

    # Load all 64 layers VRAM-resident (+ optional CPU-resident sub-block ls latents -> 0 MB extra VRAM!)
    t0 = time.perf_counter()
    loader = core.ShardedWeightsLoader(args.model_dir)
    layers_data = []
    n_scale_params = 0
    n_ls_params = 0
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

            layer_bytes = sum(
                (int(tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][0][0]) // QK_K)
                * int(tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][0][1])
                * tkr5.GTYPE_SCALE_SPEC_V5[tmap[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hn]}"][1]][1]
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
                    raw, fmt, d_off, dm_off = tkr5.read_raw_quant_blocks_v5(
                        args.in_gguf, data_start, tmap, gname,
                        device=(device if put_on_gpu else None), fh=fh_gguf,
                    )
                    d_orig, dm_orig = tkr5.extract_fp16_scales_v5(raw, fmt, d_off, dm_off)
                    d_orig_cpu = d_orig.cpu()
                    dm_orig_cpu = dm_orig.cpu() if dm_orig is not None else None
                    sd = torch.ones(d_orig_cpu.shape, device=device, dtype=torch.float32)
                    n_scale_params += sd.numel()
                    sdm = torch.ones(dm_orig_cpu.shape, device=device, dtype=torch.float32) if dm_orig_cpu is not None else None
                    if sdm is not None:
                        n_scale_params += sdm.numel()

                    ls_orig_cpu = ls_delta_cpu = m_ls_cpu = v_ls_cpu = None
                    if args.tune_ls:
                        ls_orig_cpu = v6sub.extract_subblock_ls(raw, fmt).to("cpu", dtype=torch.int8).contiguous()
                        ls_delta_cpu = torch.zeros(ls_orig_cpu.shape, dtype=torch.float16)
                        m_ls_cpu = torch.zeros(ls_orig_cpu.shape, dtype=torch.bfloat16)
                        v_ls_cpu = torch.zeros(ls_orig_cpu.shape, dtype=torch.bfloat16)
                        n_ls_params += ls_orig_cpu.numel()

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
                        "ls_orig": ls_orig_cpu, "ls_delta": ls_delta_cpu, "m_ls": m_ls_cpu, "v_ls": v_ls_cpu,
                        "perm_mode": pmode,
                    }
            layers_data.append({
                "idx": idx, "lt": lt, "is_lin": is_lin,
                "fixed": fixed_st, "unq": train_unq, "unq_init": init_unq,
                "unq_opt": unq_opt, "write_specs": write_sp, "q_mats": q_mats,
            })
    shard_handles.clear()
    print(f"[Load] {n_vram_layers}/{n_layers} layers VRAM-resident ({vram_used_bytes/1024**3:.2f} GB) in {time.perf_counter()-t0:.1f}s | "
          f"Trainable: {n_scale_params/1e6:.2f}M FP16 d + {n_ls_params/1e6:.1f}M subblock ls + {n_unq_params/1e6:.2f}M unq")

    # Hoist rotary + masks for 512 AND (if enabled) 2048!
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    hoist_table = {}

    def _get_hoist(sl, max_bs):
        key = (sl, max_bs)
        if key not in hoist_table:
            p_ids = torch.arange(sl, device=device).unsqueeze(0).expand(max_bs, -1).contiguous()
            dum = torch.empty((max_bs, sl, hidden_size), device=device, dtype=torch.bfloat16)
            p_emb = rotary_emb(dum, p_ids)
            del dum
            m_lin = core.make_layer_mask("linear_attention", max_bs, sl, torch.bfloat16, device)
            m_att = core.make_layer_mask("full_attention", max_bs, sl, torch.bfloat16, device)
            hoist_table[key] = (p_ids, p_emb, m_lin, m_att)
        return hoist_table[key]

    fwd_mb_512 = min(8, max(args.batch_seqs, 2))
    bwd_mb_512 = min(4, max(args.batch_seqs, 1))
    _get_hoist(args.seq_len, max(fwd_mb_512, bwd_mb_512))
    if has_long:
        _get_hoist(long_seq_len, 2)

    def _slice_hoist(lt, sl, bs, max_bs):
        p_ids, p_emb, m_lin, m_att = _get_hoist(sl, max_bs)
        m_full = m_lin if lt == "linear_attention" else m_att
        if bs == max_bs:
            return p_ids, p_emb, m_full
        pe = (p_emb[0][:bs], p_emb[1][:bs])
        mk = m_full[:bs] if isinstance(m_full, torch.Tensor) and m_full.shape[0] == max_bs else m_full
        return p_ids[:bs], pe, mk

    # Single shared pinned CPU checkpoint pool supporting BOTH (16 x 512) and (4 x 2048) = 8,192 tokens!
    long_batch_seqs = max(1, (args.batch_seqs * args.seq_len) // long_seq_len) if has_long else 0
    max_toks_batch = max(args.batch_seqs * args.seq_len, long_batch_seqs * long_seq_len)
    X_ckpts_flat = [torch.empty((max_toks_batch, hidden_size), dtype=torch.bfloat16, pin_memory=True) for _ in range(n_layers)]
    d2h_stream = torch.cuda.Stream()

    def mount_layer_v6(ld, requires_grad: bool):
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

        active_sd, active_sdm, active_ls = {}, {}, {}
        for hf_name, qm in ld["q_mats"].items():
            raw_gpu = qm["raw"] if qm["on_gpu"] else qm["raw"].to(device, non_blocking=True)
            sd_gpu, sdm_gpu = qm["s_d"], qm["s_dm"]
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
                W_hf, W_pos, W_neg = eng.unpack_scaled_bf16_cuda(
                    qm["fmt"], raw_gpu, s_d=sd_gpu, s_dm=sdm_gpu,
                    perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows,
                    want_hf=True, want_components=is_two,
                )
                d_o = qm["d_orig"].to(device=device, dtype=torch.float32, non_blocking=True)
                nz = d_o.abs() > 0.0
                d_safe = torch.where(nz, d_o, torch.ones_like(d_o))
                sd_q = torch.where(nz, (d_o * sd_gpu).clamp(-65504.0, 65504.0).to(torch.float16).float() / d_safe, torch.ones_like(sd_gpu))
                sd_inv = torch.where(sd_q.abs() > 1e-12, 1.0 / sd_q, torch.zeros_like(sd_q)) if not is_two else None

                n_sub, sub_len, ls_a, ls_b, _, _ = v6sub.SUBBLOCK_LS_SPEC[qm["fmt"]]
                ls_inv = None
                ls_p = None
                if args.tune_ls:
                    ls_q = v6sub.extract_subblock_ls(raw_gpu, qm["fmt"]).float()
                    ls_eff = ls_a * ls_q + ls_b
                    ls_inv = torch.where(ls_eff.abs() > 1e-6, ls_a / ls_eff, torch.zeros_like(ls_eff))
                    if is_two:
                        ls_inv.mul_(sd_q.unsqueeze(-1))
                    ls_p = torch.empty(ls_inv.shape, device=device, dtype=torch.float32, requires_grad=True)
                del d_o, nz, d_safe, sd_q

            if not qm["on_gpu"]:
                del raw_gpu
            sd_p = sd_gpu.detach().requires_grad_(True)
            sdm_p = sdm_gpu.detach().requires_grad_(True) if is_two else None
            slin = QuantScaledLinearV6(
                W_hf, W_pos if is_two else None, W_neg, sd_p, sdm_p, ls_p,
                sd_inv, ls_inv, n_sub, sub_len,
                perm_mode=qm["perm_mode"], v_perm=v_perm, qk_rows=qk_rows,
            )
            tkr.set_submodule_attr(blk, hf_name, slin)
            active_sd[hf_name] = sd_p
            if is_two:
                active_sdm[hf_name] = sdm_p
            if args.tune_ls:
                active_ls[hf_name] = ls_p
        return blk, active_unq, active_sd, active_sdm, active_ls

    @torch.no_grad()
    def forward_layer_gpu_inplace(blk, X_gpu, lt, sl, micro_bs, max_bs):
        n_seq = X_gpu.shape[0]
        for s in range(0, n_seq, micro_bs):
            e = min(n_seq, s + micro_bs)
            p_i, p_e, mk = _slice_hoist(lt, sl, e - s, max_bs)
            y = blk(X_gpu[s:e], attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
            if isinstance(y, tuple):
                y = y[0]
            X_gpu[s:e].copy_(y)
        return X_gpu

    def compute_head_kl_v6(X_last_gpu, idx_cpu, logp_cpu, backward: bool, return_stats: bool = False):
        n_s, sl, _ = X_last_gpu.shape
        W_lm_gpu = W_lm_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        out_norm_shell.weight = nn.Parameter(
            out_norm_w.to(device=device, dtype=torch.float32).detach(), requires_grad=backward
        )
        G_out_gpu = torch.empty((n_s, sl, hidden_size), device=device, dtype=torch.float32) if backward else None
        grad_onorm = torch.zeros(hidden_size, device=device, dtype=torch.float32) if backward else None
        tot_kl, tot_toks, tok_chunk = 0.0, 0, 1024
        inv_total = 1.0 / float(max(1, n_s * sl))
        seq_chunk = 4 if sl <= 512 else 1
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
                    kl_c, aux = tkr5._eval_partition65_skewkl_inplace(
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
    def eval_dataset_kl(emb_cpu, idx_cpu, logp_cpu):
        sl = emb_cpu.shape[1]
        max_bs = max(fwd_mb_512, bwd_mb_512) if sl <= 512 else 2
        mb = min(fwd_mb_512 if sl <= 512 else 2, emb_cpu.shape[0])
        X_gpu = emb_cpu.to(device=device, dtype=torch.bfloat16).clone()
        for ld in layers_data:
            blk, _, _, _, _ = mount_layer_v6(ld, requires_grad=False)
            X_gpu = forward_layer_gpu_inplace(blk, X_gpu, ld["lt"], sl, mb, max_bs)
            del blk
        v_kl, _, _, stats = compute_head_kl_v6(X_gpu, idx_cpu, logp_cpu, backward=False, return_stats=True)
        del X_gpu
        return v_kl, stats

    @torch.no_grad()
    def adamw_gpu_inplace(p_gpu, g_gpu, m_gpu_bf, v_gpu_bf, step, lr, anchor_wd, rms_eps_ratio, clamp_range):
        beta1, beta2, eps = 0.80, 0.95, 1e-8
        m = m_gpu_bf.float()
        v = v_gpu_bf.float()
        g = torch.nan_to_num(g_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        v_hat_sqrt = v.sqrt() / math.sqrt(bc2)
        denom = v_hat_sqrt.add_(torch.clamp(rms_eps_ratio * v_hat_sqrt.mean(), min=eps)) if rms_eps_ratio > 0 else v_hat_sqrt.add_(eps)
        if anchor_wd > 0.0:
            p_gpu.sub_(p_gpu - 1.0, alpha=lr * anchor_wd)
        p_gpu.addcdiv_(m, denom, value=-(lr / bc1))
        p_gpu.clamp_(clamp_range[0], clamp_range[1])
        m_gpu_bf.copy_(m.to(torch.bfloat16))
        v_gpu_bf.copy_(v.to(torch.bfloat16))

    @torch.no_grad()
    def adamw_ls_step_and_write(qm, g_ls_gpu, step, lr_ls_i):
        """Streams 1 tensor's sub-block ls state (~10 MB) to GPU, updates latent ls_delta, and writes integer ls_q into qm['raw']!"""
        beta1, beta2, eps = 0.80, 0.95, 1e-8
        _, _, _, _, lmin, lmax = v6sub.SUBBLOCK_LS_SPEC[qm["fmt"]]
        ls_o = qm["ls_orig"].to(device=device, dtype=torch.float32)
        ls_d = qm["ls_delta"].to(device=device, dtype=torch.float32)
        m = qm["m_ls"].to(device=device, dtype=torch.float32)
        v = qm["v_ls"].to(device=device, dtype=torch.float32)
        g = torch.nan_to_num(g_ls_gpu.float(), nan=0.0, posinf=0.0, neginf=0.0)
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        vhat = v.sqrt() / math.sqrt(bc2)
        denom = vhat.add_(torch.clamp(0.40 * vhat.mean(), min=eps))
        # Strong anchor to ls_delta=0 + tight trust region +-max_ls_shift!
        ls_d.mul_(1.0 - lr_ls_i * 0.05)
        ls_d.addcdiv_(m, denom, value=-(lr_ls_i / bc1))
        ls_d.clamp_(-args.max_ls_shift, args.max_ls_shift)
        ls_q = (ls_o + ls_d).round().clamp(lmin, lmax).to(torch.int32)
        if qm["on_gpu"]:
            v6sub.write_subblock_ls(qm["raw"], qm["fmt"], ls_q, inplace=True)
        else:
            v6sub.write_subblock_ls(qm["raw"], qm["fmt"], ls_q.cpu(), inplace=True)
        qm["ls_delta"].copy_(ls_d.to("cpu", dtype=torch.float16))
        qm["m_ls"].copy_(m.to("cpu", dtype=torch.bfloat16))
        qm["v_ls"].copy_(v.to("cpu", dtype=torch.bfloat16))
        n_flips = int((ls_q != ls_o.to(torch.int32)).sum().item())
        del ls_o, ls_d, m, v, g, vhat, denom, ls_q
        return n_flips

    def take_snapshot():
        return {
            "out_norm": out_norm_w.clone(),
            "layers": [
                (
                    {k: v.clone() for k, v in ld["unq"].items()},
                    {
                        k: (
                            qm["s_d"].detach().cpu().clone(),
                            qm["s_dm"].detach().cpu().clone() if qm["s_dm"] is not None else None,
                            qm["ls_delta"].clone() if args.tune_ls else None,
                        )
                        for k, qm in ld["q_mats"].items()
                    },
                )
                for ld in layers_data
            ],
        }

    def restore_snapshot(snap):
        out_norm_w.copy_(snap["out_norm"])
        for ld, (unq_s, sc_s) in zip(layers_data, snap["layers"]):
            for k, v in unq_s.items():
                ld["unq"][k].copy_(v)
            for k, (sd_v, sdm_v, lsd_v) in sc_s.items():
                qm = ld["q_mats"][k]
                qm["s_d"].copy_(sd_v.to(device))
                if sdm_v is not None:
                    qm["s_dm"].copy_(sdm_v.to(device))
                if args.tune_ls and lsd_v is not None:
                    qm["ls_delta"].copy_(lsd_v)
                    _, _, _, _, lmin, lmax = v6sub.SUBBLOCK_LS_SPEC[qm["fmt"]]
                    ls_q = (qm["ls_orig"].float() + lsd_v.float()).round().clamp(lmin, lmax).to(torch.int32)
                    v6sub.write_subblock_ls(qm["raw"], qm["fmt"], ls_q.to(device) if qm["on_gpu"] else ls_q, inplace=True)

    # Continuous-Scale EMA ("Scale Soup") state on CPU
    use_ema = (args.ema_decay > 0.0)
    ema_snap = None

    def update_ema(step):
        nonlocal ema_snap
        if not use_ema:
            return
        if step <= args.steps // 2 or ema_snap is None:
            ema_snap = take_snapshot()
            return
        d_e = args.ema_decay
        a_e = 1.0 - d_e
        ema_snap["out_norm"].mul_(d_e).add_(out_norm_w, alpha=a_e)
        for ld, (unq_e, sc_e) in zip(layers_data, ema_snap["layers"]):
            for k, v in ld["unq"].items():
                unq_e[k].mul_(d_e).add_(v, alpha=a_e)
            for k, qm in ld["q_mats"].items():
                sd_e, sdm_e, lsd_e = sc_e[k]
                sd_e.mul_(d_e).add_(qm["s_d"].detach().cpu(), alpha=a_e)
                if sdm_e is not None:
                    sdm_e.mul_(d_e).add_(qm["s_dm"].detach().cpu(), alpha=a_e)
                if lsd_e is not None:
                    lsd_e.copy_((lsd_e.float() * d_e + qm["ls_delta"].float() * a_e).to(torch.float16))

    def eval_all_vals(tag_prefix=""):
        v_fw, st_fw = eval_dataset_kl(val_emb, val_idx, val_logp)
        extra = ""
        if has_gkd:
            v_g, _ = eval_dataset_kl(gkd_val_emb, gkd_val_idx, gkd_val_logp)
            extra += f", gkd={v_g:.5f}"
        if has_long:
            v_l, _ = eval_dataset_kl(long_val_emb, long_val_idx, long_val_logp)
            extra += f", long2k={v_l:.5f}"
        return v_fw, st_fw, extra

    t_e0 = time.perf_counter()
    best_val_kl, base_stats, base_extra = eval_all_vals()
    best_snap = take_snapshot()
    print(f"\n[Baseline v6] Held-out Val KL = {best_val_kl:.6f} (med={base_stats[0]:.5f}, p99.9={base_stats[1]:.3f}{base_extra}) in {time.perf_counter()-t_e0:.1f}s")

    rng = torch.Generator().manual_seed(2026)
    fw_perm = torch.randperm(tr_emb.shape[0], generator=rng); fw_cur = 0
    gkd_perm = torch.randperm(gkd_tr_emb.shape[0], generator=rng) if has_gkd else None; gkd_cur = 0
    long_perm = torch.randperm(long_tr_emb.shape[0], generator=rng) if has_long else None; long_cur = 0
    n_gkd_per_batch = int(round(args.batch_seqs * args.gkd_ratio)) if has_gkd else 0
    n_fw_per_batch = args.batch_seqs - n_gkd_per_batch
    t_train0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        t_st0 = time.perf_counter()
        is_long_step = (has_long and args.longctx_every > 0 and (step % args.longctx_every == 0))

        if is_long_step:
            if long_cur + long_batch_seqs > long_tr_emb.shape[0]:
                long_perm = torch.randperm(long_tr_emb.shape[0], generator=rng); long_cur = 0
            bi = long_perm[long_cur:long_cur + long_batch_seqs]; long_cur += long_batch_seqs
            X_gpu = long_tr_emb[bi].to(device=device, dtype=torch.bfloat16).clone()
            idx_batch, lp_batch = long_tr_idx[bi], long_tr_logp[bi]
            cur_bs, cur_sl = long_batch_seqs, long_seq_len
            f_mb, b_mb, max_bs = 2, 1, 2
            mode_tag = "L2K"
        else:
            if fw_cur + n_fw_per_batch > tr_emb.shape[0]:
                fw_perm = torch.randperm(tr_emb.shape[0], generator=rng); fw_cur = 0
            fbi = fw_perm[fw_cur:fw_cur + n_fw_per_batch]; fw_cur += n_fw_per_batch
            if n_gkd_per_batch > 0:
                if gkd_cur + n_gkd_per_batch > gkd_tr_emb.shape[0]:
                    gkd_perm = torch.randperm(gkd_tr_emb.shape[0], generator=rng); gkd_cur = 0
                gbi = gkd_perm[gkd_cur:gkd_cur + n_gkd_per_batch]; gkd_cur += n_gkd_per_batch
                X_gpu = torch.cat([tr_emb[fbi], gkd_tr_emb[gbi]], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
                idx_batch = torch.cat([tr_idx[fbi], gkd_tr_idx[gbi]], dim=0)
                lp_batch = torch.cat([tr_logp[fbi], gkd_tr_logp[gbi]], dim=0)
                mode_tag = "GKD"
            else:
                X_gpu = tr_emb[fbi].to(device=device, dtype=torch.bfloat16).clone()
                idx_batch, lp_batch = tr_idx[fbi], tr_logp[fbi]
                mode_tag = "FW "
            cur_bs, cur_sl = args.batch_seqs, args.seq_len
            f_mb, b_mb, max_bs = fwd_mb_512, bwd_mb_512, max(fwd_mb_512, bwd_mb_512)

        lr_mult = tkr.get_lr_mult(step, args.steps, warmup=2, min_ratio=0.20)
        lr_sc = args.lr_scale * lr_mult
        lr_nm = args.lr_norm * lr_mult
        lr_sm = args.lr_ssm * lr_mult
        lr_cv = args.lr_conv * lr_mult
        lr_sg = args.lr_ssm_gate * lr_mult
        lr_ls_i = args.lr_ls * lr_mult

        # Forward
        t_f0 = time.perf_counter()
        cur_toks = cur_bs * cur_sl
        with torch.no_grad():
            for ld in layers_data:
                ev = torch.cuda.Event()
                ev.record()
                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(ev)
                    X_ckpts_flat[ld["idx"]][:cur_toks].copy_(X_gpu.view(cur_toks, hidden_size), non_blocking=True)
                blk, _, _, _, _ = mount_layer_v6(ld, requires_grad=False)
                d2h_stream.synchronize()
                X_gpu = forward_layer_gpu_inplace(blk, X_gpu, ld["lt"], cur_sl, f_mb, max_bs)
                del blk
        t_fwd_s = time.perf_counter() - t_f0

        # Head KL
        t_h0 = time.perf_counter()
        tr_kl, G_cur_gpu, grad_onorm, _ = compute_head_kl_v6(X_gpu, idx_batch, lp_batch, backward=True)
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

        # Backward
        t_b0 = time.perf_counter()
        tot_ls_flips = 0
        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]
            X_in_cpu = X_ckpts_flat[idx][:cur_toks].view(cur_bs, cur_sl, hidden_size)
            blk, active_unq, active_sd, active_sdm, active_ls = mount_layer_v6(ld, requires_grad=True)

            for s in range(0, cur_bs, b_mb):
                e = min(cur_bs, s + b_mb)
                bs = e - s
                x_seq = X_in_cpu[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True).detach().requires_grad_(True)
                pos_ids, pos_emb, mask = _slice_hoist(ld["lt"], cur_sl, bs, max_bs)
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
                    acc_ls = {k: (t.grad.detach().float() * inv_sc) for k, t in active_ls.items() if t.grad is not None}
                else:
                    for k, p in active_unq.items():
                        if p.grad is not None: acc_unq[k].add_(p.grad.detach().float(), alpha=inv_sc)
                    for k, t in active_sd.items():
                        if t.grad is not None: acc_sd[k].add_(t.grad.detach().float(), alpha=inv_sc)
                    for k, t in active_sdm.items():
                        if t.grad is not None: acc_sdm[k].add_(t.grad.detach().float(), alpha=inv_sc)
                    for k, t in active_ls.items():
                        if t.grad is not None: acc_ls[k].add_(t.grad.detach().float(), alpha=inv_sc)
                for d_act in (active_unq, active_sd, active_sdm, active_ls):
                    for t in d_act.values():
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
                adamw_gpu_inplace(qm["s_d"], g.mul_(clip), qm["m_d"], qm["v_d"], step, lr_sc, args.scale_anchor, args.scale_rms_eps, (0.50, 1.50))
            for k, g in acc_sdm.items():
                qm = ld["q_mats"][k]
                adamw_gpu_inplace(qm["s_dm"], g.mul_(clip), qm["m_dm"], qm["v_dm"], step, lr_sc, args.scale_anchor, args.scale_rms_eps, (0.50, 1.50))
            for k, g in acc_ls.items():
                qm = ld["q_mats"][k]
                tot_ls_flips += adamw_ls_step_and_write(qm, g.mul_(clip), step, lr_ls_i)
            del blk, active_unq, active_sd, active_sdm, active_ls, acc_unq, acc_sd, acc_sdm, acc_ls
        del G_cur_gpu
        t_bwd_s = time.perf_counter() - t_b0

        update_ema(step)

        dt = time.perf_counter() - t_st0
        el = time.perf_counter() - t_train0
        eta = (el / step) * (args.steps - step)
        val_str = ""
        if step % args.eval_every == 0 or step == args.steps:
            v_kl, v_st, v_ex = eval_all_vals()
            tag = ""
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_snap = take_snapshot()
                tag = " *BEST*"
            val_str = f" | val_KL={v_kl:.6f} (med={v_st[0]:.5f},p999={v_st[1]:.2f}{v_ex}){tag}"
        ls_str = f" ls_flips={tot_ls_flips/1e6:.2f}M" if args.tune_ls else ""
        print(f"Step {step:2d}/{args.steps} [{mode_tag}] | tr_KL={tr_kl:.6f}{val_str}{ls_str} | {dt:4.1f}s (fwd={t_fwd_s:.1f}s bwd={t_bwd_s:.1f}s) | el={el/60:4.1f}m ETA={eta/60:4.1f}m")

    # Compare Continuous-Scale EMA ("Scale Soup") vs best single step!
    if use_ema and ema_snap is not None:
        restore_snapshot(ema_snap)
        ema_val, ema_st, ema_ex = eval_all_vals()
        print(f"\n[v6 Scale Soup EMA] Val KL = {ema_val:.6f} (med={ema_st[0]:.5f}, p99.9={ema_st[1]:.2f}{ema_ex}) vs best_single={best_val_kl:.6f}")
        if ema_val < best_val_kl:
            best_val_kl = ema_val
            best_snap = ema_snap
            print("  -> Scale Soup EMA WON!")

    restore_snapshot(best_snap)
    print(f"\n[Export] Writing {args.out_gguf} from best KL checkpoint (val_KL={best_val_kl:.6f})...")
    t_ex = time.perf_counter()
    shutil.copy2(args.in_gguf, args.out_gguf)
    with open(args.out_gguf, "r+b") as fp:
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
                raw_cpu = qm["raw"].cpu()  # already holds best restored sub-block ls_q!
                raw_out = tkr5.apply_scales_to_raw_blocks_v5(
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
