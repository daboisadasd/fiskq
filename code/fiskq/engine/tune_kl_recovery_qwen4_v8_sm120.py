"""Qwen4 Stage 2 KL recovery with canonical GGUF scale updates, full-vocab
hybrid KL + causal thinking-closure preservation on a single GPU."""
import argparse
import uuid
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import qwen4_v85_closure as closure
import qwen4_v85_recovery as rec85
import qwen4_v85_prefix as prefix
import qwen4_v85_selection as selection
import qwen4_v86_core as v86
import qwen4_v9_core as v9
import qwen4_v9_codes as v9codes
import build_qwen38_v2_sm120 as v2
import build_qwen4_v6_sm120 as q4b
import tune_kl_recovery_sm120 as tkr
import tune_kl_recovery_v6_sm120 as tkr6
import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
import tune_kl_recovery_qwen4_v7_sm120 as tkrq4v7
import v6_subblock_lmhead_tune as v6sub
import qwen4_stage2_fast as s2
torch.set_float32_matmul_precision("high")
QK_K = 256


# ---------------------------------------------------------------------------
# Exact Q6_K `d` (FP16) + `sc` (int8 in [-128, 127]) Helpers for LM Head Polish
# ---------------------------------------------------------------------------
@torch.no_grad()
def unpack_q6_k_qs(raw_u8: torch.Tensor) -> torch.Tensor:
    """Extracts exact signed 6-bit integer codes q_s in [-32, 31] -> (R, n_sb, 16, 16) float32."""
    d_out, n_sb, bb = raw_u8.shape
    assert bb == 210
    ql = raw_u8[..., 0:128].to(torch.int32).view(d_out, n_sb, 2, 64)
    qh = raw_u8[..., 128:192].to(torch.int32).view(d_out, n_sb, 2, 32)
    ql0, ql1 = ql[..., 0:32], ql[..., 32:64]
    q1 = ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32
    return torch.cat([q1, q2, q3, q4], dim=-1).float().view(d_out, n_sb, 16, 16)


@torch.no_grad()
def extract_q6_k_d_sc(raw_u8: torch.Tensor):
    """Extracts (d_f32 [R, n_sb], sc_i8 [R, n_sb, 16]) from Q6_K raw bytes."""
    assert raw_u8.shape[-1] == 210
    sc_i8 = raw_u8[..., 192:208].contiguous().view(torch.int8).clone()
    d_f32 = raw_u8[..., 208:210].contiguous().view(torch.float16).squeeze(-1).float().clone()
    return d_f32, sc_i8


@torch.no_grad()
def write_q6_k_d_sc(raw_u8: torch.Tensor, d_f32: torch.Tensor, sc_i8: torch.Tensor, inplace: bool = True) -> torch.Tensor:
    """Bit-exact write of FP16 superblock scale `d` and int8 sub-block scales `sc` into Q6_K bytes."""
    out = raw_u8 if inplace else raw_u8.clone()
    R, n_sb, bb = out.shape
    assert bb == 210
    sc_b = sc_i8.clamp(-128, 127).to(torch.int8).contiguous().view(torch.uint8)
    d_b = d_f32.clamp(-65504.0, 65504.0).to(torch.float16).contiguous().view(torch.uint8).view(R, n_sb, 2)
    out[..., 192:208] = sc_b
    out[..., 208:210] = d_b
    return out


@torch.no_grad()
def unpack_q6_k_chunked_bf16(raw_cpu: torch.Tensor, device: torch.device, chunk_rows: int = 32768) -> torch.Tensor:
    V, n_sb, _ = raw_cpu.shape
    W_gpu = torch.empty((V, n_sb * QK_K), device=device, dtype=torch.bfloat16)
    for r0 in range(0, V, chunk_rows):
        r1 = min(V, r0 + chunk_rows)
        W_gpu[r0:r1].copy_(q4f.unpack_q6_k(raw_cpu[r0:r1].to(device)).to(torch.bfloat16))
    return W_gpu


def run_v8_self_tests():
    """Verifies bit-exact Q6_K q_s / d / sc unpack+write roundtrip AND analytic dL/d(s_d), dL/d(sc) parity."""
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(2028)
    W0 = torch.randn((64, 512), device=device, generator=g) * 0.03
    raw, _ = q4f.quantize_q6_k_imatrix(W0, iters=2)
    d_o, sc_o = extract_q6_k_d_sc(raw)
    q_s = unpack_q6_k_qs(raw)
    W_rec = (q_s * sc_o.float().unsqueeze(-1) * d_o.unsqueeze(-1).unsqueeze(-1)).reshape(64, 512)
    W_ref = q4f.unpack_q6_k(raw)
    err_rec = float((W_rec - W_ref).abs().max().item())
    assert err_rec == 0.0, f"Q6_K q_s reconstruction mismatch: {err_rec}"

    # Verify write roundtrip
    sc_mod = (sc_o.to(torch.int32) + torch.randint(-2, 3, sc_o.shape, device=device, generator=g)).clamp(-128, 127).to(torch.int8)
    d_mod = (d_o * (1.0 + 0.05 * torch.randn(d_o.shape, device=device, generator=g))).to(torch.float16).float()
    raw2 = write_q6_k_d_sc(raw, d_mod, sc_mod, inplace=False)
    W_ref2 = q4f.unpack_q6_k(raw2)
    W_exp2 = (q_s * sc_mod.float().unsqueeze(-1) * d_mod.unsqueeze(-1).unsqueeze(-1)).reshape(64, 512)
    assert float((W_ref2 - W_exp2).abs().max().item()) == 0.0, "Q6_K write_q6_k_d_sc mismatch!"

    # Analytic vs autograd finite-diff parity for dL/d(s_d) and dL/d(sc)
    x = torch.randn((16, 512), device=device, generator=g)
    dy = torch.randn((16, 64), device=device, generator=g)
    s_d = torch.ones_like(d_o, requires_grad=True)
    sc_f = sc_o.float().detach().requires_grad_(True)
    W_auto = (q_s * sc_f.unsqueeze(-1) * (d_o * s_d).unsqueeze(-1).unsqueeze(-1)).reshape(64, 512)
    loss = (F.linear(x, W_auto) * dy).sum()
    loss.backward()
    gW = torch.mm(dy.T, x)
    dot_q = (gW.view(64, 2, 16, 16) * q_s).sum(dim=-1)
    g_sc_ana = dot_q * d_o.unsqueeze(-1)
    g_sd_ana = (dot_q * sc_o.float()).sum(dim=-1) * d_o
    rel_sc = float((g_sc_ana - sc_f.grad).norm() / sc_f.grad.norm())
    rel_sd = float((g_sd_ana - s_d.grad).norm() / s_d.grad.norm())
    assert rel_sc < 1e-5 and rel_sd < 1e-5, f"Q6_K analytic grad mismatch: rel_sc={rel_sc}, rel_sd={rel_sd}"
    print(f"[PASS v8 SelfTest] Q6_K q_s/d/sc bit-exact (err=0.0) + analytic grad parity: rel_sc={rel_sc:.2e}, rel_sd={rel_sd:.2e}", flush=True)


def polish_q6k_lmhead_joint(
    raw_lm_cpu: torch.Tensor,
    out_hc_norm_cpu: torch.Tensor,
    hc_head: nn.Module,
    H_tr_cpu: torch.Tensor, idx_tr_cpu: torch.Tensor, lp_tr_cpu: torch.Tensor,
    H_val_cpu: torch.Tensor, idx_val_cpu: torch.Tensor, lp_val_cpu: torch.Tensor,
    hidden_size: int, hc_count: int, rms_norm_eps: float, device: torch.device,
    steps: int = 16, batch_seqs: int = 32,
    lr_sd: float = 4.0e-4, lr_sc: float = 0.08, lr_norm: float = 4.0e-4,
    max_sc_shift: float = 1.5, ema_decay: float = 0.80, validation_weights=None,
    validation_split=None, validation_events=(),
    h_tr_teacher_cpu=None, W_lm_bf16_cpu=None, head_veto_tol: float = 0.0,
    rkl_weight: float = 0.0,
):
    """
    Jointly polishes `output.weight` (Q6_K 1.98M FP16 `d` + 31.8M int8 `sc` STE) and `output_hc_norm`
    on cached pre-head trunk hidden states using Global-RMS-floored anchored AdamW + Scale Soup EMA.
    Strictly gated on held-out `head_val` (reverts cleanly if not improved!).
    """
    t0 = time.perf_counter()
    V, n_sb, _ = raw_lm_cpu.shape
    raw_work = raw_lm_cpu.clone()
    d_orig_cpu, sc_orig_cpu = extract_q6_k_d_sc(raw_work)
    s_d = torch.ones_like(d_orig_cpu)
    m_sd, v_sd = torch.zeros_like(s_d), torch.zeros_like(s_d)
    sc_delta = torch.zeros(sc_orig_cpu.shape, dtype=torch.float16)
    m_sc = torch.zeros(sc_orig_cpu.shape, dtype=torch.bfloat16)
    v_sc = torch.zeros(sc_orig_cpu.shape, dtype=torch.bfloat16)

    norm_cur = out_hc_norm_cpu.clone()
    norm_init = out_hc_norm_cpu.clone()
    m_nm, v_nm = torch.zeros_like(norm_cur), torch.zeros_like(norm_cur)

    @torch.no_grad()
    def _eval_head_val(raw_eval, norm_eval):
        W_g = unpack_q6_k_chunked_bf16(raw_eval, device)
        hc_head.hc_norm = Qwen4ExpTextRMSNorm(hidden_size * hc_count, group_size=hidden_size, eps=rms_norm_eps).to(device)
        hc_head.hc_norm.weight = nn.Parameter(norm_eval.to(device=device, dtype=torch.float32), requires_grad=False)
        losses = []
        for s0 in range(0, H_val_cpu.shape[0], 4):
            s1 = min(H_val_cpu.shape[0], s0 + 4)
            hm = hc_head(H_val_cpu[s0:s1].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
            ix = idx_val_cpu[s0:s1].reshape(-1, 64)
            lp = lp_val_cpu[s0:s1].reshape(-1, lp_val_cpu.size(-1))
            for c0 in range(0, hm.shape[0], 1024):
                c1 = min(hm.shape[0], c0 + 1024)
                logits = torch.mm(hm[c0:c1], W_g.T, out_dtype=torch.float32)
                # Retain per-token losses for tail and event checks. Apply
                # source exposure exactly once, only for the domain means.
                values, _ = rec85.partition(logits, ix[c0:c1].to(device),
                                             lp[c0:c1, :64].to(device), 1., False, tail=False)
                losses.append(values.cpu())
        del W_g
        loss = torch.cat(losses).reshape(H_val_cpu.shape[:2])
        exposure = lp_val_cpu[..., 64] if lp_val_cpu.size(-1) > 64 else torch.ones_like(loss)
        return selection.head_metrics(loss, exposure, validation_weights, validation_split, validation_events)

    base_val, limits = _eval_head_val(raw_work, norm_cur)
    if head_veto_tol > 0.0 and len(limits) >= 2:
        # Strict <= base on domain means (idx 0 = FW mean, idx 2 = Chat mean); allow tiny noise tolerance on p99.9 and small event slices.
        strict_means = {0, 2} if validation_weights is not None else {0}
        eff_limits = tuple(
            lim if i in strict_means else lim * (1.0 + head_veto_tol)
            for i, lim in enumerate(limits)
        )
    else:
        eff_limits = limits
    use_full_v_head = (h_tr_teacher_cpu is not None and W_lm_bf16_cpu is not None)
    best_val = base_val
    best_state = (s_d.clone(), sc_delta.clone(), norm_cur.clone())
    ema_state = None
    print(f"\n[Win 5 Q6_K LM-Head Polish] Baseline head_val={base_val:.6f} | {H_tr_cpu.shape[0]} train seqs | {steps} steps x {batch_seqs} seqs{' | full-vocab' if use_full_v_head else ''}{f' | veto_tol={head_veto_tol:.3f}' if head_veto_tol > 0 else ''}...", flush=True)

    rng = torch.Generator().manual_seed(2029)
    perm = torch.randperm(H_tr_cpu.shape[0], generator=rng)
    cur = 0
    row_slab = 62080  # 248320 / 4 exact

    for step in range(1, steps + 1):
        ts = time.perf_counter()
        if cur + batch_seqs > H_tr_cpu.shape[0]:
            perm = torch.randperm(H_tr_cpu.shape[0], generator=rng)
            cur = 0
        bi = perm[cur:cur + batch_seqs]
        cur += batch_seqs

        lr_m = tkr.get_lr_mult(step, steps, warmup=2, min_ratio=0.15)
        W_g = unpack_q6_k_chunked_bf16(raw_work, device)
        W_t_g = W_lm_bf16_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True) if use_full_v_head else None
        gW_g = torch.zeros((V, hidden_size), device=device, dtype=torch.float32)

        hc_head.hc_norm = Qwen4ExpTextRMSNorm(hidden_size * hc_count, group_size=hidden_size, eps=rms_norm_eps).to(device)
        hc_head.hc_norm.weight = nn.Parameter(norm_cur.to(device=device, dtype=torch.float32).detach(), requires_grad=True)
        g_norm = torch.zeros_like(norm_cur, device=device)

        n_s, sl = int(bi.numel()), int(H_tr_cpu.shape[1])
        inv_tot = 1.0 / float(n_s * sl)
        tot_kl, tot_t = 0.0, 0

        for s0 in range(0, n_s, 4):
            s1 = min(n_s, s0 + 4)
            xs = H_tr_cpu[bi[s0:s1]].to(device=device, dtype=torch.bfloat16)
            h_m = hc_head(xs)
            hf = h_m.detach().reshape(-1, hidden_size)
            ix = idx_tr_cpu[bi[s0:s1]].reshape(-1, 64)
            lp = lp_tr_cpu[bi[s0:s1]].reshape(-1, lp_tr_cpu.size(-1))
            ht = h_tr_teacher_cpu[bi[s0:s1]].reshape(-1, hidden_size) if use_full_v_head else None
            gh = torch.empty((hf.shape[0], hidden_size), device=device, dtype=torch.float32)
            with torch.no_grad():
                for c0 in range(0, hf.shape[0], 1024):
                    c1 = min(hf.shape[0], c0 + 1024)
                    hc_b = hf[c0:c1]
                    hc_f = hc_b.float()
                    logits = torch.mm(hc_b, W_g.T, out_dtype=torch.float32)
                    if use_full_v_head:
                        exp_c = lp[c0:c1, 64] if lp.size(-1) > 64 else None
                        km, d_log = v9.full_vocab_hybrid_kl_tiled_inplace(
                            logits, ht[c0:c1], W_t_g, exposure=exp_c, inv_total_tokens=inv_tot,
                            backward=True, rkl_weight=rkl_weight, tile=256,
                        )
                    else:
                        km, d_log = rec85.kl_inplace(
                            logits, ix[c0:c1].to(device), lp[c0:c1].to(device), inv_total_tokens=inv_tot, backward=True,
                        )
                    tot_kl += km * (c1 - c0)
                    tot_t += (c1 - c0)
                    gh_c = torch.zeros((c1 - c0, hidden_size), device=device, dtype=torch.float32)
                    with q4f._projection_precision(device), torch.autocast(device.type, enabled=False):
                        for r0 in range(0, V, 8192):
                            r1 = min(V, r0 + 8192)
                            w_sl = W_g[r0:r1].float()
                            d_sl = d_log[:, r0:r1]
                            gh_c.addmm_(d_sl, w_sl)
                            gW_g[r0:r1].addmm_(d_sl.T, hc_f)
                    gh[c0:c1] = gh_c
            ghf = gh
            sc_g = 1.0 / max(float(ghf.pow(2).mean().sqrt().item()), 1e-12)
            h_m.backward((ghf * sc_g).view_as(h_m).to(torch.bfloat16))
            if hc_head.hc_norm.weight.grad is not None:
                g_norm.add_(hc_head.hc_norm.weight.grad.detach().float(), alpha=1.0 / sc_g)
                hc_head.hc_norm.weight.grad = None
        del W_g
        if W_t_g is not None:
            del W_t_g

        # Reduce gW_g -> exact g_sd (V, n_sb) and g_sc (V, n_sb, 16) in 4 slabs (0.5 GB VRAM!)
        g_sd_g = torch.empty((V, n_sb), device=device, dtype=torch.float32)
        g_sc_g = torch.empty((V, n_sb, 16), device=device, dtype=torch.float32)
        with torch.no_grad():
            for r0 in range(0, V, row_slab):
                r1 = min(V, r0 + row_slab)
                rc = raw_work[r0:r1].to(device)
                q_s = unpack_q6_k_qs(rc)
                d_cur, sc_cur = extract_q6_k_d_sc(rc)
                d_o_c = d_orig_cpu[r0:r1].to(device)
                dot_q = (gW_g[r0:r1].view(r1 - r0, n_sb, 16, 16) * q_s).sum(dim=-1)
                g_sc_g[r0:r1] = dot_q * d_cur.unsqueeze(-1)
                g_sd_g[r0:r1] = (dot_q * sc_cur.float()).sum(dim=-1) * d_o_c
                del rc, q_s, d_cur, sc_cur, d_o_c, dot_q
            del gW_g

            # Global gradient clip
            sq = float(g_norm.pow(2).sum().item() + g_sd_g.pow(2).sum().item() + g_sc_g.pow(2).sum().item())
            clip = min(1.0, 1.0 / (math.sqrt(max(sq, 1e-24)) + 1e-12))

            # Update out_hc_norm
            tkr.adamw_anchored_step_gpu(
                norm_cur, g_norm.mul_(clip), m_nm, v_nm, step, lr_norm * lr_m,
                anchor_wd=0.05, anchor_target_cpu=norm_init, rms_eps_ratio=0.35,
            )
            # Update Q6_K superblock FP16 d with strong global-RMS floor (0.50) so rare vocab stays anchored!
            tkr.adamw_anchored_step_gpu(
                s_d, g_sd_g.mul_(clip), m_sd, v_sd, step, lr_sd * lr_m,
                anchor_wd=0.10, anchor_scalar=1.0, rms_eps_ratio=0.50, clamp_range=(0.80, 1.25),
            )
            # Update Q6_K int8 sub-block scales sc via global-RMS-floored STE AdamW
            beta1, beta2, eps = 0.80, 0.95, 1e-8
            g_sc = torch.nan_to_num(g_sc_g.mul_(clip), nan=0.0, posinf=0.0, neginf=0.0)
            m_g = m_sc.to(device=device, dtype=torch.float32)
            v_g = v_sc.to(device=device, dtype=torch.float32)
            scd_g = sc_delta.to(device=device, dtype=torch.float32)
            m_g.mul_(beta1).add_(g_sc, alpha=1.0 - beta1)
            v_g.mul_(beta2).addcmul_(g_sc, g_sc, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            vhat = v_g.sqrt() / math.sqrt(bc2)
            denom = vhat.add_(torch.clamp(0.50 * vhat.mean(), min=eps))
            scd_g.mul_(1.0 - (lr_sc * lr_m) * 0.10)
            scd_g.addcdiv_(m_g, denom, value=-(lr_sc * lr_m / bc1))
            scd_g.clamp_(-max_sc_shift, max_sc_shift)
            sc_delta.copy_(scd_g.to("cpu", dtype=torch.float16))
            m_sc.copy_(m_g.to("cpu", dtype=torch.bfloat16))
            v_sc.copy_(v_g.to("cpu", dtype=torch.bfloat16))
            del g_sd_g, g_sc_g, g_sc, m_g, v_g, scd_g, vhat, denom

            # Materialize updated Q6_K raw bytes
            d_new = (d_orig_cpu * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float()
            sc_new = (sc_orig_cpu.float() + sc_delta.float()).round().clamp(-128, 127).to(torch.int8)
            write_q6_k_d_sc(raw_work, d_new, sc_new, inplace=True)
            sc_flips = int((sc_new != sc_orig_cpu).sum().item())

        if ema_decay > 0.0:
            if step <= steps // 2 or ema_state is None:
                ema_state = (s_d.clone(), sc_delta.float().clone(), norm_cur.clone())
            else:
                de, ae = ema_decay, 1.0 - ema_decay
                ema_state[0].mul_(de).add_(s_d, alpha=ae)
                ema_state[1].mul_(de).add_(sc_delta.float(), alpha=ae)
                ema_state[2].mul_(de).add_(norm_cur, alpha=ae)

        vmsg = ""
        if step % 4 == 0 or step == steps:
            vf, checks = _eval_head_val(raw_work, norm_cur)
            tag = ""
            if vf < best_val:
                if selection.safe(checks, eff_limits):
                    best_val = vf
                    best_state = (s_d.clone(), sc_delta.clone(), norm_cur.clone())
                    tag = " *BEST*"
                else:
                    fails = [f"c{i}:{v:.5f}>{l:.5f}" for i, (v, l) in enumerate(zip(checks, eff_limits)) if v > l]
                    tag = f" [veto:{','.join(fails)}]"
            vmsg = f" | head_val={vf:.6f}{tag}"
        print(f"  Head Step {step:2d}/{steps} | tr_KL={tot_kl/max(1,tot_t):.6f}{vmsg} | sc_flips={sc_flips:,} | {time.perf_counter()-ts:.1f}s", flush=True)

    # Check Scale Soup EMA
    if ema_state is not None:
        raw_ema = raw_lm_cpu.clone()
        d_e = (d_orig_cpu * ema_state[0]).clamp(-65504.0, 65504.0).to(torch.float16).float()
        sc_e = (sc_orig_cpu.float() + ema_state[1].float()).round().clamp(-128, 127).to(torch.int8)
        write_q6_k_d_sc(raw_ema, d_e, sc_e, inplace=True)
        ev, checks = _eval_head_val(raw_ema, ema_state[2])
        print(f"  [Head Scale Soup EMA] head_val={ev:.6f} vs best_single={best_val:.6f}", flush=True)
        if ev < best_val and selection.safe(checks, eff_limits):
            best_val = ev
            best_state = ema_state
        del raw_ema

    tol = 1e-4 if validation_weights is not None else 1e-5
    if best_val < base_val - tol:
        d_b = (d_orig_cpu * best_state[0]).clamp(-65504.0, 65504.0).to(torch.float16).float()
        sc_b = (sc_orig_cpu.float() + best_state[1].float()).round().clamp(-128, 127).to(torch.int8)
        write_q6_k_d_sc(raw_work, d_b, sc_b, inplace=True)
        print(f"[Win 5 ACCEPTED] head_val: {base_val:.6f} -> {best_val:.6f} (delta={best_val-base_val:+.6f}) in {time.perf_counter()-t0:.1f}s!", flush=True)
        return raw_work, best_state[2], best_val, True
    else:
        print(f"[Win 5 REJECTED] head_val did not improve ({best_val:.6f} vs {base_val:.6f}) — keeping untouched head ({time.perf_counter()-t0:.1f}s).", flush=True)
        return raw_lm_cpu, out_hc_norm_cpu, base_val, False


def permute_training_batch(parts, generator):
    """Use one permutation for all four fields, before either host takes its slice."""
    n = len(parts[0])
    if any(len(x) != n for x in parts):
        raise ValueError("Training fields must share the batch dimension")
    order = torch.randperm(n, generator=generator)
    return tuple(x.index_select(0,order) for x in parts)


def longctx_batch_plan(seq_len: int, n_avail: int) -> tuple[int, int, int]:
    """Chooses (batch_seqs, fwd_mb, bwd_mb) keeping ~8,192 tokens/step across 2048, 4096, and 8192+."""
    n_seqs = max(1, min(int(n_avail), max(1, 8192 // int(seq_len))))
    fwd_mb = 1 if int(seq_len) >= 4096 else min(2, n_seqs)
    bwd_mb = 1
    return n_seqs, fwd_mb, bwd_mb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--ple-gguf", type=str, default=str(v9.DEFAULT_PLE_BF16))
    p.add_argument("--in-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--mathcode-cache", type=str, default="")
    p.add_argument("--longctx-cache", type=str, default="")
    p.add_argument("--gkd-cache", type=str, default="")
    p.add_argument("--wikitext-cache", type=str, default="")
    p.add_argument("--require-closures",action="store_true")
    p.add_argument("--allow-legacy-chat",action="store_true",help="Explicit baseline only")
    p.add_argument("--adaptive-tail",action="store_true",help="Training-only 16-way refinement for rescored chat rows")
    p.add_argument("--recover-codes",action="store_true",help="Try one validated Q6_K code move per selected LM-head row")
    p.add_argument("--holdout-cache", default="", help="Optional independent 512-token top-64 teacher cache")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--moment-vram-gib", type=float, default=5.5,
                   help="Upper bound for GPU-resident MoE moments. 0 keeps them on CPU.")
    p.add_argument("--reference-stage2", action="store_true",
                   help="Use the pre-speedup V8.5 Stage 2 paths on both hosts for comparison")
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--gkd-per-batch", type=int, default=2)
    p.add_argument("--math-per-batch", type=int, default=2)
    p.add_argument("--code-per-batch", type=int, default=2)
    p.add_argument("--longctx-every", type=int, default=5, help="Run a retained long-context step every N steps (0=off)")
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--lr-scale", type=float, default=5.5e-4)
    p.add_argument("--lr-ls", type=float, default=7.5e-2)
    p.add_argument("--max-ls-shift", type=float, default=1.25)
    p.add_argument("--lr-norm", type=float, default=2.0e-3)
    p.add_argument("--lr-ssm", type=float, default=1.0e-3)
    p.add_argument("--lr-shexp-gate", type=float, default=3.0e-5)
    p.add_argument("--ema-decay", type=float, default=0.85)
    p.add_argument("--tune-ls", action="store_true", default=True)
    p.add_argument("--no-tune-ls", action="store_false", dest="tune_ls")
    p.add_argument("--polish-lmhead", action="store_true", default=True)
    p.add_argument("--no-polish-lmhead", action="store_false", dest="polish_lmhead")
    p.add_argument("--fp32-router", action="store_true", help="V8.6: Run MoE router linear+softmax+topk in FP32 (matches llama.cpp/Strata)")
    p.add_argument("--full-vocab-kl", action="store_true", help="V8.6: Use exact tiled 248,320-token full-vocabulary KL from teacher h_pre_lm during training")
    p.add_argument("--ema-start-frac", type=float, default=0.5, help="Fraction of steps at which Scale Soup EMA starts (0.33 for V8.6)")
    p.add_argument("--head-veto-tol", type=float, default=0.0, help="Relative noise tolerance on p99.9 and small event slices in Win 5 / recover-codes (0.015 for V8.6)")
    p.add_argument("--head-chat-rows", type=int, default=16, help="Number of causal chat rows included in Win 5 256-seq head polish (32 for V8.6)")
    p.add_argument("--rkl-weight", type=float, default=0.0, help="V9 Phase 3a: Reverse-KL weight in Hybrid KL (1-w)*FKL + w*RKL (e.g. 0.15)")
    p.add_argument("--closure-weight", type=float, default=1.0, help="Training-only exposure multiplier on </think> and <|im_end|> boundary tokens (e.g. 4.0 to protect thinking closure under Hybrid KL)")
    p.add_argument("--mc-val-per-domain", type=int, default=0, help="V9: Hold out N math + N code rows from mathcode_cache as strictly disjoint validation (16 for V9)")
    p.add_argument("--v9-trunk-codes", action="store_true", help="V9 Phase 3b: Run gated 2-fold consensus discrete integer code (q) refinement on dense Q4_K/Q5_K/Q6_K/IQ4_XS trunk layers")
    p.add_argument("--v9-moe-down-codes", action="store_true", help="V9 Phase 3b: Also include IQ3_S/IQ2_S MoE ffn_down_exps sign-bit flips in --v9-trunk-codes")
    p.add_argument("--v9-code-flips", type=int, default=2, help="V9 Phase 3b: Max code flips per 256-weight superblock")
    p.add_argument("--resume-snap", type=str, default="", help="Optional path to saved pre-head snapshot (.pt) to resume directly into Phase 3b + Win 5 + Export with --steps 0")
    p.add_argument("--vram-resident", action="store_true", help="High-VRAM (80+ GiB): keep student weights, scales, ls_delta, optimizer moments, lm_head, and X_ckpts 100%% VRAM-resident")
    p.add_argument("--fwd-mb", type=int, default=8, help="Forward microbatch size (16 on 80-96 GiB)")
    p.add_argument("--bwd-mb", type=int, default=4, help="Backward microbatch size (8 on 80-96 GiB)")
    p.add_argument("--vocab-chunk", type=int, default=1024, help="Head vocab tile token chunk size (1024 on 80-96 GiB)")
    args = p.parse_args()
    staging_path = args.out_gguf + "." + uuid.uuid4().hex + ".partial"

    if args.self_test:
        run_v8_self_tests()
        return

    if args.recover_codes and (not args.gkd_cache or args.allow_legacy_chat):
        p.error("Code recovery requires a closure-aware chat validation partition")
    if args.recover_codes and (not args.polish_lmhead or args.eval_only):
        p.error("--recover-codes requires head polish and training")
    if args.adaptive_tail and (not args.gkd_cache or args.gkd_per_batch < 1 or args.eval_only):
        p.error("--adaptive-tail requires a rescored chat cache and chat training rows")
    causal = False
    if not args.eval_only and args.gkd_cache:
        gkd = closure.load_chat(args.gkd_cache, legacy=args.allow_legacy_chat,
                               require_pairs=args.require_closures or not args.allow_legacy_chat)
        causal = not args.allow_legacy_chat or "scoring" in gkd or "turn_ids" in gkd
        if causal:
            prefix.validate(gkd)
            print("[Causal chat] teacher support", prefix.boundary_report(gkd), flush=True)
        gkd_lp = rec85.attach(gkd, adaptive=args.adaptive_tail)
    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    v9.install_v9_fast_ops()
    fast_stage = not args.reference_stage2
    fast_experts = s2.choose_experts(device, fast_stage)
    fast_opt = s2.choose_optimizer(device, fast_stage and not args.eval_only)
    fixed_experts = s2.FixedExperts if fast_experts else tkrq4._FixedMoEExperts
    train_experts = s2.TrainExperts if fast_experts else tkrq4v7.QuantScaledMoEExpertsV7
    optim = s2 if fast_opt else tkrq4v7
    eng = q4f.SM120Qwen4FormatEngine(device)
    data_start, tmap = v2.read_gguf_tensor_map(args.in_gguf)
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    if getattr(text_cfg, "hidden_act", "silu") != "silu":
        raise ValueError(f"Unsupported hidden_act={text_cfg.hidden_act!r}; SM120 Stage 2 requires 'silu'")
    v9.install_v9_fast_ops(rms_norm_eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)))
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    v_perm, inv_v_perm, qk_rows = q4b.get_qwen4_v_perm(text_cfg, device)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    hperm_cpu, inv_hperm_cpu = tkrq4.get_qwen4_hperm(text_cfg)
    loader = core.ShardedWeightsLoader(args.model_dir)

    fw = torch.load(args.teacher_cache, map_location="cpu", weights_only=True, mmap=True)
    wt = torch.load(args.wikitext_cache, map_location="cpu", weights_only=True, mmap=True)
    n_eval_fw = 16
    if not args.eval_only and len(fw["input_ids"]) >= 64:
        # Strict 3-way split: 0:16 reported blind fineweb_val (NEVER touched!), 16:32 internal dev, 32: train
        fw_dev_s, fw_dev_e = n_eval_fw, n_eval_fw * 2
    else:
        fw_dev_s, fw_dev_e = 0, n_eval_fw
    n_val = fw_dev_e - fw_dev_s
    val_ids = fw["input_ids"][fw_dev_s:fw_dev_e].long()
    val_idx = fw["topk_idx"][fw_dev_s:fw_dev_e].long()
    val_lp = fw["topk_logp"][fw_dev_s:fw_dev_e].float()
    tr_ids = fw["input_ids"][fw_dev_e:].long()
    tr_idx = fw["topk_idx"][fw_dev_e:].long()
    tr_lp = fw["topk_logp"][fw_dev_e:].float()
    wt_ids, wt_idx, wt_lp = wt["input_ids"].long(), wt["topk_idx"].long(), wt["topk_logp"].float()

    use_gkd = (args.gkd_cache and os.path.exists(args.gkd_cache) and not args.eval_only)
    use_mc = (args.mathcode_cache and os.path.exists(args.mathcode_cache) and not args.eval_only)
    use_long = (args.longctx_cache and os.path.exists(args.longctx_cache) and args.longctx_every > 0 and not args.eval_only)

    if not args.eval_only:
        for path in (args.gkd_cache,args.longctx_cache if args.longctx_every else ""):
            if path and not os.path.isfile(path):
                raise FileNotFoundError(f"Missing retained cache {path}. Run qwen4_v7_data_builder.py first.")
        if args.require_closures and not use_gkd:
            raise ValueError("--require-closures needs a chat cache")

    use_full_vocab = bool(args.full_vocab_kl and not args.eval_only)
    W_lm_bf16_cpu = v86.load_bf16_lm_head(args.model_dir) if use_full_vocab else None
    tr_h = fw["h_pre_lm"][fw_dev_e:] if use_full_vocab else None
    tgkd_h = None
    tm_h = tc_h = tl_h = None
    if use_full_vocab and tr_h is None:
        raise ValueError("--full-vocab-kl requires h_pre_lm in teacher cache")
    # Assemble 512-tok PLE batch cleanly in 1 single mmap pass
    chunks_512 = [val_ids, wt_ids]
    if use_gkd:
        n_gkd_val = closure.split(gkd)
        if "source_ids" in gkd and not args.eval_only:
            # Strict 3-way split by source_id: 0:n_gkd_val reported blind chat_val (NEVER touched!),
            # n_gkd_dev_start:n_gkd_dev_end internal dev, n_gkd_dev_end: train.
            sids_all = gkd["source_ids"]
            val_src_end = int(gkd.get("val_sources", int(sids_all[:n_gkd_val].max().item()) + 1))
            tot_src = int(sids_all.max().item()) + 1
            n_dev_src = min(8, max(2, (tot_src - val_src_end) // 5))
            dev_src_end = val_src_end + n_dev_src
            n_gkd_dev_start = n_gkd_val
            n_gkd_dev_end = int((sids_all < dev_src_end).sum().item())
            if len(gkd["input_ids"]) - n_gkd_dev_end < max(4, args.gkd_per_batch * 2):
                n_gkd_dev_start, n_gkd_dev_end = 0, n_gkd_val
        else:
            n_gkd_dev_start, n_gkd_dev_end = 0, n_gkd_val
        vgkd_ids = gkd["input_ids"][n_gkd_dev_start:n_gkd_dev_end].long()
        vgkd_idx = gkd["topk_idx"][n_gkd_dev_start:n_gkd_dev_end].long()
        vgkd_lp = gkd_lp[n_gkd_dev_start:n_gkd_dev_end, :, :65].contiguous()
        tgkd_ids = gkd["input_ids"][n_gkd_dev_end:].long()
        tgkd_idx = gkd["topk_idx"][n_gkd_dev_end:].long()
        tgkd_lp = gkd_lp[n_gkd_dev_end:].clone()
        if args.closure_weight > 1.0 and tgkd_lp.size(-1) > 64:
            # Training-only boundary upweight so </think> & <|im_end|> (~0.02% of tokens)
            # are never outvoted by Hybrid RKL continuation gradients (dev & blind eval untouched!).
            cm_tr, em_tr, _ = closure.masks(gkd)
            b_tr = cm_tr[n_gkd_dev_end:] | em_tr[n_gkd_dev_end:]
            tgkd_lp[..., 64] = torch.where(b_tr, tgkd_lp[..., 64] * float(args.closure_weight), tgkd_lp[..., 64])
            print(f"[Causal chat] Applied {args.closure_weight:.1f}x training-only closure weight on {int(b_tr.sum())} boundary tokens", flush=True)
        if use_full_vocab:
            if "h_pre_lm" not in gkd:
                raise ValueError("--full-vocab-kl requires h_pre_lm in chat cache")
            tgkd_h = gkd["h_pre_lm"][n_gkd_dev_end:]
        chunks_512.extend([tr_ids] if causal else [vgkd_ids, tr_ids, tgkd_ids])
    else:
        n_gkd_val = 0
        n_gkd_dev_start = n_gkd_dev_end = 0
        if not args.eval_only:
            chunks_512.append(tr_ids)

    use_mc_val = False
    if use_mc:
        mc = torch.load(args.mathcode_cache, map_location="cpu", weights_only=True, mmap=True)
        n_m = int(mc.get("n_math", 64))
        vm_sl, trm_sl, vc_sl, trc_sl = v9.split_mathcode_indices(len(mc["input_ids"]), n_m, args.mc_val_per_domain)
        use_mc_val = (args.mc_val_per_domain > 0 and vm_sl.stop > 0 and vc_sl.stop > vc_sl.start)
        if use_mc_val:
            vmc_ids = torch.cat([mc["input_ids"][vm_sl], mc["input_ids"][vc_sl]], dim=0).long()
            vmc_idx = torch.cat([mc["topk_idx"][vm_sl], mc["topk_idx"][vc_sl]], dim=0).long()
            vmc_lp = torch.cat([mc["topk_logp"][vm_sl], mc["topk_logp"][vc_sl]], dim=0).float()
        tm_ids, tm_idx, tm_lp = mc["input_ids"][trm_sl].long(), mc["topk_idx"][trm_sl].long(), mc["topk_logp"][trm_sl].float()
        tc_ids, tc_idx, tc_lp = mc["input_ids"][trc_sl].long(), mc["topk_idx"][trc_sl].long(), mc["topk_logp"][trc_sl].float()
        if use_full_vocab:
            if "h_pre_lm" not in mc:
                raise ValueError("--full-vocab-kl requires h_pre_lm in mathcode cache")
            tm_h, tc_h = mc["h_pre_lm"][trm_sl], mc["h_pre_lm"][trc_sl]
        if use_mc_val:
            chunks_512.append(vmc_ids)
        chunks_512.extend([tm_ids, tc_ids])
        del mc
    del fw, wt

    holdout = None
    if args.holdout_cache:
        holdout = torch.load(args.holdout_cache, map_location="cpu", weights_only=True)
        ho_ids, ho_idx, ho_lp = holdout["input_ids"].long(), holdout["topk_idx"].long(), holdout["topk_logp"].float()
        if ho_ids.ndim != 2 or ho_ids.shape[1] != 512 or not len(ho_ids) or ho_idx.shape != (*ho_ids.shape, 64) or ho_lp.shape != ho_idx.shape:
            raise ValueError("Independent holdout must have nonempty 512-token rows and matching top-64 targets")
        chunks_512.append(ho_ids)

    all_512 = torch.cat(chunks_512, dim=0)
    if use_long:
        lc = torch.load(args.longctx_cache, map_location="cpu", weights_only=True, mmap=True)
        if lc.get("forced_ids"):
            import qwen4_v7_data_builder as db_long
            db_long.validate_cache(lc, "long")
        n_lc_val = int(lc.get("n_val", min(8, len(lc["input_ids"]) // 2)))
        tl_ids = lc["input_ids"][n_lc_val:].long()
        tl_idx = lc["topk_idx"][n_lc_val:].long()
        tl_lp = lc["topk_logp"][n_lc_val:].float()
        if use_full_vocab:
            if "h_pre_lm" not in lc:
                raise ValueError("--full-vocab-kl requires h_pre_lm in longctx cache")
            tl_h = lc["h_pre_lm"][n_lc_val:]
        sl_long = int(tl_ids.shape[1])
        print(
            f"[Integrity] Strict 3-way split active: reported blind eval (fw 0:{n_eval_fw}, "
            f"chat 0:{n_gkd_val}, longctx 0:{n_lc_val}, wt2, math/code val) is 100% excluded from "
            f"training & checkpoint selection; internal dev = fw {fw_dev_s}:{fw_dev_e}, "
            f"chat {n_gkd_dev_start}:{n_gkd_dev_end}; longctx train = {n_lc_val}:{len(lc['input_ids'])}",
            flush=True,
        )
        del lc
    else:
        sl_long = 2048
        if not args.eval_only:
            print(
                f"[Integrity] Strict 3-way split active: reported blind eval (fw 0:{n_eval_fw}, "
                f"chat 0:{n_gkd_val}, wt2, math/code val) is 100% excluded from training & selection; "
                f"internal dev = fw {fw_dev_s}:{fw_dev_e}, chat {n_gkd_dev_start}:{n_gkd_dev_end}",
                flush=True,
            )
    if fast_stage:
        batches = [all_512, tl_ids] if use_long else [all_512]
        gathered = s2.precompute_ple(q4f, args.model_dir, loader, text_cfg, args.ple_gguf, batches, device)
        ple_512 = gathered[0]
        if use_long:
            ple_tl = gathered[1]
        del gathered
    else:
        ple_512 = q4b.precompute_ple_embeddings(args.model_dir, loader, text_cfg, args.ple_gguf, all_512, device)
        if use_long:
            ple_tl = q4b.precompute_ple_embeddings(args.model_dir, loader, text_cfg, args.ple_gguf, tl_ids, device)
    off_p = 0
    ple_val = ple_512[off_p:off_p + n_val]; off_p += n_val
    ple_wt = ple_512[off_p:off_p + len(wt_ids)]; off_p += len(wt_ids)
    if use_gkd and not causal:
        ple_vgkd = ple_512[off_p:off_p + len(vgkd_ids)]; off_p += len(vgkd_ids)
        ple_tr = ple_512[off_p:off_p + tr_ids.shape[0]]; off_p += tr_ids.shape[0]
        ple_tgkd = ple_512[off_p:off_p + tgkd_ids.shape[0]]; off_p += tgkd_ids.shape[0]
    elif not args.eval_only:
        ple_tr = ple_512[off_p:off_p + tr_ids.shape[0]]; off_p += tr_ids.shape[0]
    if use_mc:
        if use_mc_val:
            ple_vmc = ple_512[off_p:off_p + vmc_ids.shape[0]]; off_p += vmc_ids.shape[0]
        ple_tm = ple_512[off_p:off_p + tm_ids.shape[0]]; off_p += tm_ids.shape[0]
        ple_tc = ple_512[off_p:off_p + tc_ids.shape[0]]; off_p += tc_ids.shape[0]
    if holdout is not None:
        ple_ho = ple_512[off_p:off_p + len(ho_ids)]
        off_p += len(ho_ids)
    if off_p != len(ple_512):
        raise ValueError("PLE split sizes do not match the gathered token rows")

    ple_mod = q4f.PrecomputedPLEEmbedding(ple_val)

    def training_embeddings(table, ids):
        selected = table[ids]
        return selected if fast_stage else selected.repeat(1, 1, hc_count).contiguous()

    _, emb_gt, _ = tmap["token_embd.weight"]
    if emb_gt in (0, 1, 30):  # F32 / F16 / BF16
        W_emb_gguf = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "token_embd.weight").to(torch.bfloat16)
    else:
        raw_emb_orig, fmt_emb, _, _ = tkrq4v7.read_gguf_quant_v7(args.in_gguf, data_start, tmap, "token_embd.weight")
        W_emb_gguf = torch.empty((raw_emb_orig.shape[0], hidden_size), dtype=torch.bfloat16)
        for r0 in range(0, raw_emb_orig.shape[0], 32768):
            r1 = min(raw_emb_orig.shape[0], r0 + 32768)
            wc, _, _ = eng.unpack_scaled_bf16_any(fmt_emb, raw_emb_orig[r0:r1].to(device), want_hf=True)
            W_emb_gguf[r0:r1].copy_(wc.cpu())
        del raw_emb_orig
    val_emb = W_emb_gguf[val_ids].repeat(1, 1, hc_count).contiguous()
    wt_emb = W_emb_gguf[wt_ids].repeat(1, 1, hc_count).contiguous()
    if not args.eval_only:
        tr_emb = training_embeddings(W_emb_gguf, tr_ids)
        if causal:
            turns = prefix.inputs(gkd, range(n_gkd_dev_start, len(gkd["input_ids"])))
            gathered = s2.precompute_ple(q4f, args.model_dir, loader, text_cfg, args.ple_gguf,
                                         list(turns.values()), device)
            corpus = prefix.Corpus(gkd, turns, W_emb_gguf, gathered, hc_count)
            del gathered, turns
        elif use_gkd:
            vgkd_emb = W_emb_gguf[vgkd_ids].repeat(1, 1, hc_count).contiguous()
            tgkd_emb = training_embeddings(W_emb_gguf, tgkd_ids)
        if use_mc:
            if use_mc_val:
                vmc_emb = W_emb_gguf[vmc_ids].repeat(1, 1, hc_count).contiguous()
            tm_emb = training_embeddings(W_emb_gguf, tm_ids)
            tc_emb = training_embeddings(W_emb_gguf, tc_ids)
        if use_long:
            tl_emb = training_embeddings(W_emb_gguf, tl_ids)
    if holdout is not None:
        ho_emb = W_emb_gguf[ho_ids].repeat(1, 1, hc_count).contiguous()
    del W_emb_gguf
    gc.collect()

    raw_lm_orig, fmt_lm, _, _ = tkrq4v7.read_gguf_quant_v7(args.in_gguf, data_start, tmap, "output.weight")
    if args.recover_codes and fmt_lm != "Q6_K":
        p.error("Discrete recovery currently supports Q6_K output.weight only")
    W_lm_cpu = torch.empty((raw_lm_orig.shape[0], hidden_size), dtype=torch.bfloat16)
    for r0 in range(0, raw_lm_orig.shape[0], 32768):
        r1 = min(raw_lm_orig.shape[0], r0 + 32768)
        wc, _, _ = eng.unpack_scaled_bf16_any(fmt_lm, raw_lm_orig[r0:r1].to(device), want_hf=True)
        W_lm_cpu[r0:r1].copy_(wc.cpu())
    # Detect V9 Phase 1 output_hc_norm -> output.weight smoothing so --recover-codes stays 100% aligned!
    s_lm_smooth = v9.detect_output_hc_smooth_scale(
        args.in_gguf, data_start, tmap, args.model_dir, loader.weight_map, hc_count, hidden_size
    )
    if s_lm_smooth is not None:
        print(f"[V9] Detected Stage 1 output_hc smoothing (range=[{s_lm_smooth.min():.3f}, {s_lm_smooth.max():.3f}]) — aligning --recover-codes reference.", flush=True)
    if args.eval_only or not args.polish_lmhead or fmt_lm != "Q6_K":
        raw_lm_keep = None
        del raw_lm_orig
    else:
        raw_lm_keep = raw_lm_orig

    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    out_hc_norm = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_norm.weight").float() - 1.0).contiguous()
    out_hc_norm_init = out_hc_norm.clone()
    out_hc_m, out_hc_v = torch.zeros_like(out_hc_norm), torch.zeros_like(out_hc_norm)
    out_hc_down = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_down.weight").to(device=device, dtype=torch.bfloat16)
    out_hc_up = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_up.weight").to(device=device, dtype=torch.bfloat16)
    hc_head.input_mix_weight_down = nn.Linear(hidden_size * hc_count, int(text_cfg.hc_lowrank), bias=False)
    hc_head.input_mix_weight_up = nn.Linear(int(text_cfg.hc_lowrank), hidden_size * hc_count, bias=False)
    hc_head.input_mix_weight_down.weight = nn.Parameter(out_hc_down, requires_grad=False)
    hc_head.input_mix_weight_up.weight = nn.Parameter(out_hc_up, requires_grad=False)

    print(
        f"[Load v8] Loading {n_layers} Qwen4 layers from {os.path.basename(args.in_gguf)} "
        f"(tune_ls={args.tune_ls}, gkd={use_gkd}, mathcode={use_mc}, longctx={sl_long if use_long else False}, polish_head={raw_lm_keep is not None})...",
        flush=True,
    )
    t0 = time.perf_counter()
    layers_data = []
    tot_ls_params = 0
    with open(args.in_gguf, "rb") as fh:
        for idx in range(n_layers):
            lt = text_cfg.layer_types[idx]
            is_lin = (lt == "linear_attention")
            fixed, unq, unq_init, wspecs = {}, {}, {}, {}

            for pname, gname in [
                ("attn_hyper_connection.hc_norm.weight", f"blk.{idx}.hc_attn_norm.weight"),
                ("mlp_hyper_connection.hc_norm.weight",  f"blk.{idx}.hc_ffn_norm.weight"),
            ]:
                v = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                unq[pname] = v; unq_init[pname] = v.clone(); wspecs[pname] = (gname, 0, 1.0, False)

            for pname, gname in [
                ("attn_hyper_connection.input_mix_weight_down.weight", f"blk.{idx}.hc_attn_down.weight"),
                ("attn_hyper_connection.input_mix_weight_up.weight",   f"blk.{idx}.hc_attn_up.weight"),
                ("attn_hyper_connection.block_inject_weight.weight",   f"blk.{idx}.hc_attn_inject.weight"),
                ("mlp_hyper_connection.input_mix_weight_down.weight",  f"blk.{idx}.hc_ffn_down.weight"),
                ("mlp_hyper_connection.input_mix_weight_up.weight",    f"blk.{idx}.hc_ffn_up.weight"),
                ("mlp_hyper_connection.block_inject_weight.weight",    f"blk.{idx}.hc_ffn_inject.weight"),
                ("mlp.shared_expert.gate_proj.weight", f"blk.{idx}.ffn_gate_shexp.weight"),
                ("mlp.shared_expert.up_proj.weight",   f"blk.{idx}.ffn_up_shexp.weight"),
                ("mlp.shared_expert.down_proj.weight", f"blk.{idx}.ffn_down_shexp.weight"),
            ]:
                r8, _, _, _ = tkrq4v7.read_gguf_quant_v7(args.in_gguf, data_start, tmap, gname, fh=fh)
                fixed[pname] = q4f.unpack_q8_0(r8.to(device)).to("cpu", dtype=torch.bfloat16)
            fixed["mlp.gate.weight"] = v2.load_gguf_unquantized_tensor(
                args.in_gguf, data_start, tmap, f"blk.{idx}.ffn_gate_inp.weight"
            ).to(torch.float32 if args.fp32_router else torch.bfloat16).contiguous()
            seg_v = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ffn_gate_inp_shexp.weight").view(1, -1).float().contiguous()
            unq["mlp.shared_expert_gate.weight"] = seg_v; unq_init["mlp.shared_expert_gate.weight"] = seg_v.clone()
            wspecs["mlp.shared_expert_gate.weight"] = (f"blk.{idx}.ffn_gate_inp_shexp.weight", 0, "squeeze_f32", False)

            if idx == ple_lidx:
                for pname, gname in [
                    ("ple.key_proj.weight",   f"blk.{idx}.ple_key.weight"),
                    ("ple.value_proj.weight", f"blk.{idx}.ple_value.weight"),
                ]:
                    fixed[pname] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).to(torch.bfloat16)
                for pname, gname in [
                    ("ple.norm_key.weight",   f"blk.{idx}.ple_norm_key.weight"),
                    ("ple.norm_query.weight", f"blk.{idx}.ple_norm_query.weight"),
                    ("ple.norm_conv.weight",  f"blk.{idx}.ple_norm_conv.weight"),
                ]:
                    tv = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                    unq[pname] = tv; unq_init[pname] = tv.clone(); wspecs[pname] = (gname, 0, 1.0, False)
                fixed["ple.conv1d.weight"] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ple_conv1d.weight").to(torch.bfloat16).unsqueeze(1).contiguous()

            if is_lin:
                for pname, gname in [
                    ("linear_attn.in_proj_a.weight", f"blk.{idx}.ssm_alpha.weight"),
                    ("linear_attn.in_proj_b.weight", f"blk.{idx}.ssm_beta.weight"),
                ]:
                    fixed[pname] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float()[inv_hperm_cpu].to(torch.bfloat16).contiguous()
                dt_v = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_dt.bias").float()[inv_hperm_cpu].contiguous()
                unq["linear_attn.dt_bias"] = dt_v; unq_init["linear_attn.dt_bias"] = dt_v.clone()
                wspecs["linear_attn.dt_bias"] = (f"blk.{idx}.ssm_dt.bias", 0, 0.0, True)
                a_v = (-v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_a").float()[inv_hperm_cpu]).clamp(min=1e-12).log().contiguous()
                unq["linear_attn.A_log"] = a_v; unq_init["linear_attn.A_log"] = a_v.clone()
                wspecs["linear_attn.A_log"] = (f"blk.{idx}.ssm_a", 0, "neg_exp", True)
                sn_v = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_norm.weight").float().contiguous()
                unq["linear_attn.norm.weight"] = sn_v; unq_init["linear_attn.norm.weight"] = sn_v.clone()
                wspecs["linear_attn.norm.weight"] = (f"blk.{idx}.ssm_norm.weight", 0, 0.0, False)
                sc_g = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_conv1d.weight").float()
                ivp_c = inv_v_perm.cpu()
                sc_v = torch.cat([sc_g[:qk_rows], sc_g[qk_rows:][ivp_c]], dim=0).unsqueeze(1).contiguous()
                unq["linear_attn.conv1d.weight"] = sc_v; unq_init["linear_attn.conv1d.weight"] = sc_v.clone()
                wspecs["linear_attn.conv1d.weight"] = (f"blk.{idx}.ssm_conv1d.weight", 0, "conv1d_vperm", False)
            else:
                for pname, gname in [
                    ("self_attn.k_proj.weight", f"blk.{idx}.attn_k.weight"),
                    ("self_attn.v_proj.weight", f"blk.{idx}.attn_v.weight"),
                ]:
                    fixed[pname] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).to(torch.bfloat16)
                iq = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.indexer.q_proj.weight").to(torch.bfloat16)
                ik = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.indexer.k_proj.weight").to(torch.bfloat16)
                fixed["self_attn.indexer.index_qk_proj.weight"] = torch.cat([iq, ik], dim=0).contiguous()
                for pname, gname in [
                    ("self_attn.indexer.q_layernorm.weight", f"blk.{idx}.indexer.q_norm.weight"),
                    ("self_attn.indexer.k_layernorm.weight", f"blk.{idx}.indexer.k_norm.weight"),
                ]:
                    fixed[pname] = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                for pname, gname in [
                    ("self_attn.q_norm.weight", f"blk.{idx}.attn_q_norm.weight"),
                    ("self_attn.k_norm.weight", f"blk.{idx}.attn_k_norm.weight"),
                ]:
                    nv = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                    unq[pname] = nv; unq_init[pname] = nv.clone(); wspecs[pname] = (gname, 0, 1.0, False)

            dense_q = {}
            d_specs = (
                [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight", 2),
                 ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight", 1),
                 ("linear_attn.out_proj",    f"blk.{idx}.ssm_out.weight", 3)]
                if is_lin else
                [("self_attn.q_proj", f"blk.{idx}.attn_q.weight", 0),
                 ("self_attn.o_proj", f"blk.{idx}.attn_output.weight", 0)]
            )
            for hf_n, gname, pmode in d_specs:
                raw, fmt, d_off, dm_off = tkrq4v7.read_gguf_quant_v7(args.in_gguf, data_start, tmap, gname, fh=fh)
                d_o, dm_o = tkrq4.extract_fp16_scales_q4(raw, fmt, d_off, dm_off)
                sd = torch.ones_like(d_o)
                sdm = torch.ones_like(dm_o) if dm_o is not None else None
                qm = {
                    "gname": gname, "fmt": fmt, "raw": raw, "d_off": d_off, "dm_off": dm_off,
                    "d_orig": d_o, "dm_orig": dm_o, "s_d": sd, "s_dm": sdm,
                    "m_d": torch.zeros_like(sd, dtype=torch.bfloat16) if not args.eval_only else None,
                    "v_d": torch.zeros_like(sd, dtype=torch.bfloat16) if not args.eval_only else None,
                    "m_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if (sdm is not None and not args.eval_only) else None,
                    "v_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if (sdm is not None and not args.eval_only) else None,
                    "perm_mode": pmode, "has_ls": False,
                }
                if not args.eval_only:
                    ls_st = tkrq4v7._init_ls_state(raw, fmt, args.tune_ls, is_moe=False)
                    if ls_st is not None:
                        qm.update(ls_st); qm["has_ls"] = True; tot_ls_params += ls_st["ls_orig"].numel()
                dense_q[hf_n] = qm

            moe_q = {}
            for key, gname in [
                ("gate", f"blk.{idx}.ffn_gate_exps.weight"),
                ("up",   f"blk.{idx}.ffn_up_exps.weight"),
                ("down", f"blk.{idx}.ffn_down_exps.weight"),
            ]:
                raw, fmt, d_off, dm_off = tkrq4v7.read_gguf_quant_v7(args.in_gguf, data_start, tmap, gname, fh=fh)
                d_o, dm_o = tkrq4.extract_fp16_scales_q4(raw, fmt, d_off, dm_off)
                sd = torch.ones_like(d_o)
                sdm = torch.ones_like(dm_o) if dm_o is not None else None
                qm = {
                    "gname": gname, "fmt": fmt, "raw": raw, "d_off": d_off, "dm_off": dm_off,
                    "d_orig": d_o, "dm_orig": dm_o, "s_d": sd, "s_dm": sdm,
                    "m_d": torch.zeros_like(sd, dtype=torch.bfloat16) if not args.eval_only else None,
                    "v_d": torch.zeros_like(sd, dtype=torch.bfloat16) if not args.eval_only else None,
                    "m_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if (sdm is not None and not args.eval_only) else None,
                    "v_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if (sdm is not None and not args.eval_only) else None,
                    "sd_steps": torch.zeros(raw.shape[0], dtype=torch.int32),
                    "sdm_steps": torch.zeros(raw.shape[0], dtype=torch.int32) if sdm is not None else None,
                    "has_ls": False,
                }
                if not args.eval_only:
                    ls_st = tkrq4v7._init_ls_state(raw, fmt, args.tune_ls, is_moe=True)
                    if ls_st is not None:
                        qm.update(ls_st); qm["has_ls"] = True; tot_ls_params += ls_st["ls_orig"].numel()
                moe_q[key] = qm

            layers_data.append({
                "idx": idx, "lt": lt, "is_lin": is_lin,
                "fixed": fixed, "unq": unq, "unq_init": unq_init,
                "unq_opt": {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in unq.items()},
                "write_specs": wspecs, "dense_q": dense_q, "moe_q": moe_q,
            })
    print(f"[Load v8] {n_layers} Qwen4 layers ready in {time.perf_counter()-t0:.1f}s | Sub-block ls params: {tot_ls_params/1e6:.1f}M!", flush=True)

    if args.vram_resident and not args.eval_only:
        print(f"[Stage 2 VRAM] Moving all {n_layers} layers + optimizer moments + LM heads directly into VRAM...", flush=True)
        W_lm_cpu = W_lm_cpu.to(device)
        if W_lm_bf16_cpu is not None:
            W_lm_bf16_cpu = W_lm_bf16_cpu.to(device)
        for ld in layers_data:
            ld["fixed"] = {k: v.to(device) for k, v in ld["fixed"].items()}
            ld["unq"] = {k: v.to(device) for k, v in ld["unq"].items()}
            ld["unq_init"] = {k: v.to(device) for k, v in ld["unq_init"].items()}
            ld["unq_opt"] = {k: (m.to(device), v.to(device)) for k, (m, v) in ld["unq_opt"].items()}
            for dct in (ld["dense_q"], ld["moe_q"]):
                for qm in dct.values():
                    for fk in ("raw", "d_orig", "dm_orig", "s_d", "s_dm", "m_d", "v_d", "m_dm", "v_dm",
                               "ls_orig", "ls_delta", "m_ls", "v_ls", "sd_steps", "sdm_steps", "ls_steps"):
                        if fk in qm and isinstance(qm[fk], torch.Tensor):
                            qm[fk] = qm[fk].to(device)
        alloc_gib = torch.cuda.memory_allocated(device) / float(1024**3)
        print(f"[Stage 2 VRAM] Model + optimizer resident in VRAM: {alloc_gib:.2f} GiB allocated!", flush=True)

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    fwd_mb, bwd_mb = int(args.fwd_mb), int(args.bwd_mb)
    max_bs = max(fwd_mb, bwd_mb)
    pos_emb, mask_qsa, mask_lin = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, max_bs, 512, device)
    if use_long:
        n_l_long, fwd_mb_long, bwd_mb_long = longctx_batch_plan(sl_long, tl_ids.shape[0])
        pos_emb_long, mask_qsa_long, mask_lin_long = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, fwd_mb_long, sl_long, device)

    def _unpack_3d_moe(qm, requires_grad: bool):
        raw_g = qm["raw"].to(device)
        E, R, n_sb, bb = raw_g.shape
        sd_g = qm["s_d"].to(device)
        sdm_g = qm["s_dm"].to(device) if qm["s_dm"] is not None else None
        is_two = (sdm_g is not None)
        W_flat, Wp, Wn = eng.unpack_scaled_bf16_any(
            qm["fmt"], raw_g.view(E * R, n_sb, bb),
            s_d=sd_g.view(E * R, n_sb), s_dm=(sdm_g.view(E * R, n_sb) if is_two else None),
            want_hf=True, want_components=(requires_grad and is_two),
        )
        ls_inv, n_sub, sub_len = (tkrq4v7.compute_ls_inv_tensor(raw_g, qm["fmt"], device, is_two=is_two, sd_q=sd_g) if (requires_grad and qm["has_ls"]) else (None, 0, 0))
        del raw_g
        W3 = W_flat.view(E, R, n_sb * QK_K)
        if not requires_grad:
            return W3, None, None, None, None, None, None, None, (0, 0)
        Wp3 = Wp.view(E, R, n_sb * QK_K) if (is_two and Wp is not None) else None
        Wn3 = Wn.view(E, R, n_sb * QK_K) if (is_two and Wn is not None) else None
        sd_inv = None
        if not is_two:
            d_o = qm["d_orig"].to(device)
            nz = d_o.abs() > 0.0
            ds = torch.where(nz, d_o, torch.ones_like(d_o))
            sdq = torch.where(nz, (d_o * sd_g).clamp(-65504.0, 65504.0).to(torch.float16).float() / ds, torch.ones_like(sd_g))
            sd_inv = torch.where(sdq.abs() > 1e-12, 1.0 / sdq, torch.zeros_like(sdq))
        sd_p = sd_g.detach().requires_grad_(True)
        sdm_p = sdm_g.detach().requires_grad_(True) if is_two else None
        ls_p = torch.zeros((E, R, n_sb, n_sub), device=device, dtype=torch.float32, requires_grad=True) if ls_inv is not None else None
        return W3, Wp3, Wn3, sd_p, sdm_p, ls_p, sd_inv, ls_inv, (n_sub, sub_len)

    def mount_qwen4_layer(ld, requires_grad: bool):
        with torch.device("meta"):
            blk = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=ld["idx"])
        if blk.ple is not None:
            blk.ple.ple_embedding = ple_mod
        for pname, val in ld["fixed"].items():
            tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device), requires_grad=False))
        act_unq = {}
        for pname, val in ld["unq"].items():
            dt = torch.bfloat16 if (pname == "mlp.shared_expert_gate.weight" and not args.fp32_router) else torch.float32
            p_new = nn.Parameter(val.to(device=device, dtype=dt).detach(), requires_grad=requires_grad)
            tkr.set_param_attr(blk, pname, p_new)
            if requires_grad:
                act_unq[pname] = p_new

        act_sd, act_sdm, act_ls = {}, {}, {}
        for hf_n, qm in ld["dense_q"].items():
            raw_g = qm["raw"].to(device)
            sd_g = qm["s_d"].to(device)
            sdm_g = qm["s_dm"].to(device) if qm["s_dm"] is not None else None
            is_two = (sdm_g is not None)
            with torch.no_grad():
                W_hf, Wp, Wn = eng.unpack_scaled_bf16_any(
                    qm["fmt"], raw_g, s_d=sd_g, s_dm=sdm_g,
                    perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows,
                    want_hf=True, want_components=(requires_grad and is_two),
                )
                ls_inv, n_sub, sub_len = (tkrq4v7.compute_ls_inv_tensor(raw_g, qm["fmt"], device, is_two=is_two, sd_q=sd_g) if (requires_grad and qm["has_ls"]) else (None, 0, 0))
            del raw_g
            if not requires_grad:
                tkr.set_submodule_attr(blk, hf_n, tkr._FixedLinear(W_hf))
            else:
                sd_inv = None
                if not is_two:
                    d_o = qm["d_orig"].to(device)
                    nz = d_o.abs() > 0.0
                    ds = torch.where(nz, d_o, torch.ones_like(d_o))
                    sdq = torch.where(nz, (d_o * sd_g).clamp(-65504.0, 65504.0).to(torch.float16).float() / ds, torch.ones_like(sd_g))
                    sd_inv = torch.where(sdq.abs() > 1e-12, 1.0 / sdq, torch.zeros_like(sdq))
                sd_p = sd_g.detach().requires_grad_(True)
                sdm_p = sdm_g.detach().requires_grad_(True) if is_two else None
                ls_p = torch.zeros(ls_inv.shape, device=device, dtype=torch.float32, requires_grad=True) if ls_inv is not None else None
                tkr.set_submodule_attr(
                    blk, hf_n,
                    tkr6.QuantScaledLinearV6(
                        W_hf, Wp if is_two else None, Wn, sd_p, sdm_p, ls_p,
                        sd_inv, ls_inv, n_sub, sub_len, qm["perm_mode"], v_perm, qk_rows,
                    ),
                )
                act_sd[("dense", hf_n)] = sd_p
                if is_two: act_sdm[("dense", hf_n)] = sdm_p
                if ls_p is not None: act_ls[("dense", hf_n)] = ls_p

        with torch.no_grad():
            Wg, Wgp, Wgn, sd_g, sdm_g, ls_g, inv_g, lsi_g, sub_g = _unpack_3d_moe(ld["moe_q"]["gate"], requires_grad)
            Wu, Wup, Wun, sd_u, sdm_u, ls_u, inv_u, lsi_u, sub_u = _unpack_3d_moe(ld["moe_q"]["up"], requires_grad)
            Wd, Wdp, Wdn, sd_d, sdm_d, ls_d, inv_d, lsi_d, sub_d = _unpack_3d_moe(ld["moe_q"]["down"], requires_grad)
        if not requires_grad:
            blk.mlp.experts = fixed_experts(Wg, Wu, Wd)
        else:
            blk.mlp.experts = train_experts(
                Wg, Wu, Wd, Wgp, Wgn, Wup, Wun, Wdp, Wdn,
                sd_g, sdm_g, ls_g, sd_u, sdm_u, ls_u, sd_d, sdm_d, ls_d,
                inv_g, inv_u, inv_d, lsi_g, lsi_u, lsi_d, sub_g, sub_u, sub_d,
            )
            act_sd[("moe", "gate")] = sd_g; act_sd[("moe", "up")] = sd_u; act_sd[("moe", "down")] = sd_d
            if sdm_g is not None: act_sdm[("moe", "gate")] = sdm_g
            if sdm_u is not None: act_sdm[("moe", "up")] = sdm_u
            if sdm_d is not None: act_sdm[("moe", "down")] = sdm_d
            if ls_g is not None: act_ls[("moe", "gate")] = ls_g
            if ls_u is not None: act_ls[("moe", "up")] = ls_u
            if ls_d is not None: act_ls[("moe", "down")] = ls_d
        if args.fp32_router:
            v86.install_fp32_router(blk)
        return blk, act_unq, act_sd, act_sdm, act_ls

    def compute_head_kl(X_last_gpu, idx_cpu, lp_cpu, backward: bool, h_teacher_cpu=None):
        n_s, sl, _ = X_last_gpu.shape
        W_lm_g = W_lm_cpu if W_lm_cpu.is_cuda else W_lm_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        use_full_v_step = (backward and h_teacher_cpu is not None and W_lm_bf16_cpu is not None)
        W_t_g = (W_lm_bf16_cpu if W_lm_bf16_cpu.is_cuda else W_lm_bf16_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)) if use_full_v_step else None
        hc_head.hc_norm = Qwen4ExpTextRMSNorm(hidden_size * hc_count, group_size=hidden_size, eps=text_cfg.rms_norm_eps).to(device)
        hc_head.hc_norm.weight = nn.Parameter(out_hc_norm.to(device=device, dtype=torch.float32).detach(), requires_grad=backward)
        G_out = torch.empty((n_s, sl, hidden_size * hc_count), device=device, dtype=torch.float32) if backward else None
        g_norm = torch.zeros_like(out_hc_norm, device=device) if backward else None
        tot_kl, tot_t = 0.0, 0
        inv_tot = 1.0 / float(n_s * sl)
        s_step = 4 if sl <= 512 else 1
        for s0 in range(0, n_s, s_step):
            s1 = min(n_s, s0 + s_step)
            xs = X_last_gpu[s0:s1].detach().requires_grad_(backward)
            h_m = hc_head(xs)
            hf = h_m.detach().reshape(-1, hidden_size)
            idx_f = idx_cpu[s0:s1].reshape(-1, 64)
            lp_f = lp_cpu[s0:s1].reshape(-1, lp_cpu.size(-1))
            ht_f = h_teacher_cpu[s0:s1].reshape(-1, hidden_size) if use_full_v_step else None
            gh = torch.empty((hf.shape[0], hidden_size), device=device, dtype=torch.float32) if backward else None
            V_lm = W_lm_g.shape[0]
            with torch.no_grad():
                for c0 in range(0, hf.shape[0], int(args.vocab_chunk)):
                    c1 = min(hf.shape[0], c0 + int(args.vocab_chunk))
                    logits = torch.mm(hf[c0:c1], W_lm_g.T, out_dtype=torch.float32)
                    if use_full_v_step:
                        exp_c = lp_f[c0:c1, 64] if lp_f.size(-1) > 64 else None
                        km, aux = v9.full_vocab_hybrid_kl_tiled_inplace(
                            logits, ht_f[c0:c1], W_t_g, exposure=exp_c, inv_total_tokens=inv_tot,
                            backward=True, rkl_weight=float(args.rkl_weight), tile=256,
                        )
                    else:
                        km, aux = rec85.kl_inplace(
                            logits, idx_f[c0:c1].to(device), lp_f[c0:c1].to(device), inv_total_tokens=inv_tot, backward=backward,
                        )
                    tot_kl += km * (c1 - c0); tot_t += (c1 - c0)
                    if backward:
                        # Tiled IEEE FP32 backprop through 248k vocab (exact zero-sum cancellation, <=256 MB VRAM!)
                        gh_c = torch.zeros((c1 - c0, hidden_size), device=device, dtype=torch.float32)
                        with q4f._projection_precision(device), torch.autocast(device.type, enabled=False):
                            for r0 in range(0, V_lm, 32768):
                                r1 = min(V_lm, r0 + 32768)
                                gh_c.addmm_(aux[:, r0:r1], W_lm_g[r0:r1].float())
                        gh[c0:c1] = gh_c
            if backward:
                ghf = gh
                sc = 1.0 / max(float(ghf.pow(2).mean().sqrt().item()), 1e-12)
                h_m.backward((ghf * sc).view_as(h_m).to(torch.bfloat16))
                G_out[s0:s1].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
                if hc_head.hc_norm.weight.grad is not None:
                    g_norm.add_(hc_head.hc_norm.weight.grad.detach().float(), alpha=1.0 / sc)
                    hc_head.hc_norm.weight.grad = None
        del W_lm_g
        if W_t_g is not None:
            del W_t_g
        return tot_kl / max(1, tot_t), G_out, g_norm

    @torch.no_grad()
    def extract_trunk_hidden_cpu(emb_cpu, ple_cpu):
        """Runs 40 frozen layers on emb_cpu (N, 512, 8192) -> pre-hc_head hidden states on CPU BF16."""
        ple_mod.ple_emb_cpu = ple_cpu
        N_s, sl, D_hc = emb_cpu.shape
        # Once the optimizer is gone the polish set (2 GiB at 256 rows)
        # can cross PCIe once in each direction instead of once per layer.
        X_cur = None
        if fast_stage:
            free = torch.cuda.mem_get_info(device)[0]
            slack = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if free + slack > emb_cpu.numel()*emb_cpu.element_size() + 7*2**30:
                try:
                    X_cur = emb_cpu.to(device, copy=True)
                except torch.cuda.OutOfMemoryError:
                    X_cur = None
        if X_cur is None:
            X_cur = emb_cpu.clone()
        for ld in layers_data:
            blk, _, _, _, _ = mount_qwen4_layer(ld, requires_grad=False)
            for s in range(0, N_s, fwd_mb):
                e = min(N_s, s + fwd_mb)
                if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                dum = torch.zeros((e - s, sl), device=device, dtype=torch.long)
                xg = X_cur[s:e].to(device=device, dtype=torch.bfloat16)
                yg = blk(xg, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum)
                X_cur[s:e].copy_(yg if fast_stage else yg.cpu())
            del blk
        return X_cur.cpu()

    @torch.no_grad()
    def eval_split(emb_cpu, ple_cpu, idx_cpu, lp_cpu):
        sl = emb_cpu.shape[1]
        ple_mod.ple_emb_cpu = ple_cpu
        X_g = emb_cpu.to(device=device, dtype=torch.bfloat16).clone()
        n_s = X_g.shape[0]
        for ld in layers_data:
            blk, _, _, _, _ = mount_qwen4_layer(ld, requires_grad=False)
            for s in range(0, n_s, fwd_mb):
                e = min(n_s, s + fwd_mb)
                if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                dum = torch.zeros((e - s, sl), device=device, dtype=torch.long)
                X_g[s:e].copy_(blk(X_g[s:e], position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum))
            del blk
        kl, _, _ = compute_head_kl(X_g, idx_cpu, lp_cpu, backward=False)
        del X_g
        return kl

    _chat_mask_cache = {}
    def chat_masks(n):
        cached = _chat_mask_cache.get(n)
        if cached is None:
            if len(_chat_mask_cache) >= 2:
                _chat_mask_cache.clear()
            cached = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 1, n, device)
            _chat_mask_cache[n] = cached
        return cached

    @torch.no_grad()
    def prefix_hidden(rows):
        batch = corpus.batch(rows, device=device)
        for ld in layers_data:
            blk = mount_qwen4_layer(ld, False)[0]
            batch.advance(blk, ple_mod, chat_masks, device)
            del blk
        _chat_mask_cache.clear()
        out = batch.gather().cpu()
        del batch
        torch.cuda.empty_cache()
        return out

    last_val_mc = [float("nan")]

    def validation(include_wt=False, capture_cache=None):
        sets = [(val_emb, ple_val, val_idx, val_lp)]
        keys = ["fw"]
        if include_wt:
            sets.append((wt_emb, ple_wt, wt_idx, wt_lp))
            keys.append("wt")
        mc_pos = None
        if use_mc_val:
            mc_pos = len(sets)
            sets.append((vmc_emb, ple_vmc, vmc_idx, vmc_lp))
            keys.append("mc")
        if use_gkd and not causal:
            sets.append((vgkd_emb, ple_vgkd, vgkd_idx, vgkd_lp))
            keys.append("gkd")
        chat_val_batch = corpus.batch(range(n_gkd_dev_start, n_gkd_dev_end), device=device) if causal else None
        if not fast_stage or (len(sets) == 1 and chat_val_batch is None) or min(len(t[0]) for t in sets) < 2:
            scores = []
            for k_s, t in zip(keys, sets):
                if capture_cache is not None:
                    h_s = extract_trunk_hidden_cpu(t[0], t[1])
                    capture_cache[k_s] = h_s
                    with torch.no_grad():
                        scores.append(compute_head_kl(h_s.to(device), t[2], t[3], False)[0])
                else:
                    scores.append(eval_split(*t))
            if chat_val_batch is not None:
                hidden = prefix_hidden(range(n_gkd_dev_start, n_gkd_dev_end))
                if capture_cache is not None:
                    capture_cache["gkd"] = hidden
                with torch.no_grad():
                    scores.append(compute_head_kl(hidden.to(device), vgkd_idx, vgkd_lp, False)[0])
        else:
            # Advance causal chat validation inside the EXACT same 40-layer mount as grouped_eval!
            _on_layer = (lambda _i, blk: chat_val_batch.advance(blk, ple_mod, chat_masks, device)) if chat_val_batch is not None else None
            cap_list = [] if capture_cache is not None else None
            scores = s2.grouped_eval(
                sets, device, layers_data, lambda ld: mount_qwen4_layer(ld, False)[0],
                lambda x, idx, lp: compute_head_kl(x, idx, lp, False)[0], ple_mod, ple_lidx,
                fwd_mb, (pos_emb, mask_qsa, mask_lin), q4b.slice_qwen4_hoisted,
                on_layer=_on_layer, capture_out=cap_list)
            if cap_list is not None:
                for k_s, h_s in zip(keys, cap_list):
                    capture_cache[k_s] = h_s
            if chat_val_batch is not None:
                _chat_mask_cache.clear()
                hidden_g = chat_val_batch.gather(device=device)
                if capture_cache is not None:
                    capture_cache["gkd"] = hidden_g.cpu()
                with torch.no_grad():
                    scores.append(compute_head_kl(hidden_g, vgkd_idx, vgkd_lp, False)[0])
                del hidden_g
        del chat_val_batch
        if mc_pos is not None:
            last_val_mc[0] = scores.pop(mc_pos)
        if not use_gkd:
            scores.append(float("nan"))
        return tuple(scores)

    @torch.no_grad()
    def eval_cached_pre_head(cache_dict, include_wt=False):
        """Part 2 #6: Score current head/out_hc_norm on cached frozen-trunk pre-head validation states."""
        def _need(key, emb, ple_t):
            if key not in cache_dict:
                cache_dict[key] = extract_trunk_hidden_cpu(emb, ple_t)
            return cache_dict[key]
        h_fw = _need("fw", val_emb, ple_val)
        s_fw = compute_head_kl(h_fw.to(device), val_idx, val_lp, False)[0]
        scores = [s_fw]
        if include_wt:
            h_wt = _need("wt", wt_emb, ple_wt)
            scores.append(compute_head_kl(h_wt.to(device), wt_idx, wt_lp, False)[0])
        if use_mc_val:
            h_mc = _need("mc", vmc_emb, ple_vmc)
            last_val_mc[0] = compute_head_kl(h_mc.to(device), vmc_idx, vmc_lp, False)[0]
        if use_gkd:
            if "gkd" not in cache_dict:
                cache_dict["gkd"] = prefix_hidden(range(n_gkd_dev_start, n_gkd_dev_end)) if causal else extract_trunk_hidden_cpu(vgkd_emb, ple_vgkd)
            scores.append(compute_head_kl(cache_dict["gkd"].to(device), vgkd_idx, vgkd_lp, False)[0])
        else:
            scores.append(float("nan"))
        return tuple(scores)

    if holdout is not None:
        base_ho = eval_split(ho_emb, ple_ho, ho_idx, ho_lp)
        print(f"Independent 65-way holdout KL before tuning: {base_ho:.6f}", flush=True)
    base_fw, base_wt, base_gkd = validation(include_wt=True)
    base_mc = last_val_mc[0]
    gkd_str = f" | GKD Val KL = {base_gkd:.6f}" if use_gkd else ""
    mc_str = f" | Disjoint MC Val KL = {base_mc:.6f}" if use_mc_val else ""
    print(f"\n[Eval {os.path.basename(args.in_gguf)}] FineWeb Val KL = {base_fw:.6f}{gkd_str}{mc_str} | WikiText-2 KL = {base_wt:.6f}", flush=True)
    if args.eval_only:
        return

    def take_snap(fp32_ls: bool = False):
        return {
            "out_hc_norm": out_hc_norm.detach().cpu().clone(),
            "layers": [
                (
                    {k: v.detach().cpu().clone() for k, v in ld["unq"].items()},
                    {k: (q["s_d"].detach().cpu().clone(), q["s_dm"].detach().cpu().clone() if q["s_dm"] is not None else None,
                         (q["ls_delta"].detach().float().cpu().clone() if fp32_ls else q["ls_delta"].detach().cpu().clone()) if q["has_ls"] else None) for k, q in ld["dense_q"].items()},
                    {k: (q["s_d"].detach().cpu().clone(), q["s_dm"].detach().cpu().clone() if q["s_dm"] is not None else None,
                         (q["ls_delta"].detach().float().cpu().clone() if fp32_ls else q["ls_delta"].detach().cpu().clone()) if q["has_ls"] else None) for k, q in ld["moe_q"].items()},
                )
                for ld in layers_data
            ],
        }

    def restore_snap(sn):
        out_hc_norm.copy_(sn["out_hc_norm"].to(out_hc_norm.device))
        for ld, (us, ds, ms) in zip(layers_data, sn["layers"]):
            for k, v in us.items(): ld["unq"][k].copy_(v.to(ld["unq"][k].device))
            for dct, s_dct in ((ld["dense_q"], ds), (ld["moe_q"], ms)):
                for k, (a, b, lsd) in s_dct.items():
                    qm = dct[k]
                    qm["s_d"].copy_(a.to(qm["s_d"].device))
                    if b is not None: qm["s_dm"].copy_(b.to(qm["s_dm"].device))
                    if lsd is not None and qm["has_ls"]:
                        qm.pop("_ls_packet", None)
                        qm["ls_delta"].copy_(lsd.to(qm["ls_delta"].device))
                        _, _, _, _, lmin, lmax = v6sub.SUBBLOCK_LS_SPEC[qm["fmt"]]
                        # F23 Fix: compute packed ls_q from stored FP16 qm["ls_delta"] so coordinator & worker are 100% bit-exact!
                        ls_q = (qm["ls_orig"].float() + qm["ls_delta"].float()).round().clamp(lmin, lmax).to(torch.int32)
                        n_sb, bb = qm["raw"].shape[-2], qm["raw"].shape[-1]
                        v6sub.write_subblock_ls(qm["raw"].view(-1, n_sb, bb), qm["fmt"], ls_q.to(qm["raw"].device).view(-1, n_sb, ls_q.shape[-1]), inplace=True)

    def metrics(fw_kl, chat_kl):
        return (fw_kl, chat_kl) if use_gkd else (fw_kl,)

    champions = selection.Champions(args.out_gguf, metrics(base_fw, base_gkd))
    champions.consider("base", champions.baseline, take_snap)
    if args.resume_snap:
        print(f"[Resume] Restoring saved Stage 2 snapshot: {args.resume_snap}", flush=True)
        sn_res = torch.load(args.resume_snap, map_location="cpu", weights_only=True)
        restore_snap(sn_res)
        rf, rg = validation()
        print(f"[Resume] Restored metrics: val_FW={rf:.6f} val_GKD={rg:.6f}" + (f" val_MC={last_val_mc[0]:.6f}" if use_mc_val else ""), flush=True)
        champions.consider("ema", metrics(rf, rg), lambda: sn_res)
        del sn_res
    if fast_opt and args.steps > 0:
        moment_cap = 4.00 if args.gkd_per_batch <= 1 else 3.50
        moment_budget = min(args.moment_vram_gib, moment_cap) if causal else args.moment_vram_gib
        resident = s2.keep_moments(layers_data, device, moment_budget)
        print(f"[Stage 2] GPU-resident optimizer moments {resident / 2**30:.2f} GiB", flush=True)
    ema_snap = None
    n_loc_tr = args.batch_seqs
    if causal and args.steps > 0 and not 0 <= args.gkd_per_batch < n_loc_tr:
        raise ValueError("Keep at least one ordinary row alongside intact prefixes")

    mixed_steps = args.steps - (args.steps // args.longctx_every if use_long else 0)
    chat_plan, chat_cap = (prefix.training_plan(gkd, args.gkd_per_batch, mixed_steps, start_row=n_gkd_dev_end)
                           if (causal and args.steps > 0) else ([], 0))
    gc.collect()
    import psutil as _psu
    print(f"[Stage 2] Host RAM available before prefix bank: {_psu.virtual_memory().available / 2**30:.2f} GiB", flush=True)
    if args.steps > 0:
        if args.vram_resident:
            # 100% VRAM-resident shared checkpoint bank (reuses same buffer for 512-ctx & 4096-ctx -> saves 5 GiB VRAM!)
            extra_rows = (chat_cap + 511) // 512 if chat_cap else 0
            storage_rows = max(n_loc_tr, (n_loc_tr - args.gkd_per_batch) + extra_rows)
            width_hc = hidden_size * hc_count
            cap_tok = max(storage_rows * 512, (n_l_long * sl_long) if use_long else 0)
            vram_bank = [torch.empty((cap_tok, width_hc), device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
            X_ckpts = [b[:storage_rows * 512].view(storage_rows, 512, width_hc) for b in vram_bank]
            X_ckpts_long = [b[:n_l_long * sl_long].view(n_l_long, sl_long, width_hc) for b in vram_bank] if use_long else None
            del vram_bank
            print(f"[Stage 2 VRAM] Allocated shared {n_layers}x({cap_tok} tok) X_ckpts bank directly in VRAM ({torch.cuda.memory_allocated(device)/2**30:.2f} GiB total)!", flush=True)
        else:
            storage_rows = prefix.storage_plan(n_loc_tr, args.gkd_per_batch, chat_cap, n_layers, hidden_size*hc_count)
            if fast_stage:
                X_ckpts, X_ckpts_long = s2.checkpoints(n_layers, hidden_size*hc_count, storage_rows,
                                                      n_l_long if use_long else 0, sl_long if use_long else 0)
            else:
                X_ckpts = [torch.empty((storage_rows, 512, hidden_size * hc_count), dtype=torch.bfloat16) for _ in range(n_layers)]
                X_ckpts_long = [torch.empty((n_l_long, sl_long, hidden_size * hc_count), dtype=torch.bfloat16) for _ in range(n_layers)] if use_long else None
    else:
        X_ckpts, X_ckpts_long = None, None

    chat_bank = ([buf[n_loc_tr-args.gkd_per_batch:].view(-1, hidden_size*hc_count) for buf in X_ckpts]
                 if chat_cap else None)
    chat_steps = iter(chat_plan)
    shuffle = torch.Generator().manual_seed(8301)
    rng = torch.Generator().manual_seed(2028)
    perm_fw = torch.randperm(tr_emb.shape[0], generator=rng); cur_fw = 0
    if use_gkd:
        perm_gkd = torch.randperm(tgkd_idx.shape[0], generator=rng); cur_gkd = 0
    if use_mc:
        perm_m = torch.randperm(tm_emb.shape[0], generator=rng); cur_m = 0
        perm_c = torch.randperm(tc_emb.shape[0], generator=rng); cur_c = 0
    if use_long:
        perm_l = torch.randperm(tl_emb.shape[0], generator=rng); cur_l = 0

    train_start = time.perf_counter()
    elapsed = dict(forward=0., backward=0., sync=0., validation=0.)
    print(f"[Stage 2] Startup + baseline {train_start-t_all0:.1f}s | "
          f"MoE={'fast' if fast_experts else 'reference'} | optimizer={'fast' if fast_opt else 'reference'}", flush=True)
    for step in range(1, args.steps + 1):
        ts0 = time.perf_counter()
        is_long_step = (use_long and (step % args.longctx_every == 0))
        lr_m = tkr.get_lr_mult(step, args.steps, warmup=2, min_ratio=0.15)
        if is_long_step and n_l_long < 4:
            # Dampen 2-document 4096-ctx steps (0.50x LR) to eliminate high-variance longctx val spikes
            lr_m *= 0.50
        lr_sc, lr_ls, lr_nm, lr_sm = args.lr_scale * lr_m, args.lr_ls * lr_m, args.lr_norm * lr_m, args.lr_ssm * lr_m

        chat_batch = None
        if is_long_step:
            n_l = n_l_long
            if cur_l + n_l > tl_emb.shape[0]:
                perm_l = torch.randperm(tl_emb.shape[0], generator=rng); cur_l = 0
            bi_l = perm_l[cur_l:cur_l + n_l]; cur_l += n_l
            ple_mod.ple_emb_cpu = ple_tl[bi_l]
            X_g = tl_emb[bi_l].to(device=device, dtype=torch.bfloat16)
            X_g = s2.expand_streams(X_g, hc_count) if fast_stage else X_g.clone()
            b_idx_loc, b_lp_loc = tl_idx[bi_l], tl_lp[bi_l]
            b_h_loc = tl_h[bi_l] if use_full_vocab else None
            sl_step, n_loc_step = sl_long, n_l
            f_mb_s, b_mb_s = fwd_mb_long, bwd_mb_long
            pe_s, mq_s, ml_s, max_s = pos_emb_long, mask_qsa_long, mask_lin_long, fwd_mb_long
            ckpts_s = X_ckpts_long
        else:
            n_g = args.gkd_per_batch if use_gkd else 0
            n_m_b = args.math_per_batch if use_mc else 0
            n_c_b = args.code_per_batch if use_mc else 0
            n_f = args.batch_seqs - n_g - n_m_b - n_c_b
            assert n_f >= 1
            if cur_fw + n_f > tr_emb.shape[0]:
                perm_fw = torch.randperm(tr_emb.shape[0], generator=rng); cur_fw = 0
            bi_f = perm_fw[cur_fw:cur_fw + n_f]; cur_fw += n_f
            p_list, x_list, i_list, l_list = [ple_tr[bi_f]], [tr_emb[bi_f]], [tr_idx[bi_f]], [tr_lp[bi_f]]
            h_list = [tr_h[bi_f]] if use_full_vocab else None
            if n_m_b > 0:
                if cur_m + n_m_b > tm_emb.shape[0]:
                    perm_m = torch.randperm(tm_emb.shape[0], generator=rng); cur_m = 0
                bi_m = perm_m[cur_m:cur_m + n_m_b]; cur_m += n_m_b
                p_list.append(ple_tm[bi_m]); x_list.append(tm_emb[bi_m]); i_list.append(tm_idx[bi_m]); l_list.append(tm_lp[bi_m])
                if use_full_vocab: h_list.append(tm_h[bi_m])
            if n_c_b > 0:
                if cur_c + n_c_b > tc_emb.shape[0]:
                    perm_c = torch.randperm(tc_emb.shape[0], generator=rng); cur_c = 0
                bi_c = perm_c[cur_c:cur_c + n_c_b]; cur_c += n_c_b
                p_list.append(ple_tc[bi_c]); x_list.append(tc_emb[bi_c]); i_list.append(tc_idx[bi_c]); l_list.append(tc_lp[bi_c])
                if use_full_vocab: h_list.append(tc_h[bi_c])
            if n_g > 0:
                if cur_gkd + n_g > tgkd_idx.shape[0]:
                    perm_gkd = torch.randperm(tgkd_idx.shape[0], generator=rng); cur_gkd = 0
                # Advance the old RNG schedule too, so ordinary domains keep
                # exactly the same permutations when comparing the chat fix.
                bi_g = next(chat_steps) if causal else perm_gkd[cur_gkd:cur_gkd + n_g]
                cur_gkd += n_g
                if not causal:
                    p_list.append(ple_tgkd[bi_g])
                    x_list.append(tgkd_emb[bi_g])
                i_list.append(tgkd_idx[bi_g])
                l_list.append(tgkd_lp[bi_g])
                if use_full_vocab: h_list.append(tgkd_h[bi_g])

            ple_batch = torch.cat(p_list, dim=0)
            X_batch_cpu = torch.cat(x_list, dim=0)
            b_idx = torch.cat(i_list, dim=0)
            b_lp = rec85.cat_lp(l_list)
            b_h = torch.cat(h_list, dim=0) if use_full_vocab else None

            if len(b_idx) != args.batch_seqs:
                raise ValueError("Requested more sequences than available in a training domain")
            n_plain = n_loc_tr
            if causal and n_g:
                # Shuffle every supervision field together. Chat never crosses the
                # worker boundary as a detached suffix or resets the PLE state.
                order = torch.randperm(len(b_idx), generator=shuffle)
                tags = torch.full((len(b_idx),), -1, dtype=torch.long)
                tags[-n_g:] = bi_g + n_gkd_dev_end
                place, chat_rows = prefix.local_order(tags[order], n_loc_tr)
                order = order[place]
                ordinary = order[order < len(ple_batch)]
                ple_batch, X_batch_cpu = ple_batch[ordinary], X_batch_cpu[ordinary]
                b_idx, b_lp = b_idx[order], b_lp[order]
                if b_h is not None:
                    b_h = b_h[order]
                n_plain -= n_g
                chat_batch = corpus.batch(chat_rows, device=device)
            else:
                if b_h is not None:
                    ple_batch, X_batch_cpu, b_idx, b_lp, b_h = permute_training_batch(
                        (ple_batch, X_batch_cpu, b_idx, b_lp, b_h), shuffle)
                else:
                    ple_batch, X_batch_cpu, b_idx, b_lp = permute_training_batch(
                        (ple_batch, X_batch_cpu, b_idx, b_lp), shuffle)
            if fast_stage:
                X_batch_cpu = s2.expand_streams(X_batch_cpu, hc_count)
            ple_mod.ple_emb_cpu = ple_batch[:n_plain]
            X_g = X_batch_cpu[:n_plain].to(device=device, dtype=torch.bfloat16).clone()
            b_idx_loc, b_lp_loc = b_idx[:n_loc_tr], b_lp[:n_loc_tr]
            b_h_loc = b_h[:n_loc_tr] if b_h is not None else None
            sl_step, n_loc_step = 512, n_plain
            f_mb_s, b_mb_s = fwd_mb, bwd_mb
            pe_s, mq_s, ml_s, max_s = pos_emb, mask_qsa, mask_lin, max_bs
            ckpts_s = X_ckpts

        with torch.no_grad():
            for ld in layers_data:
                ckpts_s[ld["idx"]][:n_loc_step].copy_(X_g if fast_stage else X_g.cpu())
                blk, _, _, _, _ = mount_qwen4_layer(ld, requires_grad=False)
                for s in range(0, n_loc_step, f_mb_s):
                    e = min(n_loc_step, s + f_mb_s)
                    if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                    pe, mq, ml = q4b.slice_qwen4_hoisted(pe_s, mq_s, ml_s, e - s, max_s)
                    dum = torch.zeros((e - s, sl_step), device=device, dtype=torch.long)
                    X_g[s:e].copy_(blk(X_g[s:e], position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum))
                if chat_batch is not None:
                    chat_batch.advance(blk, ple_mod, chat_masks, device, chat_bank[ld["idx"]])
                del blk
            if chat_batch is not None:
                X_g = torch.cat((X_g, chat_batch.gather(device=device)), dim=0)

        tr_kl, G_g, g_on = compute_head_kl(X_g, b_idx_loc, b_lp_loc, backward=True, h_teacher_cpu=b_h_loc)
        del X_g
        if chat_batch is not None:
            chat_batch.seed(G_g[n_loc_step:])
            chat_batch.x.clear()
            G_g = G_g[:n_loc_step]
        clip_on = min(1.0, 1.0 / (float(g_on.norm().item()) + 1e-12))
        tkr.adamw_anchored_step_gpu(out_hc_norm, g_on.mul_(clip_on), out_hc_m, out_hc_v, step, lr_nm, anchor_wd=0.02, anchor_target_cpu=out_hc_norm_init, rms_eps_ratio=0.25)

        head_end = time.perf_counter()
        elapsed["forward"] += head_end-ts0
        tot_flips = 0
        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]

            blk, act_unq, act_sd, act_sdm, act_ls = mount_qwen4_layer(ld, requires_grad=True)
            def backward_inputs():
                for s in range(0, n_loc_step, b_mb_s):
                    e = min(n_loc_step, s + b_mb_s)
                    yield None, (s, e), ckpts_s[idx][s:e], G_g[s:e]
                if chat_batch is not None:
                    for src, saved in chat_batch.slices(chat_bank[idx]):
                        yield src, None, saved, chat_batch.grad[src]

            for part, (src, span, saved, grad_buf) in enumerate(backward_inputs()):
                xs = saved.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                if src is None:
                    s, e = span
                    if idx == ple_lidx:
                        ple_mod.active_slice = (s, e)
                    pe, mq, ml = q4b.slice_qwen4_hoisted(pe_s, mq_s, ml_s, e - s, max_s)
                    dum = torch.zeros((e - s, sl_step), device=device, dtype=torch.long)
                    out = blk(xs, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum)
                else:
                    out = chat_batch.apply(blk, xs, src, ple_mod, chat_masks, device)
                gs = grad_buf if grad_buf.device == device else grad_buf.to(device)
                sc = 1.0 / max(float(gs.pow(2).mean().sqrt().item()), 1e-12)
                out.backward((gs * sc).to(torch.bfloat16))
                grad_buf.copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
                inv_sc = 1.0 / sc
                if part == 0:
                    acc_u = {k: p.grad.detach().float() * inv_sc for k, p in act_unq.items() if p.grad is not None}
                    acc_sd = {k: t.grad.detach().float() * inv_sc for k, t in act_sd.items() if t.grad is not None}
                    acc_sdm = {k: t.grad.detach().float() * inv_sc for k, t in act_sdm.items() if t.grad is not None}
                    acc_ls = {k: t.grad.detach().float() * inv_sc for k, t in act_ls.items() if t.grad is not None}
                else:
                    for dct_a, dct_g in ((act_unq, acc_u), (act_sd, acc_sd), (act_sdm, acc_sdm), (act_ls, acc_ls)):
                        for k, t in dct_a.items():
                            if t.grad is not None: dct_g[k].add_(t.grad.detach().float(), alpha=inv_sc)
                for dct_a in (act_unq, act_sd, act_sdm, act_ls):
                    for t in dct_a.values(): t.grad = None
                del xs, out, gs, grad_buf, saved

            unq_sq = [g.square().sum() for g in acc_u.values()]
            sc_sq = [g.square().sum() for family in (acc_sd, acc_sdm) for g in family.values()]
            ls_sq = [g.square().sum() for g in acc_ls.values()] if args.tune_ls else []
            sq_unq = torch.stack(unq_sq).sum() if unq_sq else torch.zeros((), device=device)
            sq_sc = torch.stack(sc_sq).sum() if sc_sq else torch.zeros((), device=device)
            sq_ls = torch.stack(ls_sq).sum() if ls_sq else torch.zeros((), device=device)
            sq_vals = torch.stack((sq_unq, sq_sc, sq_ls)).tolist()
            clip_unq = min(1.0, 1.0 / (math.sqrt(max(sq_vals[0], 1e-24)) + 1e-12))
            clip_sc = min(1.0, 1.0 / (math.sqrt(max(sq_vals[1], 1e-24)) + 1e-12))
            clip_ls = min(1.0, 1.0 / (math.sqrt(max(sq_vals[2], 1e-24)) + 1e-12))
            for k, g in acc_u.items():
                mc_u, vc_u = ld["unq_opt"][k]
                if "dt_bias" in k or "A_log" in k:
                    lr_u, wd_u = lr_sm, 0.08
                elif "shared_expert_gate" in k:
                    lr_u, wd_u = args.lr_shexp_gate * lr_m, 0.05
                elif "conv1d" in k:
                    lr_u, wd_u = 8.0e-5 * lr_m, 0.02
                else:
                    lr_u, wd_u = lr_nm, 0.02
                tkr.adamw_anchored_step_gpu(ld["unq"][k], g.mul_(clip_unq), mc_u, vc_u, step, lr_u, anchor_wd=wd_u, anchor_target_cpu=ld["unq_init"][k], rms_eps_ratio=0.25)
            for (kind, k), g in acc_sd.items():
                if kind == "dense":
                    qm = ld["dense_q"][k]
                    tkr.adamw_anchored_step_gpu(qm["s_d"], g.mul_(clip_sc), qm["m_d"], qm["v_d"], step, lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.30, clamp_range=(0.50, 1.50))
                else:
                    qm = ld["moe_q"][k]
                    optim.masked_moe_adamw_step(qm["s_d"], g.mul_(clip_sc), qm["m_d"], qm["v_d"], qm["sd_steps"], lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.25, clamp_range=(0.50, 1.50))
            for (kind, k), g in acc_sdm.items():
                if kind == "dense":
                    qm = ld["dense_q"][k]
                    tkr.adamw_anchored_step_gpu(qm["s_dm"], g.mul_(clip_sc), qm["m_dm"], qm["v_dm"], step, lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.30, clamp_range=(0.50, 1.50))
                else:
                    qm = ld["moe_q"][k]
                    optim.masked_moe_adamw_step(qm["s_dm"], g.mul_(clip_sc), qm["m_dm"], qm["v_dm"], qm["sdm_steps"], lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.25, clamp_range=(0.50, 1.50))
            if args.tune_ls:
                for (kind, k), g in acc_ls.items():
                    qm = ld["dense_q"][k] if kind == "dense" else ld["moe_q"][k]
                    extra = {"remote": False} if fast_opt else {}
                    tot_flips += optim.ls_ste_step_and_write_v7(
                        qm, g.mul_(clip_ls), step, lr_ls, args.max_ls_shift, is_moe=(kind == "moe"), **extra)
            del blk, act_unq, act_sd, act_sdm, act_ls, acc_u, acc_sd, acc_sdm, acc_ls

        backward_end = time.perf_counter()
        elapsed["backward"] += backward_end-head_end
        del G_g, chat_batch
        if causal:
            _chat_mask_cache.clear()
        torch.cuda.empty_cache()

        if args.ema_decay > 0.0:
            ema_start_step = max(1, int(round(args.steps * args.ema_start_frac)))
            if fast_stage and step < ema_start_step:
                pass  # Earlier snapshots would be overwritten before their first read.
            elif step <= ema_start_step or ema_snap is None:
                ema_snap = take_snap(fp32_ls=True)
            else:
                de, ae = args.ema_decay, 1.0 - args.ema_decay
                ema_snap["out_hc_norm"].mul_(de).add_(out_hc_norm.detach().cpu(), alpha=ae)
                for ld, (ue, dse, mse) in zip(layers_data, ema_snap["layers"]):
                    for k, v in ld["unq"].items(): ue[k].mul_(de).add_(v.detach().cpu(), alpha=ae)
                    for dct, e_dct in ((ld["dense_q"], dse), (ld["moe_q"], mse)):
                        for k, q in dct.items():
                            e_dct[k][0].mul_(de).add_(q["s_d"].detach().cpu(), alpha=ae)
                            if e_dct[k][1] is not None: e_dct[k][1].mul_(de).add_(q["s_dm"].detach().cpu(), alpha=ae)
                            if e_dct[k][2] is not None: e_dct[k][2].mul_(de).add_(q["ls_delta"].detach().float().cpu(), alpha=ae)

        val_start = time.perf_counter()
        val_msg = ""
        if step % args.eval_every == 0 or step == args.steps:
            vf, vg = validation()
            chosen = champions.consider(f"step{step}", metrics(vf, vg), take_snap)
            torch.cuda.empty_cache()
            tag = " *BEST*" if chosen else ""
            mc_v = f" val_MC={last_val_mc[0]:.6f}" if use_mc_val else ""
            val_msg = f" | val_FW={vf:.6f}" + (f" val_GKD={vg:.6f}" if use_gkd else "") + mc_v + tag
        elapsed["validation"] += time.perf_counter()-val_start
        flp_msg = f" | ls_flips={tot_flips:,}" if args.tune_ls else ""
        mode_tag = f"[{sl_long}-ctx]" if is_long_step else "[512-mix ]"
        print(f"Step {step:2d}/{args.steps} {mode_tag} | tr_KL={tr_kl:.6f}{val_msg}{flp_msg} | {time.perf_counter()-ts0:.1f}s", flush=True)

    train_end = time.perf_counter()
    print(f"[Stage 2] {args.steps} steps {train_end-train_start:.1f}s | host wall times in seconds "
          + ", ".join(f"{key}={val:.1f}" for key,val in elapsed.items()), flush=True)
    # Free training checkpoint buffers before EMA / LM-Head polish
    if args.steps > 0:
        del ckpts_s
    if fast_stage:
        s2.release_optimizer(layers_data)
    del X_ckpts, chat_bank
    if X_ckpts_long is not None:
        del X_ckpts_long
    gc.collect()

    if ema_snap is not None:
        restore_snap(ema_snap)
        ev, eg = validation()
        print(f"[Scale Soup EMA] val_FW={ev:.6f} val_GKD={eg:.6f}", flush=True)
        champions.consider("ema", metrics(ev, eg), lambda: ema_snap)

    del ema_snap
    restore_snap(champions.load())
    pre_head_cache = {}
    local_pre_head_metrics = champions.chosen()

    # V9 Phase 3b: Gated 2-Fold Consensus Discrete Code (`q`) Refinement on Trunk Layers
    if args.v9_trunk_codes:
        t_c0 = time.perf_counter()
        print(f"\n[V9 Phase 3b] Running 2-fold consensus discrete code refinement (flips/sb={args.v9_code_flips}, moe_down={args.v9_moe_down_codes})...", flush=True)
        pre_code_metrics = local_pre_head_metrics
        pre_code_raws = [
            ({k: qm["raw"].detach().cpu().clone() for k, qm in ld["dense_q"].items()},
             ld["moe_q"]["down"]["raw"].detach().cpu().clone() if args.v9_moe_down_codes else None)
            for ld in layers_data
        ]
        # Two disjoint 16-seq folds drawn from FineWeb + Math/Code (32 seqs = 16,384 tok for low-variance consensus!)
        def _build_fold_batch(fold_i: int):
            fw_sl = slice(fold_i * 8, fold_i * 8 + 8) if use_mc else slice(fold_i * 16, fold_i * 16 + 16)
            embs = [s2.expand_streams(tr_emb[fw_sl], hc_count) if fast_stage else tr_emb[fw_sl]]
            ples = [ple_tr[fw_sl]]
            idxs = [tr_idx[fw_sl]]
            lps = [tr_lp[fw_sl]]
            hs = [tr_h[fw_sl]] if use_full_vocab else None
            if use_mc:
                mc_sl = slice(fold_i * 4, fold_i * 4 + 4)
                embs.extend([s2.expand_streams(tm_emb[mc_sl], hc_count) if fast_stage else tm_emb[mc_sl],
                             s2.expand_streams(tc_emb[mc_sl], hc_count) if fast_stage else tc_emb[mc_sl]])
                ples.extend([ple_tm[mc_sl], ple_tc[mc_sl]])
                idxs.extend([tm_idx[mc_sl], tc_idx[mc_sl]])
                lps.extend([tm_lp[mc_sl], tc_lp[mc_sl]])
                if use_full_vocab:
                    hs.extend([tm_h[mc_sl], tc_h[mc_sl]])
            return (torch.cat(embs, 0), torch.cat(ples, 0), torch.cat(idxs, 0),
                    rec85.cat_lp(lps), torch.cat(hs, 0) if use_full_vocab else None)

        fold_data = [_build_fold_batch(0), _build_fold_batch(1)]
        fold_ckpts = [[None] * n_layers, [None] * n_layers]
        fold_G = [None, None]
        for fi, (f_emb, f_ple, f_idx, f_lp, f_h) in enumerate(fold_data):
            with torch.no_grad():
                ple_mod.ple_emb_cpu = f_ple
                Xg = f_emb.to(device=device, dtype=torch.bfloat16).clone()
                for ld in layers_data:
                    fold_ckpts[fi][ld["idx"]] = Xg.cpu()
                    blk = mount_qwen4_layer(ld, requires_grad=False)[0]
                    for s in range(0, len(Xg), fwd_mb):
                        e = min(len(Xg), s + fwd_mb)
                        if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                        pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                        dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                        Xg[s:e].copy_(blk(Xg[s:e], position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum))
                    del blk
            _, g_head_f, _ = compute_head_kl(Xg, f_idx, f_lp, backward=True, h_teacher_cpu=f_h)
            fold_G[fi] = g_head_f.cpu()
            del Xg, g_head_f
        tot_code_flips = 0
        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]
            # Mount dense linear weights with requires_grad=True directly to get exact gW per fold!
            with torch.device("meta"):
                blk = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=idx)
            if blk.ple is not None:
                blk.ple.ple_embedding = ple_mod
            for pname, val in ld["fixed"].items():
                tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device), requires_grad=False))
            for pname, val in ld["unq"].items():
                dt = torch.bfloat16 if pname == "mlp.shared_expert_gate.weight" else torch.float32
                tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device, dtype=dt), requires_grad=False))
            dense_params = {}
            for hf_n, qm in ld["dense_q"].items():
                with torch.no_grad():
                    W_hf, _, _ = eng.unpack_scaled_bf16_any(
                        qm["fmt"], qm["raw"].to(device), s_d=qm["s_d"].to(device),
                        s_dm=(qm["s_dm"].to(device) if qm["s_dm"] is not None else None),
                        perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows, want_hf=True,
                    )
                p_w = nn.Parameter(W_hf.detach(), requires_grad=(qm["fmt"] in v9codes.SCALAR_CODE_FORMATS))
                lin_m = nn.Linear(W_hf.shape[1], W_hf.shape[0], bias=False)
                lin_m.weight = p_w
                tkr.set_submodule_attr(blk, hf_n, lin_m)
                if p_w.requires_grad:
                    dense_params[hf_n] = (p_w, qm)
            with torch.no_grad():
                Wg = _unpack_3d_moe(ld["moe_q"]["gate"], False)[0]
                Wu = _unpack_3d_moe(ld["moe_q"]["up"], False)[0]
                Wd = _unpack_3d_moe(ld["moe_q"]["down"], False)[0]
            want_moe_dn = (args.v9_moe_down_codes and ld["moe_q"]["down"]["fmt"] in v9codes.IQ_SIGN_FORMATS)
            if want_moe_dn:
                Wd_p = nn.Parameter(Wd.detach(), requires_grad=True)

                class _FastDiffMoEDownFn(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x, ids, w, wg, wu, wd):
                        out, ctx.counts, saved = s2._forward(x, ids, w, wg, wu, wd)
                        ctx.save_for_backward(*saved, wg, wu, wd)
                        ctx.route_shape = w.shape
                        return out

                    @staticmethod
                    def backward(ctx, grad_out):
                        order, tok, sw, by_token, xe, gate, up, silu, act, y, wg, wu, wd = ctx.saved_tensors
                        counts = ctx.counts
                        go = grad_out.bfloat16().index_select(0, tok)
                        route = torch.empty_like(sw)
                        route[order] = (go * y).sum(-1)
                        gy = (go.float() * sw.float()[:, None]).bfloat16()
                        gWd = torch.zeros(wd.shape, device=wd.device, dtype=torch.float32)
                        for ei, (n, dy_e, act_e) in enumerate(zip(counts, gy.split(counts), act.split(counts))):
                            if n:
                                torch.mm(dy_e.T, act_e, out_dtype=torch.float32, out=gWd[ei])
                        ga = s2._mm_routes(gy, wd, counts, False)
                        gu = ga * silu
                        gg = torch.ops.aten.silu_backward(ga * up, gate)
                        gx = s2._mm_routes(gg, wg, counts, False)
                        gx.add_(s2._mm_routes(gu, wu, counts, False))
                        return s2._ordered_sum(gx, by_token), None, route.view(ctx.route_shape), None, None, gWd

                class _FastDiffMoEDown(nn.Module):
                    def __init__(self, wg, wu, wd):
                        super().__init__(); self.wg, self.wu, self.wd = wg, wu, wd
                    def forward(self, x, ids, w):
                        return _FastDiffMoEDownFn.apply(x, ids, w, self.wg, self.wu, self.wd)

                blk.mlp.experts = _FastDiffMoEDown(Wg, Wu, Wd_p)
            else:
                blk.mlp.experts = fixed_experts(Wg, Wu, Wd)
                Wd_p = None
            if args.fp32_router:
                v86.install_fp32_router(blk)

            fold_g_dense = [{}, {}]
            fold_g_moe = [None, None]
            for fi in range(2):
                ple_mod.ple_emb_cpu = fold_data[fi][1]
                n_f_s = len(fold_ckpts[fi][idx])
                for s in range(0, n_f_s, bwd_mb):
                    e = min(n_f_s, s + bwd_mb)
                    if idx == ple_lidx: ple_mod.active_slice = (s, e)
                    xs = fold_ckpts[fi][idx][s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                    pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                    dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                    out = blk(xs, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum)
                    gs = fold_G[fi][s:e].to(device)
                    sc = 1.0 / max(float(gs.pow(2).mean().sqrt().item()), 1e-12)
                    out.backward((gs * sc).to(torch.bfloat16))
                    fold_G[fi][s:e].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
                    inv_sc = 1.0 / sc
                    for hf_n, (pw, _) in dense_params.items():
                        if pw.grad is not None:
                            g_add = pw.grad.detach().float() * inv_sc
                            fold_g_dense[fi][hf_n] = g_add if hf_n not in fold_g_dense[fi] else (fold_g_dense[fi][hf_n] + g_add)
                            pw.grad = None
                    if Wd_p is not None and Wd_p.grad is not None:
                        g_add = Wd_p.grad.detach().float() * inv_sc
                        fold_g_moe[fi] = g_add if fold_g_moe[fi] is None else (fold_g_moe[fi] + g_add)
                        Wd_p.grad = None
                    del xs, out, gs
                fold_ckpts[fi][idx] = None

            # Apply 2-fold consensus proximal discrete code flips in physical GGUF order
            for hf_n, (_, qm) in dense_params.items():
                if hf_n not in fold_g_dense[0] or hf_n not in fold_g_dense[1]:
                    continue
                ga, gb = fold_g_dense[0][hf_n], fold_g_dense[1][hf_n]
                pm = qm["perm_mode"]
                if pm == 1:
                    ga, gb = ga[v_perm].contiguous(), gb[v_perm].contiguous()
                elif pm == 2:
                    ga = torch.cat([ga[:qk_rows], ga[qk_rows:][v_perm]], dim=0).contiguous()
                    gb = torch.cat([gb[:qk_rows], gb[qk_rows:][v_perm]], dim=0).contiguous()
                elif pm == 3:
                    ga, gb = ga[:, v_perm].contiguous(), gb[:, v_perm].contiguous()
                raw_new, nf = v9codes.apply_consensus_code_flips(
                    qm["fmt"], qm["raw"].to(device), None, ga, gb, s_d=qm["s_d"].to(device),
                    max_flips_per_sb=args.v9_code_flips,
                )
                if nf > 0:
                    qm["raw"].copy_(raw_new.cpu())
                    tot_code_flips += nf
            if Wd_p is not None and fold_g_moe[0] is not None and fold_g_moe[1] is not None:
                qm_d = ld["moe_q"]["down"]
                grid_d = eng.d_grid3s_u32 if qm_d["fmt"] == "IQ3_S" else (eng.d_grid2s_u64 if qm_d["fmt"] == "IQ2_S" else None)
                raw_new, nf = v9codes.apply_consensus_code_flips(
                    qm_d["fmt"], qm_d["raw"].to(device), Wd_p.detach(), fold_g_moe[0], fold_g_moe[1],
                    s_d=qm_d["s_d"].to(device), max_flips_per_sb=1, grid_raw=grid_d,
                )
                if nf > 0:
                    qm_d["raw"].copy_(raw_new.cpu())
                    tot_code_flips += nf
            del blk, dense_params, Wg, Wu, Wd, Wd_p, fold_g_dense, fold_g_moe
        del fold_ckpts, fold_G, fold_data
        torch.cuda.empty_cache()
        if tot_code_flips > 0:
            cand_cache = {}
            cf, cg = validation(capture_cache=cand_cache)
            cand_m = metrics(cf, cg)
            if selection.safe(cand_m, pre_code_metrics) and selection.rank(cand_m, champions.baseline) < selection.rank(pre_code_metrics, champions.baseline):
                print(f"[V9 Phase 3b ACCEPTED] {tot_code_flips:,} trunk code flips | {pre_code_metrics} -> {cand_m} in {time.perf_counter()-t_c0:.1f}s!", flush=True)
                champions.consider("v9codes", cand_m, take_snap)
                local_pre_head_metrics = cand_m
                pre_head_cache = cand_cache
            else:
                print(f"[V9 Phase 3b REJECTED] {tot_code_flips:,} flips did not improve all splits ({cand_m} vs {pre_code_metrics}) — rolling back cleanly ({time.perf_counter()-t_c0:.1f}s).", flush=True)
                for ld, (d_bak, m_bak) in zip(layers_data, pre_code_raws):
                    for k, r_bak in d_bak.items():
                        ld["dense_q"][k]["raw"].copy_(r_bak)
                    if m_bak is not None:
                        ld["moe_q"]["down"]["raw"].copy_(m_bak)
        else:
            print(f"[V9 Phase 3b] 0 consensus trunk flips proposed ({time.perf_counter()-t_c0:.1f}s).", flush=True)
        del pre_code_raws

    # Win 5 joint Q6_K scale/norm gate, followed by the optional discrete head gate.
    polished_lm_raw = None
    pre_head_norm = out_hc_norm.clone()
    if raw_lm_keep is not None:
        print("\n[Win 5] Extracting hidden states for head fitting and validation...", flush=True)
        sel = selection.polish_rows(gkd, min(args.head_chat_rows, 255), start_row=n_gkd_dev_end) if use_gkd else torch.empty(0, dtype=torch.long)
        n_chat_h = int(len(sel))
        if use_mc:
            nm_h = min(32, len(tm_emb))
            nc_h = min(32, len(tc_emb))
            # V11 Fix: trim FineWeb to fit Chat so all 32 Math AND all 32 Code rows are preserved!
            nf_h = max(16, 256 - nm_h - nc_h - n_chat_h)
            h_emb_tr = torch.cat([tr_emb[:nf_h], tm_emb[:nm_h], tc_emb[:nc_h]], dim=0)
            h_ple_tr = torch.cat([ple_tr[:nf_h], ple_tm[:nm_h], ple_tc[:nc_h]], dim=0)
            h_idx_tr = torch.cat([tr_idx[:nf_h], tm_idx[:nm_h], tc_idx[:nc_h]], dim=0)
            h_lp_tr = torch.cat([tr_lp[:nf_h], tm_lp[:nm_h], tc_lp[:nc_h]], dim=0)
            h_t_tr = torch.cat([tr_h[:nf_h], tm_h[:nm_h], tc_h[:nc_h]], dim=0) if use_full_vocab else None
        else:
            nf_h = max(16, 256 - n_chat_h)
            h_emb_tr, h_ple_tr, h_idx_tr, h_lp_tr = tr_emb[:nf_h], ple_tr[:nf_h], tr_idx[:nf_h], tr_lp[:nf_h]
            h_t_tr = tr_h[:nf_h] if use_full_vocab else None
        if use_gkd and n_chat_h > 0:
            if not causal:
                h_emb_tr = torch.cat([h_emb_tr, tgkd_emb[sel]])
                h_ple_tr = torch.cat([h_ple_tr, ple_tgkd[sel]])
            h_idx_tr = torch.cat([h_idx_tr, tgkd_idx[sel]])
            selected_lp = tgkd_lp[sel].clone()
            if "source_ids" in gkd:
                selected_lp[..., 64] = rec85.source_weights(
                    selected_lp[..., 64] > 0, gkd["source_ids"][sel + n_gkd_dev_end])
            if args.closure_weight > 1.0 and selected_lp.size(-1) > 64:
                cm_h, em_h, _ = closure.masks(gkd)
                b_h_sel = cm_h[sel + n_gkd_dev_end] | em_h[sel + n_gkd_dev_end]
                selected_lp[..., 64] = torch.where(b_h_sel, selected_lp[..., 64] * float(args.closure_weight), selected_lp[..., 64])
            h_lp_tr = rec85.cat_lp([h_lp_tr, selected_lp])
            if h_t_tr is not None:
                h_t_tr = torch.cat([h_t_tr, tgkd_h[sel]])
        if fast_stage:
            h_emb_tr = s2.expand_streams(h_emb_tr, hc_count)
        H_tr_last = extract_trunk_hidden_cpu(h_emb_tr, h_ple_tr)
        del h_emb_tr
        if causal and len(sel):
            H_tr_last = torch.cat([H_tr_last, prefix_hidden(sel + n_gkd_dev_end)])
        # Part 2 #6: Reuse cached single-host pre-head validation states when available (0 redundant 40-layer replays!)
        if "fw" in pre_head_cache and (not use_gkd or "gkd" in pre_head_cache):
            H_val_last = pre_head_cache["fw"]
            if use_gkd:
                H_val_last = torch.cat([H_val_last, pre_head_cache["gkd"]])
        else:
            # Aligned split boundaries preserve the exact layer microbatches.
            share_val = fast_stage and use_gkd and not causal and len(val_emb) % fwd_mb == 0
            if share_val:
                H_val_last = extract_trunk_hidden_cpu(torch.cat([val_emb, vgkd_emb]), torch.cat([ple_val, ple_vgkd]))
                pre_head_cache["fw"] = H_val_last[:len(val_emb)]
                pre_head_cache["gkd"] = H_val_last[len(val_emb):]
            else:
                h_fw_v = pre_head_cache.get("fw")
                if h_fw_v is None:
                    h_fw_v = extract_trunk_hidden_cpu(val_emb, ple_val)
                    pre_head_cache["fw"] = h_fw_v
                H_val_last = h_fw_v
                if use_gkd:
                    h_gkd_v = pre_head_cache.get("gkd")
                    if h_gkd_v is None:
                        h_gkd_v = prefix_hidden(range(n_gkd_dev_start, n_gkd_dev_end)) if causal else extract_trunk_hidden_cpu(vgkd_emb, ple_vgkd)
                        pre_head_cache["gkd"] = h_gkd_v
                    H_val_last = torch.cat([H_val_last, h_gkd_v])
        polish_idx, polish_lp = val_idx, val_lp
        polish_weights = None
        if use_gkd:
            polish_idx = torch.cat([val_idx, vgkd_idx])
            polish_lp = rec85.cat_lp([val_lp, vgkd_lp])
            # A long answer can add an extra chat window. Preserve the 50/50
            # normalized domain weighting independently of the number of rows.
            count = len(val_lp)+len(vgkd_lp)
            polish_weights = ([count/(2*len(val_lp)*max(base_fw,1e-9))]*len(val_lp) +
                              [count/(2*len(vgkd_lp)*max(base_gkd,1e-9))]*len(vgkd_lp))
        raw_out_lm, norm_out_lm, val_after_head, accepted = polish_q6k_lmhead_joint(
            raw_lm_keep, out_hc_norm, hc_head,
            H_tr_last, h_idx_tr, h_lp_tr,
            H_val_last, polish_idx, polish_lp,
            hidden_size, hc_count, text_cfg.rms_norm_eps, device, validation_weights=polish_weights,
            validation_split=n_val if use_gkd else None,
            validation_events=tuple(mask[n_gkd_dev_start:n_gkd_dev_end] for mask in closure.masks(gkd)[:2]) if use_gkd else (),
            h_tr_teacher_cpu=h_t_tr, W_lm_bf16_cpu=W_lm_bf16_cpu, head_veto_tol=args.head_veto_tol,
            rkl_weight=0.0,  # Pure FKL matching Win 5's pure-FKL validation & closure gates!
        )
        if args.recover_codes:
            # Start from the incumbent selected by the existing joint scale/norm gate.
            # Build the two correction folds exclusively from disjoint FineWeb rows.
            with torch.no_grad(), q4f._projection_precision(device):
                hc_head.hc_norm.weight = nn.Parameter(norm_out_lm.to(device).float(),requires_grad=False)
                def features(block):
                    return torch.cat([hc_head(chunk.to(device)).detach().bfloat16().cpu()
                                      for chunk in block.split(4)],dim=0)
                def training_rows(rows):
                    return (features(H_tr_last[rows]), h_idx_tr[rows], h_lp_tr[rows])
                # Only the first eight FW rows are used for the correction. Chat
                # windows in the polish blend can share a prompt, so they are
                # reserved for the ordinary optimizer and the boundary gate.
                fw_count = min(192 if use_mc else 256,len(tr_emb))
                if use_gkd:
                    fw_count = min(fw_count,len(h_idx_tr)-len(sel))
                if fw_count < 8:
                    raise ValueError("Discrete recovery needs eight distinct FineWeb training rows")
                folds = [training_rows(slice(i,8,2)) for i in range(2)]
                h_val = features(H_val_last)
                held = [(h_val[:n_val],polish_idx[:n_val],polish_lp[:n_val])]
                if use_gkd:
                    held.append((h_val[n_val:],polish_idx[n_val:],polish_lp[n_val:]))
                    # Independently guard the actual closing and answer-end positions (internal dev only!).
                    for event in closure.masks(gkd)[:2]:
                        mask = event[n_gkd_dev_start:n_gkd_dev_end]
                        if mask.any():
                            held.append(tuple(t[mask] for t in held[1]))
                W_work = unpack_q6_k_chunked_bf16(raw_out_lm, device)
                def _ref_rows_aligned(ids):
                    ref_r = rec85.reference_rows(args.model_dir, ids)
                    return (ref_r * s_lm_smooth[None, :]) if s_lm_smooth is not None else ref_r
                code_raw, code_ok, audit = rec85.recover_head(
                    raw_out_lm, W_work, folds, held,
                    _ref_rows_aligned, q4f.unpack_q6_k,
                    tail_tol=args.head_veto_tol)
                print(f"[V8.5 discrete Q6_K] accepted={code_ok} {audit}",flush=True)
                del W_work, folds, held, h_val
                if code_ok:
                    raw_out_lm = code_raw
                    accepted = True
                del code_raw
        del H_tr_last, H_val_last
        if accepted:
            polished_lm_raw = raw_out_lm
            out_hc_norm.copy_(norm_out_lm)
            # Re-unpack W_lm_cpu for final blind WikiText-2 KL report
            for r0 in range(0, polished_lm_raw.shape[0], 32768):
                r1 = min(polished_lm_raw.shape[0], r0 + 32768)
                W_lm_cpu[r0:r1].copy_(q4f.unpack_q6_k(polished_lm_raw[r0:r1].to(device)).to("cpu", dtype=torch.bfloat16))

    if pre_head_cache:
        best_val, fin_wt, fin_gkd = eval_cached_pre_head(pre_head_cache, include_wt=True)
    else:
        best_val, fin_wt, fin_gkd = validation(include_wt=True)
    limits = tuple(v + 1e-7 for v in local_pre_head_metrics)
    final_metrics = metrics(best_val, fin_gkd)
    if polished_lm_raw is not None and not selection.safe(final_metrics, limits):
        print(f"[Selection] post-head veto {final_metrics}. Restoring the original Q6_K head.", flush=True)
        polished_lm_raw = None
        out_hc_norm.copy_(pre_head_norm)
        for r0 in range(0, raw_lm_keep.shape[0], 32768):
            r1 = min(raw_lm_keep.shape[0], r0 + 32768)
            restored = eng.unpack_scaled_bf16_any(fmt_lm, raw_lm_keep[r0:r1].to(device), want_hf=True)[0]
            W_lm_cpu[r0:r1].copy_(restored.cpu())
            del restored
        if pre_head_cache:
            best_val, fin_wt, fin_gkd = eval_cached_pre_head(pre_head_cache, include_wt=True)
        else:
            best_val, fin_wt, fin_gkd = validation(include_wt=True)
        final_metrics = metrics(best_val, fin_gkd)
    pre_head_cache.clear()
    if not selection.safe(final_metrics, limits):
        raise RuntimeError(f"Export veto. Development KL {final_metrics} regressed from {champions.chosen()}. "
                           f"Pre-head snapshots retained in {champions.root}")
    if use_mc_val:
        print(f"Disjoint Math/Code Val KL ({len(vmc_ids)} seqs): {base_mc:.6f} -> {last_val_mc[0]:.6f}", flush=True)
    if holdout is not None:
        fin_ho = eval_split(ho_emb, ple_ho, ho_idx, ho_lp)
        print(f"Independent 65-way holdout KL: {base_ho:.6f} -> {fin_ho:.6f}", flush=True)
    print(
        f"\n[Final Qwen4 v8.5] FineWeb Val KL: {base_fw:.6f} -> {best_val:.6f} | "
        f"WikiText-2 KL: {base_wt:.6f} -> {fin_wt:.6f}"
        + (f" | GKD Val KL: {base_gkd:.6f} -> {fin_gkd:.6f}" if use_gkd else ""),
        flush=True,
    )

    def _write_gguf_unq_checked(fp_out, gname, tensor):
        """F17 Fix: verify GGUF destination dtype (F32/F16/BF16) and exact element count before writing."""
        dims, gt, off = tmap[gname]
        exp_elems = math.prod(int(d) for d in dims)
        t_cpu = tensor.detach().cpu().contiguous()
        if t_cpu.numel() != exp_elems:
            raise ValueError(f"Export size mismatch for {gname}: got {t_cpu.numel()} elems, expected {exp_elems}")
        if gt == 0:
            raw_b = t_cpu.float().contiguous().view(torch.uint8).numpy().tobytes()
        elif gt == 1:
            raw_b = t_cpu.to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
        elif gt == 30:
            raw_b = t_cpu.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
        else:
            raise ValueError(f"Unsupported unquantized GGUF dtype gt={gt} for {gname}")
        fp_out.seek(data_start + off)
        fp_out.write(raw_b)

    export_start = time.perf_counter()
    print(f"[Stage 2] Selection, head polish and final eval {export_start-train_end:.1f}s", flush=True)
    shutil.copy2(args.in_gguf, staging_path)
    with open(staging_path, "r+b") as fp:
        _write_gguf_unq_checked(fp, "output_hc_norm.weight", out_hc_norm + 1.0)
        if polished_lm_raw is not None:
            _, _, off_lm = tmap["output.weight"]
            fp.seek(data_start + off_lm)
            fp.write(polished_lm_raw.contiguous().numpy().tobytes())
        vp_c = v_perm.cpu()
        for ld in layers_data:
            for pname, (gname, gt, om, uhp) in ld["write_specs"].items():
                val = ld["unq"][pname].detach().cpu().float()
                if om == "neg_exp": g_out = -val[hperm_cpu].exp()
                elif om == "conv1d_vperm":
                    vc = val.squeeze(1)
                    g_out = torch.cat([vc[:qk_rows], vc[qk_rows:][vp_c]], dim=0)
                elif om == "squeeze_f32":
                    g_out = val.reshape(-1)
                else:
                    g_out = val + float(om)
                    if uhp: g_out = g_out[hperm_cpu]
                _write_gguf_unq_checked(fp, gname, g_out)
            for dct in (ld["dense_q"], ld["moe_q"]):
                for qm in dct.values():
                    raw_out = tkrq4.apply_scales_to_raw_q4(
                        qm["raw"].detach().cpu(), qm["fmt"], qm["s_d"].detach().cpu(),
                        qm["s_dm"].detach().cpu() if qm["s_dm"] is not None else None,
                        qm["d_orig"].detach().cpu(),
                        qm["dm_orig"].detach().cpu() if qm["dm_orig"] is not None else None,
                        qm["d_off"], qm["dm_off"],
                    )
                    _, _, oq = tmap[qm["gname"]]
                    fp.seek(data_start + oq)
                    fp.write(raw_out.contiguous().numpy().tobytes())
    os.replace(staging_path, args.out_gguf)
    finished = time.perf_counter()
    seconds = finished-t_all0
    status = "under 30 min" if seconds < 1800 else "30 min target missed"
    print(f"[Stage 2] Export {finished-export_start:.1f}s | total {seconds:.2f}s | {status}", flush=True)
    print(f"DONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter()-t_all0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
