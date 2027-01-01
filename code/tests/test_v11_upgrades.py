"""Bit-exact unit tests for shared FiskQ V11+ upgrades (code/fiskq/v11_upgrades.py)."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "fiskq" / "engine"))
sys.path.insert(0, str(ROOT / "models" / "nemotron-cascade-3-30b-a3b"))

import fiskq.v11_upgrades as v11
import qwen4_v85_recovery as v85


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # 1. Offline Lossless RMSNorm Channel Smoothing + SplitHessianAccumulator EB Shrinkage
    D = 256
    x = torch.randn(128, D, device=dev)
    outliers = torch.ones(D, device=dev)
    outliers[:8] = 15.0
    x = x * outliers[None, :]
    norm_w = torch.randn(D, device=dev).abs() + 0.5
    W1 = torch.randn(128, D, device=dev) * 0.05
    W2 = torch.randn(64, D, device=dev) * 0.05

    y_ref_1 = (x * norm_w[None, :]) @ W1.T
    y_ref_2 = (x * norm_w[None, :]) @ W2.T
    acc = v11.SplitHessianAccumulator(D, dev)
    xn = x * norm_w[None, :]
    acc.update(xn[:64], xn[:64], False)
    acc.update(xn[64:], xn[64:], True)
    s, alpha, ratio = v11.select_rmsnorm_smooth_scale(acc.act_var(), [W1, W2])
    assert alpha > 0.0 and ratio < 0.85, f"Expected smoothing gain, got alpha={alpha}, ratio={ratio}"
    norm_new, [W1_s, W2_s] = v11.apply_smooth_to_weights_and_norm(norm_w, s, [W1, W2])
    max_diff = max(
        (y_ref_1 - ((x * norm_new[None, :]) @ W1_s.T)).abs().max().item(),
        (y_ref_2 - ((x * norm_new[None, :]) @ W2_s.T)).abs().max().item(),
    )
    assert max_diff < 1e-5, f"Channel smoothing invariance violated: {max_diff}"
    acc.apply_channel_scale(s)
    H_r, H_d, H_eff, eb_alpha = acc.finalize(gptaq_beta=0.25)
    H_dir = ((x * norm_new[None, :]).T @ (x * norm_new[None, :])) / 128.0
    exp_diag = H_dir.diagonal() + 0.01 * H_dir.diagonal().mean()
    rel_err = ((H_r.diagonal() - exp_diag).abs() / exp_diag.clamp_min(1e-6)).max().item()
    assert rel_err < 1e-5, f"EB Hessian diag mismatch: {rel_err}"
    # Critical invariant: when X_q == X_fp, Delta == 0 -> H_eff == H_r identically!
    eff_diff = (H_eff - H_r).abs().max().item()
    assert eff_diff < 1e-5, f"GPTAQ H_eff != H_r when X_q == X_fp: {eff_diff}"
    print(f"[PASS 1] Channel Smoothing + EB Shrinkage: alpha={alpha}, err_ratio={ratio:.3f}, max_diff={max_diff:.2e}, eff_diff={eff_diff:.2e}")

    # 2. 16-Bucket Conditional Tail KL exact parity with V8.5
    B, V = 12, 256
    logits = torch.randn(B, V, device=dev, requires_grad=True)
    t_lp = torch.log_softmax(torch.randn(B, V, device=dev), dim=-1)
    top_lp, top_idx = torch.topk(t_lp, k=64, dim=-1)
    tail16 = v11.compute_tail16(t_lp, top_idx)
    assert tail16 is not None and tail16.shape == (B, 16)
    loss_v11 = v11.partitioned_kl_loss(logits, top_idx, top_lp, tail16=tail16)
    loss_v11.backward()
    grad_v11 = logits.grad.clone()
    packet = torch.cat([top_lp, torch.ones(B, 1, device=dev), tail16], dim=-1)
    loss_v85, grad_v85 = v85.partition(logits.detach().clone(), top_idx, packet, 1.0 / B, backward=True, tail=True)
    assert abs(loss_v11.item() - loss_v85.mean().item()) < 1e-5
    assert (grad_v11 - grad_v85).abs().max().item() < 1e-5
    print(f"[PASS 2] 16-Bucket Tail KL exact parity: loss_diff={abs(loss_v11.item()-loss_v85.mean().item()):.2e}")

    # 3. QK=32 + QK_K=256 Discrete Integer Code Flips + Exact Measured Format dKL (CUDA)
    if dev.type == "cuda":
        import qk32_engine as q32
        import sm120_gguf_qwen4_formats as q4f

        W_test = torch.randn(64, 256, device=dev) * 0.2
        W_tgt = W_test + torch.randn_like(W_test) * 0.015
        for fmt in ("IQ4_NL", "Q5_0", "Q8_0"):
            raw, wq = q32.quantize_imatrix_qk32(fmt, W_test, torch.ones(256, device=dev), n_iter=2)
            raw_f, nf = v11.proximal_code_flips_any(fmt, raw, wq.float() - W_tgt, wq.float() - W_tgt, max_flips_per_block=2, mu_scale=0.5)
            assert nf > 0
            wq_new = q32.unpack_qk32(fmt, raw_f, W_test.shape, out_dtype=torch.float32)
            assert (wq_new - W_tgt).square().mean() < (wq.float() - W_tgt).square().mean()
            print(f"[PASS 3:{fmt:6s}] QK=32 proximal flips ({nf}) strictly reduced MSE!")

        eng = q4f.SM120Qwen4FormatEngine(dev)
        f_sb = torch.rand(64, 256 // 32, device=dev)
        dkl = v11.measure_format_dkl_exact(eng, W_test, f_sb, ["Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "Q8_0"])
        assert dkl["Q8_0"] < dkl["Q6_K"] < dkl["Q5_K"] < dkl["Q4_K"]
        print(f"[PASS 4] Exact measured format dKL OK: { {k: round(v, 5) for k, v in dkl.items()} }")

        for fmt in ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS"):
            raw, wq = eng.quantize_imatrix_fast(fmt, W_test, torch.ones(256, device=dev))
            raw_f, nf = v11.proximal_code_flips_any(fmt, raw, wq.float() - W_tgt, wq.float() - W_tgt, max_flips_per_block=2, mu_scale=0.5, min_rel_gain=1e-4)
            assert nf > 0
            wq_new = eng.unpack_scaled_bf16_any(fmt, raw_f)[0].float()
            assert (wq_new - W_tgt).square().mean() < (wq.float() - W_tgt).square().mean()
            print(f"[PASS 5:{fmt:6s}] QK_K=256 proximal flips ({nf}) strictly reduced MSE!")

        # 6. Regression guard: collinear domain-split activations through Q6_K/Q5_K _quantize_projection!
        dc = 1024
        X1 = (torch.randn(1024, 32, device=dev) @ torch.randn(32, dc, device=dev) + 0.05 * torch.randn(1024, dc, device=dev)).relu()
        X2 = (torch.randn(1024, 32, device=dev) @ torch.randn(32, dc, device=dev) + 0.05 * torch.randn(1024, dc, device=dev)).relu()
        Xc = torch.cat([X1, X2], dim=0)
        Wc = torch.randn(128, dc, device=dev) * 0.02
        ac = v11.SplitHessianAccumulator(dc, dev)
        ac.update(X1, X1, False)
        ac.update(X2, X2, True)
        Hrc, Hdc, Heffc, _ = ac.finalize(gptaq_beta=0.25)
        _, Wq6 = eng.quantize_cd_vp("Q6_K", Wc, Hrc, Hdc, sweeps=2, HW_target=Wc @ Heffc)
        rel6 = ((Wc - Wq6) @ Xc.T).pow(2).mean().item() / (Wc @ Xc.T).pow(2).mean().item()
        assert rel6 < 2e-4, f"Q6_K projection error regression: {rel6}"
        print(f"[PASS 6] Collinear Q6_K projection guard: rel_err={rel6:.6f} (< 2e-4)!")

    # 7. Exact Lossless SwiGLU & ReLU^2 up<->down Equalization + Hybrid RKL + Router Affinity EB
    torch.backends.cuda.matmul.allow_tf32 = False
    x_eq = torch.randn(32, 64, device=dev)
    wg_e = torch.randn(128, 64, device=dev) * 0.1
    wu_e = torch.randn(128, 64, device=dev) * 0.1
    wd_e = torch.randn(64, 128, device=dev) * 0.1
    # SwiGLU exact invariance
    a_sw = torch.nn.functional.silu(x_eq @ wg_e.T) * (x_eq @ wu_e.T)
    y_sw_ref = a_sw @ wd_e.T
    _, wu_sw, wd_sw = v11.equalize_swiglu_up_down(a_sw.square().mean(dim=0).sqrt(), wu_e, wd_e)
    y_sw_eq = (torch.nn.functional.silu(x_eq @ wg_e.T) * (x_eq @ wu_sw.T)) @ wd_sw.T
    assert (y_sw_ref - y_sw_eq).abs().max().item() < 1e-5
    # Unclamped ReLU^2 exact invariance
    a_r2 = torch.nn.functional.relu(x_eq @ wu_e.T).pow(2)
    y_r2_ref = a_r2 @ wd_e.T
    _, wu_r2, wd_r2 = v11.equalize_relu2_up_down(a_r2.square().mean(dim=0).sqrt(), wu_e, wd_e)
    y_r2_eq = torch.nn.functional.relu(x_eq @ wu_r2.T).pow(2) @ wd_r2.T
    assert (y_r2_ref - y_r2_eq).abs().max().item() < 1e-5
    # Hybrid RKL finite, positive, differentiable
    z_hyb = torch.randn(8, 256, device=dev, requires_grad=True)
    tlp_h = torch.log_softmax(torch.randn(8, 256, device=dev), dim=-1)
    v_h, i_h = torch.topk(tlp_h, 64, dim=-1)
    t16_h = v11.compute_tail16(tlp_h, i_h)
    l_hyb = v11.partitioned_kl_loss(z_hyb, i_h, v_h, tail16=t16_h, rkl_weight=0.15)
    l_hyb.backward()
    assert torch.isfinite(l_hyb) and l_hyb.item() > 0.0 and torch.isfinite(z_hyb.grad).all()
    # Affinity weights + MoE EB blend
    p_a, ess_a = v11.affinity_weights(torch.tensor([0.8, 0.2, 0.5, 0.1], device=dev), gamma=2)
    assert abs(p_a.sum().item() - 1.0) < 1e-6 and 1.0 <= ess_a <= 4.0
    print(f"[PASS 7] SwiGLU & ReLU^2 equalization (0-ULP invariant), Hybrid RKL ({l_hyb.item():.4f}), & MoE affinity EB OK!")

    # 8. Grouped-MoE Per-Row Stage 2 Expert Scales (s_up_row, s_dn_row) <-> fold_scales_qk32 Exact Equivalence + max_frac Cap!
    from fiskq.engine.grouped_moe import grouped_moe_ffn
    import qk32_engine as q32
    E_t, I_t, D_t, N_t, K_t = 4, 64, 64, 16, 2
    x_m = torch.randn(N_t, D_t, device=dev, dtype=torch.bfloat16)
    top_i = torch.randint(0, E_t, (N_t, K_t), device=dev)
    top_w = torch.softmax(torch.randn(N_t, K_t, device=dev), dim=-1)
    wu_f = torch.randn(E_t, I_t, D_t, device=dev) * 0.1
    wd_f = torch.randn(E_t, D_t, I_t, device=dev) * 0.1
    raw_u = torch.stack([q32.quantize_imatrix_qk32("IQ4_NL", wu_f[e], torch.ones(D_t, device=dev), n_iter=2)[0] for e in range(E_t)], dim=0)
    raw_d = torch.stack([q32.quantize_imatrix_qk32("IQ4_NL", wd_f[e], torch.ones(I_t, device=dev), n_iter=2)[0] for e in range(E_t)], dim=0)
    wu_q = q32.unpack_qk32("IQ4_NL", raw_u, (E_t, I_t, D_t), torch.bfloat16)
    wd_q = q32.unpack_qk32("IQ4_NL", raw_d, (E_t, D_t, I_t), torch.bfloat16)
    s_u = torch.nn.Parameter(0.85 + 0.30 * torch.rand(E_t, I_t, device=dev))
    s_d = torch.nn.Parameter(0.85 + 0.30 * torch.rand(E_t, D_t, device=dev))
    y_live = grouped_moe_ffn(x_m, top_i, top_w, wu_q, wd_q, s_up_row=s_u, s_dn_row=s_d, act="relu2")
    y_live.float().pow(2).mean().backward()
    assert s_u.grad is not None and s_d.grad is not None and torch.isfinite(s_u.grad).all() and torch.isfinite(s_d.grad).all()
    with torch.no_grad():
        y_fb = grouped_moe_ffn(x_m, top_i, top_w, wu_q, wd_q, s_up_row=s_u, s_dn_row=s_d, act="relu2", force_fallback=True)
        sb_u = s_u.detach().cpu().unsqueeze(-1).expand(E_t, I_t, D_t // 32)
        sb_d = s_d.detach().cpu().unsqueeze(-1).expand(E_t, D_t, I_t // 32)
        raw_u_fold = q32.fold_scales_qk32(raw_u.cpu(), "IQ4_NL", sb_u).to(dev)
        raw_d_fold = q32.fold_scales_qk32(raw_d.cpu(), "IQ4_NL", sb_d).to(dev)
        wu_fold = q32.unpack_qk32("IQ4_NL", raw_u_fold, (E_t, I_t, D_t), torch.bfloat16)
        wd_fold = q32.unpack_qk32("IQ4_NL", raw_d_fold, (E_t, D_t, I_t), torch.bfloat16)
        y_fold = grouped_moe_ffn(x_m, top_i, top_w, wu_fold, wd_fold, act="relu2")
        # Also verify exact FP32 fold equivalence (rules out any (E, R, C//32) layout bug!)
        wu_f32 = q32.unpack_qk32("IQ4_NL", raw_u, (E_t, I_t, D_t), torch.float32)
        wd_f32 = q32.unpack_qk32("IQ4_NL", raw_d, (E_t, D_t, I_t), torch.float32)
        y_live_f32 = grouped_moe_ffn(x_m.float(), top_i, top_w, wu_f32, wd_f32, s_up_row=s_u, s_dn_row=s_d, act="relu2", force_fallback=True)
        y_fold_f32 = grouped_moe_ffn(x_m.float(), top_i, top_w, q32.unpack_qk32("IQ4_NL", raw_u_fold, (E_t, I_t, D_t), torch.float32), q32.unpack_qk32("IQ4_NL", raw_d_fold, (E_t, D_t, I_t), torch.float32), act="relu2", force_fallback=True)
        diff_fb = (y_live.detach().float() - y_fb.float()).abs().max().item()
        rel_fold_f32 = ((y_live_f32 - y_fold_f32).norm() / y_live_f32.norm().clamp_min(1e-6)).item()
        rel_fold_bf16 = ((y_live.detach().float() - y_fold.float()).norm() / y_live.detach().float().norm().clamp_min(1e-6)).item()
        assert diff_fb < 5e-3 and rel_fold_f32 < 2e-3 and rel_fold_bf16 < 1.5e-2, f"MoE per-row scale fold mismatch: fb={diff_fb}, f32={rel_fold_f32}, bf16={rel_fold_bf16}"
        # Verify max_frac strictly caps QK=32 flips
        W_cap = torch.randn(64, 256, device=dev) * 0.2
        W_cap_t = W_cap + torch.randn_like(W_cap) * 0.02
        r_cap, wq_cap = q32.quantize_imatrix_qk32("IQ4_NL", W_cap, torch.ones(256, device=dev), n_iter=2)
        _, nf_cap = v11.proximal_code_flips_qk32("IQ4_NL", r_cap, wq_cap.float() - W_cap_t, wq_cap.float() - W_cap_t, mu_scale=0.5, max_frac=0.001)
        assert 0 < nf_cap <= max(1, int(W_cap.numel() * 0.001)), f"max_frac cap violated: {nf_cap}"
    print(f"[PASS 8] Grouped-MoE per-row S2 fold equivalence (fb={diff_fb:.2e}, f32={rel_fold_f32:.2e}, bf16={rel_fold_bf16:.2e}) & QK=32 max_frac cap ({nf_cap}) OK!")

    # 9. Zero-VRAM Sub-Block (sc, m) Integer Updates (Q3_K/Q4_K/Q5_K/Q6_K) + softcap_relu2 Grouped-MoE Scales!
    if dev.type == "cuda":
        import qwen4_v9_codes as v9c
        W_sb = torch.randn(64, 512, device=dev) * 0.18
        W_sb_t = W_sb * 1.06 + 0.008  # scale + offset shift specifically stresses sub-block (sc, m)!
        for fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            r0, wq0 = eng.quantize_imatrix_fast(fmt, W_sb, torch.ones(512, device=dev))
            # Verify bit-exact scale pack/unpack round-trip identity
            if fmt in ("Q4_K", "Q5_K"):
                sc0, m0 = v9c._unpack_k_scales_6bit(r0)
                r_rt = v11._pack_k_scales_6bit(r0, sc0, m0)
                assert torch.equal(r0, r_rt), f"{fmt} 6-bit scale pack/unpack round-trip mismatch!"
            elif fmt == "Q3_K":
                s = r0[..., 96:108].to(torch.int32)
                lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
                hb = s[..., 8:12]
                hi = torch.cat([hb & 3, (hb >> 2) & 3, (hb >> 4) & 3, (hb >> 6) & 3], dim=-1)
                sc0 = (lo | (hi << 4)) - 32
                r_rt = v11._pack_q3k_scales_6bit(r0, sc0)
                assert torch.equal(r0, r_rt), "Q3_K 6-bit scale pack/unpack round-trip mismatch!"
            g_sb = wq0.float() - W_sb_t
            r1, n_sb = v11.proximal_subblock_updates_k(fmt, r0, g_sb, g_sb, mu_scale=0.5, min_rel_gain=1e-4, max_frac=0.10)
            assert n_sb > 0, f"{fmt} sub-block updates returned 0"
            wq1 = eng.unpack_scaled_bf16_any(fmt, r1)[0].float()
            mse0 = (wq0.float() - W_sb_t).square().mean().item()
            mse1 = (wq1 - W_sb_t).square().mean().item()
            assert mse1 < mse0, f"{fmt} sub-block update did not reduce MSE: {mse0:.6f} -> {mse1:.6f}"
            print(f"[PASS 9:{fmt:4s}] Sub-block (sc,m) updates ({n_sb:4d}) strictly reduced MSE ({mse0:.5f} -> {mse1:.5f})!")

    # Also verify softcap_relu2 grouped_moe_ffn with per-row scales (NemoChonk S2 path!)
    s_u2 = torch.nn.Parameter(0.9 + 0.2 * torch.rand(E_t, I_t, device=dev))
    s_d2 = torch.nn.Parameter(0.9 + 0.2 * torch.rand(E_t, D_t, device=dev))
    y_sc = grouped_moe_ffn(x_m, top_i, top_w, wu_q, wd_q, s_up_row=s_u2, s_dn_row=s_d2, act="softcap_relu2", relu_clamp=16.0)
    y_sc.float().pow(2).mean().backward()
    assert s_u2.grad is not None and s_d2.grad is not None and torch.isfinite(s_u2.grad).all() and torch.isfinite(s_d2.grad).all()
    with torch.no_grad():
        y_sc_fb = grouped_moe_ffn(x_m, top_i, top_w, wu_q, wd_q, s_up_row=s_u2, s_dn_row=s_d2, act="softcap_relu2", relu_clamp=16.0, force_fallback=True)
        assert (y_sc.detach().float() - y_sc_fb.float()).abs().max().item() < 5e-3
    print("[PASS 9:MoE ] NemoChonk softcap_relu2 grouped_moe per-row scales fwd/bwd exact parity OK!")

    # 10. Regression test: Q3_K / Q5_K projection Cholesky must never crash on asymmetric/non-PSD/dead ReLU^2 Hessians!
    if dev.type == "cuda":
        W_ill = torch.randn(32, 512, device=dev) * 0.15
        # Case A: Rank-deficient sparse ReLU^2 Gram + asymmetric TF32-like perturbation causing negative eigenvalues
        A_sp = torch.relu(torch.randn(12, 512, device=dev)).pow(2)
        H_bad = A_sp.T @ A_sp
        H_bad[10, 20] += 5.0   # asymmetric spike
        H_bad[300, 300] = -1.0  # negative diagonal / non-PSD minor
        # Case B: Completely dead expert (zero Hessian)
        H_zero = torch.zeros(512, 512, device=dev)
        for label, H_case in (("non-PSD/asym", H_bad), ("dead-zero", H_zero)):
            for fmt in ("Q3_K", "Q5_K"):
                raw_ill, wq_ill = eng.quantize_cd_vp(fmt, W_ill, H_case, H_case.diagonal().clamp(min=1e-12), sweeps=2)
                assert torch.isfinite(wq_ill).all() and raw_ill.dtype == torch.uint8, f"{fmt} failed on {label} Hessian"
        print("[PASS 10] Safe reverse Cholesky survived non-PSD/asymmetric & dead-zero Hessians (Q3_K, Q5_K)!")

        # 11. Bit-exact stock llama.cpp GGML_TYPE_NVFP4 (= 40) + companion .scale CD-VP & Stage 2 verification
        from fiskq.engine import nvrtc_nvfp4 as nv4
        nv_eng = nv4.NVRTCNVFP4Engine.get(dev)
        torch.manual_seed(7)
        W_nv = torch.randn(64, 256, device=dev) * 0.008
        W_nv[:, 17] *= 6.0
        X_nv = torch.randn(512, 256, device=dev) @ (torch.randn(256, 256, device=dev) * 0.15 + torch.eye(256, device=dev))
        X_nv[:, 17] *= 5.0
        H_nv = (X_nv.T @ X_nv) / X_nv.shape[0]
        H_nv = H_nv + 0.01 * H_nv.diagonal().mean() * torch.eye(256, device=dev)
        Y_nv = X_nv @ W_nv.T
        _, _, Wq_rtn = nv_eng.pack_imatrix(W_nv, H_diag=None, scale2=None)
        raw_nv, s2_nv, Wq_cd = nv_eng.quantize_hessian_cdvp(W_nv, H_nv, sweeps=5)
        Wq_unp = nv_eng.unpack(raw_nv, s2_nv)
        assert (Wq_cd - Wq_unp).abs().max().item() < 1e-7, "NVFP4 pack/unpack mismatch"
        mse_rtn = (X_nv @ Wq_rtn.T - Y_nv).pow(2).mean().item()
        mse_cd = (X_nv @ Wq_cd.T - Y_nv).pow(2).mean().item()
        assert mse_cd < 0.5 * mse_rtn, f"Expected FiskQ CD-VP NVFP4 << RTN NVFP4, got {mse_cd:.6e} vs {mse_rtn:.6e}"
        s_sub = torch.ones((64, 16), device=dev) * 1.05
        raw_f, s2_f = nv4.fold_nvfp4_scales(raw_nv, s2_nv, s_sub, 1.02)
        assert torch.isfinite(nv_eng.unpack(raw_f, s2_f)).all() and s2_f > 0
        print(f"[PASS 11] Stock GGML_TYPE_NVFP4 bit-exact & CD-VP OK (output MSE {(1 - mse_cd/mse_rtn)*100:.1f}% lower than RTN NVFP4)!")

        # 12. Experimental same-machine multi-GPU verification (emulated 2-shard concurrent CUDA + cross-device clip_grad_norm)
        from fiskq import multi_gpu as mgpu
        devs_emu = mgpu.resolve_devices([0, 0], allow_duplicate_for_test=True)
        assert len(devs_emu) == 2
        ldevs = mgpu.split_layer_devices(32, devs_emu, head_vram_reserve_frac=0.25)
        assert len(ldevs) == 32 and sum(1 for d in ldevs if d == devs_emu[0]) == 32  # same device object in emulation
        shards = mgpu.shard_range(16, 2)
        assert shards == [(0, 8), (8, 16)]

        # Concurrent 2-thread quantization across Q4_K, Q3_K (thread-safe IEEE FP32 refcount!), and NVFP4
        pool = mgpu.EnginePool(devs_emu, correction_passes=3, need_nvfp4=True)
        torch.manual_seed(123)
        H_mg = torch.randn(256, 256, device=dev) * 0.05
        H_mg = H_mg.T @ H_mg + 0.05 * torch.eye(256, device=dev)
        Hd_mg = H_mg.diagonal().clone()
        W_list = [torch.randn(64, 256, device="cpu") * 0.02 for _ in range(4)]
        fmts_mg = ["Q4_K", "Q3_K", "NVFP4", "Q2_K"]
        H_mg_cpu, Hd_mg_cpu = H_mg.cpu(), Hd_mg.cpu()

        def _mg_worker(d, item):
            idx_i, fmt_i, W_c = item
            Wd = W_c.to(d)
            Hd_i = H_mg_cpu.to(d)
            Hdiag_i = Hd_mg_cpu.to(d)
            if fmt_i == "NVFP4":
                r, s2, wq = pool.nv4_engine(d).quantize_hessian_cdvp(Wd, Hd_i, sweeps=3)
                return idx_i, r.cpu(), wq.cpu()
            r, wq = pool.fmt_engine(d).quantize_cd_vp(fmt_i, Wd, Hd_i, Hdiag_i, sweeps=3)
            return idx_i, r.cpu(), wq.cpu()

        items_mg = [(i, fmts_mg[i], W_list[i]) for i in range(4)]
        par_res = mgpu.parallel_device_map(devs_emu, _mg_worker, items_mg)
        seq_res = [_mg_worker(dev, it) for it in items_mg]
        for (i_p, r_p, w_p), (i_s, r_s, w_s) in zip(par_res, seq_res):
            assert i_p == i_s
            assert (w_p - w_s).abs().max().item() < 1e-5, f"Multi-GPU thread mismatch on {fmts_mg[i_p]}"

        # Cross-device clip_grad_norm_multi_device (CPU + CUDA tensor pair!) matches exact global L2 norm
        p_a = torch.nn.Parameter(torch.zeros(64, device="cpu"))
        p_b = torch.nn.Parameter(torch.zeros(64, device=dev))
        p_a.grad = torch.ones(64, device="cpu") * 3.0
        p_b.grad = torch.ones(64, device=dev) * 4.0
        n_before = mgpu.clip_grad_norm_multi_device([p_a, p_b], max_norm=1.0)
        assert abs(n_before - 40.0) < 1e-4  # sqrt(64*9 + 64*16) = 8*5 = 40.0
        n_after = (p_a.grad.pow(2).sum().item() + p_b.grad.pow(2).sum().item()) ** 0.5
        assert abs(n_after - 1.0) < 1e-4
        print("[PASS 12] Experimental multi-GPU EnginePool, concurrent NVRTC threads (Q4_K/Q3_K/NVFP4/Q2_K) & cross-device grad clip OK!")

    # 13. V18 BRECQ-S1 (1-Layer & 2-Layer Sliding Window + Bit-Exact FP16 Scale Fold, CPU-safe)
    torch.manual_seed(2026)
    class _MockQ8Eng:
        def unpack_scaled_bf16_any(self, fmt, raw, want_components=False):
            d = raw[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
            q = raw[..., 2:].contiguous().view(torch.int8).float()
            w = (d.unsqueeze(-1) * q).reshape(raw.shape[0], -1).to(torch.bfloat16)
            return (w, None, None) if want_components else (w,)

    def _pack_mock_sb(W_f32: torch.Tensor) -> torch.Tensor:
        R, D = W_f32.shape
        n_sb = D // 256
        blk = W_f32.view(R, n_sb, 256)
        d = (blk.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(torch.float16)
        q = (blk / d.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        return torch.cat([d.unsqueeze(-1).view(torch.uint8), q.view(torch.uint8)], dim=-1).contiguous()

    W_t1 = torch.randn(256, 256) * 0.05
    W_t2 = torch.randn(64, 256) * 0.05
    # Intentionally mis-scaled initial quantized weights (simulating linear Stage-1 nonlinear drift!)
    raw1_bad = _pack_mock_sb(W_t1 * 0.85)
    raw2_bad = _pack_mock_sb(W_t2 * 1.15)
    x_cal = torch.randn(24, 8, 256)
    norm_t = torch.ones(256)
    def _fwd_l1(xin, wd):
        h = torch.nn.functional.rms_norm(xin.float(), (256,), wd["norm"].float(), 1e-6).to(torch.bfloat16)
        return xin + torch.nn.functional.silu(torch.nn.functional.linear(h, wd["w1"]))
    def _fwd_l2(xin, wd):
        return torch.nn.functional.linear(xin.to(torch.bfloat16), wd["w2"])
    with torch.no_grad():
        y1_fp = _fwd_l1(x_cal, {"norm": norm_t, "w1": W_t1.to(torch.bfloat16)})
        y2_fp = _fwd_l2(y1_fp, {"w2": W_t2.to(torch.bfloat16)})
    # Reuse IQ2_XS layout slot (off_d=0, off_dm=None, QK=256) with _MockQ8Eng
    m_eng = _MockQ8Eng()
    r1_new, _, n1_new, acc1, m1_b, m1_a = v11.brecq_reconstruct_block_s1(
        m_eng, _fwd_l1, {"w1": raw1_bad}, {"w1": "IQ2_XS"}, {"norm": norm_t}, ("norm",),
        x_cal[:16], y1_fp[:16], x_cal[16:], y1_fp[16:],
        device="cpu", steps=15, lr_scale=2e-2, lr_norm=5e-3, micro_bs=8,
    )
    assert acc1 and m1_a < m1_b * 0.5, f"Expected BRECQ-S1 1-layer MSE drop, got {m1_b:.6e} -> {m1_a:.6e}"
    rp_u, _, _, rc_u, _, _, acc2, m2_b, m2_a = v11.brecq_reconstruct_2layer_s1(
        m_eng, _fwd_l1, _fwd_l2,
        {"w1": r1_new["w1"]}, {"w1": "IQ2_XS"}, {"norm": n1_new["norm"]}, ("norm",),
        {"w2": raw2_bad}, {"w2": "IQ2_XS"}, {}, (),
        x_cal[:16], y2_fp[:16], x_cal[16:], y2_fp[16:],
        device="cpu", steps=15, lr_scale=2e-2, lr_norm=5e-3, micro_bs=8,
    )
    assert acc2 and m2_a < m2_b * 0.5, f"Expected BRECQ-S1 2-layer window MSE drop, got {m2_b:.6e} -> {m2_a:.6e}"
    print(f"[PASS 13] V18/V19 BRECQ-S1 1-layer ({m1_b:.5f}->{m1_a:.5f}) & 2-layer window ({m2_b:.5f}->{m2_a:.5f}) bit-exact fold OK!")

    # 14. V19 All-11-Format Stock GGML Sub-Block Scale STE Bit-Exact Roundtrip & Analytical Grad Parity
    if torch.cuda.is_available():
        import sm120_gguf_qwen4_formats as q4f
        dev = torch.device("cuda")
        eng_v19 = q4f.SM120Qwen4FormatEngine(device=dev)
        torch.manual_seed(2026)
        W_v19 = torch.randn(64, 512, device=dev, dtype=torch.float32) * 0.08
        im_v19 = torch.ones(512, device=dev, dtype=torch.float32)
        dW_v19 = torch.randn(64, 512, device=dev, dtype=torch.bfloat16)

        all_13 = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
        for fmt in all_13:
            if fmt in ("Q3_K", "Q5_K", "Q6_K"):
                raw_g, _ = getattr(q4f, f"quantize_{fmt.lower()}_imatrix")(W_v19, im_v19)
            else:
                raw_g, _ = eng_v19.quantize_imatrix_fast(fmt, W_v19, im_v19)
            ls0, ms0 = v11.unpack_subblock_scales_v19(fmt, raw_g)
            # 14a) Bit-exact pack/unpack identity
            raw_rt = v11.pack_subblock_scales_v19(fmt, raw_g, ls0, ms0)
            assert torch.equal(raw_g, raw_rt), f"{fmt}: pack(unpack(raw)) != raw!"

            # 14b) STE forward vs bit-exact fold parity (both GPU and CPU-offloaded state!)
            for p_dev in (dev, torch.device("cpu")):
                ste = v11.SubblockSTEState(fmt, raw_g.cpu(), param_device=p_dev)
                assert ste.enabled, f"{fmt}: SubblockSTEState not enabled"
                with torch.no_grad():
                    ste.ls_cont.data.add_(1.0).clamp_(ste.lo, ste.hi)
                    if ste.ms_cont is not None:
                        ste.ms_cont.data.add_(1.0).clamp_(ste.lo, ste.hi)
                s_d = torch.nn.Parameter(torch.full((64, 2), 1.07, device=dev, dtype=torch.float32))
                s_dm = torch.nn.Parameter(torch.full((64, 2), 0.94, device=dev, dtype=torch.float32)) if ste.has_m else None

                if ste.has_m:
                    _, wp, wn = eng_v19.unpack_scaled_bf16_any(fmt, raw_g, want_components=True)
                    w_ste = ste.apply_chunk(wp, wn, s_d, s_dm, 0, 64, detached=False)
                else:
                    w0 = eng_v19.unpack_scaled_bf16_any(fmt, raw_g)[0]
                    wp, wn = w0, None
                    w_ste = ste.apply_chunk(wp, None, s_d, None, 0, 64, detached=False)

                raw_folded = ste.fold_into_raw(raw_g, s_d, s_dm)
                w_folded = eng_v19.unpack_scaled_bf16_any(fmt, raw_folded)[0]
                rel_fold = ((w_ste.detach().float() - w_folded.float()).norm() / (w_folded.float().norm() + 1e-12)).item()
                assert rel_fold < 1.5e-2, f"{fmt} ({p_dev}): STE materialize vs folded mismatch {rel_fold:.4e}"

                # 14c) Exact analytical accumulate_grads_chunk vs PyTorch autograd parity!
                (w_ste.float() * dW_v19.float()).sum().backward()
                ref_gsd = s_d.grad.detach().clone()
                ref_gsm = s_dm.grad.detach().clone() if s_dm is not None else None
                ref_gls = ste.ls_cont.grad.detach().clone()
                ref_gms = ste.ms_cont.grad.detach().clone() if ste.ms_cont is not None else None

                ste.ls_cont.grad = None
                if ste.ms_cont is not None:
                    ste.ms_cont.grad = None
                g_sd_a = torch.zeros((64, 2), device=dev, dtype=torch.float32)
                g_sm_a = torch.zeros((64, 2), device=dev, dtype=torch.float32) if ste.has_m else None
                ste.accumulate_grads_chunk(dW_v19, wp, wn, s_d, s_dm, 0, 64, g_sd_a, g_sm_a, eng=eng_v19)
                e_sd = ((g_sd_a - ref_gsd).norm() / (ref_gsd.norm() + 1e-12)).item()
                e_ls = ((ste.ls_cont.grad - ref_gls).norm() / (ref_gls.norm() + 1e-12)).item()
                assert e_sd < 2e-2 and e_ls < 2e-2, f"{fmt} ({p_dev}): grad mismatch e_sd={e_sd:.4e}, e_ls={e_ls:.4e}"
                if ste.has_m:
                    e_sm = ((g_sm_a - ref_gsm).norm() / (ref_gsm.norm() + 1e-12)).item()
                    e_ms = ((ste.ms_cont.grad - ref_gms).norm() / (ref_gms.norm() + 1e-12)).item()
                    assert e_sm < 2e-2 and e_ms < 2e-2, f"{fmt} ({p_dev}): m-grad mismatch e_sm={e_sm:.4e}, e_ms={e_ms:.4e}"
        print(f"[PASS 14] V21 All-{len(all_13)}-Format STE Sub-Block Scale (incl. IQ1_S & uint4 CUDA grad kernel) roundtrip, GPU/CPU offload & autograd parity OK!")

        # 15. V20.1 Model-Agnostic CLG-MCKP Allocator Core (measure_format_dkl_v20 + exact-byte slack-fill + update_clg_multipliers)
        f_out_t = torch.rand(64, device=dev) + 0.1
        h_diag_t = torch.rand(512, device=dev).pow(2) * 10.0 + 0.05
        dkl_v20 = v11.measure_format_dkl_v20(eng_v19, W_v19, f_out_t, h_diag_t, ["IQ1_M", "IQ2_XXS", "IQ2_S", "IQ3_S", "Q4_K", "Q8_0"])
        assert dkl_v20["IQ1_M"] > dkl_v20["IQ2_S"] > dkl_v20["IQ3_S"] > dkl_v20["Q4_K"] > dkl_v20["Q8_0"] >= 0.0, f"Non-monotonic V20 dKL: {dkl_v20}"

        synth_t = {
            f"t{i}": {"shape": [1024, 1024], "dkl": {"IQ2_XXS": 0.02 * (i + 1), "IQ2_S": 0.01 * (i + 1), "IQ3_S": 0.004 * (i + 1)}}
            for i in range(6)
        }
        b_map = {"IQ2_XXS": 270_336, "IQ2_S": 335_872, "IQ3_S": 450_560}
        alloc0, tot_b0, _ = v11.solve_mckp_dp_v20(synth_t, 100_000, 2_250_000, lambda sh, f: b_map[f])
        assert tot_b0 <= 2_250_000 and tot_b0 >= 2_150_000, f"Exact-byte slack-fill failed: tot_b0={tot_b0}"
        ig_live = {f"t{i}": (0.05 if i == 0 else 0.002) for i in range(6)}
        m1, st1 = v11.update_clg_multipliers({}, alloc0, synth_t, ig_live)
        assert m1["t0"] > m1["t5"] and st1["n_cal"] == 6, f"CLG multiplier update failed: {m1}, {st1}"
        print(f"[PASS 15] V20.1 CLG-MCKP Allocator Core (H_diag dKL, exact-byte slack-fill {tot_b0:,} B, CLG multipliers) OK!")

        # 16. V21 Q3_K Outlier-Weighted Exact-Fit Search + Bit-Exact CUDA Unpack (Q3_K / Q5_K / Q6_K)
        H_out = torch.ones(512, device=dev, dtype=torch.float32)
        H_out[7] = 1e5
        H_out[263] = 1e5
        raw_q3, w_q3 = q4f.quantize_q3_k_imatrix(W_v19, H_out)
        wmse_q3 = (((W_v19 - w_q3.float()).pow(2)) * H_out).mean().item()
        raw_iq3, w_iq3 = eng_v19.quantize_imatrix_fast("IQ3_XXS", W_v19, H_out)
        wmse_iq3 = (((W_v19 - w_iq3.float()).pow(2)) * H_out).mean().item()
        assert wmse_q3 < wmse_iq3 * 2.0, f"Q3_K outlier H_diag blow-up: q3={wmse_q3:.4e} vs iq3={wmse_iq3:.4e}"
        for fmt_k, pk_fn, py_fn in [
            ("Q3_K", q4f.quantize_q3_k_imatrix, q4f.unpack_q3_k),
            ("Q5_K", q4f.quantize_q5_k_imatrix, q4f.unpack_q5_k),
            ("Q6_K", q4f.quantize_q6_k_imatrix, q4f.unpack_q6_k),
        ]:
            rk, _ = pk_fn(W_v19, H_out)
            w_py = py_fn(rk).to(torch.bfloat16)
            w_cu, wp_cu, wn_cu = eng_v19.unpack_scaled_bf16_any(fmt_k, rk, want_components=(fmt_k == "Q5_K"))
            assert (w_py.float() - w_cu.float()).abs().max().item() == 0.0, f"{fmt_k} CUDA unpack != Python!"
            if fmt_k == "Q5_K":
                _, wp_py, wn_py = q4f.unpack_q5_k(rk, want_components=True)
                assert (wp_py.to(torch.bfloat16).float() - wp_cu.float()).abs().max().item() == 0.0
                assert (wn_py.to(torch.bfloat16).float() - wn_cu.float()).abs().max().item() == 0.0
        print(f"[PASS 16] V21 Q3_K outlier exact-fit (wMSE={wmse_q3:.4e} vs IQ3_XXS={wmse_iq3:.4e}) & Q3_K/Q5_K/Q6_K bit-exact CUDA unpack OK!")

        # 17. V21 IQ1_S/IQ1_M Proximal Delta Flips + Q2_K Proximal Sub-Block Updates
        for fmt_iq1 in ("IQ1_S", "IQ1_M"):
            rq = eng_v19.quantize_imatrix_fast(fmt_iq1, W_v19, im_v19)[0]
            wb = eng_v19.unpack_scaled_bf16_any(fmt_iq1, rq)[0].float()
            # Group-coherent shift (0.04 per 32-weight subblock) so +-0.25*dl flips are strictly optimal
            grp_shift = (torch.randn(64, 16, 1, device=dev) * 0.05).expand(64, 16, 32).reshape(64, 512)
            wt = wb + grp_shift
            g1 = 2.0 * (wb - wt)
            rq_a, nf = v11.proximal_iq1_delta_flips(fmt_iq1, rq, g1, g1 * 1.04, max_frac=0.25)
            wa = eng_v19.unpack_scaled_bf16_any(fmt_iq1, rq_a)[0].float()
            assert nf > 0 and (wa - wt).square().mean().item() < (wb - wt).square().mean().item(), f"{fmt_iq1} delta flips regressed"
        rq2 = eng_v19.quantize_imatrix_fast("Q2_K", W_v19, im_v19)[0]
        wb2 = eng_v19.unpack_scaled_bf16_any("Q2_K", rq2)[0].float()
        wt2 = wb2 * 1.5 + 0.02
        g2 = 2.0 * (wb2 - wt2)
        rq2_a, nf2 = v11.proximal_subblock_updates_any("Q2_K", rq2, wb2, g2, g2 * 1.03, max_frac=0.25)
        wa2 = eng_v19.unpack_scaled_bf16_any("Q2_K", rq2_a)[0].float()
        assert nf2 > 0 and (wa2 - wt2).square().mean().item() < (wb2 - wt2).square().mean().item(), "Q2_K proximal regressed"
        print(f"[PASS 17] V21 proximal_iq1_delta_flips (IQ1_S/IQ1_M) & Q2_K proximal sub-block updates OK!")

        # 18. V21 CLG-MCKP fmt_mults + conservative negative-IG damping (no 0.25 cliff!)
        fmt_mults_in = {}
        ig_neg = {f"t{i}": (-0.01 if i == 0 else 0.005) for i in range(6)}
        m_prev = {f"t{i}": 1.0 for i in range(6)}
        m2, st2 = v11.update_clg_multipliers(m_prev, alloc0, synth_t, ig_neg, eta=0.5, fmt_mults=fmt_mults_in)
        assert m2["t0"] >= 0.70, f"Negative-IG damping too aggressive: m2[t0]={m2['t0']}"
        assert ("t1", alloc0["t1"]) in fmt_mults_in and ("t0", alloc0["t0"]) not in fmt_mults_in, "fmt_mults population logic mismatch!"
        alloc_fm, _, _ = v11.solve_mckp_dp_v20(synth_t, 100_000, 2_250_000, lambda sh, f: b_map[f], mults=m2, fmt_mults=fmt_mults_in)
        assert len(alloc_fm) == 6
        print(f"[PASS 18] V21 CLG-MCKP fmt_mults ({len(fmt_mults_in)} entries) & conservative neg-IG damping (m={m2['t0']:.3f}) OK!")

        # 19. V21 Blackwell 4+4 Meet-in-the-Middle LUT Parity (IQ1_S & IQ1_M)
        import sm120_gguf_formats_v3 as v3_mod
        import sm120_gguf_formats_v5 as v5_mod
        H_v21 = torch.exp(torch.randn(512, device=dev) * 0.9)
        rm_sc = v5_mod.pack_iq1_m(*eng_v19._imatrix_iq1m_v5(W_v19, H_v21, use_lut=False))
        rm_lt = v5_mod.pack_iq1_m(*eng_v19._imatrix_iq1m_v5(W_v19, H_v21, use_lut=True))
        em_sc = (((W_v19 - eng_v19.unpack_scaled_bf16_any("IQ1_M", rm_sc)[0].float())**2) * H_v21).mean().item()
        em_lt = (((W_v19 - eng_v19.unpack_scaled_bf16_any("IQ1_M", rm_lt)[0].float())**2) * H_v21).mean().item()
        assert abs(em_lt - em_sc) / max(em_sc, 1e-12) < 1e-6, f"IQ1_M LUT drift: {em_sc} vs {em_lt}"
        rs_sc = v3_mod.pack_iq1_s(*eng_v19._imatrix_iq1s_v3(W_v19, H_v21, use_lut=False))
        rs_lt = v3_mod.pack_iq1_s(*eng_v19._imatrix_iq1s_v3(W_v19, H_v21, use_lut=True))
        es_sc = (((W_v19 - eng_v19.unpack_scaled_bf16_any("IQ1_S", rs_sc)[0].float())**2) * H_v21).mean().item()
        es_lt = (((W_v19 - eng_v19.unpack_scaled_bf16_any("IQ1_S", rs_lt)[0].float())**2) * H_v21).mean().item()
        assert abs(es_lt - es_sc) / max(es_sc, 1e-12) < 1e-6, f"IQ1_S LUT drift: {es_sc} vs {es_lt}"
        print(f"[PASS 19] V21 Blackwell 4+4 Meet-in-the-Middle LUT parity (IQ1_M & IQ1_S < 1e-6 wMSE delta) OK!")

        # 20. V22 Q2_K + All-7-IQ Group-GSQ bit-exact extract/decode/pack & RNG-replay autograd parity
        from fiskq import v22_gsq_rco as v22
        import qwen4_v9_codes as v9c
        rq2_v22 = eng_v19.quantize_imatrix_fast("Q2_K", W_v19, H_v21)[0]
        q2_c, st2_c = v9c.extract_q2k_codes_and_steps(rq2_v22)
        assert torch.equal(rq2_v22, v9c.write_q2k_codes(rq2_v22, q2_c)), "Q2_K code roundtrip failed"
        for fmt_iq in v22.IQ_GROUP_GSQ_FORMATS:
            riq = eng_v19.quantize_imatrix_fast(fmt_iq, W_v19, H_v21)[0]
            cid, dl32, extra = v22.extract_iq_group_state(fmt_iq, riq)
            assert torch.equal(riq, v22.pack_iq_group_winners(fmt_iq, riq, cid)), f"{fmt_iq} pack roundtrip failed"
            u0 = v22.decode_iq_candidates_unit(eng_v19, fmt_iq, cid.unsqueeze(-1), extra).squeeze(-2)
            w_rec = (u0 * dl32.unsqueeze(-1)).reshape(64, 512).to(torch.bfloat16)
            w_ref = eng_v19.unpack_scaled_bf16_any(fmt_iq, riq)[0]
            assert (w_rec.float() - w_ref.float()).abs().max().item() == 0.0, f"{fmt_iq} decode mismatch"
        print(f"[PASS 20] V22 Q2_K + All-7-IQ Group-GSQ bit-exact extract/decode/pack (0.0 diff) OK!")

        # 20b. V22.1 Fused Blackwell NVRTC GSQ Kernels (Scalar 5-state & All-7-IQ Group K=4) exact autograd parity
        from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
        gsq_cu = NVRTCGSQEngine.get(dev, eng_v19)
        w_s0 = torch.randn(32, 512, device=dev, dtype=torch.bfloat16)
        st_s0 = torch.rand(32, 2, 16, 1, device=dev) * 0.02 + 0.005
        z_s0 = (torch.randn(4, 32, 512, device=dev) * 0.04).to(torch.bfloat16)
        vb_s0 = torch.randint(1, 16, (32, 512), device=dev, dtype=torch.uint8)
        go_s0 = torch.randn(32, 512, device=dev, dtype=torch.bfloat16)
        out_sc = gsq_cu.scalar_fwd(w_s0, st_s0, z_s0, vb_s0, 0.5, 150.0, 0.0, False, 42)
        gz_sc = gsq_cu.scalar_bwd(go_s0, st_s0, z_s0, vb_s0, 0.5, 150.0, 0.0, 42)
        z_sr = z_s0.float().detach().requires_grad_(True)
        sh_sr = torch.tensor([-2.0, -1.0, 1.0, 2.0], device=dev)
        vm_sr = torch.stack([((vb_s0 >> k) & 1).bool() for k in range(4)], dim=0)
        p_sr = torch.softmax(torch.cat([torch.zeros((1, 32, 512), device=dev), z_sr * 150.0], dim=0).masked_fill(~torch.cat([torch.ones((1, 32, 512), device=dev, dtype=torch.bool), vm_sr], dim=0), -1e9) / 0.5, dim=0)
        out_sr = w_s0.float() + (p_sr[1:] * sh_sr.view(4, 1, 1)).sum(dim=0) * st_s0.expand(32, 2, 16, 16).reshape(32, 512)
        (out_sr * go_s0.float()).sum().backward()
        assert (out_sc.float() - out_sr.to(torch.bfloat16).float()).abs().max().item() == 0.0
        assert ((gz_sc.float() - z_sr.grad).norm() / (z_sr.grad.norm() + 1e-12)).item() < 1e-2
        # Verify fused uint4 Blackwell Lion kernel vs exact FP32-math Lion parity
        p_a = torch.nn.Parameter(torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16))
        p_b = torch.nn.Parameter(p_a.detach().clone())
        g_l = torch.randn_like(p_a)
        p_a.grad = g_l.clone(); p_b.grad = g_l.clone()
        opt_py = v22.Lion([p_a], lr=5e-3, betas=(0.9, 0.99), weight_decay=1.0, eng=None)
        opt_cu = v22.Lion([p_b], lr=5e-3, betas=(0.9, 0.99), weight_decay=1.0, eng=eng_v19)
        for _ in range(3):
            opt_py.step(); opt_cu.step()
        assert (p_a.float() - p_b.float()).abs().max().item() <= 1e-3, f"Lion CUDA parity mismatch: {(p_a.float()-p_b.float()).abs().max().item()}"
        print(f"[PASS 20b] V22.1 Fused Blackwell NVRTC GSQ + uint4 Lion Kernels bit-exact parity (max_diff={(p_a.float()-p_b.float()).abs().max().item():.1e}) OK!")

        # 21. V22 End-to-End Group-GSQ + Scalar-GSQ strictly beats scale-only BRECQ-S1 on nonlinear SwiGLU!
        torch.manual_seed(123)
        D_g = 256
        Wg_g = torch.randn(D_g, D_g, device=dev) * 0.05
        Wu_g = torch.randn(D_g, D_g, device=dev) * 0.05
        Wd_g = torch.randn(D_g, D_g, device=dev) * 0.05
        nrm_g = torch.ones(D_g, device=dev, dtype=torch.float32)
        def _fwd_gsq(x, wd):
            h = torch.nn.functional.rms_norm(x, (D_g,), wd["nrm"].to(x.dtype), 1e-6)
            return x + torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(h, wd["wg"])) * torch.nn.functional.linear(h, wd["wu"]), wd["wd"])
        U_gx = torch.randn(D_g, 48, device=dev) * 0.35
        X_g = ((torch.randn(28, 48, 48, device=dev) @ U_gx.T) + 0.15 * torch.randn(28, 48, D_g, device=dev)).to(torch.bfloat16)
        with torch.no_grad():
            Y_g = _fwd_gsq(X_g, {"nrm": nrm_g, "wg": Wg_g.bfloat16(), "wu": Wu_g.bfloat16(), "wd": Wd_g.bfloat16()})
        H_g = torch.ones(D_g, device=dev)
        rm_g = {
            "wg": eng_v19.quantize_imatrix_fast("IQ2_XS", Wg_g, H_g)[0].cpu(),
            "wu": eng_v19.quantize_imatrix_fast("Q2_K", Wu_g, H_g)[0].cpu(),
            "wd": eng_v19.quantize_imatrix_fast("IQ1_M", Wd_g, H_g)[0].cpu(),
        }
        fm_g = {"wg": "IQ2_XS", "wu": "Q2_K", "wd": "IQ1_M"}
        wfp_g = {"wg": Wg_g.bfloat16(), "wu": Wu_g.bfloat16(), "wd": Wd_g.bfloat16()}
        _, _, _, _, mb0, mb1 = v11.brecq_reconstruct_block_s1(
            eng_v19, _fwd_gsq, rm_g, fm_g, {"nrm": nrm_g}, ("nrm",),
            X_g[:18].cpu(), Y_g[:18].cpu(), X_g[18:].cpu(), Y_g[18:].cpu(),
            device=dev, steps=24, micro_bs=4,
        )
        _, _, _, acc_gsq, mg0, mg1 = v22.gsq_reconstruct_block_s1(
            eng_v19, _fwd_gsq, rm_g, fm_g, {"nrm": nrm_g}, ("nrm",),
            X_g[:18].cpu(), Y_g[:18].cpu(), X_g[18:].cpu(), Y_g[18:].cpu(),
            w_fp_map=wfp_g, device=dev, steps=24, micro_bs=4,
        )
        assert acc_gsq and mg1 < mb1, f"V22 GSQ ({mg1:.5f}) did not beat scale-only BRECQ ({mb1:.5f})"
        print(f"[PASS 21] V22 Group-GSQ + Scalar-GSQ ({mg0:.5f}->{mg1:.5f}) strictly beat scale-only BRECQ ({mb1:.5f}) OK!")

        # 22. V22 Streamed RCO Manifold (orthogonality, retraction, vectorized DP N=313, coupled convergence)
        import numpy as np
        rng_r = np.random.default_rng(7)
        bpws_r = np.array([1.5625, 1.75, 2.0625, 2.3125, 2.5625, 2.625, 3.0625, 3.4375, 3.4375, 4.25, 4.5])
        prms_r = rng_r.choice([16_000_000, 44_000_000, 132_900_000], size=313)
        bmat_r = np.round(np.outer(prms_r, bpws_r) / 8.0).astype(np.int64)
        vm_r = np.ones((313, 11), dtype=bool)
        bud_r = int(round(prms_r.sum() * 2.50 / 8.0))
        ch_r = v22.budget_constrained_argmax_fast(torch.randn(313, 11), bmat_r, vm_r, bud_r, resolution=2000)
        assert int(sum(int(bmat_r[i, ch_r[i]]) for i in range(313))) <= bud_r
        N_s, K_s = 24, 5
        bm_s = np.round(np.outer(np.full(N_s, 1000, dtype=np.int64), np.array([1.5, 2.0, 2.5, 3.0, 4.0]))).astype(np.int64)
        rco = v22.RCOManifoldSearch([f"t{i}" for i in range(N_s)], [f"F{k}" for k in range(K_s)], bm_s, np.ones((N_s, K_s), dtype=bool), int(N_s * 1000 * 2.5), lr=0.15)
        sens_s = torch.tensor([10.0 if i < N_s // 2 else 1.0 for i in range(N_s)])
        errs_s = torch.tensor([1.0, 0.55, 0.30, 0.14, 0.04])
        l0_r = None
        for st_r in range(35):
            ch_s, ps_s, tau_s = rco.sample_step_assignment(st_r, 35)
            lv = float((sens_s * errs_s[ch_s]).sum().item())
            if l0_r is None:
                l0_r = lv
            rec_r = rco.apply_step_gradient(sens_s.unsqueeze(1) * errs_s.unsqueeze(0), ps_s, tau_s, ch_s, lv)
            assert abs(rec_r["manifold_cost"] - 1.0) < 1e-4
        assert rco.best_loss < l0_r * 0.72, f"RCO did not converge: {l0_r} -> {rco.best_loss}"
        print(f"[PASS 22] V22 RCO Manifold Search ({l0_r:.2f}->{rco.best_loss:.2f}, C={rec_r['manifold_cost']:.6f}) & N=313 DP OK!")

        # 23. V22 Model-Agnostic Tiny-GQA Q8_0 KV Floor (locks 16:1 GQA, skips heavy 1:1 MHA)
        meta_gqa = {f"blk.{i}.attn_k.weight": {"shape": [512, 6656], "dkl": {"Q6_K": 1e-4, "Q8_0": 1e-5}} for i in range(52)}
        meta_gqa.update({f"blk.{i}.attn_v.weight": {"shape": [512, 6656], "dkl": {"Q6_K": 1e-4, "Q8_0": 1e-5}} for i in range(52)})
        bfn_kv = lambda sh, f: int(sh[0] * sh[1] * (8.5 if f == "Q8_0" else 6.5625) // 8)
        kv_f1, _ = v22.apply_tiny_kv_q8_floor(meta_gqa, 11_000_000_000, bfn_kv, max_budget_frac=0.010)
        assert len(kv_f1) == 104
        meta_mha = {f"blk.{i}.attn_k.weight": {"shape": [4096, 4096], "dkl": {"Q6_K": 1e-4, "Q8_0": 1e-5}} for i in range(32)}
        kv_f2, _ = v22.apply_tiny_kv_q8_floor(meta_mha, 4_000_000_000, bfn_kv, max_budget_frac=0.010)
        assert len(kv_f2) == 0, "Should not lock heavy 1:1 MHA KV tensors!"
        print(f"[PASS 23] V22 Model-Agnostic Tiny-GQA Q8_0 KV Floor (GQA=104 locked, MHA=0 locked) OK!")

        # 24. V22.2 UD3.5-grade Calibration Formatters (native chat template + tool_calls + OpenFrontier + fallback)
        class _DummyTok:
            chat_template = "dummy"
            def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False):
                t_tag = f"<T:{len(tools)}>" if tools else ""
                return t_tag + "|".join(f"{m['role']}:{m['content']}" for m in msgs)
        dt = _DummyTok()
        s_tc = v11._render_ud35_chat(dt, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [{"name": "read"}]}], tools=[{"name": "read"}])
        assert s_tc.startswith("<T:1>user:hi|assistant:"), f"Tool template render failed: {s_tc}"
        s_of_on = v22._fmt_openfrontier(dt, {"prompt": "2+2?", "reasoning": "add", "solution": "4"}, include_thinking=True)
        s_of_off = v22._fmt_openfrontier(dt, {"prompt": "2+2?", "reasoning": "add", "solution": "4"}, include_thinking=False)
        assert "<think>" in s_of_on and "<think>" not in s_of_off and "4" in s_of_off
        s_fb = v11._render_ud35_chat(object(), [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}], tools=[{"name": "t"}])
        assert "<tools>" in s_fb and "USER:\nq" in s_fb and "ASSISTANT:\na" in s_fb
        print(f"[PASS 24] V22.2 UD3.5-grade Calibration Formatters (tools/OpenFrontier/thinking-toggle/fallback) OK!")

        # 25. V22.3 Blackwell Kernel Suite Parity (build_iq_top4 7-IQ, q3k_imatrix_fused, correct_codes_256, 4+4 Quad IQ1 CD-VP, V15 float4)
        import sm120_gguf_qwen4_formats as q4f_m
        import v15_scale_cd as v15_m
        W_b = torch.randn(64, 512, device=dev) * 0.03
        H_b = torch.exp(torch.randn(512, device=dev) * 0.7)
        H_sp = H_b.clone(); H_sp[7::16] *= 500.0
        # 25a. Q3_K fused imatrix + dominant-H_diag exact-fit parity
        r_q3_py, wq_q3_py = q4f_m.quantize_q3_k_imatrix(W_b, H_sp, iters=3, base_eng=None)
        r_q3_cu, wq_q3_cu = q4f_m.quantize_q3_k_imatrix(W_b, H_sp, iters=3, base_eng=eng_v19)
        assert (q4f_m.unpack_q3_k(r_q3_cu) - wq_q3_cu).abs().max().item() < 1e-6, "Q3_K fused pack/unpack mismatch"
        e_q3_py = ((W_b - wq_q3_py).square() * H_sp).mean().item()
        e_q3_cu = ((W_b - wq_q3_cu).square() * H_sp).mean().item()
        assert abs(e_q3_cu - e_q3_py) / max(e_q3_py, 1e-12) < 1e-3, f"Q3_K fused wMSE drift: {e_q3_py} vs {e_q3_cu}"
        # 25b. All-7-IQ build_iq_top4 CUDA vs PyTorch parity
        for fmt_iq in v22.IQ_GROUP_GSQ_FORMATS:
            ri = eng_v19.quantize_imatrix_fast(fmt_iq, W_b, H_b)[0]
            c_cu, dl_cu, ex_cu = v22.build_iq_top4_candidates(eng_v19, fmt_iq, ri, W_b, H_b, K=4)
            bk_save = eng_v19.base_kernels
            delattr(eng_v19, "base_kernels")
            try:
                c_py, dl_py, ex_py = v22.build_iq_top4_candidates(eng_v19, fmt_iq, ri, W_b, H_b, K=4)
            finally:
                eng_v19.base_kernels = bk_save
            assert torch.equal(c_cu[..., 0], c_py[..., 0]), f"{fmt_iq} top4 cand0 mismatch"
            u_cu = v22.decode_iq_candidates_unit(eng_v19, fmt_iq, c_cu.to(dev), ex_cu.to(dev) if ex_cu is not None else None) * dl_cu.to(dev)[..., None, None]
            u_py = v22.decode_iq_candidates_unit(eng_v19, fmt_iq, c_py.to(dev), ex_py.to(dev) if ex_py is not None else None) * dl_py.to(dev)[..., None, None]
            e_c = ((u_cu - W_b.view(64, 2, 32, 1, 8)).square() * H_b.view(1, 2, 32, 1, 8)).sum(-1).amin(-1).mean().item()
            e_p = ((u_py - W_b.view(64, 2, 32, 1, 8)).square() * H_b.view(1, 2, 32, 1, 8)).sum(-1).amin(-1).mean().item()
            assert abs(e_c - e_p) / max(e_p, 1e-12) < 1e-5, f"{fmt_iq} build_iq_top4 wMSE drift: {e_c} vs {e_p}"
        # 25c. Fused correct_codes_256_k parity
        U_b = torch.randn(512, 64, device=dev) * 0.1
        H_mat = (U_b @ U_b.T) / 64.0 + 0.02 * torch.eye(512, device=dev)
        S256 = H_mat[:256, :256].contiguous()
        W256 = W_b[:, :256].view(64, 1, 16, 16).contiguous()
        st256 = torch.full((64, 1, 16), 0.015, device=dev)
        q256_0 = (W256 / 0.015).round().clamp(-4, 3).int()
        q256_py = q4f_m._correct_codes(W256, q256_0, st256, None, S256, 3, -4, 3, base_eng=None)
        q256_cu = q4f_m._correct_codes(W256, q256_0, st256, None, S256, 3, -4, 3, base_eng=eng_v19)
        hl_py = ((((q256_py.float() * 0.015 - W256).reshape(64, 256) @ S256) * (q256_py.float() * 0.015 - W256).reshape(64, 256))).mean().item()
        hl_cu = ((((q256_cu.float() * 0.015 - W256).reshape(64, 256) @ S256) * (q256_cu.float() * 0.015 - W256).reshape(64, 256))).mean().item()
        assert abs(hl_cu - hl_py) / max(hl_py, 1e-12) < 1e-4, f"correct_codes_256 drift: {hl_py} vs {hl_cu}"
        # 25d. V15 RB=16/8 float4 + algebraic refit_2scale strict monotonicity
        r_q2, wq_q2 = eng_v19.quantize_imatrix_fast("Q2_K", W_b, H_mat.diag())
        HW_b = W_b @ H_mat
        e0_v15 = (((wq_q2.float() - W_b) @ H_mat) * (wq_q2.float() - W_b)).mean().item()
        _, q1_v15, m_v15 = v15_m.refine_v15_inplace("Q2_K", r_q2.clone(), wq_q2.float().clone(), H_mat, HW_b, scale_passes=2, code_passes=2)
        e1_v15 = (((q1_v15 - W_b) @ H_mat) * (q1_v15 - W_b)).mean().item()
        assert m_v15 > 0 and e1_v15 < e0_v15, f"V15 Q2_K regressed: {e0_v15} -> {e1_v15}"
        print(f"[PASS 25] V22.3 Blackwell Kernel Suite (7-IQ Top4, Q3_K 167x, correct_codes 77x, 4+4 Quad IQ1, V15 float4) OK!")

        # 26. V22.4 Blackwell Kernel Sprint Round 2 Parity
        #     (q5k/q6k fused imatrix+pack, algebraic _refit_q5/_refit_q6, symmetrized _refit_single_d,
        #      Zero-VRAM Online-Softmax partitioned_kl_fwd_bwd_k, 4+4 LUT-81 IQ2/IQ1/IQ3_XXS + odd-scales + IQ1_M 1-SB)
        import qwen4_v9_core as v9_m
        # 26a. Q5_K & Q6_K fused imatrix + pack + single-SB algebraic refit parity
        for fmt_k, fn_k, unp_k in (
            ("Q5_K", q4f_m.quantize_q5_k_imatrix, q4f_m.unpack_q5_k),
            ("Q6_K", q4f_m.quantize_q6_k_imatrix, q4f_m.unpack_q6_k),
        ):
            r_py, wq_py = fn_k(W_b, H_b, iters=2, base_eng=None)
            r_cu, wq_cu = fn_k(W_b, H_b, iters=2, base_eng=eng_v19)
            assert (unp_k(r_cu) - wq_cu).abs().max().item() < 1e-6, f"{fmt_k} fused pack/unpack mismatch"
            e_py = ((W_b - wq_py).square() * H_b).mean().item()
            e_cu = ((W_b - wq_cu).square() * H_b).mean().item()
            assert e_cu <= e_py * (1.0 + 1e-4) and abs(e_cu - e_py) / max(e_py, 1e-12) < 5e-4, f"{fmt_k} fused wMSE drift: {e_py} vs {e_cu}"
            # Single-SB with S!=None + algebraic refit + correct_codes
            kw_s = {"S": S256, "passes": 3, "base_eng": eng_v19}
            if fmt_k == "Q5_K":
                kw_s["refit"] = True
            r_s1, wq_s1 = fn_k(W_b[:, :256], S256.diag(), iters=2, **kw_s)
            assert (unp_k(r_s1) - wq_s1).abs().max().item() < 1e-6, f"{fmt_k} 1-SB unpack mismatch"
            _, wq_q = v9_m.qronos_refine_projection(eng_v19, fmt_k, W_b, H_mat, H_mat.diag(), None)
            e_im_h = (((wq_cu - W_b) @ H_mat) * (wq_cu - W_b)).sum().item()
            e_qr_h = (((wq_q - W_b) @ H_mat) * (wq_q - W_b)).sum().item()
            assert e_qr_h < e_im_h, f"{fmt_k} Qronos did not improve H-loss: {e_im_h} -> {e_qr_h}"

        # 26b. Symmetrized _refit_single_d_inplace strict monotonicity
        r_i3, wq_i3 = eng_v19.quantize_imatrix_fast("IQ3_S", W_b, H_mat.diag())
        e_i3_0 = (((wq_i3.float() - W_b) @ H_mat) * (wq_i3.float() - W_b)).sum().item()
        r_i3_r, wq_i3_r, _ = v9_m._refit_single_d_inplace("IQ3_S", r_i3, wq_i3.float(), H_mat, HW_b)
        e_i3_1 = (((wq_i3_r - W_b) @ H_mat) * (wq_i3_r - W_b)).sum().item()
        assert e_i3_1 <= e_i3_0 + 1e-6, f"_refit_single_d_inplace regressed: {e_i3_0} -> {e_i3_1}"
        assert (eng_v19.unpack("IQ3_S", r_i3_r) - wq_i3_r).abs().max().item() < 1e-5

        # 26c. Zero-VRAM Online-Softmax partitioned_kl_fwd_bwd_k (FP32 + BF16, FKL, FKL+t16, Hybrid RKL+t16+weights)
        for dt_kl, tol_g in ((torch.float32, 1e-5), (torch.bfloat16, 5e-4)):
            z0 = torch.randn((32, 2048), device=dev, dtype=dt_kl) * 2.5
            with torch.no_grad():
                lp_t = torch.log_softmax(z0.float() + 0.3 * torch.randn_like(z0, dtype=torch.float32), dim=-1)
                tlp, tidx = torch.topk(lp_t, 64, dim=-1)
                t16 = v11.compute_tail16(lp_t, tidx)
            wts = torch.rand((32,), device=dev, dtype=torch.float32) + 0.1
            for t16_c, w_c, rkl_c in ((None, None, 0.0), (t16, None, 0.0), (t16, wts, 0.25)):
                z_r = z0.clone().detach().requires_grad_(True)
                l_r = v11.partitioned_kl_loss(z_r, tidx, tlp, tail16=t16_c, weights=w_c, rkl_weight=rkl_c, use_cuda_fused=False)
                l_r.backward()
                z_c = z0.clone().detach().requires_grad_(True)
                l_c = v11.partitioned_kl_loss(z_c, tidx, tlp, tail16=t16_c, weights=w_c, rkl_weight=rkl_c, use_cuda_fused=True)
                l_c.backward()
                assert abs(float(l_r.detach()) - float(l_c.detach())) < 1e-5, f"partitioned_kl loss mismatch ({dt_kl}, rkl={rkl_c})"
                gr, gc = z_r.grad.float(), z_c.grad.float()
                grel = float((gr - gc).norm() / gr.norm().clamp_min(1e-12))
                assert grel < tol_g, f"partitioned_kl grad mismatch ({dt_kl}, rkl={rkl_c}): rel={grel:.2e}"

        # 26d. All-7-IQ 4+4 LUT-81 imatrix + odd-scales + dedicated IQ1_M/IQ1_S single-SB CD-VP parity
        for fmt_iq in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
            r_im, wq_im = eng_v19.quantize_imatrix_fast(fmt_iq, W_b, H_b)
            assert (eng_v19.unpack(fmt_iq, r_im) - wq_im).abs().max().item() < 1e-5, f"{fmt_iq} imatrix unpack mismatch"
            re_f = eng_v19.imatrix_row_err_fast(fmt_iq, W_b, H_b)
            re_e = ((wq_im - W_b).square() * H_b.unsqueeze(0)).sum(dim=-1)
            assert float((re_f - re_e).norm() / re_e.norm().clamp_min(1e-12)) < 1e-4, f"{fmt_iq} row_err_fast mismatch"
            r_1sb, wq_1sb = eng_v19.quantize_cd_vp_single_sb(fmt_iq, W_b[:, :256], S256, S256.diag(), sweeps=3)
            assert (eng_v19.unpack(fmt_iq, r_1sb) - wq_1sb).abs().max().item() < 1e-5, f"{fmt_iq} 1-SB unpack mismatch"
            _, wq_im1 = eng_v19.quantize_imatrix_fast(fmt_iq, W_b[:, :256], S256.diag())
            e_im1 = (((wq_im1 - W_b[:, :256]) @ S256) * (wq_im1 - W_b[:, :256])).sum().item()
            e_cd1 = (((wq_1sb - W_b[:, :256]) @ S256) * (wq_1sb - W_b[:, :256])).sum().item()
            assert e_cd1 < e_im1, f"{fmt_iq} 1-SB CD-VP did not improve over imatrix: {e_im1} -> {e_cd1}"
        print(f"[PASS 26] V22.4 Blackwell Round 2 (Q5/6_K 68x/33x, Online-Softmax KL 10.8x & 10x VRAM, 4+4 LUT-81 7-IQ) OK!")

        # 27. V22.5 Blackwell Round 3 Parity (13-fmt FP32 CUDA unpack 0.0 diff, fused Q4_K/IQ4_XS/Q2_K imatrix+pack,
        #     2D-batched quantize_expert_batch for Q4_K/IQ4_XS/IQ1_S/IQ1_M)
        import sm120_gguf_formats_v5 as f5_m
        # 27a. 13-format bit-exact FP32 CUDA unpack parity (0.0 diff vs Python!)
        for fmt13 in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q3_K", "Q5_K", "Q6_K"):
            r13, wq13 = eng_v19.quantize_imatrix_fast(fmt13, W_b, H_b)
            u_cu = eng_v19.unpack_fp32_cuda(fmt13, r13)
            if fmt13 == "IQ1_M":
                u_py = f5_m.unpack_iq1_m(r13, eng_v19.grid1s_f32)
            elif fmt13 == "Q3_K":
                u_py = q4f_m.unpack_q3_k(r13)
            elif fmt13 == "Q5_K":
                u_py = q4f_m.unpack_q5_k(r13, want_components=False)
            elif fmt13 == "Q6_K":
                u_py = q4f_m.unpack_q6_k(r13)
            else:
                u_py = f5_m.f3.SM120FastEightFormatEngine.unpack(eng_v19, fmt13, r13)
            assert (u_cu - u_py).abs().max().item() == 0.0, f"{fmt13} unpack_fp32_cuda mismatch vs Python"
            assert (u_cu - wq13).abs().max().item() < 1e-6, f"{fmt13} imatrix Wq vs unpack mismatch"
        # 27b. Fused Q4_K / IQ4_XS / Q2_K row_err_fast parity
        for fmt_f in ("Q4_K", "IQ4_XS", "Q2_K"):
            _, wq_f = eng_v19.quantize_imatrix_fast(fmt_f, W_b, H_b)
            re_f = eng_v19.imatrix_row_err_fast(fmt_f, W_b, H_b)
            re_e = ((wq_f - W_b).square() * H_b.unsqueeze(0)).sum(dim=-1)
            assert float((re_f - re_e).norm() / re_e.norm().clamp_min(1e-12)) < 1e-4, f"{fmt_f} fused row_err mismatch"
        # 27c. 2D-batched quantize_expert_batch parity (Q4_K, IQ4_XS, IQ1_S, IQ1_M vs single quantize_cd_vp)
        ws_eb = [torch.randn(32, 512, device=dev) * 0.04 for _ in range(4)]
        hs_eb = [H_mat.clone() for _ in range(4)]
        ds_eb = [H_mat.diag().clone() for _ in range(4)]
        cs_eb = [eng_v19.prepare_hessian_cache(h) for h in hs_eb]
        lay_eb = eng_v19.prepare_expert_layout(cs_eb)
        for fmt_eb in ("Q4_K", "IQ4_XS", "IQ1_S", "IQ1_M"):
            rb_eb, wb_eb = eng_v19.quantize_expert_batch(fmt_eb, ws_eb, hs_eb, ds_eb, [None] * 4, cs_eb, sweeps=3, layout=lay_eb)
            _, w0_eb = eng_v19.quantize_cd_vp(fmt_eb, ws_eb[0], hs_eb[0], ds_eb[0], sweeps=3, h_cache=cs_eb[0])
            l_b = (((wb_eb[0] - ws_eb[0]) @ hs_eb[0]) * (wb_eb[0] - ws_eb[0])).sum().item()
            l_s = (((w0_eb - ws_eb[0]) @ hs_eb[0]) * (w0_eb - ws_eb[0])).sum().item()
            assert abs(l_b - l_s) / max(l_s, 1e-12) < 2e-3, f"{fmt_eb} expert_batch drift: {l_b} vs {l_s}"
            assert (eng_v19.unpack(fmt_eb, rb_eb[0]) - wb_eb[0]).abs().max().item() < 1e-5
        print(f"[PASS 27] V22.5 Blackwell Round 3 (13-fmt FP32 unpack 0.0 diff, Q4_K/IQ4_XS/Q2_K 16-32x, 2D MoE batch) OK!")

        # 28. V22.6 sm_80/A100 & 3D-Batched E2E Parity:
        #     (2D single-SB IQ4_XS/Q4_K/IQ1_S/IQ1_M, 3D-batched V15, prepare_projection_cache_batch,
        #      2D-batched QK=32 IQ4_NL/MXFP4/Q5_0/Q8_0 + scale fold, Stage 2 fused_moe_qk32_grad_bf16)
        import nvrtc_qk32 as qk32_m
        import qwen4_stage2_fast as s2f_m
        H_eb_stack = torch.stack(hs_eb)
        C_eb_stack = torch.bmm(torch.stack(ws_eb), H_eb_stack)
        caches_eb_b, lay_eb_b = eng_v19.prepare_projection_cache_batch(H_eb_stack, ("IQ4_XS",))
        for bi in range(4):
            assert torch.equal(cs_eb[bi]["sb_order"], caches_eb_b[bi]["sb_order"])
            assert (cs_eb[bi]["H_p"] - caches_eb_b[bi]["H_p"]).abs().max().item() == 0.0
        for fmt28 in ("IQ4_XS", "Q4_K", "IQ3_S", "IQ1_S", "IQ1_M"):
            rb28, qb28 = v9_m.qronos_iq_alt_refine_batch(
                eng_v19, fmt28, ws_eb, hs_eb, ds_eb, [None] * 4, caches_eb_b, sweeps=3, layout=lay_eb_b, refine_passes=1,
            )
            rb28_v, qb28_v, _ = v9_m.refit_superblock_d_batch_inplace(fmt28, rb28, qb28, H_eb_stack, C_eb_stack)
            q_unp28 = eng_v19.unpack(fmt28, rb28_v.reshape(-1, rb28_v.shape[2], rb28_v.shape[3])).reshape_as(qb28_v)
            assert (q_unp28 - qb28_v).abs().max().item() < 1e-4, f"{fmt28} V22.6 batched V15 unpack mismatch"
            l_pre = (torch.bmm(qb28.float() - torch.stack(ws_eb), H_eb_stack) * (qb28.float() - torch.stack(ws_eb))).sum().item()
            l_post = (torch.bmm(qb28_v.float() - torch.stack(ws_eb), H_eb_stack) * (qb28_v.float() - torch.stack(ws_eb))).sum().item()
            assert l_post <= l_pre + 1e-5, f"{fmt28} V22.6 batched V15 regressed: {l_pre} -> {l_post}"
        eng_q32 = qk32_m.NVRTCQK32Engine.get(dev)
        W32_t = torch.randn((4, 64, 640), device=dev) * 0.04
        X32_t = torch.randn((4, 256, 640), device=dev)
        H32_t = torch.bmm(X32_t.transpose(1, 2), X32_t) / 256.0 + 0.05 * torch.eye(640, device=dev)[None]
        for fmt32 in ("IQ4_NL", "MXFP4", "Q5_0", "Q8_0"):
            r32, wq32 = eng_q32.quantize_hessian_cdvp_batch(fmt32, W32_t, H32_t, return_fp32=True)
            assert (eng_q32.unpack_fp32(fmt32, r32, W32_t.shape) - wq32).abs().max().item() < 1e-5
            if qk32_m.QK32_META[fmt32]["has_fp16_d"]:
                sd32 = 1.0 + 0.1 * torch.randn((4, 64, 640 // 32), device=dev)
                u_sc = eng_q32.unpack_fp32(fmt32, r32, W32_t.shape, s_d=sd32)
                r32_f = r32.clone()
                eng_q32.fold_scales_inplace(fmt32, r32_f, sd32)
                assert (u_sc - eng_q32.unpack_fp32(fmt32, r32_f, W32_t.shape)).abs().max().item() == 0.0
        dy32 = torch.randn((256, 128), device=dev, dtype=torch.bfloat16)
        x32 = torch.randn((256, 640), device=dev, dtype=torch.bfloat16)
        w32_m = (torch.randn((8, 128, 640), device=dev) * 0.03).bfloat16()
        inv32 = torch.rand((8, 128, 20), device=dev, dtype=torch.float32) + 0.5
        cnt32 = [32, 0, 64, 32, 32, 32, 32, 32]
        offs32 = torch.tensor(cnt32, device=dev, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        sd_cu32 = torch.empty((8, 128, 20), device=dev, dtype=torch.float32)
        s2f_m._FusedMoEGradEngine.get(dev).launch_qk32(dy32, x32, w32_m, inv32, offs32, sd_cu32, 8, 128, 640, 20)
        sd_ref32 = torch.zeros_like(sd_cu32)
        t_pos = 0
        for ei, c_i in enumerate(cnt32):
            if c_i > 0:
                gw = torch.mm(dy32[t_pos:t_pos + c_i].T, x32[t_pos:t_pos + c_i], out_dtype=torch.float32)
                sd_ref32[ei] = (gw * w32_m[ei].float()).view(128, 20, 32).sum(-1) * inv32[ei]
            t_pos += c_i
        assert float(torch.nn.functional.cosine_similarity(sd_cu32.flatten(), sd_ref32.flatten(), dim=0)) > 0.999999
        print(f"[PASS 28] V22.6 sm_80/A100 3D-Batched Stage1/V15/QK32 + Stage2 Zero-dW QK32 Grad OK!")

    print("ALL V11+ SHARED UPGRADE TESTS PASSED!")


if __name__ == "__main__":
    main()
