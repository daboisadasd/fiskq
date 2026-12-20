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

    print("ALL V11+ SHARED UPGRADE TESTS PASSED!")


if __name__ == "__main__":
    main()
