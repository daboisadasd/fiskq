"""
Parity & Speed Verification Suite for FiskQ Performance Kernels:
  1. `grouped_moe_ffn` (torch._grouped_mm vs .unbind(0) loop) — 2-matrix ReLU^2 + 3-matrix SwiGLU,
     with Stage 2 per-expert `s_exp` scales and empty-expert edge cases.
  2. `NVRTCQK32Engine` (warp-parallel NVRTC CUDA C++ vs PyTorch GGML reference) — bit-exact
     pack/unpack + Hessian CD-VP across MXFP4, IQ4_NL, Q5_0, and Q8_0.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from fiskq.engine.grouped_moe import grouped_moe_ffn
from fiskq.engine.nvrtc_qk32 import NVRTCQK32Engine, QK32, QK32_META

_K_IQ4NL = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.float32)
_K_MXFP4 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32)


def _ref_unpack_qk32(fmt: str, raw: torch.Tensor, shape_pt: tuple[int, ...]) -> torch.Tensor:
    dev = raw.device
    R, C = shape_pt
    nb = C // QK32
    b = raw.view(R, nb, QK32_META[fmt]["bytes"])
    if fmt == "IQ4_NL":
        lut = _K_IQ4NL.to(dev)
        d = b[:, :, :2].contiguous().view(torch.float16).float()
        qs = b[:, :, 2:]
        return (torch.cat([lut[(qs & 15).long()], lut[(qs >> 4).long()]], dim=-1) * d).view(R, C).to(torch.bfloat16)
    if fmt == "MXFP4":
        lut = _K_MXFP4.to(dev)
        d = torch.exp2(b[:, :, 0:1].float() - 128.0)
        qs = b[:, :, 1:]
        return (torch.cat([lut[(qs & 15).long()], lut[(qs >> 4).long()]], dim=-1) * d).view(R, C).to(torch.bfloat16)
    if fmt == "Q5_0":
        shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
        d = b[:, :, :2].contiguous().view(torch.float16).float()
        qh = ((b[:, :, 2:6].contiguous().view(torch.int32) >> shifts) & 1) << 4
        qs = b[:, :, 6:].to(torch.int32)
        q5 = (torch.cat([qs & 15, qs >> 4], dim=-1) | qh) - 16
        return (q5.float() * d).view(R, C).to(torch.bfloat16)
    if fmt == "Q8_0":
        d = b[:, :, :2].contiguous().view(torch.float16).float()
        qs = b[:, :, 2:].contiguous().view(torch.int8).float()
        return (qs * d).view(R, C).to(torch.bfloat16)
    raise ValueError(fmt)


def _ref_pytorch_cdvp_iq4nl(W: torch.Tensor, H: torch.Tensor, sweeps: int = 4) -> tuple[torch.Tensor, float]:
    """Pure PyTorch per-block reference loop (what NVRTCQK32Engine replaces)."""
    dev = W.device
    R, C = W.shape
    nb = C // QK32
    lut = _K_IQ4NL.to(dev)
    H_f = H.float()
    hd = H_f.diag().clamp(min=1e-12)
    inv_hd = 1.0 / hd

    def q_blk(wf, hw, iters):
        R0, C0 = wf.shape
        nb0 = C0 // QK32
        w3 = wf.view(R0, nb0, QK32)
        h3 = hw.view(1, nb0, QK32)
        amax = w3.abs().amax(dim=-1, keepdim=True)
        d = (amax / 118.0).clamp(min=1e-12)
        for _ in range(iters):
            idx = ((w3 / d).unsqueeze(-1) - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1)
            q = lut[idx]
            dn = ((h3 * w3 * q).sum(dim=-1, keepdim=True) / (h3 * q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(-65504.0, 65504.0)
            d = torch.where(dn.abs() > 1e-12, dn, d)
        d16 = torch.where(amax > 0, d, torch.zeros_like(d)).to(torch.float16).float()
        sd = torch.where(d16.abs() > 1e-12, d16, torch.ones_like(d16))
        idx = ((w3 / sd).unsqueeze(-1) - lut.view(1, 1, 1, 16)).abs().argmin(dim=-1)
        return (lut[idx] * d16).view(R0, C0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Wq = q_blk(W.float(), hd, 3)
    EH = torch.matmul(Wq - W.float(), H_f)
    for _ in range(sweeps):
        for b in range(nb):
            c0, c1 = b * QK32, (b + 1) * QK32
            wt = Wq[:, c0:c1] - EH[:, c0:c1] * inv_hd[c0:c1]
            wb = q_blk(wt, hd[c0:c1], 2)
            dW = wb - Wq[:, c0:c1]
            Wq[:, c0:c1] = wb
            EH.addmm_(dW, H_f[c0:c1, :])
    torch.cuda.synchronize()
    return Wq.to(torch.bfloat16), (time.perf_counter() - t0) * 1000.0


def test_grouped_moe():
    dev = torch.device("cuda")
    print("\n=== 1. Grouped-GEMM MoE Parity & Speed (Cascade-3 ReLU^2 + SwiGLU) ===")
    torch.manual_seed(42)

    for label, N, K, E, D, I, act in [
        ("Cascade-3 ReLU^2 (128E, top-6, with empty experts)", 1024, 6, 128, 2688, 1856, "relu2"),
        ("MiniCPM5 SwiGLU  (160E, top-16)",                    1024, 16, 160, 2560, 512,  "swiglu"),
    ]:
        x = torch.randn(N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_up = (torch.randn(E, I, D, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
        w_dn = (torch.randn(E, D, I, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
        w_gt = (torch.randn(E, I, D, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_(True) if act == "swiglu" else None
        s_exp = (torch.ones(E, device=dev, dtype=torch.float32) + 0.05 * torch.randn(E, device=dev)).requires_grad_(True)

        # Intentionally leave experts 0, 1, 2 empty to verify empty-group safety!
        top_idx = torch.randint(3, E, (N, K), device=dev)
        top_w = F.softmax(torch.randn(N, K, device=dev), dim=-1)
        go = torch.randn(N, D, device=dev, dtype=torch.bfloat16)

        params = [x, w_up, w_dn, s_exp] + ([w_gt] if w_gt is not None else [])
        y_ref = grouped_moe_ffn(x, top_idx, top_w, w_up, w_dn, w_gate=w_gt, s_exp=s_exp, act=act, force_fallback=True)
        g_ref = torch.autograd.grad(y_ref, params, go)
        y_fst = grouped_moe_ffn(x, top_idx, top_w, w_up, w_dn, w_gate=w_gt, s_exp=s_exp, act=act, force_fallback=False)
        g_fst = torch.autograd.grad(y_fst, params, go)

        fwd_rel = ((y_ref - y_fst).float().norm() / y_ref.float().norm()).item()
        ds_rel = ((g_ref[3] - g_fst[3]).float().norm() / g_ref[3].float().norm().clamp(min=1e-9)).item()
        assert fwd_rel < 1e-3, f"Forward mismatch: {fwd_rel}"
        assert ds_rel < 5e-3, f"s_exp grad mismatch: {ds_rel}"

        def bench(fb: bool, bwd: bool):
            for _ in range(3):
                y = grouped_moe_ffn(x, top_idx, top_w, w_up, w_dn, w_gate=w_gt, s_exp=s_exp, act=act, force_fallback=fb)
                if bwd:
                    torch.autograd.grad(y, params, go)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                y = grouped_moe_ffn(x, top_idx, top_w, w_up, w_dn, w_gate=w_gt, s_exp=s_exp, act=act, force_fallback=fb)
                if bwd:
                    torch.autograd.grad(y, params, go)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / 8.0

        tf_r, tf_f = bench(True, False), bench(False, False)
        tb_r, tb_f = bench(True, True), bench(False, True)
        print(f"  {label}")
        print(f"    Parity:  fwd_rel={fwd_rel:.2e} | ds_exp_rel={ds_rel:.2e}")
        print(f"    FWD:     {tf_r:6.2f} ms -> {tf_f:6.2f} ms ({tf_r/tf_f:.2f}x)")
        print(f"    FWD+BWD: {tb_r:6.2f} ms -> {tb_f:6.2f} ms ({tb_r/tb_f:.2f}x)")


def test_nvrtc_qk32():
    dev = torch.device("cuda")
    print("\n=== 2. NVRTC QK=32 Bit-Exactness & Hessian CD-VP Speed (Cascade-3 [1856, 2688]) ===")
    eng = NVRTCQK32Engine.get(dev)
    torch.manual_seed(123)
    R, C = 1856, 2688
    W = torch.randn(R, C, device=dev, dtype=torch.bfloat16) * 0.04
    X = torch.randn(512, C, device=dev, dtype=torch.float32)
    H = (X.T @ X) / 512.0
    H.diagonal().add_(0.01 * H.diag().mean())
    hd = H.diag()

    for fmt in ("MXFP4", "IQ4_NL", "Q5_0", "Q8_0"):
        raw, wq = eng.quantize_imatrix(fmt, W, hd, n_iter=3)
        dec_nv = eng.unpack_bf16(fmt, raw, (R, C))
        dec_ref = _ref_unpack_qk32(fmt, raw, (R, C))
        assert torch.equal(dec_nv, dec_ref), f"{fmt}: NVRTC unpack != GGML reference!"
        assert torch.equal(dec_nv, wq), f"{fmt}: packed bytes != returned Wq!"

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_cd, wq_cd = eng.quantize_hessian_cdvp(fmt, W, H)
        torch.cuda.synchronize()
        ms_cd = (time.perf_counter() - t0) * 1000.0

        dec_cd = _ref_unpack_qk32(fmt, raw_cd, (R, C))
        assert torch.equal(dec_cd, wq_cd), f"{fmt} CD-VP bytes != returned Wq!"
        loss_im = ((wq.float() - W.float()) @ H * (wq.float() - W.float())).sum().item()
        loss_cd = ((wq_cd.float() - W.float()) @ H * (wq_cd.float() - W.float())).sum().item()
        print(f"  {fmt:6s}: bit-exact=OK | H-loss {loss_im:.3e} -> {loss_cd:.3e} | NVRTC CD-VP={ms_cd:6.1f} ms")

    # Head-to-head IQ4_NL CD-VP speed vs PyTorch loop
    _, ms_py = _ref_pytorch_cdvp_iq4nl(W, H, sweeps=4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    eng.quantize_hessian_cdvp("IQ4_NL", W, H, sweeps=4)
    torch.cuda.synchronize()
    ms_nv = (time.perf_counter() - t0) * 1000.0
    print(f"  IQ4_NL CD-VP [1856x2688] Speedup: PyTorch={ms_py:6.1f} ms -> NVRTC CUDA={ms_nv:6.1f} ms ({ms_py/ms_nv:.2f}x)")


if __name__ == "__main__":
    test_grouped_moe()
    test_nvrtc_qk32()
    print("\nALL FISKQ PERF KERNEL TESTS PASSED!")
