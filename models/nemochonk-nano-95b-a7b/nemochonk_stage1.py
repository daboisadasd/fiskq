"""
Resumable Single-GPU Stage 1 Sequential Hessian CD-VP Quantizer
for NemoChonk-Nano-95B-A7B-Preview.

Checkpoints every completed block to disk so stopping/resuming loses zero layers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import build_qwen38_iq3xxs_gguf as bld
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_gguf_qwen4_formats as q4f
bld.GGML_TYPE_SPEC[39] = (32, 17)  # GGML_TYPE_MXFP4 (untouched MTP blk.40 experts)
b3.bld.GGML_TYPE_SPEC[39] = (32, 17)  # Same for AsyncGGUFWriter's imported bld module
from fiskq import multi_gpu as mgpu
from fiskq import v11_upgrades as v11
from nemochonk_model import (
    NemoChonkGGUF,
    forward_block,
    gdn_l2_norm,
    load_block_weights,
    rms_norm,
    run_dense_ffn,
    run_dsa_mqa_block,
    run_gdp_block,
    softcap_squared_relu,
    wide_read,
    wide_write,
)

torch.set_float32_matmul_precision("high")
QK_K = 256

DEFAULT_GGUF = Path(os.environ.get("NEMOCHONK_MXFP4_GGUF", "/content/prep_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"))
DEFAULT_CACHE_DIR = Path(os.environ.get("NEMOCHONK_CACHE_DIR", "/content/caches_nemochonk"))
DEFAULT_ALLOC_DIR = Path(os.environ.get("NEMOCHONK_ALLOC_DIR", "/content/nemochonk/allocs"))
DEFAULT_OUT_DIR = Path(os.environ.get("NEMOCHONK_OUT_DIR", "/content/out_nemochonk"))


def _sweeps_for(fmt: str) -> int:
    if fmt in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"):
        return 6
    if fmt in ("IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K"):
        return 4
    return 2


def _quant_v13(f_eng, fmt: str, W_f: torch.Tensor, Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor, sweeps: int, h_cache=None):
    HW_t = torch.matmul(W_f, Heff)
    if fmt in ("Q5_K", "Q6_K"):
        r, wq = v9.qronos_refine_projection(f_eng, fmt, W_f, Hr, Hd, HW_t, h_cache=h_cache, refine_passes=2)
    elif fmt in v9.QRONOS_IQ_FORMATS:
        r, wq = v9.qronos_iq_alt_refine(f_eng, fmt, W_f, Hr, Hd, HW_t, sweeps=sweeps, refine_passes=2, h_cache=h_cache)
    else:
        r, wq = f_eng.quantize_cd_vp(fmt, W_f, Hr, Hd, sweeps=sweeps, HW_target=HW_t, h_cache=h_cache)
    if fmt in v9.V15_SUPPORTED_FORMATS:
        r, wq, _ = v9.refit_superblock_d_inplace(fmt, r, wq, Hr, HW_t, ridge=1e-2)
    return r, wq


def _reg_hessian(H: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    H_f = H.float()
    if not torch.isfinite(H_f).all():
        H_f = torch.nan_to_num(H_f, nan=0.0, posinf=0.0, neginf=0.0)
    H_sym = 0.5 * (H_f + H_f.T)
    diag = H_sym.diagonal().clamp(min=0.0)
    mean_d = float(diag.mean().item())
    if mean_d <= 1e-12:
        Hr = torch.eye(H_sym.size(0), device=H_sym.device, dtype=torch.float32)
        return Hr, torch.ones(H_sym.size(0), device=H_sym.device, dtype=torch.float32)
    Hr = H_sym.clone()
    Hr.diagonal().clamp_(min=0.0).add_(damp * mean_d)
    return Hr, Hr.diagonal().clamp(min=1e-12)


@torch.no_grad()
def quantize_nemochonk_experts_slice_local(
    eng: q4f.SM120Qwen4FormatEngine,
    W_up_slice: torch.Tensor,       # [n_slice, 4096, 768] BF16 CPU/GPU
    W_dn_slice: torch.Tensor,       # [n_slice, 768, 4096] BF16 CPU/GPU
    zq_all: torch.Tensor,           # [N_tok, 768] BF16 CPU
    zf_all: torch.Tensor,           # [N_tok, 768] BF16 CPU
    H_shared: torch.Tensor,         # [768, 768] FP32
    H_fq_shared: torch.Tensor,      # [768, 768] FP32
    sorted_tok_slice: torch.Tensor, # 1D int64 CPU
    local_offsets: list[int],       # len = n_slice + 1
    fmt_up: str,
    fmt_dn: str,
    gptaq_beta: float = 0.25,
    tau_eb: float = 256.0,
    relu_clamp: float = 16.0,
    sorted_prob_slice: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact V11 Hessian CD-VP + GPTAQ + H37 softcap-Squared-ReLU activation caching
    for NemoChonk routed experts on a single GPU.
    Returns (raw_up_u8_cpu, raw_dn_u8_cpu, W_up_q_bf16_cpu, W_dn_q_bf16_cpu).
    """
    dev = eng.device
    n_slice, inter, lat = W_up_slice.shape
    up_is_mx = (fmt_up == "MXFP4")
    dn_is_mx = (fmt_dn == "MXFP4")
    if up_is_mx and dn_is_mx:
        # Both expert matrices stay native MXFP4 (0s quant time, exact 0.0 error!)
        return None, None, W_up_slice, W_dn_slice

    H_sh_g = H_shared.to(dev, dtype=torch.float32)
    H_fq_g = H_fq_shared.to(dev, dtype=torch.float32)

    raw_up = None if up_is_mx else torch.empty((n_slice, inter, lat // QK_K, q4f.FORMAT_META_QWEN4[fmt_up]["bytes"]), dtype=torch.uint8)
    raw_dn = None if dn_is_mx else torch.empty((n_slice, lat, inter // QK_K, q4f.FORMAT_META_QWEN4[fmt_dn]["bytes"]), dtype=torch.uint8)
    Wu_q_out = W_up_slice if up_is_mx else torch.empty((n_slice, inter, lat), dtype=torch.bfloat16)
    Wd_q_out = W_dn_slice if dn_is_mx else torch.empty((n_slice, lat, inter), dtype=torch.bfloat16)

    sw_u = 0 if up_is_mx else _sweeps_for(fmt_up)
    sw_d = 0 if dn_is_mx else _sweeps_for(fmt_dn)

    for i in range(n_slice):
        p0, p1 = local_offsets[i], local_offsets[i + 1]
        n_e = p1 - p0
        if n_e >= 8:
            toks = sorted_tok_slice[p0:p1]
            zq = zq_all.index_select(0, toks).to(dev, non_blocking=True)
            zf = zf_all.index_select(0, toks).to(dev, non_blocking=True)
            p_e = None
            if sorted_prob_slice is not None:
                p_e, ess = v11.affinity_weights(sorted_prob_slice[p0:p1].to(dev), gamma=2)
            else:
                ess = float(n_e)
        else:
            zq = None; zf = None; p_e = None; ess = 0.0

        Wu = W_up_slice[i].to(dev, dtype=torch.float32)
        if up_is_mx:
            Wuq_bf = Wu.to(torch.bfloat16)
        else:
            if n_e >= 8:
                zqf = zq.float(); zff = zf.float()
                if p_e is not None:
                    with q4f._projection_precision(dev):
                        zqf_w = zqf * p_e.sqrt()[:, None]
                        H_e = torch.matmul(zqf_w.T, zqf_w)
                    H_efq = torch.matmul((zff * p_e[:, None]).T, zqf)
                else:
                    with q4f._projection_precision(dev):
                        H_e = torch.matmul(zqf.T, zqf) / n_e
                    H_efq = torch.matmul(zff.T, zqf) / n_e
                Hr_u, Hfqb = v11.moe_eb_blend(H_e, H_efq, H_sh_g, H_fq_g, ess, tau=tau_eb, damp=0.015)
                Hd_u = Hr_u.diagonal().clamp_min(1e-12)
            else:
                Hr_u, Hd_u = _reg_hessian(H_sh_g, 0.015)
                Hfqb = H_fq_g
            Heff_u = (1.0 - gptaq_beta) * Hr_u + gptaq_beta * Hfqb
            ru, Wuq = _quant_v13(eng, fmt_up, Wu, Hr_u, Hd_u, Heff_u, sweeps=sw_u)
            raw_up[i].copy_(ru.cpu())
            Wuq_bf = Wuq.to(torch.bfloat16)
            Wu_q_out[i].copy_(Wuq_bf.cpu())

        if dn_is_mx:
            continue

        # Exact H37 softcap-Squared-ReLU activation Hessian for down_exps ([4096, 4096])!
        if n_e >= 8:
            # Chunk if n_e is very large to keep VRAM < 10 GiB
            H_d = torch.zeros((inter, inter), device=dev, dtype=torch.float32)
            H_dfq = torch.zeros((inter, inter), device=dev, dtype=torch.float32)
            Wu_bf = Wu.to(torch.bfloat16)
            for c0 in range(0, n_e, 2048):
                c1 = min(c0 + 2048, n_e)
                aq = softcap_squared_relu(F.linear(zq[c0:c1], Wuq_bf), relu_clamp).float()
                af = softcap_squared_relu(F.linear(zf[c0:c1], Wu_bf), relu_clamp).float()
                if p_e is not None:
                    pw = p_e[c0:c1, None]
                    with q4f._projection_precision(dev):
                        aq_w = aq * pw.sqrt()
                        H_d.addmm_(aq_w.T, aq_w)
                    H_dfq.addmm_((af * pw).T, aq)
                else:
                    with q4f._projection_precision(dev):
                        H_d.addmm_(aq.T, aq, alpha=1.0 / n_e)
                    H_dfq.addmm_(af.T, aq, alpha=1.0 / n_e)
            Hr_d, Hd_d = _reg_hessian(H_d, 0.02)
            Heff_d = (1.0 - gptaq_beta) * Hr_d + gptaq_beta * H_dfq
        else:
            Hr_d = torch.eye(inter, device=dev, dtype=torch.float32)
            Hd_d = torch.ones(inter, device=dev, dtype=torch.float32)
            Heff_d = Hr_d

        Wd = W_dn_slice[i].to(dev, dtype=torch.float32)
        rd, Wdq = _quant_v13(eng, fmt_dn, Wd, Hr_d, Hd_d, Heff_d, sweeps=sw_d)
        raw_dn[i].copy_(rd.cpu())
        Wd_q_out[i].copy_(Wdq.to(torch.bfloat16).cpu())

    return raw_up, raw_dn, Wu_q_out, Wd_q_out


# ---------------------------------------------------------------------------
# Full 40-Block Resumable Stage 1 Runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_nemochonk_stage1(
    tier_name: str,
    alloc_path: Path,
    gguf_path: Path = DEFAULT_GGUF,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_calib_seqs: int = 512,
    gptaq_beta: float = 0.25,
    stream_ckpt_every: int = 10,
    devices: list[torch.device] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"NemoChonk-Nano-95B-A7B-FiskQ-{tier_name}-S1.gguf"
    if out_gguf.exists() and out_gguf.stat().st_size > 20_000_000_000:
        print(f"[NemoChonk S1:{tier_name}] Reusing existing {out_gguf}", flush=True)
        return out_gguf

    ckpt_dir = out_dir / f"ckpt_{tier_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))["alloc"]
    calib = torch.load(cache_dir / "calib_nemochonk_multidomain_640x512.pt", map_location="cpu", weights_only=True)[:n_calib_seqs]
    n_seq, seq_len = calib.shape
    N_tok = n_seq * seq_len

    devs = list(devices) if devices else [torch.device("cuda:0")]
    dev = devs[0]
    pool = mgpu.EnginePool(devs, correction_passes=3)
    eng = pool.fmt_engine(dev)
    gg = NemoChonkGGUF(gguf_path, format_engine=eng)

    # Resume state if checkpoint exists!
    state_pt = ckpt_dir / "running_streams.pt"
    start_il = 0
    if state_pt.exists():
        st = torch.load(state_pt, map_location="cpu", weights_only=False)
        start_il = int(st["next_il"])
        S_fp = st["S_fp"]
        S_q = st["S_q"]
        print(f"[NemoChonk S1:{tier_name}] RESUMING from block {start_il:02d}/{gg.n_trunk}!", flush=True)
    else:
        tok_embd = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
        e0 = tok_embd[calib]  # [n_seq, 512, 3072]
        S_fp = e0.unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
        S_q = S_fp.clone()
        # Quantize token_embd -> Q6_K and cache to ckpt_dir
        emb_ckpt = ckpt_dir / "token_embd.pt"
        if not emb_ckpt.exists():
            print(f"[NemoChonk S1:{tier_name}] Packing token_embd.weight -> {alloc['token_embd.weight']}...", flush=True)
            chunks = []
            for r0 in range(0, tok_embd.shape[0], 8192):
                r1 = min(r0 + 8192, tok_embd.shape[0])
                rc, _ = eng.quantize_imatrix_fast(alloc["token_embd.weight"], tok_embd[r0:r1].to(dev, dtype=torch.float32), None)
                chunks.append(rc.cpu())
            torch.save(torch.cat(chunks, dim=0), emb_ckpt)
            del chunks
        del tok_embd, e0

    bs = 16
    t_all = time.time()
    D = gg.n_embd

    for il in range(start_il, gg.n_trunk):
        t_l = time.time()
        blk_ckpt = ckpt_dir / f"blk_{il:02d}.pt"
        # Load non-expert block weights on GPU (~150 MB); load huge 6.4 GB MoE experts straight to CPU!
        w_fp = {}
        pfx_b = f"blk.{il}."
        for tname in gg.tensors:
            if tname.startswith(pfx_b):
                sub = tname[len(pfx_b):]
                is_exp_t = sub in ("ffn_up_exps.weight", "ffn_down_exps.weight")
                dt = torch.float32 if (len(gg.tensors[tname].shape_pt) <= 1 or sub.startswith("hc_") or sub.endswith(".bias") or sub == "ssm_a.weight") else torch.bfloat16
                if is_exp_t:
                    # Dequantize MXFP4 on GPU in 64-expert chunks straight into pinned/CPU BF16 (peak ~0.4 GB VRAM!)
                    sh_e = gg.tensors[tname].shape_pt
                    buf_cpu = torch.empty(sh_e, dtype=torch.bfloat16)
                    for e0_c in range(0, sh_e[0], 64):
                        e1_c = min(e0_c + 64, sh_e[0])
                        buf_cpu[e0_c:e1_c].copy_(gg.load_expert_slice(tname, e0_c, e1_c, device=dev, dtype=torch.bfloat16).cpu())
                    w_fp[sub] = buf_cpu
                else:
                    w_fp[sub] = gg.load_tensor(tname, device=dev, dtype=dt)
        w_q = {k: (None if k in ("ffn_up_exps.weight", "ffn_down_exps.weight") else v.clone()) for k, v in w_fp.items()}
        blk_raw: dict[str, torch.Tensor] = {}

        is_gdp = (gg.n_kv_heads_arr[il] == 0)
        has_moe = ("ffn_up_exps.weight" in w_fp)
        has_ffn = ("ffn_norm.weight" in w_fp)

        # V17 Breaker #3C: Exact GL(head_dim) V <-> O Head-Space Hadamard on ungated Full-Attn layers!
        if (not is_gdp) and ("attn_v.weight" in w_fp) and ("attn_output.weight" in w_fp):
            wv_h, wo_h = v11.apply_vo_hadamard(w_fp["attn_v.weight"], w_fp["attn_output.weight"], gg.n_heads, 1, gg.head_dim)
            w_fp["attn_v.weight"] = wv_h
            w_fp["attn_output.weight"] = wo_h
            w_q["attn_v.weight"] = wv_h.clone()
            w_q["attn_output.weight"] = wo_h.clone()

        # --- Step 1: Mixer input projections (Split-Half EB Hessian on `cur`) ---
        half_seq = n_seq // 2
        acc_a = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            cf = wide_read(S_fp[s0:s1].to(dev), w_fp["hc_attn_read.weight"], w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            cq = wide_read(S_q[s0:s1].to(dev), w_q["hc_attn_read.weight"], w_q["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            acc_a.update(cq, cf, is_second_half=((s0 // bs) % 2 == 1))
        Hr_a, Hd_a, Heff_a, _ = acc_a.finalize(gptaq_beta=gptaq_beta)
        in_projs = [sfx for sfx in (("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight") if is_gdp else ("attn_q.weight", "attn_k.weight", "attn_v.weight")) if f"blk.{il}.{sfx}" in alloc]
        if len(devs) == 1 or len(in_projs) <= 1:
            in_fmts = tuple(alloc[f"blk.{il}.{sfx}"] for sfx in in_projs)
            h_cache_a = eng.prepare_projection_cache(Hr_a, in_fmts) if in_fmts else None
            for sfx in in_projs:
                gn = f"blk.{il}.{sfx}"
                fmt = alloc[gn]
                W = w_fp[sfx].float()
                raw, Wq = _quant_v13(eng, fmt, W, Hr_a, Hd_a, Heff_a, sweeps=_sweeps_for(fmt), h_cache=h_cache_a)
                blk_raw[gn] = raw.cpu()
                w_q[sfx] = Wq.to(torch.bfloat16)
            del h_cache_a
        else:
            Hr_ac, Hd_ac, Heff_ac = Hr_a.cpu(), Hd_a.cpu(), Heff_a.cpu()
            items_a = [(sfx, f"blk.{il}.{sfx}", alloc[f"blk.{il}.{sfx}"], w_fp[sfx].float().cpu()) for sfx in in_projs]

            def _proj_worker(d: torch.device, item):
                sfx_k, gn_k, fmt_k, W_c = item
                Wd = W_c.to(d)
                Hr_d, Hd_d, Heff_d = Hr_ac.to(d), Hd_ac.to(d), Heff_ac.to(d)
                f_eng_d = pool.fmt_engine(d)
                hc_d = f_eng_d.prepare_projection_cache(Hr_d, (fmt_k,))
                raw_d, Wq_d = _quant_v13(f_eng_d, fmt_k, Wd, Hr_d, Hd_d, Heff_d, sweeps=_sweeps_for(fmt_k), h_cache=hc_d)
                return (sfx_k, gn_k, raw_d.cpu(), Wq_d.to(torch.bfloat16).cpu())

            for sfx_k, gn_k, raw_c, Wq_c in mgpu.parallel_device_map(devs, _proj_worker, items_a):
                blk_raw[gn_k] = raw_c
                w_q[sfx_k] = Wq_c.to(dev)
        del acc_a, Hr_a, Hd_a, Heff_a

        # --- Step 2: Mixer output projection (Split-Half EB Hessian + Offline Channel Smoothing on GDP ssm_norm!) ---
        o_in = w_fp["attn_output.weight"].shape[1]
        acc_o = v11.SplitHessianAccumulator(o_in, dev)

        # Helper to compute mixer pre-wo activation cleanly
        def mixer_pre_o(S_chunk, ww):
            x = wide_read(S_chunk, ww["hc_attn_read.weight"], ww["attn_norm.weight"], gg.rms_eps)
            B0, T0, _ = x.shape
            if is_gdp:
                # Re-use run_gdp_block up to wo by temporarily replacing wo with identity!
                # Faster: call run_gdp_block logic directly
                h, d, v, r = gg.ssm_n_group, gg.ssm_d_state, gg.ssm_d_inner // gg.ssm_n_group, gg.ssm_householder
                qkv = torch.cat([F.linear(x, ww["attn_q.weight"]), F.linear(x, ww["attn_k.weight"]), F.linear(x, ww["attn_v.weight"])], dim=-1)
                cw = ww["ssm_conv1d.weight"].float()
                mixed = F.silu(F.conv1d(F.pad(qkv.float().transpose(1, 2), (cw.shape[1] - 1, 0)), cw.unsqueeze(1), groups=cw.shape[0])).transpose(1, 2)
                cq, ck, cv = h * d, h * d * r, h * v * r
                q = gdn_l2_norm(mixed[:, :, :cq].view(B0, T0, 1, h, d), 1e-6)
                k = gdn_l2_norm(mixed[:, :, cq : cq + ck].view(B0, T0, r, h, d), 1e-6)
                val = mixed[:, :, cq + ck : cq + ck + cv].view(B0, T0, r, h, v)
                beta = torch.sigmoid(F.linear(x.float(), ww["ssm_beta.weight"].float())).view(B0, T0, r, h)
                g = F.softplus(F.linear(x.float(), ww["ssm_alpha.weight"].float()) + ww["ssm_dt.bias"].float()) * ww["ssm_a.weight"].float()
                if gg.ssm_decay_min < 0.0:
                    g = g.clamp(min=gg.ssm_decay_min, max=0.0)
                q_pad = torch.zeros((B0, T0, r, h, d), device=dev, dtype=torch.float32); q_pad[:, :, r - 1] = q[:, :, 0]
                g_pad = torch.zeros((B0, T0, r, h), device=dev, dtype=torch.float32); g_pad[:, :, 0] = g
                v_pad = F.pad(val.float(), (0, d - v))
                import sm120_deltanet
                out_seq, _ = sm120_deltanet.fast_chunk_gated_delta_rule(
                    q_pad.reshape(B0, T0 * r, h, d), k.reshape(B0, T0 * r, h, d), v_pad.reshape(B0, T0 * r, h, d),
                    g_pad.reshape(B0, T0 * r, h), beta.reshape(B0, T0 * r, h),
                    chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
                )
                out = out_seq.view(B0, T0, r, h, d)[:, :, r - 1, :, :v].reshape(B0, T0, h * v)
                out = out * F.silu(F.linear(x.float(), ww["attn_gate.weight"].float()))
                out = out.view(B0, T0, h, v)
                out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + gg.rms_eps)
                return (out.view(B0, T0, h * v) * ww["ssm_norm.weight"].float()).reshape(-1, o_in)
            else:
                q = F.linear(x, ww["attn_q.weight"]).view(B0, T0, gg.n_heads, gg.head_dim).transpose(1, 2)
                k = F.linear(x, ww["attn_k.weight"]).view(B0, T0, 1, gg.head_dim).transpose(1, 2).expand(B0, gg.n_heads, T0, gg.head_dim)
                v = F.linear(x, ww["attn_v.weight"]).view(B0, T0, 1, gg.head_dim).transpose(1, 2).expand(B0, gg.n_heads, T0, gg.head_dim)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=gg.head_dim ** -0.5)
                return ao.transpose(1, 2).contiguous().reshape(-1, o_in).float()

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            af = mixer_pre_o(S_fp[s0:s1].to(dev), w_fp)
            aq = mixer_pre_o(S_q[s0:s1].to(dev), w_q)
            acc_o.update(aq, af, is_second_half=((s0 // bs) % 2 == 1))
        if is_gdp and "ssm_norm.weight" in w_fp:
            s_o, a_o, _ = v11.select_rmsnorm_smooth_scale(acc_o.act_var(), [w_fp["attn_output.weight"]])
            if a_o > 0.0:
                sn_new, [wo_sm] = v11.apply_smooth_to_weights_and_norm(w_fp["ssm_norm.weight"], s_o, [w_fp["attn_output.weight"]])
                w_fp["ssm_norm.weight"] = sn_new; w_q["ssm_norm.weight"] = sn_new
                w_fp["attn_output.weight"] = wo_sm
                gn_sn = f"blk.{il}.ssm_norm.weight"
                blk_raw[gn_sn] = v11.pack_unquantized_u8(sn_new, gg.tensors[gn_sn].qtype)
                acc_o.apply_channel_scale(s_o)
        Hr_o, Hd_o, Heff_o, _ = acc_o.finalize(gptaq_beta=gptaq_beta)
        gn_o = f"blk.{il}.attn_output.weight"
        fmt_o = alloc[gn_o]
        W_o = w_fp["attn_output.weight"].float()
        raw_o, Woq = _quant_v13(eng, fmt_o, W_o, Hr_o, Hd_o, Heff_o, sweeps=_sweeps_for(fmt_o))
        blk_raw[gn_o] = raw_o.cpu()
        w_q["attn_output.weight"] = Woq.to(torch.bfloat16)
        del acc_o, Hr_o, Hd_o, Heff_o

        # Compute post-mixer streams S_mid_fp and S_mid_q (+ pre-mixer shortcut if MoE!)
        # Note: in nemochonk.cpp line 255: shortcut is read BEFORE mixer write!
        if has_ffn:
            # Save shortcut before updating S_fp/S_q if MoE!
            S_mid_fp = torch.empty_like(S_fp)
            S_mid_q = torch.empty_like(S_q)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                sf0 = S_fp[s0:s1].to(dev); sq0 = S_q[s0:s1].to(dev)
                yf = F.linear(mixer_pre_o(sf0, w_fp).to(torch.bfloat16).view(s1 - s0, seq_len, o_in), w_fp["attn_output.weight"])
                yq = F.linear(mixer_pre_o(sq0, w_q).to(torch.bfloat16).view(s1 - s0, seq_len, o_in), w_q["attn_output.weight"])
                S_mid_fp[s0:s1].copy_(wide_write(sf0, w_fp["hc_attn_mix.weight"], w_fp["hc_attn_write.weight"], yf).cpu())
                S_mid_q[s0:s1].copy_(wide_write(sq0, w_q["hc_attn_mix.weight"], w_q["hc_attn_write.weight"], yq).cpu())

            # FFN input Split-Half EB Hessian + Offline Lossless Channel Smoothing on ffn_norm!
            acc_f = v11.SplitHessianAccumulator(D, dev)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                hf = wide_read(S_mid_fp[s0:s1].to(dev), w_fp["hc_ffn_read.weight"], w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq = wide_read(S_mid_q[s0:s1].to(dev), w_q["hc_ffn_read.weight"], w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                acc_f.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
            ffn_up_key = "ffn_up_shexp.weight" if has_moe else "ffn_up.weight"
            s_f, a_f, _ = v11.select_rmsnorm_smooth_scale(acc_f.act_var(), [w_fp[ffn_up_key]])
            if a_f > 0.0:
                fn_new, [wfu_sm] = v11.apply_smooth_to_weights_and_norm(w_fp["ffn_norm.weight"], s_f, [w_fp[ffn_up_key]])
                w_fp["ffn_norm.weight"] = fn_new; w_q["ffn_norm.weight"] = fn_new
                w_fp[ffn_up_key] = wfu_sm
                gn_fn = f"blk.{il}.ffn_norm.weight"
                blk_raw[gn_fn] = v11.pack_unquantized_u8(fn_new, gg.tensors[gn_fn].qtype)
                acc_f.apply_channel_scale(s_f)
            Hr_f, Hd_f, Heff_f, _ = acc_f.finalize(gptaq_beta=gptaq_beta)
            del acc_f

            if not has_moe:
                # Dense FFN (blk.00, 01, 38, 39): 2-matrix softcap squared-relu!
                gn_u = f"blk.{il}.ffn_up.weight"; fmt_u = alloc[gn_u]
                Wu = w_fp["ffn_up.weight"].float()
                ru, Wuq = _quant_v13(eng, fmt_u, Wu, Hr_f, Hd_f, Heff_f, sweeps=_sweeps_for(fmt_u))
                blk_raw[gn_u] = ru.cpu(); w_q["ffn_up.weight"] = Wuq.to(torch.bfloat16)

                inter_d = w_fp["ffn_down.weight"].shape[1]
                acc_d = v11.SplitHessianAccumulator(inter_d, dev)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    hf = wide_read(S_mid_fp[s0:s1].to(dev), w_fp["hc_ffn_read.weight"], w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                    hq = wide_read(S_mid_q[s0:s1].to(dev), w_q["hc_ffn_read.weight"], w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                    af = softcap_squared_relu(F.linear(hf, w_fp["ffn_up.weight"]), gg.relu_clamp)
                    aq = softcap_squared_relu(F.linear(hq, w_q["ffn_up.weight"]), gg.relu_clamp)
                    acc_d.update(aq, af, is_second_half=((s0 // bs) % 2 == 1))
                Hr_d, Hd_d, Heff_d, _ = acc_d.finalize(gptaq_beta=gptaq_beta)
                gn_d = f"blk.{il}.ffn_down.weight"; fmt_d = alloc[gn_d]
                Wd = w_fp["ffn_down.weight"].float()
                rd, Wdq = _quant_v13(eng, fmt_d, Wd, Hr_d, Hd_d, Heff_d, sweeps=_sweeps_for(fmt_d))
                blk_raw[gn_d] = rd.cpu(); w_q["ffn_down.weight"] = Wdq.to(torch.bfloat16)
                del acc_d, Hr_d, Hd_d, Heff_d
            else:
                # 3a. Shared expert (ffn_up_shexp + ffn_down_shexp)
                gn_su = f"blk.{il}.ffn_up_shexp.weight"; fmt_su = alloc[gn_su]
                Wsu = w_fp["ffn_up_shexp.weight"].float()
                rsu, Wsuq = _quant_v13(eng, fmt_su, Wsu, Hr_f, Hd_f, Heff_f, sweeps=_sweeps_for(fmt_su))
                blk_raw[gn_su] = rsu.cpu(); w_q["ffn_up_shexp.weight"] = Wsuq.to(torch.bfloat16)

                inter_sh = w_fp["ffn_down_shexp.weight"].shape[1]
                acc_sd = v11.SplitHessianAccumulator(inter_sh, dev)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    hf = wide_read(S_mid_fp[s0:s1].to(dev), w_fp["hc_ffn_read.weight"], w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                    hq = wide_read(S_mid_q[s0:s1].to(dev), w_q["hc_ffn_read.weight"], w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                    af = softcap_squared_relu(F.linear(hf, w_fp["ffn_up_shexp.weight"]), gg.relu_clamp)
                    aq = softcap_squared_relu(F.linear(hq, w_q["ffn_up_shexp.weight"]), gg.relu_clamp)
                    acc_sd.update(aq, af, is_second_half=((s0 // bs) % 2 == 1))
                Hr_sd, Hd_sd, Heff_sd, _ = acc_sd.finalize(gptaq_beta=gptaq_beta)
                gn_sd = f"blk.{il}.ffn_down_shexp.weight"; fmt_sd = alloc[gn_sd]
                Wsd = w_fp["ffn_down_shexp.weight"].float()
                rsd, Wsdq = _quant_v13(eng, fmt_sd, Wsd, Hr_sd, Hd_sd, Heff_sd, sweeps=_sweeps_for(fmt_sd))
                blk_raw[gn_sd] = rsd.cpu(); w_q["ffn_down_shexp.weight"] = Wsdq.to(torch.bfloat16)
                del acc_sd, Hr_sd, Hd_sd, Heff_sd

                # 3b. Latent down projection (Split-Half EB + Offline Channel Smoothing on ffn_pre_exp_norm!)
                acc_sc = v11.SplitHessianAccumulator(D, dev)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    rf = wide_read(S_fp[s0:s1].to(dev), w_fp["hc_moe_read.weight"], w_fp["ffn_pre_exp_norm.weight"], gg.rms_eps).reshape(-1, D)
                    rq = wide_read(S_q[s0:s1].to(dev), w_q["hc_moe_read.weight"], w_q["ffn_pre_exp_norm.weight"], gg.rms_eps).reshape(-1, D)
                    acc_sc.update(rq, rf, is_second_half=((s0 // bs) % 2 == 1))
                s_sc, a_sc, _ = v11.select_rmsnorm_smooth_scale(acc_sc.act_var(), [w_fp["ffn_latent_down.weight"]])
                if a_sc > 0.0:
                    pen_new, [wld_sm, wgi_sm] = v11.apply_smooth_to_weights_and_norm(
                        w_fp["ffn_pre_exp_norm.weight"], s_sc, [w_fp["ffn_latent_down.weight"], w_fp["ffn_gate_inp.weight"]]
                    )
                    w_fp["ffn_pre_exp_norm.weight"] = pen_new; w_q["ffn_pre_exp_norm.weight"] = pen_new
                    w_fp["ffn_latent_down.weight"] = wld_sm
                    w_fp["ffn_gate_inp.weight"] = wgi_sm; w_q["ffn_gate_inp.weight"] = wgi_sm
                    gn_pen = f"blk.{il}.ffn_pre_exp_norm.weight"
                    gn_gi = f"blk.{il}.ffn_gate_inp.weight"
                    blk_raw[gn_pen] = v11.pack_unquantized_u8(pen_new, gg.tensors[gn_pen].qtype)
                    blk_raw[gn_gi] = v11.pack_unquantized_u8(wgi_sm, gg.tensors[gn_gi].qtype)
                    acc_sc.apply_channel_scale(s_sc)
                Hr_sc, Hd_sc, Heff_sc, _ = acc_sc.finalize(gptaq_beta=gptaq_beta)
                gn_ld = f"blk.{il}.ffn_latent_down.weight"; fmt_ld = alloc[gn_ld]
                Wld = w_fp["ffn_latent_down.weight"].float()
                rld, Wldq = _quant_v13(eng, fmt_ld, Wld, Hr_sc, Hd_sc, Heff_sc, sweeps=_sweeps_for(fmt_ld))
                blk_raw[gn_ld] = rld.cpu(); w_q["ffn_latent_down.weight"] = Wldq.to(torch.bfloat16)
                del acc_sc, Hr_sc, Hd_sc, Heff_sc

                # 3c. Gather latent inputs (768-dim: only 390 MB CPU!) & routing for all 512 experts
                lat = gg.moe_latent
                zq_all = torch.empty((N_tok, lat), dtype=torch.bfloat16)
                zf_all = torch.empty((N_tok, lat), dtype=torch.bfloat16)
                top_idx_all = torch.empty((N_tok, gg.n_expert_used), dtype=torch.int32)
                top_w_all = torch.empty((N_tok, gg.n_expert_used), dtype=torch.float32)
                H_lat = torch.zeros((lat, lat), device=dev, dtype=torch.float32)
                H_lat_fq = torch.zeros((lat, lat), device=dev, dtype=torch.float32)

                gate_w = w_q["ffn_gate_inp.weight"].float()
                bias_e = w_q["exp_probs_b.bias"].float()
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    t0_i, t1_i = s0 * seq_len, s1 * seq_len
                    rf = wide_read(S_fp[s0:s1].to(dev), w_fp["hc_moe_read.weight"], w_fp["ffn_pre_exp_norm.weight"], gg.rms_eps).reshape(-1, D)
                    rq = wide_read(S_q[s0:s1].to(dev), w_q["hc_moe_read.weight"], w_q["ffn_pre_exp_norm.weight"], gg.rms_eps).reshape(-1, D)
                    zf = F.linear(rf, w_fp["ffn_latent_down.weight"])
                    zq = F.linear(rq, w_q["ffn_latent_down.weight"])
                    zf_all[t0_i:t1_i].copy_(zf.cpu()); zq_all[t0_i:t1_i].copy_(zq.cpu())
                    H_lat.addmm_(zq.float().T, zq.float(), alpha=1.0 / N_tok)
                    H_lat_fq.addmm_(zf.float().T, zq.float(), alpha=1.0 / N_tok)
                    probs = torch.sigmoid(F.linear(rq.float(), gate_w))
                    sel = probs + bias_e
                    ti = torch.topk(sel, k=gg.n_expert_used, dim=-1, sorted=False).indices
                    tw = probs.gather(1, ti)
                    if gg.weights_norm:
                        tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-20)
                    tw = tw * gg.routed_scale
                    top_idx_all[t0_i:t1_i].copy_(ti.to(torch.int32).cpu())
                    top_w_all[t0_i:t1_i].copy_(tw.cpu())

                flat_e = top_idx_all.reshape(-1)
                flat_w = top_w_all.reshape(-1)
                flat_t = torch.arange(N_tok, dtype=torch.int32).unsqueeze(1).expand(N_tok, gg.n_expert_used).reshape(-1)
                order = torch.argsort(flat_e)
                e_sorted = flat_e[order]
                t_sorted = flat_t[order].long()
                p_sorted = flat_w[order]
                counts = torch.bincount(e_sorted, minlength=gg.n_expert).tolist()
                offsets = [0]
                for c in counts:
                    offsets.append(offsets[-1] + c)

                fmt_eu = alloc[f"blk.{il}.ffn_up_exps.weight"]
                fmt_ed = alloc[f"blk.{il}.ffn_down_exps.weight"]
                W_up_cpu = w_fp["ffn_up_exps.weight"]
                W_dn_cpu = w_fp["ffn_down_exps.weight"]
                torch.cuda.empty_cache()

                # 3d. Quantize all routed experts across 1+ local GPUs (Gold Qwen4 gamma=2 router weights + EB blend!)
                t_exp = time.time()
                if len(devs) == 1 or (fmt_eu == "MXFP4" and fmt_ed == "MXFP4"):
                    raw_up_all, raw_dn_all, Wuq_all, Wdq_all = quantize_nemochonk_experts_slice_local(
                        eng,
                        W_up_cpu, W_dn_cpu,
                        zq_all, zf_all, H_lat, H_lat_fq,
                        t_sorted, offsets,
                        fmt_eu, fmt_ed, gptaq_beta=gptaq_beta, relu_clamp=gg.relu_clamp,
                        sorted_prob_slice=p_sorted,
                    )
                    mode_tag = "native MXFP4 passthrough" if (fmt_eu == "MXFP4" and fmt_ed == "MXFP4") else "local"
                else:
                    H_lat_cpu = H_lat.cpu()
                    H_lat_fq_cpu = H_lat_fq.cpu()
                    shards = mgpu.shard_range(gg.n_expert, len(devs))

                    def _exp_worker(d: torch.device, rng_e: tuple[int, int]):
                        e0, e1 = rng_e
                        tok0, tok1 = offsets[e0], offsets[e1]
                        sub_offs = [offsets[e] - tok0 for e in range(e0, e1 + 1)]
                        return quantize_nemochonk_experts_slice_local(
                            pool.fmt_engine(d),
                            W_up_cpu[e0:e1], W_dn_cpu[e0:e1],
                            zq_all, zf_all, H_lat_cpu.to(d), H_lat_fq_cpu.to(d),
                            t_sorted[tok0:tok1], sub_offs,
                            fmt_eu, fmt_ed, gptaq_beta=gptaq_beta, relu_clamp=gg.relu_clamp,
                            sorted_prob_slice=p_sorted[tok0:tok1],
                        )

                    shard_res = mgpu.parallel_device_map(devs, _exp_worker, shards)
                    raw_up_all = None if fmt_eu == "MXFP4" else torch.cat([r[0] for r in shard_res], dim=0)
                    raw_dn_all = None if fmt_ed == "MXFP4" else torch.cat([r[1] for r in shard_res], dim=0)
                    Wuq_all = W_up_cpu if fmt_eu == "MXFP4" else torch.cat([r[2] for r in shard_res], dim=0)
                    Wdq_all = W_dn_cpu if fmt_ed == "MXFP4" else torch.cat([r[3] for r in shard_res], dim=0)
                    mode_tag = f"{len(devs)}-GPU parallel"

                if raw_up_all is not None:
                    blk_raw[f"blk.{il}.ffn_up_exps.weight"] = raw_up_all
                if raw_dn_all is not None:
                    blk_raw[f"blk.{il}.ffn_down_exps.weight"] = raw_dn_all
                print(f"    [MoE L{il:02d}] 512 experts ({fmt_eu}/{fmt_ed}) in {time.time()-t_exp:.1f}s ({mode_tag})", flush=True)

                # 3e. Quantize ffn_latent_up using exact routed output Hessian (post-ffn_routed_norm)!
                # Accumulate routed_acc directly on GPU (eliminates 1024 CPU index_add_ stalls & duplicate MXFP4 copies!)
                lat_fp_acc = torch.zeros((N_tok, lat), device=dev, dtype=torch.float32)
                lat_q_acc = torch.zeros((N_tok, lat), device=dev, dtype=torch.float32)
                zq_dev = zq_all.to(dev, non_blocking=True)
                zf_dev = zf_all.to(dev, non_blocking=True)
                t_sorted_dev = t_sorted.to(dev, non_blocking=True)
                flat_w_dev = top_w_all.reshape(-1)[order].to(dev, non_blocking=True)
                same_up = (Wuq_all is W_up_cpu)
                same_dn = (Wdq_all is W_dn_cpu)
                for ei in range(gg.n_expert):
                    p0, p1 = offsets[ei], offsets[ei + 1]
                    if p0 == p1:
                        continue
                    toks = t_sorted_dev[p0:p1]
                    wts = flat_w_dev[p0:p1].unsqueeze(-1)
                    wu_fp_e = W_up_cpu[ei].to(dev, non_blocking=True)
                    wd_fp_e = W_dn_cpu[ei].to(dev, non_blocking=True)
                    wu_q_e = wu_fp_e if same_up else Wuq_all[ei].to(dev, non_blocking=True)
                    wd_q_e = wd_fp_e if same_dn else Wdq_all[ei].to(dev, non_blocking=True)
                    # Q expert
                    zq = zq_dev.index_select(0, toks)
                    aq = softcap_squared_relu(F.linear(zq, wu_q_e), gg.relu_clamp)
                    yq = F.linear(aq, wd_q_e).float() * wts
                    lat_q_acc.index_add_(0, toks, yq)
                    # FP expert
                    zf = zf_dev.index_select(0, toks)
                    af = softcap_squared_relu(F.linear(zf, wu_fp_e), gg.relu_clamp)
                    yf = F.linear(af, wd_fp_e).float() * wts
                    lat_fp_acc.index_add_(0, toks, yf)
                del zq_dev, zf_dev, t_sorted_dev, flat_w_dev

                acc_lu = v11.SplitHessianAccumulator(lat, dev)
                rn_w = w_fp["ffn_routed_norm.weight"]
                for t0_i in range(0, N_tok, 8192):
                    t1_i = min(t0_i + 8192, N_tok)
                    lf = rms_norm(lat_fp_acc[t0_i:t1_i].to(torch.bfloat16), rn_w, gg.rms_eps)
                    lq = rms_norm(lat_q_acc[t0_i:t1_i].to(torch.bfloat16), rn_w, gg.rms_eps)
                    acc_lu.update(lq, lf, is_second_half=((t0_i // 8192) % 2 == 1))
                Hr_lu, Hd_lu, Heff_lu, _ = acc_lu.finalize(gptaq_beta=gptaq_beta)
                gn_lu = f"blk.{il}.ffn_latent_up.weight"; fmt_lu = alloc[gn_lu]
                Wlu = w_fp["ffn_latent_up.weight"].float()
                rlu, Wluq = _quant_v13(eng, fmt_lu, Wlu, Hr_lu, Hd_lu, Heff_lu, sweeps=_sweeps_for(fmt_lu))
                blk_raw[gn_lu] = rlu.cpu(); w_q["ffn_latent_up.weight"] = Wluq.to(torch.bfloat16)
                del acc_lu, Hr_lu, Hd_lu, Heff_lu

                # Advance S_fp and S_q directly using precomputed lat_fp_acc / lat_q_acc + shared expert (saves a full 512-expert pass!)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    t0_i, t1_i = s0 * seq_len, s1 * seq_len
                    smf = S_mid_fp[s0:s1].to(dev); smq = S_mid_q[s0:s1].to(dev)
                    hf = wide_read(smf, w_fp["hc_ffn_read.weight"], w_fp["ffn_norm.weight"], gg.rms_eps)
                    hq = wide_read(smq, w_q["hc_ffn_read.weight"], w_q["ffn_norm.weight"], gg.rms_eps)
                    sh_f = F.linear(softcap_squared_relu(F.linear(hf, w_fp["ffn_up_shexp.weight"]), gg.relu_clamp), w_fp["ffn_down_shexp.weight"])
                    sh_q = F.linear(softcap_squared_relu(F.linear(hq, w_q["ffn_up_shexp.weight"]), gg.relu_clamp), w_q["ffn_down_shexp.weight"])
                    rt_f = F.linear(rms_norm(lat_fp_acc[t0_i:t1_i].to(torch.bfloat16), rn_w, gg.rms_eps), w_fp["ffn_latent_up.weight"]).view(s1 - s0, seq_len, D)
                    rt_q = F.linear(rms_norm(lat_q_acc[t0_i:t1_i].to(torch.bfloat16), rn_w, gg.rms_eps), w_q["ffn_latent_up.weight"]).view(s1 - s0, seq_len, D)
                    S_fp[s0:s1].copy_(wide_write(smf, w_fp["hc_ffn_mix.weight"], w_fp["hc_ffn_write.weight"], sh_f + rt_f).cpu())
                    S_q[s0:s1].copy_(wide_write(smq, w_q["hc_ffn_mix.weight"], w_q["hc_ffn_write.weight"], sh_q + rt_q).cpu())
                del lat_fp_acc, lat_q_acc, zq_all, zf_all, top_idx_all, top_w_all, Wuq_all, Wdq_all, W_up_cpu, W_dn_cpu

            if not has_moe:
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    smf = S_mid_fp[s0:s1].to(dev); smq = S_mid_q[s0:s1].to(dev)
                    yf = run_dense_ffn(wide_read(smf, w_fp["hc_ffn_read.weight"], w_fp["ffn_norm.weight"], gg.rms_eps), w_fp, gg.relu_clamp)
                    yq = run_dense_ffn(wide_read(smq, w_q["hc_ffn_read.weight"], w_q["ffn_norm.weight"], gg.rms_eps), w_q, gg.relu_clamp)
                    S_fp[s0:s1].copy_(wide_write(smf, w_fp["hc_ffn_mix.weight"], w_fp["hc_ffn_write.weight"], yf).cpu())
                    S_q[s0:s1].copy_(wide_write(smq, w_q["hc_ffn_mix.weight"], w_q["hc_ffn_write.weight"], yq).cpu())
            del S_mid_fp, S_mid_q, Hr_f, Hd_f, Heff_f
        else:
            # Mixer-only block (blk.02, 06, 11, 16, 21, 26, 31, 35)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                sf0 = S_fp[s0:s1].to(dev); sq0 = S_q[s0:s1].to(dev)
                yf = F.linear(mixer_pre_o(sf0, w_fp).to(torch.bfloat16).view(s1 - s0, seq_len, o_in), w_fp["attn_output.weight"])
                yq = F.linear(mixer_pre_o(sq0, w_q).to(torch.bfloat16).view(s1 - s0, seq_len, o_in), w_q["attn_output.weight"])
                S_fp[s0:s1].copy_(wide_write(sf0, w_fp["hc_attn_mix.weight"], w_fp["hc_attn_write.weight"], yf).cpu())
                S_q[s0:s1].copy_(wide_write(sq0, w_q["hc_attn_mix.weight"], w_q["hc_attn_write.weight"], yq).cpu())

        # Save quantized block tensor bytes; only dump the 12.9 GB running_streams.pt every `stream_ckpt_every` blocks
        # (saving 12.9 GB every block = 515 GB/tier throttles GCE Persistent Disk IOPS down to ~35 MB/s!)
        tmp_blk = blk_ckpt.with_suffix(".pt.tmp")
        torch.save(blk_raw, tmp_blk)
        os.replace(tmp_blk, blk_ckpt)
        if stream_ckpt_every > 0 and ((il + 1) % stream_ckpt_every == 0) and (il + 1 < gg.n_trunk):
            tmp_st = state_pt.with_suffix(".pt.tmp")
            torch.save({"next_il": il + 1, "S_fp": S_fp, "S_q": S_q}, tmp_st)
            os.replace(tmp_st, state_pt)

        del w_fp, w_q, blk_raw
        torch.cuda.empty_cache()
        print(f"  [NemoChonk S1:{tier_name}] Block {il:02d}/{gg.n_trunk-1} ({'GDP' if is_gdp else 'DSA'}{'+MoE' if has_moe else ('+Dense' if has_ffn else '')}) in {time.time()-t_l:.1f}s | elapsed={(time.time()-t_all)/60:.1f}m", flush=True)

    # Quantize output.weight with full correlated D x D EB Hessian CD-VP + GPTAQ!
    hc_head = gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    acc_lm = v11.SplitHessianAccumulator(D, dev)
    for s0 in range(0, n_seq, bs):
        s1 = min(s0 + bs, n_seq)
        hf_l = wide_read(S_fp[s0:s1].to(dev), hc_head, out_norm, gg.rms_eps).reshape(-1, D)
        hq_l = wide_read(S_q[s0:s1].to(dev), hc_head, out_norm, gg.rms_eps).reshape(-1, D)
        acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs) % 2 == 1))
    Hr_lm, Hd_lm, Heff_lm, _ = acc_lm.finalize(gptaq_beta=gptaq_beta)
    out_w_cpu = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
    fmt_lm = alloc["output.weight"]
    lm_chunks = []
    hc_lm = eng.prepare_projection_cache(Hr_lm, (fmt_lm,))
    for r0 in range(0, out_w_cpu.shape[0], 16384):
        r1 = min(r0 + 16384, out_w_cpu.shape[0])
        W_c = out_w_cpu[r0:r1].to(dev, dtype=torch.float32)
        rc, _ = _quant_v13(eng, fmt_lm, W_c, Hr_lm, Hd_lm, Heff_lm, sweeps=_sweeps_for(fmt_lm), h_cache=hc_lm)
        lm_chunks.append(rc.cpu())
    del acc_lm, Hr_lm, Hd_lm, Heff_lm
    raw_lm = torch.cat(lm_chunks, dim=0)
    del lm_chunks, out_w_cpu, S_fp, S_q

    # Assemble final stock GGUF cleanly from per-block checkpoints!
    print(f"[NemoChonk S1:{tier_name}] Assembling final GGUF -> {out_gguf}...", flush=True)
    replace_types = {k: q4f.FORMAT_META_QWEN4[f]["id"] for k, f in alloc.items() if f != "MXFP4"}
    staging = out_gguf.with_suffix(".gguf.partial")
    if staging.exists():
        staging.unlink()
    writer = b3.AsyncGGUFWriter(str(gguf_path), str(staging), replace_types)
    emb_p = ckpt_dir / "token_embd.pt"
    emb_raw = torch.load(emb_p, map_location="cpu", weights_only=True)
    writer.write_tensor("token_embd.weight", emb_raw)
    del emb_raw
    if str(ckpt_dir).startswith("/dev/shm"):
        emb_p.unlink(missing_ok=True)
    for il in range(gg.n_trunk):
        bp = ckpt_dir / f"blk_{il:02d}.pt"
        blk_raw = torch.load(bp, map_location="cpu", weights_only=True)
        for gn, raw in blk_raw.items():
            writer.write_tensor(gn, raw)
        del blk_raw
        if str(ckpt_dir).startswith("/dev/shm"):
            bp.unlink(missing_ok=True)
    writer.write_tensor("output.weight", raw_lm)
    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    print(f"[NemoChonk S1:{tier_name}] COMPLETE: {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t_all)/60:.1f} min!", flush=True)
    return out_gguf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="IQ3_XXS")
    ap.add_argument("--alloc-json", type=Path, default=None)
    ap.add_argument("--n-calib-seqs", type=int, default=512)
    ap.add_argument("--stream-ckpt-every", type=int, default=10)
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--devices", type=int, nargs="+", default=None)
    args = ap.parse_args()
    devs = mgpu.resolve_devices(args.devices, multi_gpu=args.multi_gpu)
    mgpu.announce_multi_gpu(devs)
    ap_path = args.alloc_json or (DEFAULT_ALLOC_DIR / f"nemochonk_alloc_{args.tier}.json")
    run_nemochonk_stage1(
        args.tier, ap_path,
        n_calib_seqs=args.n_calib_seqs,
        stream_ckpt_every=args.stream_ckpt_every,
        devices=devs,
    )
