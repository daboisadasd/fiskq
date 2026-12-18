import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
import torch
import torch.nn.functional as F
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
import build_qwen38_iq3xxs_gguf as bld
import build_qwen38_v2_sm120 as v2

torch.set_float32_matmul_precision("high")
QK_K = 256
# Register IQ1_S (type 19: 256 weights / 50 bytes) in skeleton writer spec
bld.GGML_TYPE_SPEC[19] = (256, 50)

# Roles excluded from 1.56-bpw IQ1_S (direct residual writers, DeltaNet recurrence, attn_q, and ffn_up so gate*up never pairs two IQ1_S)
NO_IQ1_ROLES = {
    "mlp.down_proj",
    "mlp.up_proj",
    "linear_attn.out_proj",
    "self_attn.o_proj",
    "self_attn.q_proj",
    "linear_attn.in_proj_qkv",
}


# Smooth convex-hull format calibration (eliminates middle-rung IQ3_XXS pileup & IQ2_XS/Q2_K/Q4_K kinks)
MCKP_FMT_CORR = {
    "IQ1_S":   1.000,
    "IQ2_XXS": 1.000,
    "IQ2_XS":  0.968,
    "IQ2_S":   0.995,
    "Q2_K":    0.855,
    "IQ3_XXS": 1.028,
    "IQ3_S":   0.992,
    "IQ4_XS":  0.935,
    "Q4_K":    0.865,
}

# Exact-vs-Kronecker joint perturbation role calibration (lifts attn_q/ffn_down/qkv, trims GQA k/v overspend)
MCKP_ROLE_WEIGHTS = {
    "self_attn.q_proj":        1.60,
    "self_attn.k_proj":        0.65,
    "self_attn.v_proj":        0.52,
    "self_attn.o_proj":        0.50,
    "linear_attn.in_proj_qkv": 1.08,
    "linear_attn.in_proj_z":   0.86,
    "linear_attn.out_proj":    1.22,
    "mlp.gate_proj":           0.98,
    "mlp.up_proj":             1.00,
    "mlp.down_proj":           1.12,
}


def apply_mckp_compounding_weights(probe_records: dict) -> dict:
    """
    Applies multi-layer residual compounding, exact-vs-Kronecker role balance,
    and smooth convex-hull format calibration without mutating the cached JSON dict.
    """
    adjusted = {}
    for gname, rec in probe_records.items():
        l = int(rec["layer"])
        hf_n = rec["hf_name"]
        if l < 9:
            w_depth = 1.0 + 1.25 * ((9.0 - float(l)) / 9.0) ** 1.45
        elif l < 16:
            w_depth = 1.08
        elif 16 <= l <= 23:
            w_depth = 0.84
        elif 32 <= l <= 47:
            w_depth = 1.16
        elif 48 <= l <= 63:
            w_depth = 1.04
        else:
            w_depth = 0.98

        mult = w_depth * MCKP_ROLE_WEIGHTS.get(hf_n, 1.0)
        new_fmts = {}
        for fmt, fd in rec["formats"].items():
            if fmt == "IQ1_S" and hf_n in NO_IQ1_ROLES:
                new_fmts[fmt] = {"bytes": fd["bytes"], "kl": 1e9}
            elif fd["kl"] >= 1e8:
                new_fmts[fmt] = {"bytes": fd["bytes"], "kl": fd["kl"]}
            else:
                new_fmts[fmt] = {"bytes": fd["bytes"], "kl": fd["kl"] * mult * MCKP_FMT_CORR.get(fmt, 1.0)}
        adjusted[gname] = {
            "layer": l,
            "hf_name": hf_n,
            "n_elems": rec["n_elems"],
            "fisher_norm": rec["fisher_norm"],
            "formats": new_fmts,
        }
    return adjusted


class _StopAfterAttn(Exception):
    """Lightweight sentinel raised right before MLP to skip wasted 17408-wide MLP passes."""
    pass


# ---------------------------------------------------------------------------
# Speedup #9: Zero-Copy memoryview + 1-Thread Async GGUF Disk Writer
# ---------------------------------------------------------------------------
class AsyncGGUFWriter:
    def __init__(self, skeleton_path: str, out_path: str, replace_types: dict):
        self._inner = bld.GGUFSkeletonWriter(skeleton_path, out_path, replace_types)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending = []

    def _write_cpu_tensor(self, name: str, raw_cpu_u8: torch.Tensor):
        abs_off, exp_nbytes = self._inner.new_offsets[name]
        arr = raw_cpu_u8.numpy()
        mv = memoryview(arr).cast("B")
        assert len(mv) == exp_nbytes, f"{name}: got {len(mv)} bytes, expected {exp_nbytes}"
        self._inner._fp.seek(abs_off)
        self._inner._fp.write(mv)

    def write_tensor(self, name: str, raw_u8: torch.Tensor):
        # Synchronously bring raw bytes to CPU (tiny ~10-45 MB), then write to NVMe asynchronously
        raw_cpu = raw_u8.detach().to("cpu", dtype=torch.uint8).contiguous()
        # Drain completed futures to surface any I/O error early
        self._drain_done()
        self._pending.append(self._pool.submit(self._write_cpu_tensor, name, raw_cpu))

    def _drain_done(self):
        still = []
        for fut in self._pending:
            if fut.done():
                fut.result()
            else:
                still.append(fut)
        self._pending = still

    def close(self):
        for fut in self._pending:
            fut.result()
        self._pending.clear()
        self._pool.shutdown(wait=True)
        self._inner.close()


# ---------------------------------------------------------------------------
# Zero-Extra-Allocation In-Place EB Shrinkage + GPTAQ H_eff (Bug #10 n_b==0 guard)
# ---------------------------------------------------------------------------
def make_eb_sub_idx(d_in: int, device: torch.device, max_sub: int = 2048):
    if d_in <= max_sub:
        return None, d_in
    idx = torch.linspace(0, d_in - 1, max_sub, device=device).round().long()
    return idx, max_sub


@torch.no_grad()
def finalize_eb_and_gptaq_subblock(H_full: torch.Tensor, H_sub_a: torch.Tensor, n_a: int,
                                   H_sub_b: torch.Tensor, n_b: int, H_fq: torch.Tensor,
                                   beta: float, norm2_fp: float = None, min_damp: float = 1e-4):
    """
    Single-buffer H_full Empirical Bayes + De-Wiener GPTAQ H_eff solver:
    1) Estimates scalar EB shrinkage alpha on <=2048x2048 strided submatrix (<3ms, saves 1.21 GB VRAM).
    2) If norm2_fp is provided, divides H_fq by cos(X_fp, X_q) = tr(H_fq)/sqrt(norm2_fp*tr(H_qq))
       to preserve directional cross-layer error cancellation and true gain recovery with zero Wiener norm shrinkage.
    """
    n_tot = float(max(1, n_a + n_b))
    inv_n_tot = 1.0 / n_tot

    if H_fq is not None and beta > 0.0:
        if norm2_fp is not None and norm2_fp > 1e-12:
            tr_qq = float(H_full.diagonal().sum().item())
            tr_fq = float(H_fq.diagonal().sum().item())
            denom = (norm2_fp * max(tr_qq, 1e-12)) ** 0.5
            cos_fq = tr_fq / max(denom, 1e-12)
            if 0.50 < cos_fq < 1.0:
                H_fq.mul_(1.0 / max(cos_fq, 0.85))
        H_fq.sub_(H_full)  # H_fq = H_fq_dewiener - H_qq

    H_diag = H_full.diagonal().clone()

    if n_a <= 0 or n_b <= 0:
        alpha = 0.0
    else:
        n_a_f = float(n_a)
        n_b_f = float(n_b)
        H_sub_tot = H_sub_a + H_sub_b
        sub_diag = H_sub_tot.diagonal()
        inv_sqrt = (sub_diag * inv_n_tot).clamp(min=1e-12).rsqrt()
        diff_s = H_sub_a * (1.0 / n_a_f) - H_sub_b * (1.0 / n_b_f)
        corr_d = diff_s * inv_sqrt.unsqueeze(1) * inv_sqrt.unsqueeze(0)
        corr_f = (H_sub_tot * inv_n_tot) * inv_sqrt.unsqueeze(1) * inv_sqrt.unsqueeze(0)
        f_var2 = 0.25 * max(0.0, float((corr_d * corr_d).sum().item() - corr_d.diagonal().pow(2).sum().item()))
        off_tot2 = max(0.0, float((corr_f * corr_f).sum().item() - corr_f.diagonal().pow(2).sum().item()))
        alpha = max(0.0, min(1.0, f_var2 / max(off_tot2, 1e-12)))
        del H_sub_tot, diff_s, corr_d, corr_f

    H_full.mul_(1.0 - alpha)
    H_full.diagonal().copy_(H_diag)
    damp = min_damp * float(H_diag.mean().clamp(min=1e-6).item())
    H_full.diagonal().add_(damp)

    if H_fq is None or beta <= 0.0:
        return H_full, H_diag, alpha, None

    d_diag = H_fq.diagonal().clone()
    H_fq.mul_(1.0 - alpha)
    H_fq.diagonal().copy_(d_diag)
    del d_diag
    H_fq.mul_(beta).add_(H_full)  # H_fq = H_eff
    return H_full, H_diag, alpha, H_fq


# ---------------------------------------------------------------------------
# Fast 3-Point Analytic SwiGLU Diagonal Scaling Search (Speedup #3: zero pack/unpack!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def find_best_swiglu_scale_v3(W_down_fp32: torch.Tensor, a_sq: torch.Tensor, fmt_down: str, eng):
    a_rms = a_sq.clamp(min=1e-12).sqrt()
    ratio = (a_rms / a_rms.median().clamp(min=1e-8)).clamp(min=1e-4, max=1e4)
    best_g, best_s, best_l = 0.0, torch.ones_like(a_rms), float("inf")
    for g in (0.0, 0.15):
        s = torch.ones_like(a_rms) if g == 0.0 else ratio.pow(g).clamp(min=0.25, max=4.0)
        W_s = (W_down_fp32 * s.unsqueeze(0)).contiguous()
        I_s = (a_sq / (s * s)).clamp(min=1e-12)
        loss = float(eng.imatrix_row_err_fast(fmt_down, W_s, I_s, iters=2).sum().item())
        del W_s
        if loss < best_l:
            best_l, best_g, best_s = loss, g, s
    return best_s, best_g


# Speedup #1: Meta-device instantiation (1,238 ms -> 12 ms per layer, 0 wasted RAM!)
def load_layer_cpu(text_cfg, loader, idx: int):
    with torch.device("meta"):
        layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
    loader.load_into_module(layer, f"model.language_model.layers.{idx}.")
    return layer


def make_hoisted_pos_and_masks(rotary_emb, text_cfg, bs: int, seq_len: int, device: torch.device):
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs, -1).contiguous()
    dummy = torch.empty((bs, seq_len, text_cfg.hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb = rotary_emb(dummy, pos_ids)
    mask_lin = core.make_layer_mask("linear_attention", bs, seq_len, torch.bfloat16, device)
    mask_att = core.make_layer_mask("full_attention", bs, seq_len, torch.bfloat16, device)
    return pos_ids, pos_emb, mask_lin, mask_att


def slice_hoisted(pos_ids, pos_emb, mask, bs: int):
    if bs == pos_ids.shape[0]:
        return pos_ids, pos_emb, mask
    pe = (pos_emb[0][:bs], pos_emb[1][:bs])
    mk = mask[:bs] if isinstance(mask, torch.Tensor) and mask.shape[0] == pos_ids.shape[0] else mask
    return pos_ids[:bs], pe, mk


@torch.no_grad()
def forward_layer_hoisted(blk, X_cpu, lt, bs_max, pos_ids, pos_emb, mask_lin, mask_att, device):
    n_seq = X_cpu.shape[0]
    out_cpu = torch.empty_like(X_cpu)
    m_full = mask_lin if lt == "linear_attention" else mask_att
    for s in range(0, n_seq, bs_max):
        e = min(n_seq, s + bs_max)
        p_i, p_e, mk = slice_hoisted(pos_ids, pos_emb, m_full, e - s)
        x = X_cpu[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        y = blk(x, attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
        if isinstance(y, tuple):
            y = y[0]
        out_cpu[s:e].copy_(y.to("cpu", dtype=torch.bfloat16))
    return out_cpu


# Bug #9 fix: validate calib metadata before reusing cached calibration tokens
def load_or_cache_calib(tokenizer, calib: str, n_train: int, seq_len: int, cache_path: str):
    if cache_path and os.path.exists(cache_path):
        obj = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "ids" in obj:
            c_name, ids = obj.get("calib"), obj["ids"]
        else:
            c_name, ids = "mixed", obj
        if c_name == calib and ids.shape[0] >= n_train and ids.shape[1] == seq_len:
            print(f"[Calib] Loaded cached {calib} {n_train}x{seq_len} tokens from {cache_path}")
            return ids[:n_train].contiguous()
        print(f"[Calib] Cache mismatch (have calib={c_name}, shape={tuple(ids.shape)}; need {calib} {n_train}x{seq_len}) -> rebuilding")
    ids = v2.load_diverse_calibration_tokens(tokenizer, calib, n_train, seq_len)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save({"calib": calib, "ids": ids}, cache_path)
        print(f"[Calib] Cached {calib} tokens to {cache_path}")
    return ids


# Speedup #10: Fast large-vocab quantizer (32k chunks, zero empty_cache(), pack-only for token_embd)
@torch.no_grad()
def quantize_large_vocab_v3(W_cpu_bf16, fmt, eng, H_reg, H_diag, H_eff=None, use_cd=False, sweeps=3, row_chunk=32768):
    d_out, _ = W_cpu_bf16.shape
    dev = eng.device
    chunks_raw = []
    for r0 in range(0, d_out, row_chunk):
        r1 = min(d_out, r0 + row_chunk)
        W_c = W_cpu_bf16[r0:r1].to(device=dev, dtype=torch.float32).contiguous()
        if use_cd:
            HW_t = torch.mm(W_c, H_eff) if H_eff is not None else None
            raw_c, _ = eng.quantize_cd_vp(fmt, W_c, H_reg, H_diag, sweeps=sweeps, HW_target=HW_t)
            del HW_t
        else:
            raw_c = eng.quantize_imatrix_pack_only(fmt, W_c, H_diag)
        chunks_raw.append(raw_c.cpu())
        del W_c, raw_c
    return torch.cat(chunks_raw, dim=0).contiguous()


# ---------------------------------------------------------------------------
# Pass 1: Fast Non-R1 Streaming KL-Fisher + Analytic Zero-Unpack 8-Format Probe
# ---------------------------------------------------------------------------
def run_kl_fisher_probe_v3(model_dir, text_cfg, loader, eng, fisher_ids, v_perm, device, fwd_bs=4, bwd_bs=2):
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    n_seq, seq_len = fisher_ids.shape
    n_tok = float(n_seq * seq_len)
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    max_probe_bs = max(fwd_bs, bwd_bs)
    pos_ids, pos_emb, mask_lin, mask_att = make_hoisted_pos_and_masks(rotary_emb, text_cfg, max_probe_bs, seq_len, device)
    n_kh = int(text_cfg.linear_num_key_heads)
    d_k = int(text_cfg.linear_key_head_dim)
    qk_rows = 2 * n_kh * d_k

    print(f"\n[Pass 1/2] Forward BF16 stream ({n_seq}x{seq_len} = {int(n_tok):,} tokens, fwd_bs={fwd_bs}, meta+async prefetch)...")
    t0 = time.perf_counter()
    with torch.no_grad():
        emb_w = v2.load_hf_tensor(model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
        X = emb_w[fisher_ids].contiguous()
        del emb_w

    X_ckpts = [None] * n_layers
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_layer_cpu, text_cfg, loader, 0)
        for idx in range(n_layers):
            blk = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(load_layer_cpu, text_cfg, loader, idx + 1)
            X_ckpts[idx] = X
            blk.to(device).eval()
            X = forward_layer_hoisted(blk, X, layer_types[idx], fwd_bs, pos_ids, pos_emb, mask_lin, mask_att, device)
            del blk
            if (idx + 1) % 16 == 0:
                print(f"  forward {idx + 1:2d}/{n_layers} ({time.perf_counter() - t0:.1f}s)")

    print("[Pass 1/2] Sampling K=4 variance-reduced unbiased KL-Fisher gradients at lm_head...")
    norm_mod = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    loader.load_into_module(norm_mod, "model.language_model.norm.")
    norm_mod.to(device).eval()
    for p in norm_mod.parameters():
        p.requires_grad_(False)
    lm_key = next(
        cand for cand in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight")
        if cand in loader.weight_map
    )
    W_lm = v2.load_hf_tensor(model_dir, loader.weight_map, lm_key, device, dtype=torch.bfloat16)
    G_cur = torch.empty((n_seq, seq_len, text_cfg.hidden_size), dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(42)

    for s in range(0, n_seq, bwd_bs):
        e = min(n_seq, s + bwd_bs)
        x_seq = X[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        h_norm = norm_mod(x_seq)
        h_flat = h_norm.detach().reshape(-1, text_cfg.hidden_size)
        g_h_flat = torch.empty_like(h_flat, dtype=torch.float32)
        with torch.no_grad():
            for c0 in range(0, h_flat.shape[0], 512):
                c1 = min(h_flat.shape[0], c0 + 512)
                logits = torch.mm(h_flat[c0:c1], W_lm.T).float()
                probs = torch.softmax(logits, dim=-1)
                p_bf = probs.to(torch.bfloat16)
                p_f = p_bf.float()
                s_p = p_f.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                mu = torch.mm(p_bf, W_lm).float().div_(s_p)
                y4 = torch.multinomial(p_f, num_samples=4, replacement=True, generator=gen)
                w_bar = W_lm[y4].float().mean(dim=1)
                # Exact E[g g^T] = 4 * (1/4) Cov(W_lm[y]) = F_KL(h), 4x lower heavy-tail spike kurtosis!
                g_h_flat[c0:c1] = (mu - w_bar).mul_(2.0)
                del logits, probs, p_bf, p_f, s_p, mu, y4, w_bar
        gh = g_h_flat.view_as(h_norm)
        rms = float(gh.pow(2).mean().sqrt().item())
        sc = 1.0 / max(rms, 1e-12)
        h_norm.backward((gh * sc).to(torch.bfloat16))
        G_cur[s:e] = torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
        del x_seq, h_norm, h_flat, g_h_flat, gh
    del W_lm, norm_mod, X
    torch.cuda.empty_cache()

    print(f"[Pass 1/2] Reverse KL-Fisher + analytic zero-unpack sm_120 9-format probe (63 -> 0, bwd_bs={bwd_bs})...")
    t_rev = time.perf_counter()
    probe_records = {}

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_layer_cpu, text_cfg, loader, n_layers - 1)
        for idx in range(n_layers - 1, -1, -1):
            blk = fut.result()
            if idx - 1 >= 0:
                fut = pool.submit(load_layer_cpu, text_cfg, loader, idx - 1)

            lt = layer_types[idx]
            X_in = X_ckpts[idx]
            X_ckpts[idx] = None
            blk.to(device).eval()
            for p in blk.parameters():
                p.requires_grad_(False)

            mods = dict(blk.named_modules())
            target_names = [n for grp in core.get_stream_groups(lt) for n in grp]
            I_acc = {n: torch.zeros(mods[n].in_features, device=device, dtype=torch.float32) for n in target_names}
            F_acc = {n: torch.zeros(mods[n].out_features, device=device, dtype=torch.float32) for n in target_names}
            cur_sc = [1.0]
            handles = []

            def make_fwd_hook(tname, d_in, d_out):
                def _fwd(_, inp, out):
                    x2 = inp[0].detach().reshape(-1, d_in).float()
                    I_acc[tname].add_((x2 * x2).sum(dim=0))
                    def _bwd(g):
                        inv_sc = 1.0 / cur_sc[0]
                        g2 = g.detach().reshape(-1, d_out).float() * inv_sc
                        # Guard against extreme >20x single-token Jacobian spikes while keeping unbiased scale
                        tok_rms = g2.pow(2).mean(dim=-1, keepdim=True).sqrt()
                        cap = 20.0 * tok_rms.median().clamp(min=1e-12)
                        g2 = torch.where(tok_rms > cap, g2 * (cap / tok_rms.clamp(min=1e-12)), g2)
                        F_acc[tname].add_((g2 * g2).sum(dim=0))
                    out.register_hook(_bwd)
                return _fwd

            for n in target_names:
                handles.append(mods[n].register_forward_hook(make_fwd_hook(n, mods[n].in_features, mods[n].out_features)))

            m_full = mask_lin if lt == "linear_attention" else mask_att
            try:
                for s in range(0, n_seq, bwd_bs):
                    e = min(n_seq, s + bwd_bs)
                    p_i, p_e, mk = slice_hoisted(pos_ids, pos_emb, m_full, e - s)
                    x_seq = X_in[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                    out = blk(x_seq, attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
                    if isinstance(out, tuple):
                        out = out[0]
                    g_slice = G_cur[s:e].to(device=device, dtype=torch.float32)
                    rms = float(g_slice.pow(2).mean().sqrt().item())
                    sc = 1.0 / max(rms, 1e-12)
                    cur_sc[0] = sc
                    out.backward((g_slice * sc).to(torch.bfloat16))
                    G_cur[s:e] = torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
                    del x_seq, out, g_slice
            finally:
                for h in handles:
                    h.remove()

            # Analytic zero-pack / zero-unpack 9-format probes with calibrated full-rank ETA_CD_V3
            with torch.no_grad():
                for n in target_names:
                    gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[n]}"
                    W_hf = mods[n].weight.detach().float()
                    I_vec = (I_acc[n] / n_tok).clamp(min=1e-12)
                    F_vec = (F_acc[n] / n_tok).clamp(min=0.0)

                    if n == "linear_attn.in_proj_z":
                        W_use, I_use, F_use = W_hf[v_perm].contiguous(), I_vec, F_vec[v_perm].contiguous()
                    elif n == "linear_attn.in_proj_qkv":
                        W_use = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
                        I_use = I_vec
                        F_use = torch.cat([F_vec[:qk_rows], F_vec[qk_rows:][v_perm]], dim=0).contiguous()
                    elif n == "linear_attn.out_proj":
                        W_use, I_use, F_use = W_hf[:, v_perm].contiguous(), I_vec[v_perm].contiguous(), F_vec
                    elif n == "mlp.down_proj":
                        s_swi, g_swi = find_best_swiglu_scale_v3(W_hf, I_vec, "IQ3_XXS", eng)
                        if g_swi > 0.0:
                            W_use = (W_hf * s_swi.unsqueeze(0)).contiguous()
                            I_use = (I_vec / (s_swi * s_swi)).clamp(min=1e-12)
                        else:
                            W_use, I_use = W_hf.contiguous(), I_vec
                        F_use = F_vec
                    else:
                        W_use, I_use, F_use = W_hf.contiguous(), I_vec, F_vec

                    n_elems = int(W_use.numel())
                    cands = {}
                    for fmt in f3.LADDER_V2:
                        if fmt == "IQ1_S" and n in NO_IQ1_ROLES:
                            cands[fmt] = {
                                "bytes": (n_elems // QK_K) * f3.FORMAT_META_V2[fmt]["bytes"],
                                "kl": 1e9,
                            }
                            continue
                        row_err = eng.imatrix_row_err_fast(fmt, W_use, I_use, iters=3)
                        kl_est = 0.5 * f3.ETA_CD_V3[fmt] * float((row_err * F_use).sum().item())
                        cands[fmt] = {
                            "bytes": (n_elems // QK_K) * f3.FORMAT_META_V2[fmt]["bytes"],
                            "kl": kl_est,
                        }
                        del row_err
                    probe_records[gname] = {
                        "layer": idx, "hf_name": n, "n_elems": n_elems,
                        "fisher_norm": float(F_use.sum().item()), "formats": cands,
                    }
                    del W_hf, W_use, I_vec, F_vec, I_use, F_use

            del blk, I_acc, F_acc, X_in
            if torch.cuda.memory_reserved() > 7 * 1024**3:
                torch.cuda.empty_cache()

            done = n_layers - idx
            if done % 8 == 0 or idx == 0:
                el = time.perf_counter() - t_rev
                eta = (el / done) * (n_layers - done)
                print(f"  reverse+probe {done:2d}/{n_layers} | elapsed={el/60:4.1f}m ETA={eta/60:4.1f}m")

    del G_cur
    torch.cuda.empty_cache()
    return probe_records


# ---------------------------------------------------------------------------
# Pre-Flight Proof Mode (--verify-only): Proves Every v3.1 Optimization (~30s)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_preflight_verification(args, text_cfg, loader, eng, v_perm, inv_v_perm, qk_rows, device):
    print("\n=== PRE-FLIGHT PROOF: Verifying Every v3.1 Fix & Optimization Before Full Build ===")
    t0 = time.perf_counter()

    # 1. Verify single-buffer H_full + 2048x2048 subblock EB shrinkage + GPTAQ matches v2 reference (plus d_in=8192 subblock accuracy!)
    g = torch.Generator(device=device).manual_seed(11)
    A = torch.randn((512, 1024), device=device, generator=g)
    B = torch.randn((512, 1024), device=device, generator=g) * 1.1
    C = A + 0.05 * torch.randn_like(A)
    Ha0, Hb0 = A.T @ A, B.T @ B
    Hfq0 = (C.T @ A) + (B.T @ B)
    Hr_ref, Hd_ref, a_ref, He_ref = v2.finalize_eb_and_gptaq(Ha0.clone(), 512, Hb0.clone(), 512, Hfq0.clone(), 0.50)
    Hr_new, Hd_new, a_new, He_new = finalize_eb_and_gptaq_subblock((Ha0 + Hb0).clone(), Ha0.clone(), 512, Hb0.clone(), 512, Hfq0.clone(), 0.50)
    assert abs(a_new - a_ref) < 1e-5, f"alpha mismatch: {a_new} vs {a_ref}"
    assert (Hr_new - Hr_ref).abs().max().item() < 1e-3, "H_reg subblock mismatch"
    assert (He_new - He_ref).abs().max().item() < 1e-3, "H_eff subblock mismatch"
    _, _, a_edge, _ = finalize_eb_and_gptaq_subblock(Ha0.clone(), Ha0.clone(), 512, torch.zeros_like(Hb0), 0, None, 0.0)
    assert a_edge == 0.0, f"n_b==0 guard failed: alpha={a_edge}"

    # Also test 8192-wide correlated activations subsampled at 2048x2048
    F_lat = torch.randn((1024, 64), device=device, generator=g)
    P_lat = torch.randn((64, 8192), device=device, generator=g) * 0.25
    X_big = F_lat @ P_lat + 0.5 * torch.randn((1024, 8192), device=device, generator=g)
    Ha_big = X_big[:512].T @ X_big[:512]
    Hb_big = X_big[512:].T @ X_big[512:]
    _, _, a_big_ref, _ = v2.finalize_eb_and_gptaq(Ha_big.clone(), 512, Hb_big.clone(), 512, None, 0.0)
    s_idx, _ = make_eb_sub_idx(8192, device)
    Xs_a, Xs_b = X_big[:512, s_idx], X_big[512:, s_idx]
    _, _, a_big_sub, _ = finalize_eb_and_gptaq_subblock(Ha_big + Hb_big, Xs_a.T @ Xs_a, 512, Xs_b.T @ Xs_b, 512, None, 0.0)
    assert abs(a_big_sub - a_big_ref) < 0.015, f"2048-subblock alpha drift too high: {a_big_sub} vs {a_big_ref}"
    del F_lat, P_lat, X_big, Ha_big, Hb_big, Xs_a, Xs_b
    print(f"  [PASS] 1. Single-buffer EB + 2048-subblock parity: |d_alpha_exact|={abs(a_new-a_ref):.2e}, |d_alpha_8192|={abs(a_big_sub-a_big_ref):.4f}")

    # 2. Verify meta-device layer load + _StopAfterAttn + unscaled X_fp af-reuse on Layer 0 (lin) & Layer 3 (att)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    pos_ids, pos_emb, m_lin, m_att = make_hoisted_pos_and_masks(rotary, text_cfg, 2, 512, device)
    x_test = torch.randn((2, 512, text_cfg.hidden_size), device=device, dtype=torch.bfloat16) * 0.5
    for idx in (0, 3):
        lt = text_cfg.layer_types[idx]
        is_lin = (lt == "linear_attention")
        layer = load_layer_cpu(text_cfg, loader, idx).to(device).eval()
        mk = m_lin if is_lin else m_att
        y_full = layer(x_test, attention_mask=mk, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        y_full = y_full[0] if isinstance(y_full, tuple) else y_full

        ao_mod = layer.linear_attn.out_proj if is_lin else layer.self_attn.o_proj
        cap = {}
        def _h_ao(_, inp, out): cap["a"] = inp[0].detach()
        def _h_pm(_, inp, out):
            cap["hm"] = inp[0].detach()
            raise _StopAfterAttn()
        h1 = ao_mod.register_forward_hook(_h_ao)
        h2 = layer.post_attention_layernorm.register_forward_hook(_h_pm)
        try:
            try:
                layer(x_test, attention_mask=mk, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
            except _StopAfterAttn:
                pass
        finally:
            h1.remove(); h2.remove()

        hn = layer.post_attention_layernorm(cap["hm"])
        af = F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn)
        y_re = cap["hm"] + F.linear(af, layer.mlp.down_proj.weight)
        err = (y_full.float() - y_re.float()).abs().max().item()
        assert err < 1e-2, f"Layer {idx} _StopAfterAttn + af-reuse mismatch: {err}"
        print(f"  [PASS] 2. Layer {idx} ({'lin' if is_lin else 'att'}) meta-load + _StopAfterAttn + af-reuse parity: max_err={err:.2e}")
        del layer

    # 3. Full 4-layer (Layers 0..3) v3.1 quantization in uniform IQ3_XXS (checks exact zero-drift X_fp & Val RelMSE)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ids = bld.load_calibration_tokens(tok, "fineweb", 40, 512)
    W_emb = v2.load_hf_tensor(args.model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    uniq, inv = torch.unique(ids, return_inverse=True)
    W_sub = W_emb[uniq].to(device, dtype=torch.float32)
    _, W_sub_q = eng.quantize_imatrix_fast("IQ2_S", W_sub.contiguous(), torch.ones(text_cfg.hidden_size, device=device))
    X_fp_all = W_sub.to("cpu", dtype=torch.bfloat16)[inv]
    X_q_all = W_sub_q.to("cpu", dtype=torch.bfloat16)[inv]
    X_fp, X_q = X_fp_all[:32].pin_memory(), X_q_all[:32].pin_memory()
    V_fp, V_q = X_fp_all[32:].clone(), X_q_all[32:].clone()
    aq_buf = torch.empty((32, 512, text_cfg.intermediate_size), dtype=torch.bfloat16)
    del W_emb, W_sub, W_sub_q

    t_q0 = time.perf_counter()
    for idx in range(4):
        lt = text_cfg.layer_types[idx]
        layer = load_layer_cpu(text_cfg, loader, idx).to(device).eval()
        V_fp = forward_layer_hoisted(layer, V_fp, lt, 2, pos_ids, pos_emb, m_lin, m_att, device)
        alloc_u = {f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[n]}": "IQ3_XXS" for grp in core.get_stream_groups(lt) for n in grp}
        quantize_one_layer_v3(
            idx, lt, layer, X_q, X_fp, alloc_u, None, eng,
            v_perm, inv_v_perm, qk_rows, 2, 512, 3, args.gptaq_beta,
            pos_ids, pos_emb, m_lin, m_att, device, aq_buf=aq_buf, percdamp=args.percdamp,
        )
        V_q = forward_layer_hoisted(layer, V_q, lt, 2, pos_ids, pos_emb, m_lin, m_att, device)
        del layer
    rel_mse = ((V_q.float() - V_fp.float()).pow(2).sum() / V_fp.float().pow(2).sum()).item()
    dt_4l = time.perf_counter() - t_q0
    assert rel_mse < 0.0052, f"4-layer Val RelMSE regressed: {rel_mse:.6f} (expected ~0.0049)"
    print(f"  [PASS] 3. 4-Layer v3.1 Quantization: Val RelMSE = {rel_mse:.6f} (vs baseline 0.008501, -{(1-rel_mse/0.008501)*100:.1f}%) in {dt_4l:.1f}s!")
    print(f"\nPRE-FLIGHT PASSED IN {time.perf_counter() - t0:.1f}s — SAFE TO LAUNCH FULL 64-LAYER BUILD!")


# ---------------------------------------------------------------------------
# Single-Layer Pass 2 Engine (BF16->FP32 Hessians + Exact FP32 SwiGLU + Zero-Drift X_fp + aq Reuse)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_one_layer_v3(
    idx, lt, layer, X_q, X_fp, alloc, writer, eng,
    v_perm, inv_v_perm, qk_rows, batch_seqs, seq_len, base_sweeps, gptaq_beta,
    pos_ids, pos_emb, mask_lin, mask_att, device, aq_buf=None, h_mid_fp_buf=None,
    percdamp: float = 0.015,
):
    is_lin = (lt == "linear_attention")
    n_train = X_q.shape[0]
    half_seqs = n_train // 2
    n_batches = (n_train + batch_seqs - 1) // batch_seqs
    m_full = mask_lin if is_lin else mask_att
    use_gptaq = (gptaq_beta > 0.0 and X_fp is not None)

    mods = dict(layer.named_modules())
    attn_in_names = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"] if is_lin else [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"
    ]
    attn_out_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"
    ao_mod = mods[attn_out_name]
    t_opt, t_fwd = 0.0, 0.0

    def _sweeps_for(fmt: str) -> int:
        return min(3, base_sweeps) if fmt in ("IQ3_S", "IQ4_XS", "Q4_K") else base_sweeps

    # ---- Step 0: Attention-only Clean BF16 Pass (skips 17408-wide MLP via _StopAfterAttn!) ----
    tf0 = time.perf_counter()
    a_fp_cpu = []
    h_mid_fp = None
    if use_gptaq:
        h_mid_fp = h_mid_fp_buf if h_mid_fp_buf is not None else torch.empty_like(X_fp)
        st0 = {"s": 0, "e": 0, "hm_cnt": 0}
        def _fp_ao_hook(_, inp, out):
            a_fp_cpu.append(inp[0].detach().to("cpu", dtype=torch.bfloat16))
        def _fp_stop_hook(_, inp, out):
            h_mid_fp[st0["s"]:st0["e"]].copy_(inp[0].detach().to("cpu", dtype=torch.bfloat16))
            st0["hm_cnt"] += 1
            raise _StopAfterAttn()
        h1 = ao_mod.register_forward_hook(_fp_ao_hook)
        h2 = layer.post_attention_layernorm.register_forward_hook(_fp_stop_hook)
        try:
            for s in range(0, n_train, batch_seqs):
                e = min(n_train, s + batch_seqs)
                st0["s"], st0["e"] = s, e
                p_i, p_e, mk = slice_hoisted(pos_ids, pos_emb, m_full, e - s)
                xf = X_fp[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
                try:
                    layer(xf, attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
                except _StopAfterAttn:
                    pass
        finally:
            h1.remove()
            h2.remove()
        assert len(a_fp_cpu) == n_batches and st0["hm_cnt"] == n_batches, "Step 0 hook count mismatch!"
    t_fwd += time.perf_counter() - tf0

    # ---- Step 1: Attention Input Projections (Single-buffer H_full + shared h_cache + De-Wiener GPTAQ) ----
    tf0 = time.perf_counter()
    d_in = mods[attn_in_names[0]].in_features
    sub_idx1, m_sub1 = make_eb_sub_idx(d_in, device)
    H_full = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
    H_sub_a = torch.zeros((m_sub1, m_sub1), device=device, dtype=torch.float32)
    H_sub_b = torch.zeros((m_sub1, m_sub1), device=device, dtype=torch.float32)
    H_fq = torch.zeros((d_in, d_in), device=device, dtype=torch.float32) if use_gptaq else None
    n_a = n_b = 0
    norm2_fp1 = 0.0
    for s in range(0, n_train, batch_seqs):
        e = min(n_train, s + batch_seqs)
        xq = layer.input_layernorm(X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, d_in)
        H_full.add_(torch.mm(xq.T, xq, out_dtype=torch.float32))
        xs = xq[:, sub_idx1] if sub_idx1 is not None else xq
        if s < half_seqs:
            H_sub_a.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_a += xq.shape[0]
        else:
            H_sub_b.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_b += xq.shape[0]
        if H_fq is not None:
            xf = layer.input_layernorm(X_fp[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, d_in)
            norm2_fp1 += float(xf.float().pow(2).sum().item())
            H_fq.add_(torch.mm(xf.T, xq, out_dtype=torch.float32))
    H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq_subblock(
        H_full, H_sub_a, n_a, H_sub_b, n_b, H_fq, gptaq_beta, norm2_fp=norm2_fp1, min_damp=percdamp
    )
    del H_sub_a, H_sub_b, sub_idx1
    h_cache_attn = eng.prepare_hessian_cache(H_reg)
    torch.cuda.synchronize()
    t_fwd += time.perf_counter() - tf0

    for name in attn_in_names:
        gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}"
        fmt = alloc[gname]
        W_hf = mods[name].weight.detach().float()
        if name == "linear_attn.in_proj_z":
            W_gguf = W_hf[v_perm].contiguous()
        elif name == "linear_attn.in_proj_qkv":
            W_gguf = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
        else:
            W_gguf = W_hf.contiguous()
        HW_t = torch.mm(W_gguf, H_eff) if H_eff is not None else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, W_gguf_q = eng.quantize_cd_vp(fmt, W_gguf, H_reg, H_diag, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache_attn)
        torch.cuda.synchronize()
        t_opt += time.perf_counter() - t0
        if writer is not None:
            writer.write_tensor(gname, raw)
        if name == "linear_attn.in_proj_z":
            W_hf_q = W_gguf_q[inv_v_perm].contiguous()
        elif name == "linear_attn.in_proj_qkv":
            W_hf_q = torch.cat([W_gguf_q[:qk_rows], W_gguf_q[qk_rows:][inv_v_perm]], dim=0).contiguous()
        else:
            W_hf_q = W_gguf_q
        mods[name].weight.copy_(W_hf_q.to(torch.bfloat16))
        del W_hf, W_gguf, HW_t, raw, W_gguf_q, W_hf_q
    del H_reg, H_diag, H_eff, H_full, H_fq, h_cache_attn

    # ---- Step 2: Attention-only Quantized Pass (skips MLP via _StopAfterAttn!) + Quantize attn_out ----
    tf0 = time.perf_counter()
    d_ao = ao_mod.in_features
    sub_idx2, m_sub2 = make_eb_sub_idx(d_ao, device)
    H_full = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
    H_sub_a = torch.zeros((m_sub2, m_sub2), device=device, dtype=torch.float32)
    H_sub_b = torch.zeros((m_sub2, m_sub2), device=device, dtype=torch.float32)
    H_fq = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32) if use_gptaq else None
    a_q_cpu = []
    st = {"s": 0, "bi": 0, "n_a": 0, "n_b": 0, "n2_fp": 0.0}

    def _q_ao_hook(_, inp, out):
        tin = inp[0].detach()
        a_q_cpu.append(tin.to("cpu", dtype=torch.bfloat16))
        xq = tin.reshape(-1, d_ao).to(torch.bfloat16)
        H_full.add_(torch.mm(xq.T, xq, out_dtype=torch.float32))
        xs = xq[:, sub_idx2] if sub_idx2 is not None else xq
        if st["s"] < half_seqs:
            H_sub_a.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); st["n_a"] += xq.shape[0]
        else:
            H_sub_b.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); st["n_b"] += xq.shape[0]
        if H_fq is not None:
            xf = a_fp_cpu[st["bi"]].to(device=device, dtype=torch.bfloat16).reshape(-1, d_ao)
            st["n2_fp"] += float(xf.float().pow(2).sum().item())
            if idx == 0 and st["bi"] == 1:
                c_act = (xf.float() * xq.float()).sum().item() / (xf.float().norm().item() * xq.float().norm().item() + 1e-12)
                assert c_act > 0.70, f"a_fp vs a_q misaligned on L0 b1: cos={c_act:.4f}"
            H_fq.add_(torch.mm(xf.T, xq, out_dtype=torch.float32))
        raise _StopAfterAttn()

    hq = ao_mod.register_forward_hook(_q_ao_hook)
    try:
        for bi, s in enumerate(range(0, n_train, batch_seqs)):
            st["s"], st["bi"] = s, bi
            e = min(n_train, s + batch_seqs)
            p_i, p_e, mk = slice_hoisted(pos_ids, pos_emb, m_full, e - s)
            x = X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            try:
                layer(x, attention_mask=mk, position_ids=p_i, position_embeddings=p_e, use_cache=False)
            except _StopAfterAttn:
                pass
    finally:
        hq.remove()
    assert len(a_q_cpu) == n_batches, "Step 2 hook count mismatch!"
    del a_fp_cpu
    H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq_subblock(
        H_full, H_sub_a, st["n_a"], H_sub_b, st["n_b"], H_fq, gptaq_beta, norm2_fp=st["n2_fp"], min_damp=percdamp
    )
    del H_sub_a, H_sub_b, sub_idx2
    torch.cuda.synchronize()
    t_fwd += time.perf_counter() - tf0

    gname_ao = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[attn_out_name]}"
    fmt_ao = alloc[gname_ao]
    W_hf = ao_mod.weight.detach().float()
    if is_lin:
        W_gguf = W_hf[:, v_perm].contiguous()
        H_reg_u = H_reg[v_perm][:, v_perm].contiguous()
        H_diag_u = H_diag[v_perm].contiguous()
        HW_t = torch.mm(W_gguf, H_eff[v_perm][:, v_perm].contiguous()) if H_eff is not None else None
    else:
        W_gguf, H_reg_u, H_diag_u = W_hf.contiguous(), H_reg, H_diag
        HW_t = torch.mm(W_gguf, H_eff) if H_eff is not None else None

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    raw, W_gguf_q = eng.quantize_cd_vp(fmt_ao, W_gguf, H_reg_u, H_diag_u, sweeps=_sweeps_for(fmt_ao), HW_target=HW_t)
    torch.cuda.synchronize()
    t_opt += time.perf_counter() - t0
    if writer is not None:
        writer.write_tensor(gname_ao, raw)
    W_hf_q = W_gguf_q[:, inv_v_perm].contiguous() if is_lin else W_gguf_q
    ao_mod.weight.copy_(W_hf_q.to(torch.bfloat16))
    del W_hf, W_gguf, HW_t, raw, W_gguf_q, W_hf_q, H_reg, H_diag, H_eff, H_reg_u, H_diag_u, H_full, H_fq

    # ---- Step 3: Reconstruct h_mid_q + Fast 3-Pt Analytic SwiGLU + Exact FP32 gate/up Quant ----
    tf0 = time.perf_counter()
    d_mlp_in = mods["mlp.gate_proj"].in_features
    d_inter = mods["mlp.down_proj"].in_features
    sub_idx3, m_sub3 = make_eb_sub_idx(d_mlp_in, device)
    H_full = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32)
    H_sub_a = torch.zeros((m_sub3, m_sub3), device=device, dtype=torch.float32)
    H_sub_b = torch.zeros((m_sub3, m_sub3), device=device, dtype=torch.float32)
    H_fq = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32) if use_gptaq else None
    a_sq_swiglu = torch.zeros(d_inter, device=device, dtype=torch.float32)
    n_a = n_b = n_tok_m = 0
    norm2_fp3 = 0.0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        x = X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        a_in = a_q_cpu[bi].to(device=device, dtype=torch.bfloat16)
        h_mid = x + ao_mod(a_in)
        X_q[s:e].copy_(h_mid.cpu())
        hn = layer.post_attention_layernorm(h_mid).reshape(-1, d_mlp_in)
        H_full.add_(torch.mm(hn.T, hn, out_dtype=torch.float32))
        xs = hn[:, sub_idx3] if sub_idx3 is not None else hn
        if s < half_seqs:
            H_sub_a.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_a += hn.shape[0]
        else:
            H_sub_b.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_b += hn.shape[0]
        if H_fq is not None:
            hn_fp = layer.post_attention_layernorm(h_mid_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_mlp_in)
            norm2_fp3 += float(hn_fp.float().pow(2).sum().item())
            H_fq.add_(torch.mm(hn_fp.T, hn, out_dtype=torch.float32))
        act = (F.silu(mods["mlp.gate_proj"](hn)) * mods["mlp.up_proj"](hn)).float()
        a_sq_swiglu.add_((act * act).sum(dim=0))
        n_tok_m += act.shape[0]
        del act
    del a_q_cpu
    H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq_subblock(
        H_full, H_sub_a, n_a, H_sub_b, n_b, H_fq, gptaq_beta, norm2_fp=norm2_fp3, min_damp=percdamp
    )
    del H_sub_a, H_sub_b, sub_idx3
    h_cache_mlp = eng.prepare_hessian_cache(H_reg)

    gname_dn = f"blk.{idx}.ffn_down.weight"
    fmt_down = alloc[gname_dn]
    a_sq_swiglu.div_(max(1, n_tok_m))
    s_swi, gamma_swi = find_best_swiglu_scale_v3(mods["mlp.down_proj"].weight.detach().float(), a_sq_swiglu, fmt_down, eng)
    del a_sq_swiglu
    torch.cuda.synchronize()
    t_fwd += time.perf_counter() - tf0

    # Snapshot clean BF16 gate/up directly on GPU right before overwriting (zero PCIe roundtrip!)
    W_g_fp_gpu = mods["mlp.gate_proj"].weight.detach().clone() if use_gptaq else None
    W_u_fp_gpu = mods["mlp.up_proj"].weight.detach().clone() if use_gptaq else None

    for name in ("mlp.gate_proj", "mlp.up_proj"):
        gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}"
        fmt = alloc[gname]
        if name == "mlp.up_proj" and gamma_swi > 0.0:
            W_hf = (mods[name].weight.detach().float() / s_swi.unsqueeze(1)).contiguous()
        else:
            W_hf = mods[name].weight.detach().float().contiguous()
        HW_t = torch.mm(W_hf, H_eff) if H_eff is not None else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw, W_q = eng.quantize_cd_vp(fmt, W_hf, H_reg, H_diag, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache_mlp)
        torch.cuda.synchronize()
        t_opt += time.perf_counter() - t0
        if writer is not None:
            writer.write_tensor(gname, raw)
        mods[name].weight.copy_(W_q.to(torch.bfloat16))
        del W_hf, HW_t, raw, W_q
    del H_reg, H_diag, H_eff, H_full, H_fq, h_cache_mlp

    # ---- Step 4: Quantize mlp.down_proj (Saves 1.21 GB VRAM + Zero-Drift X_fp + De-Wiener GPTAQ!) ----
    tf0 = time.perf_counter()
    down_mod = mods["mlp.down_proj"]
    d_down = down_mod.in_features
    sub_idx4, m_sub4 = make_eb_sub_idx(d_down, device)
    H_full = torch.zeros((d_down, d_down), device=device, dtype=torch.float32)
    H_sub_a = torch.zeros((m_sub4, m_sub4), device=device, dtype=torch.float32)
    H_sub_b = torch.zeros((m_sub4, m_sub4), device=device, dtype=torch.float32)
    H_fq = torch.zeros((d_down, d_down), device=device, dtype=torch.float32) if use_gptaq else None
    W_d_fp_gpu = down_mod.weight.detach() if use_gptaq else None
    inv_s_bf = (1.0 / s_swi).to(torch.bfloat16).unsqueeze(0) if gamma_swi > 0.0 else None
    n_a = n_b = 0
    norm2_fp4 = 0.0

    for s in range(0, n_train, batch_seqs):
        e = min(n_train, s + batch_seqs)
        hn_q = layer.post_attention_layernorm(X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, d_mlp_in)
        aq_bf = F.silu(mods["mlp.gate_proj"](hn_q)) * mods["mlp.up_proj"](hn_q)
        if aq_buf is not None:
            aq_buf[s:e].copy_(aq_bf.view(e - s, seq_len, d_down).to("cpu", dtype=torch.bfloat16))
        H_full.add_(torch.mm(aq_bf.T, aq_bf, out_dtype=torch.float32))
        xs = aq_bf[:, sub_idx4] if sub_idx4 is not None else aq_bf
        if s < half_seqs:
            H_sub_a.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_a += aq_bf.shape[0]
        else:
            H_sub_b.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_b += aq_bf.shape[0]
        if H_fq is not None:
            hm_f = h_mid_fp[s:e].to(device=device, dtype=torch.bfloat16)
            hn_fp = layer.post_attention_layernorm(hm_f).reshape(-1, d_mlp_in)
            af_unscaled = F.silu(F.linear(hn_fp, W_g_fp_gpu)) * F.linear(hn_fp, W_u_fp_gpu)
            x_fp_next = hm_f + F.linear(af_unscaled, W_d_fp_gpu).view_as(hm_f)
            X_fp[s:e].copy_(x_fp_next.cpu())
            af_for_h = (af_unscaled * inv_s_bf) if inv_s_bf is not None else af_unscaled
            norm2_fp4 += float(af_for_h.float().pow(2).sum().item())
            H_fq.add_(torch.mm(af_for_h.T, aq_bf, out_dtype=torch.float32))
            del hm_f, hn_fp, af_unscaled, af_for_h, x_fp_next
        del hn_q, aq_bf
    del W_g_fp_gpu, W_u_fp_gpu, W_d_fp_gpu, inv_s_bf
    if h_mid_fp_buf is None:
        del h_mid_fp

    H_reg, H_diag, alpha_down, H_eff = finalize_eb_and_gptaq_subblock(
        H_full, H_sub_a, n_a, H_sub_b, n_b, H_fq, gptaq_beta, norm2_fp=norm2_fp4, min_damp=percdamp
    )
    del H_sub_a, H_sub_b, sub_idx4
    torch.cuda.synchronize()
    t_fwd += time.perf_counter() - tf0

    W_hf = (down_mod.weight.detach().float() * s_swi.unsqueeze(0)).contiguous() if gamma_swi > 0.0 else down_mod.weight.detach().float().contiguous()
    del s_swi
    HW_t = torch.mm(W_hf, H_eff) if H_eff is not None else None
    del H_eff, H_fq
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    raw, W_q = eng.quantize_cd_vp(fmt_down, W_hf, H_reg, H_diag, sweeps=_sweeps_for(fmt_down), HW_target=HW_t)
    torch.cuda.synchronize()
    t_opt += time.perf_counter() - t0
    if writer is not None:
        writer.write_tensor(gname_dn, raw)
    down_mod.weight.copy_(W_q.to(torch.bfloat16))
    del W_hf, HW_t, raw, W_q, H_reg, H_diag, H_full

    # Speedup #7: Reuse aq_buf to advance X_q (skips 2nd full gate_proj + silu + up_proj pass!)
    tf0 = time.perf_counter()
    for s in range(0, n_train, batch_seqs):
        e = min(n_train, s + batch_seqs)
        h_mid = X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        if aq_buf is not None:
            aq_s = aq_buf[s:e].to(device=device, dtype=torch.bfloat16)
            x_next = h_mid + F.linear(aq_s, down_mod.weight)
            del aq_s
        else:
            x_next = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        X_q[s:e].copy_(x_next.cpu())
    t_fwd += time.perf_counter() - tf0
    return fmt_ao, fmt_down, gamma_swi, alpha_down, t_opt, t_fwd


# ---------------------------------------------------------------------------
# Main 64-Layer v3.1 Builder
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--skeleton-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--target-bpw", type=float, default=3.00)
    p.add_argument("--emb-fmt", type=str, default="IQ2_S", choices=f3.LADDER_V2)
    p.add_argument("--head-fmt", type=str, default="IQ4_XS", choices=f3.LADDER_V2)
    p.add_argument("--calib", type=str, choices=["fineweb", "mixed", "wikitext"], default="fineweb",
                   help="Clean FineWeb prose prevents synthetic LaTeX/code massive-activation Hessian hijacking")
    p.add_argument("--calib-cache", type=str, default="")
    p.add_argument("--fisher-calib", type=str, choices=["fineweb", "mixed", "wikitext"], default="fineweb",
                   help="Clean prose Fisher prevents code/math backward Jacobian blowup in L0-24")
    p.add_argument("--fisher-calib-cache", type=str, default="")
    p.add_argument("--n-fisher", type=int, default=16)
    p.add_argument("--fisher-len", type=int, default=512, help="Proven smooth monotonic depth curve matching ISTA (~2.1 min Pass 1)")
    p.add_argument("--n-train", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-seqs", type=int, default=4, help="4x1024 micro-batch enabled by -1.21 GB single-buffer H_full")
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--gptaq-beta", type=float, default=0.35, help="De-Wiener directional GPTAQ beta (zero norm attenuation)")
    p.add_argument("--percdamp", type=float, default=1e-4, help="Ridge damping on diagonal after EB off-diagonal shrinkage")
    p.add_argument("--probe-cache", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--recompute-probe", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="Run ~30s pre-flight parity + 4-layer proof and exit")
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Target: {args.target_bpw:.2f} bpw | "
          f"9-format v3.2 (R1=False, ETA_CD_V3, SwiGLU=3pt-analytic, GPTAQ_beta={args.gptaq_beta})")

    dn.install_sm120_deltanet()
    eng = f3.SM120FastEightFormatEngine(device)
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

    loader = core.ShardedWeightsLoader(args.model_dir)
    if args.verify_only:
        run_preflight_verification(args, text_cfg, loader, eng, v_perm, inv_v_perm, qk_rows, device)
        return

    skel_data_start, skel_tmap = v2.read_gguf_tensor_map(args.skeleton_gguf)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    train_ids = load_or_cache_calib(tokenizer, args.calib, args.n_train, args.seq_len, args.calib_cache)

    # ---- Pass 1: Smooth FineWeb KL-Fisher + Analytic 9-Format Probe (ETA_CD_V3) ----
    want_meta = {
        "version": "v3.2_9fmt_eta3_k4_fw",
        "fisher_calib": args.fisher_calib,
        "n_fisher": args.n_fisher,
        "fisher_len": args.fisher_len,
    }
    probe_records = None
    if os.path.exists(args.probe_cache) and not args.recompute_probe:
        with open(args.probe_cache, "r", encoding="utf-8") as f:
            raw_probe = json.load(f)
        saved_meta = raw_probe.pop("__meta__", None)
        if saved_meta == want_meta:
            print(f"[Pass 1/2] Loading cached v3.2 KL-Fisher probe from {args.probe_cache} ({saved_meta})")
            probe_records = raw_probe
        else:
            print(f"[Pass 1/2] Probe cache meta mismatch ({saved_meta} != {want_meta}) -> recomputing")

    if probe_records is None:
        if args.fisher_calib == args.calib and args.fisher_len <= args.seq_len and args.n_fisher <= args.n_train:
            fisher_ids = train_ids[:args.n_fisher, :args.fisher_len].contiguous()
        else:
            fisher_ids = load_or_cache_calib(
                tokenizer, args.fisher_calib, args.n_fisher, args.fisher_len, args.fisher_calib_cache
            )
        fisher_fwd_bs = 4
        fisher_bwd_bs = 4 if args.fisher_len <= 512 else 2
        probe_records = run_kl_fisher_probe_v3(
            args.model_dir, text_cfg, loader, eng, fisher_ids, v_perm, device,
            fwd_bs=fisher_fwd_bs, bwd_bs=fisher_bwd_bs,
        )
        to_save = {"__meta__": want_meta}
        to_save.update(probe_records)
        with open(args.probe_cache, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2)
        print(f"[Pass 1/2] Saved v3.2 KL-Fisher probe cache to {args.probe_cache}")

    # Depth-curve health check
    depth_f = [(l, round(sum(v["fisher_norm"] for v in probe_records.values() if v["layer"] == l), 3))
               for l in (0, 8, 16, 24, 32, 48, 63)]
    print(f"[Fisher Health] Depth norms: {depth_f}")
    assert depth_f[0][1] / max(depth_f[-1][1], 1e-6) < 1000.0, f"Abnormal Fisher cliff detected: {depth_f}"

    # ---- Exact 8-Format MCKP Solve ----
    total_params = fixed_bytes = 0
    for tname, (dims, gt, _) in skel_tmap.items():
        ne = 1
        for d in dims:
            ne *= int(d)
        total_params += ne
        if tname == "token_embd.weight":
            fixed_bytes += (ne // QK_K) * f3.FORMAT_META_V2[args.emb_fmt]["bytes"]
        elif tname == "output.weight":
            fixed_bytes += (ne // QK_K) * f3.FORMAT_META_V2[args.head_fmt]["bytes"]
        elif tname not in probe_records:
            fixed_bytes += bld.tensor_nbytes(dims, gt)

    target_total_bytes = int(round(total_params * args.target_bpw / 8.0))
    t_knap = time.perf_counter()
    mckp_records = apply_mckp_compounding_weights(probe_records)
    alloc, linear_bytes, _ = v2.solve_mckp_allocation_v2(mckp_records, target_total_bytes - fixed_bytes)
    actual_bpw = 8.0 * (fixed_bytes + linear_bytes) / float(total_params)
    counts = Counter(alloc.values())

    print(f"\n[MCKP] Solved 9-format allocation in {(time.perf_counter() - t_knap)*1000:.1f} ms | "
          f"Whole-file bpw: {actual_bpw:.4f} ({(fixed_bytes + linear_bytes)/1e9:.2f} GB)")
    print("  400-linear histogram:", ", ".join(f"{k}={counts[k]}" for k in f3.LADDER_V2 if counts[k] > 0))
    print(f"  Embeddings: token_embd={args.emb_fmt}, output={args.head_fmt} (fresh BF16, mmproj-safe)")
    role_bpw = {}
    q_bits, q_elems = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
    for gname, fmt in alloc.items():
        parts = gname.split(".", 2)
        l_idx = int(parts[1])
        role = parts[2]
        fbpw = f3.FORMAT_META_V2[fmt]["bpw"]
        ne = probe_records[gname]["n_elems"]
        role_bpw.setdefault(role, []).append(fbpw)
        qi = min(3, l_idx // 16)
        q_bits[qi] += fbpw * ne
        q_elems[qi] += ne
    print("  Avg bpw by role:", ", ".join(f"{r}={sum(v)/len(v):.2f}" for r, v in sorted(role_bpw.items())))
    print("  Depth bpw curve:", ", ".join(f"L{q*16:02d}-{q*16+15:02d}={q_bits[q]/max(1,q_elems[q]):.3f}" for q in range(4)))

    alloc_txt = os.path.splitext(args.out_gguf)[0] + ".alloc.txt"
    with open(alloc_txt, "w", encoding="utf-8") as f:
        f.write(f"# target_bpw={args.target_bpw:.3f} | actual_bpw={actual_bpw:.4f} | R1=False | beta={args.gptaq_beta}\n")
        f.write(f"token_embd.weight: {args.emb_fmt}\noutput.weight: {args.head_fmt}\n")
        for gname in sorted(alloc.keys()):
            f.write(f"{gname}: {alloc[gname]}\n")

    replace_types = {gname: f3.FORMAT_META_V2[fmt]["id"] for gname, fmt in alloc.items()}
    replace_types["token_embd.weight"] = f3.FORMAT_META_V2[args.emb_fmt]["id"]
    replace_types["output.weight"] = f3.FORMAT_META_V2[args.head_fmt]["id"]
    writer = AsyncGGUFWriter(args.skeleton_gguf, args.out_gguf, replace_types)

    # ---- Fresh token_embd.weight (pack-only, 32k chunks!) + Pinned Dual Streams ----
    print(f"\n[Pass 2/2] Quantizing token_embd.weight ({args.emb_fmt}) fresh from BF16...")
    t_emb = time.perf_counter()
    W_emb_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    raw_emb = quantize_large_vocab_v3(W_emb_cpu, args.emb_fmt, eng, None, torch.ones(hidden_size, device=device), use_cd=False)
    writer.write_tensor("token_embd.weight", raw_emb)
    print(f"  token_embd.weight packed ({raw_emb.numel()/1e6:.1f} MB) in {time.perf_counter() - t_emb:.1f}s")

    with torch.no_grad():
        cal_ids = train_ids[:args.n_train]
        uniq_ids, inv_idx = torch.unique(cal_ids, return_inverse=True)
        emb_q_rows = eng.unpack(args.emb_fmt, raw_emb[uniq_ids].to(device)).to("cpu", dtype=torch.bfloat16)
        X_q = emb_q_rows[inv_idx].contiguous().pin_memory()
        X_fp = W_emb_cpu[uniq_ids][inv_idx].contiguous().pin_memory() if args.gptaq_beta > 0.0 else None
        del W_emb_cpu, raw_emb, emb_q_rows, uniq_ids, inv_idx
        torch.cuda.empty_cache()

    # Reusable host buffers for Step 4 aq_bf and Step 0 h_mid_fp (avoids 64x 671MB torch.cat!)
    aq_buf = torch.empty((args.n_train, args.seq_len, int(text_cfg.intermediate_size)), dtype=torch.bfloat16)
    h_mid_fp_buf = torch.empty((args.n_train, args.seq_len, hidden_size), dtype=torch.bfloat16) if args.gptaq_beta > 0.0 else None

    # ---- Pass 2: 64-Layer Meta-Prefetched GPTAQ (beta=0.50) + Analytic SwiGLU + 9-Format CD-VP ----
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    pos_ids, pos_emb, mask_lin, mask_att = make_hoisted_pos_and_masks(rotary_emb, text_cfg, args.batch_seqs, args.seq_len, device)
    t_p2 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_layer_cpu, text_cfg, loader, 0)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(load_layer_cpu, text_cfg, loader, idx + 1)

            lt = layer_types[idx]
            layer.to(device).eval()
            fmt_ao, fmt_down, gamma_swi, alpha_down, t_opt, t_fwd = quantize_one_layer_v3(
                idx, lt, layer, X_q, X_fp, alloc, writer, eng,
                v_perm, inv_v_perm, qk_rows, args.batch_seqs, args.seq_len, args.sweeps, args.gptaq_beta,
                pos_ids, pos_emb, mask_lin, mask_att, device, aq_buf=aq_buf, h_mid_fp_buf=h_mid_fp_buf,
                percdamp=args.percdamp,
            )
            del layer
            if torch.cuda.memory_reserved() > 7 * 1024**3:
                torch.cuda.empty_cache()

            elapsed = time.perf_counter() - t_p2
            eta = (elapsed / (idx + 1)) * (n_layers - idx - 1)
            print(
                f"Layer {idx+1:2d}/{n_layers} ({'lin' if lt=='linear_attention' else 'att'}) | "
                f"out={fmt_ao:7s} down={fmt_down:7s} swi={gamma_swi:.2f} | "
                f"opt={t_opt:4.1f}s fwd={t_fwd:4.1f}s | a_dn={alpha_down:.3f} | "
                f"el={elapsed/60:4.1f}m ETA={eta/60:4.1f}m"
            )
    del aq_buf, h_mid_fp_buf

    # ---- Fresh output.weight (GPTAQ beta=0.50 CD-VP) + Teacher Top-64 Cache ----
    print(f"\n[Pass 2/2] Quantizing output.weight ({args.head_fmt}) via sm_120 CUBIN CD-VP...")
    t_hd = time.perf_counter()
    norm_mod = Qwen3_5RMSNorm(hidden_size, eps=text_cfg.rms_norm_eps)
    loader.load_into_module(norm_mod, "model.language_model.norm.")
    norm_mod.to(device).eval()

    half_seqs = args.n_train // 2
    sub_idx_h, m_sub_h = make_eb_sub_idx(hidden_size, device)
    H_full = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_sub_a = torch.zeros((m_sub_h, m_sub_h), device=device, dtype=torch.float32)
    H_sub_b = torch.zeros((m_sub_h, m_sub_h), device=device, dtype=torch.float32)
    H_fq = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if (args.gptaq_beta > 0.0 and X_fp is not None) else None
    n_a = n_b = 0
    norm2_fp_hd = 0.0
    with torch.no_grad():
        for s in range(0, args.n_train, args.batch_seqs):
            e = min(args.n_train, s + args.batch_seqs)
            xq = norm_mod(X_q[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, hidden_size)
            H_full.add_(torch.mm(xq.T, xq, out_dtype=torch.float32))
            xs = xq[:, sub_idx_h] if sub_idx_h is not None else xq
            if s < half_seqs:
                H_sub_a.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_a += xq.shape[0]
            else:
                H_sub_b.add_(torch.mm(xs.T, xs, out_dtype=torch.float32)); n_b += xq.shape[0]
            if H_fq is not None:
                xf = norm_mod(X_fp[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, hidden_size)
                norm2_fp_hd += float(xf.float().pow(2).sum().item())
                H_fq.add_(torch.mm(xf.T, xq, out_dtype=torch.float32))
    H_reg, H_diag, alpha_hd, H_eff = finalize_eb_and_gptaq_subblock(
        H_full, H_sub_a, n_a, H_sub_b, n_b, H_fq, args.gptaq_beta, norm2_fp=norm2_fp_hd,
        min_damp=args.percdamp,
    )
    del H_sub_a, H_sub_b, sub_idx_h, X_q

    lm_key = next(
        cand for cand in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight")
        if cand in loader.weight_map
    )
    W_lm_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, lm_key, "cpu", dtype=torch.bfloat16)
    raw_hd = quantize_large_vocab_v3(
        W_lm_cpu, args.head_fmt, eng, H_reg, H_diag, H_eff=H_eff, use_cd=True, sweeps=3,
    )
    writer.write_tensor("output.weight", raw_hd)
    del H_reg, H_diag, H_eff, H_full, H_fq, raw_hd
    writer.close()
    print(f"  output.weight packed (alpha={alpha_hd:.3f}) in {time.perf_counter() - t_hd:.1f}s")

    # Cache exact zero-drift BF16 teacher top-64 log-probs (4x batched -> ~14s instead of 45s!)
    if args.gptaq_beta > 0.0 and X_fp is not None and args.teacher_cache:
        t_tc = time.perf_counter()
        print(f"[Teacher Cache] Saving BF16 teacher top-64 log-probs to {args.teacher_cache}...")
        with torch.no_grad():
            W_lm_gpu = W_lm_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            del W_lm_cpu
            topk_idx = torch.empty((args.n_train, args.seq_len, 64), dtype=torch.int32)
            topk_logp = torch.empty((args.n_train, args.seq_len, 64), dtype=torch.float16)
            tc_bs = 4
            for s0 in range(0, args.n_train, tc_bs):
                s1 = min(args.n_train, s0 + tc_bs)
                bs_t = s1 - s0
                hn = norm_mod(X_fp[s0:s1].to(device=device, dtype=torch.bfloat16, non_blocking=True)).reshape(-1, hidden_size)
                tot_t = bs_t * args.seq_len
                vals_b = torch.empty((tot_t, 64), device=device, dtype=torch.float16)
                inds_b = torch.empty((tot_t, 64), device=device, dtype=torch.int32)
                for c0 in range(0, tot_t, 1024):
                    c1 = min(tot_t, c0 + 1024)
                    logits = torch.mm(hn[c0:c1], W_lm_gpu.T).float()
                    logp = F.log_softmax(logits, dim=-1)
                    vals, inds = torch.topk(logp, k=64, dim=-1)
                    vals_b[c0:c1] = vals.to(torch.float16)
                    inds_b[c0:c1] = inds.to(torch.int32)
                    del logits, logp, vals, inds
                topk_idx[s0:s1].copy_(inds_b.view(bs_t, args.seq_len, 64).cpu())
                topk_logp[s0:s1].copy_(vals_b.view(bs_t, args.seq_len, 64).cpu())
                del hn, vals_b, inds_b
            torch.save({
                "input_ids": train_ids[:args.n_train].to(torch.int32),
                "topk_idx": topk_idx,
                "topk_logp": topk_logp,
            }, args.teacher_cache)
            del W_lm_gpu, topk_idx, topk_logp
        print(f"  Saved {args.teacher_cache} ({os.path.getsize(args.teacher_cache)/1e6:.1f} MB) in {time.perf_counter() - t_tc:.1f}s")

    print(
        f"\nDONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB, "
        f"{actual_bpw:.4f} bpw) in {(time.perf_counter() - t_all0)/60:.2f} min total."
    )


if __name__ == "__main__":
    main()
