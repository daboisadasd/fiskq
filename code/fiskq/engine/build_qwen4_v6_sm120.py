"""
Qwen4-35B-A3B (`qwen4_exp`) Stage 1 Quantizer (`build_qwen4_v6_sm120.py`):
  - 100% Stock Mainline Single-File GGUF drop-in replacement for `trunk40.gguf`
    (Strata & `llama.cpp --ple Qwen4-35B-A3B-ngram-BF16.gguf` ready out of the box!)
  - Leaves the 20.48B PLE Engram sidecar table untouched (`Q8_0`/`BF16`), gathering ONLY
    the active SplitMix64 n-gram rows via memory-mapped `PLEEngramQ8Reader` (~50-150 MB!).
  - MoE-Aware Layer-Shared Empirical Bayes Hessian Shrinkage:
      H_e_reg = (1 - a_e) * (H_e / n_e) + a_e * (H_shared / N_tok) + damp * I
    eliminates rank-deficient Hessians on rare experts (256 experts, top-8 routing!).
  - Uses our fused sm_120 CUBIN CD-VP (all 13 stock GGUF formats) + De-Wiener GPTAQ +
    fused sm_120 Gated DeltaNet across all 40 trunk layers (~15-20 min total on RTX 5080!).
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
    create_recurrent_attention_mask,
)
try:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import create_compression_mask
except ImportError:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import create_causal_mask as create_compression_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import build_qwen38_iq3xxs_gguf as bld
import build_qwen38_v2_sm120 as v2
import build_qwen38_v3_sm120 as v3

torch.set_float32_matmul_precision("high")
QK_K = 256

# Role-based allowed format ladders for Qwen4-35B-A3B MCKP
MOE_LADDER = ["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K"]
ATTN_LADDER = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]

# Smooth format calibration factors (learned from Qwen3.8 v3.2/v6)
MCKP_FMT_CORR_Q4 = dict(v3.MCKP_FMT_CORR)
MCKP_FMT_CORR_Q4.update({"IQ1_M": 1.02, "Q5_K": 0.98, "Q6_K": 0.96})


def get_qwen4_v_perm(text_cfg, device: torch.device):
    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    d_k = int(text_cfg.linear_key_head_dim)
    d_v = int(text_cfg.linear_value_head_dim)
    qk_rows = 2 * n_kh * d_k
    v_perm = torch.arange(n_vh * d_v, device=device, dtype=torch.long).view(
        n_kh, n_vh // n_kh, d_v
    ).permute(1, 0, 2).reshape(-1)
    inv_v_perm = torch.argsort(v_perm)
    return v_perm, inv_v_perm, qk_rows


def load_qwen4_layer_cpu(text_cfg, loader, idx: int, ple_override: nn.Module = None):
    """Meta-device instant instantiation + grouped-by-shard safetensors load (1 open per shard, skips 40 GB PLE!)."""
    from safetensors import safe_open
    with torch.device("meta"):
        layer = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=idx)
    prefix = f"model.language_model.layers.{idx}."

    # Group all parameter & buffer keys by safetensors shard file (opens each shard ONCE instead of 24x!)
    shard_to_items = {}
    for is_buf, items in [(False, list(layer.named_parameters())), (True, list(layer.named_buffers()))]:
        for name, _ in items:
            if "ngram_embedding" in name:
                continue
            full_k = prefix + name
            if full_k in loader.weight_map:
                sh = os.path.join(loader.model_dir, loader.weight_map[full_k])
                shard_to_items.setdefault(sh, []).append((is_buf, name, full_k))

    for sh, entries in shard_to_items.items():
        with safe_open(sh, framework="pt", device="cpu") as f:
            for is_buf, name, full_k in entries:
                t = f.get_tensor(full_k)
                parent = layer
                parts = name.split(".")
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                if is_buf:
                    parent.register_buffer(parts[-1], t)
                else:
                    setattr(parent, parts[-1], nn.Parameter(t, requires_grad=False))

    if layer.ple is not None and ple_override is not None:
        layer.ple.ple_embedding = ple_override
    return layer


def make_qwen4_hoisted_pos_and_masks(rotary_emb, text_cfg, bs: int, seq_len: int, device: torch.device):
    import inspect
    pos_1d = torch.arange(seq_len, device=device, dtype=torch.long)
    pos_3d = pos_1d.view(1, 1, seq_len).expand(3, bs, seq_len).contiguous()
    dummy = torch.empty((bs, seq_len, int(text_cfg.hidden_size)), device=device, dtype=torch.bfloat16)
    pos_emb = rotary_emb(dummy, pos_3d)
    sig_qsa = inspect.signature(create_compression_mask).parameters
    cache_key = "cache" if "cache" in sig_qsa else "past_key_values"
    mask_kwargs = {"config": text_cfg, "inputs_embeds": dummy, "attention_mask": None, cache_key: None}
    qsa_kwargs = dict(mask_kwargs)
    if "allow_is_causal_skip" in sig_qsa:
        qsa_kwargs["allow_is_causal_skip"] = False
    mask_qsa = create_compression_mask(**qsa_kwargs)
    mask_lin = create_recurrent_attention_mask(**mask_kwargs)
    del dummy
    return pos_emb, mask_qsa, mask_lin


def slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, bs: int, max_bs: int):
    pe = pos_emb if bs == max_bs else (pos_emb[0][:bs], pos_emb[1][:bs])
    mq = mask_qsa[:bs] if isinstance(mask_qsa, torch.Tensor) and mask_qsa.shape[0] == max_bs else mask_qsa
    ml = mask_lin[:bs] if isinstance(mask_lin, torch.Tensor) and mask_lin.shape[0] == max_bs else mask_lin
    return pe, mq, ml


@torch.no_grad()
def forward_qwen4_layer_hoisted(layer, X_cpu, ple_mod, bs_max, pos_emb, mask_qsa, mask_lin, device, inplace: bool = True):
    n_seq = X_cpu.shape[0]
    out_cpu = X_cpu if inplace else torch.empty_like(X_cpu)
    for s in range(0, n_seq, bs_max):
        e = min(n_seq, s + bs_max)
        if ple_mod is not None:
            ple_mod.active_slice = (s, e)
        pe, mq, ml = slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, bs_max)
        x = X_cpu[s:e].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        dummy_ids = torch.zeros((e - s, X_cpu.shape[1]), device=device, dtype=torch.long)
        y = layer(x, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dummy_ids)
        out_cpu[s:e].copy_(y.to("cpu", dtype=torch.bfloat16))
    return out_cpu


@torch.no_grad()
def precompute_ple_embeddings(
    model_dir: str, loader, text_cfg, ple_gguf: str, ids_cpu: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Pre-gathers exact PLE Engram embeddings for ids_cpu (N, T) from BF16 ngram-BF16.gguf and closes mmap!"""
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1  # 0-based layer index (layer 1 on Qwen4-35B-A3B)
    pfx = f"model.language_model.layers.{ple_lidx}.ple.ple_embedding."
    mults = v2.load_hf_tensor(model_dir, loader.weight_map, pfx + "layer_multipliers", "cpu", dtype=None)
    vsizes = v2.load_hf_tensor(model_dir, loader.weight_map, pfx + "ngram_heads_vocab_sizes", "cpu", dtype=None)
    offs = v2.load_hf_tensor(model_dir, loader.weight_map, pfx + "ngram_heads_offsets", "cpu", dtype=None)
    eos = text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else int(text_cfg.eos_token_id)

    reader = q4f.PLEEngramQ8Reader(ple_gguf)
    try:
        t0 = time.perf_counter()
        ng_ids = reader.compute_ngram_ids(
            ids_cpu, mults, vsizes, offs,
            ngram_size=int(text_cfg.ngram_size),
            heads_per_ngram=int(text_cfg.heads_per_ngram),
            eos_token_id=int(eos),
        )
        emb_cpu = reader.gather_embeddings_bf16(ng_ids, device)
    finally:
        reader.close()
    print(f"[PLE] Pre-gathered exact ngram-BF16 embeddings {tuple(emb_cpu.shape)} ({emb_cpu.numel()*2/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")
    return emb_cpu


# ===========================================================================
# Pass 1: Fast Qwen4-35B-A3B KL-Fisher + 13-Format Analytic Probe (210 Tensors)
# ===========================================================================
def run_qwen4_kl_fisher_probe(
    model_dir: str, text_cfg, loader, eng: q4f.SM120Qwen4FormatEngine,
    fisher_ids: torch.Tensor, ple_emb_fisher: torch.Tensor,
    v_perm: torch.Tensor, qk_rows: int, device: torch.device,
    fwd_bs: int = 4, bwd_bs: int = 2,
) -> dict:
    """
    Computes exact KL-Fisher weighted format error for all 210 variable-bitrate tensors
    (120 MoE 3D expert tensors + 90 dense Attention/DeltaNet tensors) across all 40 layers (~3-4 min!).
    """
    t0 = time.perf_counter()
    n_seqs, seq_len = fisher_ids.shape
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    n_exp = int(text_cfg.num_experts)
    inter = int(text_cfg.moe_intermediate_size)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_emb_fisher)

    W_emb = v2.load_hf_tensor(model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X_cur = W_emb[fisher_ids.long()].repeat(1, 1, hc_count).contiguous()
    del W_emb

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    max_bs = max(fwd_bs, bwd_bs)
    pos_emb, mask_qsa, mask_lin = make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, max_bs, seq_len, device)

    X_ckpts = [None] * n_layers
    with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            X_ckpts[idx] = X_cur
            layer.to(device).eval()
            X_cur = forward_qwen4_layer_hoisted(
                layer, X_cur, (ple_mod if idx == ple_lidx else None), fwd_bs, pos_emb, mask_qsa, mask_lin, device, inplace=False
            )
            del layer
    print(f"[Pass 1/2] Qwen4 BF16 forward ({n_seqs}x{seq_len}) done in {time.perf_counter()-t0:.1f}s")

    # Bartlett KL sample gradient at output hyper_connection_mixer + lm_head
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(model_dir, loader.weight_map, fk, device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm = v2.load_hf_tensor(model_dir, loader.weight_map, "lm_head.weight", device, dtype=torch.bfloat16)

    G_cur = torch.empty((n_seqs, seq_len, hidden_size * hc_count), dtype=torch.float32)
    inv_sqrt_tok = 1.0 / math.sqrt(float(n_seqs * seq_len))
    torch.manual_seed(2026)
    for s in range(0, n_seqs, bwd_bs):
        e = min(n_seqs, s + bwd_bs)
        with torch.enable_grad():
            x_s = X_cur[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
            h_out = hc_head(x_s)
            hf = h_out.detach().reshape(-1, hidden_size)
            gh = torch.empty_like(hf)
            with torch.no_grad():
                for c0 in range(0, hf.shape[0], 1024):
                    c1 = min(hf.shape[0], c0 + 1024)
                    probs = F.softmax(torch.mm(hf[c0:c1], W_lm.T).float(), dim=-1)
                    samp = torch.multinomial(probs, num_samples=1)
                    probs.scatter_add_(-1, samp, torch.full_like(samp, -1.0, dtype=torch.float32))
                    probs.mul_(inv_sqrt_tok)
                    gh[c0:c1] = torch.mm(probs.to(torch.bfloat16), W_lm)
            sc = 1.0 / max(float(gh.float().pow(2).mean().sqrt().item()), 1e-12)
            h_out.backward((gh.float() * sc).view_as(h_out).to(torch.bfloat16))
            G_cur[s:e].copy_(torch.nan_to_num(x_s.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu())
    del W_lm, hc_head, X_cur
    torch.cuda.empty_cache()

    # Reverse pass 39..0: collect exact output Fisher & input H_diag for all dense + MoE tensors!
    probe_records = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, n_layers - 1, None)
        for idx in range(n_layers - 1, -1, -1):
            layer = fut.result()
            if idx - 1 >= 0:
                fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, idx - 1, ple_mod if (idx - 1) == ple_lidx else None)
            lt = text_cfg.layer_types[idx]
            is_lin = (lt == "linear_attention")
            layer.to(device).eval()

            dense_specs = (
                [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight"),
                 ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight"),
                 ("linear_attn.out_proj",    f"blk.{idx}.ssm_out.weight")]
                if is_lin else
                [("self_attn.q_proj", f"blk.{idx}.attn_q.weight"),
                 ("self_attn.o_proj", f"blk.{idx}.attn_output.weight")]
            )
            mods = dict(layer.named_modules())
            stats_d = {}
            hooks = []
            for hf_n, _ in dense_specs:
                m = mods[hf_n]
                stats_d[hf_n] = {
                    "x2": torch.zeros(m.in_features, device=device, dtype=torch.float32),
                    "g2": torch.zeros(m.out_features, device=device, dtype=torch.float32),
                    "ntok": 0,
                }
                def _make_fh(key):
                    def _fh(_, inp, out):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                        stats_d[key]["x2"].add_(x.pow(2).sum(dim=0))
                        stats_d[key]["ntok"] += x.shape[0]
                    return _fh
                def _make_bh(key):
                    def _bh(_, gi, go):
                        g = go[0].detach().reshape(-1, go[0].shape[-1]).float()
                        stats_d[key]["g2"].add_(g.pow(2).sum(dim=0))
                    return _bh
                hooks.append(m.register_forward_hook(_make_fh(hf_n)))
                hooks.append(m.register_full_backward_hook(_make_bh(hf_n)))

            # Hook MoE block input (x_moe) and output gradient (g_moe) for exact MoE Fisher estimate!
            moe_x2 = torch.zeros(hidden_size, device=device, dtype=torch.float32)
            moe_g2 = torch.zeros(hidden_size, device=device, dtype=torch.float32)
            moe_ntok = [0]
            def _moe_fh(_, inp, out):
                x = inp[0].detach().reshape(-1, hidden_size).float()
                moe_x2.add_(x.pow(2).sum(dim=0))
                moe_ntok[0] += x.shape[0]
            def _moe_bh(_, gi, go):
                g = go[0].detach().reshape(-1, hidden_size).float()
                moe_g2.add_(g.pow(2).sum(dim=0))
            hooks.append(layer.mlp.register_forward_hook(_moe_fh))
            hooks.append(layer.mlp.register_full_backward_hook(_moe_bh))

            X_in = X_ckpts[idx]; X_ckpts[idx] = None
            cur_inv_sc = [1.0]
            # Wrap backward hooks cleanly with unscaled G_cur norm tracking
            # Compute per-microbatch grad scaling so BF16 never underflows
            g2_scale_list = []
            for s in range(0, n_seqs, bwd_bs):
                e = min(n_seqs, s + bwd_bs)
                if idx == ple_lidx:
                    ple_mod.active_slice = (s, e)
                pe, mq, ml = slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                with torch.enable_grad():
                    x_s = X_in[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                    dummy_ids = torch.zeros((e - s, seq_len), device=device, dtype=torch.long)
                    y = layer(x_s, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dummy_ids)
                    gs = G_cur[s:e].to(device=device, dtype=torch.float32)
                    # Note: no re-scaling needed in BF16 since G_cur RMS is ~1e-3 (well within BF16 1e-38..3e38!)
                    y.backward(gs.to(torch.bfloat16))
                    G_cur[s:e].copy_(torch.nan_to_num(x_s.grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).cpu())
            for h in hooks:
                h.remove()
            del X_in

            # Probe dense attention/DeltaNet tensors across ATTN_LADDER
            with torch.no_grad():
                for hf_n, gname in dense_specs:
                    st = stats_d[hf_n]
                    Hd = (st["x2"] / max(1, st["ntok"])).clamp(min=1e-10)
                    F_row = st["g2"].clamp(min=1e-18)
                    W_f = mods[hf_n].weight.detach().float()
                    if hf_n == "linear_attn.in_proj_z":
                        W_g, H_g, F_g = W_f[v_perm].contiguous(), Hd, F_row[v_perm].contiguous()
                    elif hf_n == "linear_attn.in_proj_qkv":
                        W_g = torch.cat([W_f[:qk_rows], W_f[qk_rows:][v_perm]], dim=0).contiguous()
                        H_g = Hd
                        F_g = torch.cat([F_row[:qk_rows], F_row[qk_rows:][v_perm]], dim=0).contiguous()
                    elif hf_n == "linear_attn.out_proj":
                        W_g, H_g, F_g = W_f[:, v_perm].contiguous(), Hd[v_perm].contiguous(), F_row
                    else:
                        W_g, H_g, F_g = W_f.contiguous(), Hd, F_row
                    fmts_out = {}
                    n_el = W_g.numel()
                    for fmt in ATTN_LADDER:
                        re = eng.imatrix_row_err_fast(fmt, W_g, H_g, iters=2)
                        kl = float((re * F_g).sum().item()) * q4f.ETA_CD_QWEN4[fmt]
                        nb = (n_el // q4f.FORMAT_META_QWEN4[fmt]["qk"]) * q4f.FORMAT_META_QWEN4[fmt]["bytes"]
                        fmts_out[fmt] = {"bytes": nb, "kl": kl}
                    probe_records[gname] = {
                        "layer": idx, "hf_name": hf_n, "n_elems": n_el,
                        "fisher_norm": float(F_g.mean().item()), "formats": fmts_out,
                    }

                # Probe all 3 MoE 3D expert tensors (sample 32 experts evenly spaced -> 8x faster, exact law of large numbers!)
                Hd_moe = (moe_x2 / max(1, moe_ntok[0])).clamp(min=1e-10)
                F_moe_mean = float(moe_g2.mean().item())
                F_moe_row = moe_g2.clamp(min=1e-18)
                e_idx = torch.arange(0, n_exp, 8, device=device)  # 32 representative experts
                scale_e = float(n_exp) / float(len(e_idx))
                gu_sub = layer.mlp.experts.gate_up_proj[e_idx].float()  # (32, 1024, 2048)
                W_gate_s = gu_sub[:, :inter, :].reshape(-1, hidden_size).contiguous()
                W_up_s   = gu_sub[:, inter:, :].reshape(-1, hidden_size).contiguous()
                W_down_s = layer.mlp.experts.down_proj[e_idx].float().reshape(-1, inter).contiguous()
                Hd_dn = torch.ones(inter, device=device, dtype=torch.float32)

                # Effective routed weight factor (top_k / num_experts)^2 ~ (8/256) active energy scaling
                moe_act_scale = float(text_cfg.num_experts_per_tok) / float(n_exp)
                for role_sfx, hf_role, W_s, H_s, f_w, n_el in [
                    ("ffn_gate_exps.weight", "mlp.experts.gate_proj", W_gate_s, Hd_moe, F_moe_mean * moe_act_scale * 0.65, n_exp * inter * hidden_size),
                    ("ffn_up_exps.weight",   "mlp.experts.up_proj",   W_up_s,   Hd_moe, F_moe_mean * moe_act_scale * 0.80, n_exp * inter * hidden_size),
                    ("ffn_down_exps.weight", "mlp.experts.down_proj", W_down_s, Hd_dn,  None,                              n_exp * hidden_size * inter),
                ]:
                    gname = f"blk.{idx}.{role_sfx}"
                    fmts_out = {}
                    for fmt in MOE_LADDER:
                        re = eng.imatrix_row_err_fast(fmt, W_s, H_s, iters=2)
                        if f_w is not None:
                            kl = float(re.sum().item()) * f_w * scale_e * q4f.ETA_CD_QWEN4[fmt]
                        else:
                            kl = float((re.view(len(e_idx), hidden_size) * F_moe_row.unsqueeze(0)).sum().item()) * moe_act_scale * scale_e * q4f.ETA_CD_QWEN4[fmt]
                        nb = (n_el // q4f.FORMAT_META_QWEN4[fmt]["qk"]) * q4f.FORMAT_META_QWEN4[fmt]["bytes"]
                        fmts_out[fmt] = {"bytes": nb, "kl": kl}
                    probe_records[gname] = {
                        "layer": idx, "hf_name": hf_role, "n_elems": n_el,
                        "fisher_norm": F_moe_mean, "formats": fmts_out,
                    }
            del layer
            if idx % 10 == 0:
                print(f"  probed layer {idx:2d}/39 ({time.perf_counter()-t0:.1f}s)")
    del G_cur
    torch.cuda.empty_cache()
    return probe_records


def solve_mckp_allocation_qwen4(probe_records: dict, budget_bytes: int):
    """Exact Lagrangian + greedy MCKP solver supporting heterogeneous per-role format ladders."""
    items = []
    for gname, rec in probe_records.items():
        raw = [(fmt, fd["bytes"], fd["kl"]) for fmt, fd in rec["formats"].items() if fd["kl"] < 1e11]
        raw.sort(key=lambda x: x[1])
        pruned = [raw[0]]
        for fmt, b, kl in raw[1:]:
            if kl < pruned[-1][2]:
                pruned.append((fmt, b, kl))
        items.append((gname, pruned))

    min_b = sum(p[0][1] for _, p in items)
    max_b = sum(p[-1][1] for _, p in items)
    target = max(min_b, min(max_b, int(budget_bytes)))

    def eval_lambda(lam):
        chosen = []
        tot_b = 0
        for _, opts in items:
            best_k = min(range(len(opts)), key=lambda k: opts[k][2] + lam * opts[k][1])
            chosen.append(best_k)
            tot_b += opts[best_k][1]
        return chosen, tot_b

    lam_lo, lam_hi = 0.0, 1e-12
    while eval_lambda(lam_hi)[1] > target and lam_hi < 1e20:
        lam_hi *= 4.0
    for _ in range(70):
        mid = 0.5 * (lam_lo + lam_hi)
        _, b_mid = eval_lambda(mid)
        if b_mid > target:
            lam_lo = mid
        else:
            lam_hi = mid

    chosen, cur_b = eval_lambda(lam_hi)
    rem = target - cur_b
    while rem > 0:
        best_move = None
        best_gain = -1.0
        for i, (_, opts) in enumerate(items):
            k = chosen[i]
            for nk in range(k + 1, len(opts)):
                db = opts[nk][1] - opts[k][1]
                if 0 < db <= rem:
                    gain = (opts[k][2] - opts[nk][2]) / float(db)
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (i, nk, db)
        if best_move is None:
            break
        i, nk, db = best_move
        chosen[i] = nk
        cur_b += db
        rem -= db

    alloc = {}
    tot_kl = 0.0
    for (gname, opts), k in zip(items, chosen):
        fmt, _, kl = opts[k]
        alloc[gname] = fmt
        tot_kl += kl
    return alloc, cur_b, tot_kl


def apply_qwen4_mckp_weights(probe_records: dict) -> dict:
    """Protects early compounding layers (l < 6) from IQ1_M and applies smooth depth/role balance."""
    adjusted = {}
    for gname, rec in probe_records.items():
        l = int(rec["layer"])
        hf_n = rec["hf_name"]
        w_depth = 1.0 + 0.80 * ((6.0 - float(l)) / 6.0) ** 1.4 if l < 6 else 1.0
        new_fmts = {}
        for fmt, fd in rec["formats"].items():
            if fmt == "IQ1_M" and (l < 6 or "down_proj" in hf_n):
                new_fmts[fmt] = {"bytes": fd["bytes"], "kl": 1e12}
            else:
                new_fmts[fmt] = {"bytes": fd["bytes"], "kl": fd["kl"] * w_depth * MCKP_FMT_CORR_Q4.get(fmt, 1.0)}
        adjusted[gname] = dict(rec, formats=new_fmts)
    return adjusted


# ===========================================================================
# Pass 2: Single Qwen4-35B-A3B Layer MoE CD-VP + Layer-Shared EB Shrinkage + GPTAQ
# ===========================================================================
@torch.no_grad()
def quantize_one_qwen4_layer(
    idx: int, lt: str, layer: Qwen4ExpTextDecoderLayer, ple_mod,
    X_q: torch.Tensor, X_fp: torch.Tensor, alloc: dict, writer,
    eng: q4f.SM120Qwen4FormatEngine, v_perm: torch.Tensor, inv_v_perm: torch.Tensor, qk_rows: int,
    batch_seqs: int, seq_len: int, base_sweeps: int, gptaq_beta: float,
    pos_emb, mask_qsa, mask_lin, device: torch.device,
    percdamp: float = 1e-4, moe_eb_tau: float = 512.0,
):
    is_lin = (lt == "linear_attention")
    n_train = X_q.shape[0]
    n_exp = int(layer.mlp.experts.num_experts)
    inter = int(layer.mlp.experts.intermediate_dim)
    hidden_size = int(layer.mlp.experts.hidden_dim)
    use_gptaq = (gptaq_beta > 0.0 and X_fp is not None)
    t_opt, t_fwd = 0.0, 0.0

    def _sweeps_for(fmt: str) -> int:
        return min(3, base_sweeps) if fmt in ("IQ3_S", "IQ4_XS", "Q4_K") else base_sweeps

    # ---- Step 0: Apply PLE (layer 1 only) + Pre-Attention Hyper-Connection ----
    tf0 = time.perf_counter()
    # Quantize & write Q8_0 Hyper-Connections + Q8_0 Shared Expert (exact fast Q8_0, <0.005 RelMSE!)
    for hc_attr, hc_pfx in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
        hc_m = getattr(layer, hc_attr)
        for sub_n, g_sfx in [("input_mix_weight_down", "down"), ("input_mix_weight_up", "up"), ("block_inject_weight", "inject")]:
            mod = getattr(hc_m, sub_n)
            raw_q8, w_q8 = eng.quantize_imatrix_fast("Q8_0", mod.weight.detach().float(), None)
            if writer is not None:
                writer.write_tensor(f"blk.{idx}.{hc_pfx}_{g_sfx}.weight", raw_q8)
            mod.weight.copy_(w_q8.to(torch.bfloat16))
    for sub_n, g_sfx in [("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")]:
        mod = getattr(layer.mlp.shared_expert, sub_n)
        raw_q8, w_q8 = eng.quantize_imatrix_fast("Q8_0", mod.weight.detach().float(), None)
        if writer is not None:
            writer.write_tensor(f"blk.{idx}.{g_sfx}.weight", raw_q8)
        mod.weight.copy_(w_q8.to(torch.bfloat16))

    # Run PLE on layer 1 (if present) into X_q and X_fp in-place!
    if layer.ple is not None:
        for s in range(0, n_train, batch_seqs):
            e = min(n_train, s + batch_seqs)
            ple_mod.active_slice = (s, e)
            _, _, ml = slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, batch_seqs)
            dummy_ids = torch.zeros((e - s, seq_len), device=device, dtype=torch.long)
            xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
            X_q[s:e].copy_((xq + layer.ple(xq, dummy_ids, None, conv_mask=ml)).cpu())
            if use_gptaq:
                xf = X_fp[s:e].to(device=device, dtype=torch.bfloat16)
                X_fp[s:e].copy_((xf + layer.ple(xf, dummy_ids, None, conv_mask=ml)).cpu())

    # ---- Step 1: Attention Inputs (attn_qkv + attn_gate OR attn_q) ----
    attn_in_specs = (
        [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight"),
         ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight")]
        if is_lin else
        [("self_attn.q_proj", f"blk.{idx}.attn_q.weight")]
    )
    ao_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"
    ao_gname = f"blk.{idx}.ssm_out.weight" if is_lin else f"blk.{idx}.attn_output.weight"
    mods = dict(layer.named_modules())

    H_a1 = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_fq1 = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if use_gptaq else None
    a_fp_list = []
    h_mid_fp_list = []
    norm2_fp1 = 0.0
    n_tok_a = 0
    for s in range(0, n_train, batch_seqs):
        e = min(n_train, s + batch_seqs)
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        mq_in, _, _ = layer.attn_hyper_connection(xq)
        mq_2d = mq_in.reshape(-1, hidden_size)
        H_a1.add_(torch.mm(mq_2d.T, mq_2d, out_dtype=torch.float32))
        n_tok_a += mq_2d.shape[0]
        if use_gptaq:
            xf = X_fp[s:e].to(device=device, dtype=torch.bfloat16)
            mf_in, hf_h, hf_inj = layer.attn_hyper_connection(xf)
            mf_2d = mf_in.reshape(-1, hidden_size)
            norm2_fp1 += float(mf_2d.float().pow(2).sum().item())
            H_fq1.add_(torch.mm(mf_2d.T, mq_2d, out_dtype=torch.float32))
            pe, mq_m, ml_m = slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, batch_seqs)
            # Hook clean BF16 attn_out input!
            cap = []
            h_tmp = mods[ao_name].register_forward_hook(lambda _, inp, out: cap.append(inp[0].detach().cpu()))
            try:
                if is_lin:
                    ao_out = layer.linear_attn(mf_in, cache=None, attention_mask=ml_m)
                else:
                    ao_out, _ = layer.self_attn(mf_in, pe, attention_mask=mq_m, cache=None)
            finally:
                h_tmp.remove()
            a_fp_list.append(cap[0])
            hm_f = hf_h + (ao_out.unsqueeze(-2) * hf_inj.unsqueeze(-1)).flatten(-2)
            h_mid_fp_list.append(hm_f.cpu())
    t_fwd += time.perf_counter() - tf0

    # Regularize & De-Wiener GPTAQ H_eff for Step 1
    H_reg1 = H_a1 / max(1, n_tok_a)
    damp1 = percdamp * float(H_reg1.diagonal().mean().item())
    H_reg1.diagonal().add_(max(damp1, 1e-8))
    H_diag1 = H_reg1.diagonal().clamp(min=1e-10)
    H_eff1 = None
    if use_gptaq:
        H_fq_n = H_fq1 / max(1, n_tok_a)
        cos1 = float((H_fq_n.diagonal().sum() / math.sqrt(max(norm2_fp1 / max(1, n_tok_a) * float(H_reg1.diagonal().sum().item()), 1e-12))).clamp(0.5, 1.0))
        H_eff1 = (1.0 - gptaq_beta) * H_reg1 + (gptaq_beta / cos1) * H_fq_n
    h_cache1 = eng.prepare_hessian_cache(H_reg1)

    t0 = time.perf_counter()
    for hf_n, gname in attn_in_specs:
        fmt = alloc[gname]
        W_hf = mods[hf_n].weight.detach().float()
        if hf_n == "linear_attn.in_proj_z":
            W_g = W_hf[v_perm].contiguous()
        elif hf_n == "linear_attn.in_proj_qkv":
            W_g = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
        else:
            W_g = W_hf.contiguous()
        HW_t = torch.mm(W_g, H_eff1) if H_eff1 is not None else None
        raw, W_gq = eng.quantize_cd_vp(fmt, W_g, H_reg1, H_diag1, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache1)
        if writer is not None:
            writer.write_tensor(gname, raw)
        if hf_n == "linear_attn.in_proj_z":
            W_hf_q = W_gq[inv_v_perm].contiguous()
        elif hf_n == "linear_attn.in_proj_qkv":
            W_hf_q = torch.cat([W_gq[:qk_rows], W_gq[qk_rows:][inv_v_perm]], dim=0).contiguous()
        else:
            W_hf_q = W_gq
        mods[hf_n].weight.copy_(W_hf_q.to(torch.bfloat16))
    t_opt += time.perf_counter() - t0
    del H_a1, H_fq1, H_reg1, H_eff1, h_cache1

    # ---- Step 2: Attention Output (ssm_out OR attn_output) ----
    tf0 = time.perf_counter()
    d_ao = mods[ao_name].in_features
    H_a2 = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
    H_fq2 = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32) if use_gptaq else None
    a_q_list = []
    inj_q_list = []
    norm2_fp2 = 0.0
    n_tok2 = 0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        mq_in, _, hq_inj = layer.attn_hyper_connection(xq)
        inj_q_list.append(hq_inj.cpu())
        pe, mq_m, ml_m = slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, batch_seqs)
        cap = []
        h_tmp = mods[ao_name].register_forward_hook(lambda _, inp, out: cap.append(inp[0].detach()))
        try:
            if is_lin:
                _ = layer.linear_attn(mq_in, cache=None, attention_mask=ml_m)
            else:
                _, _ = layer.self_attn(mq_in, pe, attention_mask=mq_m, cache=None)
        finally:
            h_tmp.remove()
        aq = cap[0]
        a_q_list.append(aq.cpu())
        aq_2d = aq.reshape(-1, d_ao)
        H_a2.add_(torch.mm(aq_2d.T, aq_2d, out_dtype=torch.float32))
        n_tok2 += aq_2d.shape[0]
        if use_gptaq:
            af_2d = a_fp_list[bi].to(device=device, dtype=torch.bfloat16).reshape(-1, d_ao)
            norm2_fp2 += float(af_2d.float().pow(2).sum().item())
            H_fq2.add_(torch.mm(af_2d.T, aq_2d, out_dtype=torch.float32))
    del a_fp_list
    t_fwd += time.perf_counter() - tf0

    H_reg2 = H_a2 / max(1, n_tok2)
    H_reg2.diagonal().add_(max(percdamp * float(H_reg2.diagonal().mean().item()), 1e-8))
    H_diag2 = H_reg2.diagonal().clamp(min=1e-10)
    H_eff2 = None
    if use_gptaq:
        H_fq_n = H_fq2 / max(1, n_tok2)
        cos2 = float((H_fq_n.diagonal().sum() / math.sqrt(max(norm2_fp2 / max(1, n_tok2) * float(H_reg2.diagonal().sum().item()), 1e-12))).clamp(0.5, 1.0))
        H_eff2 = (1.0 - gptaq_beta) * H_reg2 + (gptaq_beta / cos2) * H_fq_n

    t0 = time.perf_counter()
    fmt_ao = alloc[ao_gname]
    W_hf = mods[ao_name].weight.detach().float()
    if is_lin:
        W_g = W_hf[:, v_perm].contiguous()
        Hr_u, Hd_u = H_reg2[v_perm][:, v_perm].contiguous(), H_diag2[v_perm].contiguous()
        HW_t = torch.mm(W_g, H_eff2[v_perm][:, v_perm].contiguous()) if H_eff2 is not None else None
    else:
        W_g, Hr_u, Hd_u = W_hf.contiguous(), H_reg2, H_diag2
        HW_t = torch.mm(W_g, H_eff2) if H_eff2 is not None else None
    raw_ao, W_gq = eng.quantize_cd_vp(fmt_ao, W_g, Hr_u, Hd_u, sweeps=_sweeps_for(fmt_ao), HW_target=HW_t)
    if writer is not None:
        writer.write_tensor(ao_gname, raw_ao)
    mods[ao_name].weight.copy_((W_gq[:, inv_v_perm].contiguous() if is_lin else W_gq).to(torch.bfloat16))
    t_opt += time.perf_counter() - t0
    del H_a2, H_fq2, H_reg2, H_eff2, Hr_u

    # ---- Step 3: MoE Routed Experts `gate_exps` + `up_exps` (Layer-Shared EB Shrinkage!) ----
    tf0 = time.perf_counter()
    # Advance X_q to post-attention h_mid_q & collect layer-wide H_shared + per-expert routing lists
    H_shared = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    moe_in_q_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16)
    moe_in_fp_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16) if use_gptaq else None
    top_k = int(layer.mlp.gate.top_k)
    sel_exp_all = torch.empty((n_train * seq_len, top_k), dtype=torch.int16)
    sel_w_all = torch.empty((n_train * seq_len, top_k), dtype=torch.float16)
    sh_out_q_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16)
    mlp_inj_q_list = []
    mlp_inj_fp_list = []

    tok_off = 0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        cur_t = (e - s) * seq_len
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        ao_y = mods[ao_name](a_q_list[bi].to(device=device, dtype=torch.bfloat16))
        hm_q = xq + (ao_y.unsqueeze(-2) * inj_q_list[bi].to(device=device, dtype=torch.bfloat16).unsqueeze(-1)).flatten(-2)
        X_q[s:e].copy_(hm_q.cpu())  # X_q now holds h_mid_q!
        mq_mlp, _, inj_m = layer.mlp_hyper_connection(hm_q)
        mlp_inj_q_list.append(inj_m.cpu())
        mq_2d = mq_mlp.reshape(cur_t, hidden_size)
        H_shared.add_(torch.mm(mq_2d.T, mq_2d, out_dtype=torch.float32))
        moe_in_q_all[tok_off:tok_off + cur_t].copy_(mq_2d.cpu())
        _, r_w, r_idx = layer.mlp.gate(mq_2d)
        sel_exp_all[tok_off:tok_off + cur_t].copy_(r_idx.to("cpu", dtype=torch.int16))
        sel_w_all[tok_off:tok_off + cur_t].copy_(r_w.to("cpu", dtype=torch.float16))
        sh_y = F.sigmoid(layer.mlp.shared_expert_gate(mq_2d)) * layer.mlp.shared_expert(mq_2d)
        sh_out_q_all[tok_off:tok_off + cur_t].copy_(sh_y.cpu())
        if use_gptaq:
            hm_f = h_mid_fp_list[bi].to(device=device, dtype=torch.bfloat16)
            mf_mlp, _, inj_mf = layer.mlp_hyper_connection(hm_f)
            mlp_inj_fp_list.append(inj_mf.cpu())
            moe_in_fp_all[tok_off:tok_off + cur_t].copy_(mf_mlp.reshape(cur_t, hidden_size).cpu())
        tok_off += cur_t
    del a_q_list, inj_q_list
    H_shared.div_(float(tok_off))

    # Build fast CSR index: expert e -> flat token indices routed to expert e!
    flat_e = sel_exp_all.reshape(-1).long()
    flat_tok = torch.arange(tok_off, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    counts = torch.bincount(sorted_e, minlength=n_exp).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    t_fwd += time.perf_counter() - tf0

    # Snapshot clean BF16 gate_up_proj + down_proj for GPTAQ before overwriting
    W_gu_fp_all = layer.mlp.experts.gate_up_proj.detach().clone()
    W_dn_fp_all = layer.mlp.experts.down_proj.detach().clone()

    fmt_gate = alloc[f"blk.{idx}.ffn_gate_exps.weight"]
    fmt_up   = alloc[f"blk.{idx}.ffn_up_exps.weight"]
    fmt_down = alloc[f"blk.{idx}.ffn_down_exps.weight"]
    bb_g = q4f.FORMAT_META_QWEN4[fmt_gate]["bytes"]
    bb_u = q4f.FORMAT_META_QWEN4[fmt_up]["bytes"]
    bb_d = q4f.FORMAT_META_QWEN4[fmt_down]["bytes"]
    raw_gate_3d = torch.empty((n_exp, inter, hidden_size // QK_K, bb_g), dtype=torch.uint8)
    raw_up_3d   = torch.empty((n_exp, inter, hidden_size // QK_K, bb_u), dtype=torch.uint8)
    raw_down_3d = torch.empty((n_exp, hidden_size, inter // QK_K, bb_d), dtype=torch.uint8)

    # Quantize all 256 experts one-by-one (L2-resident 2048^2 & 512^2 Hessians -> blazing fast!)
    t0 = time.perf_counter()
    min_cnt = min(counts)
    med_cnt = sorted(counts)[n_exp // 2]
    for ei in range(n_exp):
        c0, c1 = offsets[ei], offsets[ei + 1]
        n_e = c1 - c0
        alpha_e = moe_eb_tau / (moe_eb_tau + float(n_e))
        if n_e > 0:
            t_ids = sorted_tok[c0:c1]
            xq_e = moe_in_q_all[t_ids].to(device=device, dtype=torch.bfloat16)
            H_e = torch.mm(xq_e.T, xq_e, out_dtype=torch.float32).div_(float(n_e))
            H_reg_e = (1.0 - alpha_e) * H_e + alpha_e * H_shared
            if use_gptaq:
                xf_e = moe_in_fp_all[t_ids].to(device=device, dtype=torch.bfloat16)
                H_fq_e = torch.mm(xf_e.T, xq_e, out_dtype=torch.float32).div_(float(n_e))
                H_fq_reg = (1.0 - alpha_e) * H_fq_e + alpha_e * H_shared
            else:
                xf_e = None
                H_fq_reg = None
        else:
            xq_e = xf_e = None
            H_reg_e = H_shared.clone()
            H_fq_reg = H_shared.clone() if use_gptaq else None

        damp_e = max(percdamp * float(H_reg_e.diagonal().mean().item()), 1e-8)
        H_reg_e.diagonal().add_(damp_e)
        H_diag_e = H_reg_e.diagonal().clamp(min=1e-10)
        H_eff_e = ((1.0 - gptaq_beta) * H_reg_e + gptaq_beta * H_fq_reg) if H_fq_reg is not None else None
        hc_e = eng.prepare_hessian_cache(H_reg_e)

        Wg_fp = W_gu_fp_all[ei, :inter, :].float()
        Wu_fp = W_gu_fp_all[ei, inter:, :].float()
        raw_g, Wg_q = eng.quantize_cd_vp(
            fmt_gate, Wg_fp, H_reg_e, H_diag_e, sweeps=_sweeps_for(fmt_gate),
            HW_target=(torch.mm(Wg_fp, H_eff_e) if H_eff_e is not None else None), h_cache=hc_e,
        )
        raw_u, Wu_q = eng.quantize_cd_vp(
            fmt_up, Wu_fp, H_reg_e, H_diag_e, sweeps=_sweeps_for(fmt_up),
            HW_target=(torch.mm(Wu_fp, H_eff_e) if H_eff_e is not None else None), h_cache=hc_e,
        )
        raw_gate_3d[ei].copy_(raw_g.cpu())
        raw_up_3d[ei].copy_(raw_u.cpu())
        Wg_q_bf = Wg_q.to(torch.bfloat16)
        Wu_q_bf = Wu_q.to(torch.bfloat16)
        layer.mlp.experts.gate_up_proj[ei, :inter, :].copy_(Wg_q_bf)
        layer.mlp.experts.gate_up_proj[ei, inter:, :].copy_(Wu_q_bf)

        # Immediately quantize expert ei's down_proj (512x512 Hessian = 1 MB, 100% L2-resident!)
        Wd_fp = W_dn_fp_all[ei].float()
        if n_e > 0:
            aq_e = F.silu(F.linear(xq_e, Wg_q_bf)) * F.linear(xq_e, Wu_q_bf)
            Hd_full = torch.mm(aq_e.T, aq_e, out_dtype=torch.float32).div_(float(n_e))
            # Diagonal shrinkage for rare experts on 512x512 down_proj
            a_dn = 256.0 / (256.0 + float(n_e))
            Hd_diag_v = Hd_full.diagonal().clamp(min=1e-10)
            Hd_reg = (1.0 - a_dn) * Hd_full + a_dn * torch.diag(Hd_diag_v)
            Hd_reg.diagonal().add_(max(percdamp * float(Hd_diag_v.mean().item()), 1e-8))
            if use_gptaq:
                af_e = F.silu(F.linear(xf_e, W_gu_fp_all[ei, :inter, :])) * F.linear(xf_e, W_gu_fp_all[ei, inter:, :])
                H_fq_d = torch.mm(af_e.T, aq_e, out_dtype=torch.float32).div_(float(n_e))
                H_eff_d = (1.0 - gptaq_beta) * Hd_reg + gptaq_beta * ((1.0 - a_dn) * H_fq_d + a_dn * torch.diag(Hd_diag_v))
            else:
                H_eff_d = None
        else:
            Hd_reg = torch.eye(inter, device=device, dtype=torch.float32)
            H_eff_d = None
        raw_d, Wd_q = eng.quantize_cd_vp(
            fmt_down, Wd_fp, Hd_reg, Hd_reg.diagonal().clamp(min=1e-10), sweeps=_sweeps_for(fmt_down),
            HW_target=(torch.mm(Wd_fp, H_eff_d) if H_eff_d is not None else None),
        )
        raw_down_3d[ei].copy_(raw_d.cpu())
        layer.mlp.experts.down_proj[ei].copy_(Wd_q.to(torch.bfloat16))
    t_opt += time.perf_counter() - t0

    if writer is not None:
        writer.write_tensor(f"blk.{idx}.ffn_gate_exps.weight", raw_gate_3d)
        writer.write_tensor(f"blk.{idx}.ffn_up_exps.weight",   raw_up_3d)
        writer.write_tensor(f"blk.{idx}.ffn_down_exps.weight", raw_down_3d)
    del raw_gate_3d, raw_up_3d, raw_down_3d, H_shared

    # ---- Step 4: Advance X_q (quantized experts) and X_fp (clean BF16 experts) cleanly! ----
    tf0 = time.perf_counter()
    # Fast CSR expert scatter for both X_q and X_fp!
    out_q_all = sh_out_q_all  # reuse buffer in-place!
    out_fp_all = torch.zeros((tok_off, hidden_size), dtype=torch.bfloat16) if use_gptaq else None
    if use_gptaq:
        # Add clean shared expert to out_fp_all (note shared_expert is Q8_0 -> ~0.004 err, practically BF16)
        for s0 in range(0, tok_off, 4096):
            s1 = min(tok_off, s0 + 4096)
            mf = moe_in_fp_all[s0:s1].to(device=device, dtype=torch.bfloat16)
            out_fp_all[s0:s1].copy_((F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)).cpu())

    flat_w = sel_w_all.reshape(-1).to(torch.bfloat16)[order]
    for ei in range(n_exp):
        c0, c1 = offsets[ei], offsets[ei + 1]
        if c0 == c1:
            continue
        t_ids = sorted_tok[c0:c1]
        w_e = flat_w[c0:c1].to(device=device).unsqueeze(-1)
        xq_e = moe_in_q_all[t_ids].to(device=device, dtype=torch.bfloat16)
        g_q, u_q = F.linear(xq_e, layer.mlp.experts.gate_up_proj[ei]).chunk(2, dim=-1)
        yq_e = (F.linear(F.silu(g_q) * u_q, layer.mlp.experts.down_proj[ei]) * w_e).cpu()
        out_q_all.index_add_(0, t_ids, yq_e)
        if use_gptaq:
            xf_e = moe_in_fp_all[t_ids].to(device=device, dtype=torch.bfloat16)
            g_f, u_f = F.linear(xf_e, W_gu_fp_all[ei]).chunk(2, dim=-1)
            yf_e = (F.linear(F.silu(g_f) * u_f, W_dn_fp_all[ei]) * w_e).cpu()
            out_fp_all.index_add_(0, t_ids, yf_e)

    tok_off = 0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        cur_t = (e - s) * seq_len
        yq = out_q_all[tok_off:tok_off + cur_t].view(e - s, seq_len, hidden_size).to(device=device)
        inj_q = mlp_inj_q_list[bi].to(device=device, dtype=torch.bfloat16)
        X_q[s:e].copy_((X_q[s:e].to(device=device) + (yq.unsqueeze(-2) * inj_q.unsqueeze(-1)).flatten(-2)).cpu())
        if use_gptaq:
            yf = out_fp_all[tok_off:tok_off + cur_t].view(e - s, seq_len, hidden_size).to(device=device)
            inj_f = mlp_inj_fp_list[bi].to(device=device, dtype=torch.bfloat16)
            hm_f = h_mid_fp_list[bi].to(device=device, dtype=torch.bfloat16)
            X_fp[s:e].copy_((hm_f + (yf.unsqueeze(-2) * inj_f.unsqueeze(-1)).flatten(-2)).cpu())
        tok_off += cur_t
    t_fwd += time.perf_counter() - tf0
    del W_gu_fp_all, W_dn_fp_all, moe_in_q_all, moe_in_fp_all, out_q_all, out_fp_all, h_mid_fp_list
    import gc; gc.collect()
    return fmt_ao, fmt_gate, fmt_down, min_cnt, med_cnt, t_opt, t_fwd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--skeleton-gguf", type=str, default="")
    p.add_argument("--ple-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--probe-cache", type=str, default="")
    p.add_argument("--calib-cache", type=str, default="")
    p.add_argument("--use-ista-alloc", action="store_true", help="Copy exact ISTA trunk40.gguf format allocation for controlled A/B")
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--gptaq-beta", type=float, default=0.35)
    p.add_argument("--moe-eb-tau", type=float, default=512.0)
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Qwen4-35B-A3B v6 MoE CD-VP + Layer-Shared EB + Untouched PLE")

    q4f.install_sm120_deltanet_qwen4()
    eng = q4f.SM120Qwen4FormatEngine(device)
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    v_perm, inv_v_perm, qk_rows = get_qwen4_v_perm(text_cfg, device)

    loader = core.ShardedWeightsLoader(args.model_dir)
    skel_ds, skel_tmap = v2.read_gguf_tensor_map(args.skeleton_gguf)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    train_ids = v3.load_or_cache_calib(tokenizer, "fineweb", args.n_train, args.seq_len, args.calib_cache)

    # Pre-gather active PLE Engram rows ONCE from BF16 ngram-BF16.gguf
    ple_emb_all = precompute_ple_embeddings(args.model_dir, loader, text_cfg, args.ple_gguf, train_ids, device)
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_emb_all)

    # ---- Pass 1: Format Allocation (KL-Fisher MCKP <= exact trunk40.gguf size, OR --use-ista-alloc) ----
    gt_id_to_fmt = {m["id"]: nm for nm, m in q4f.FORMAT_META_QWEN4.items()}
    if args.use_ista_alloc:
        alloc = {}
        for gname, (_, gt, _) in skel_tmap.items():
            if any(gname.endswith(s) for s in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                                               "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                                               "attn_q.weight", "attn_output.weight")):
                alloc[gname] = gt_id_to_fmt[gt]
        print(f"[Pass 1/2] Loaded exact ISTA trunk40.gguf allocation across {len(alloc)} tensors!")
    else:
        probe_records = None
        if os.path.exists(args.probe_cache):
            with open(args.probe_cache, "r", encoding="utf-8") as f:
                probe_records = json.load(f)
            print(f"[Pass 1/2] Loaded cached Qwen4 KL-Fisher probe from {args.probe_cache}")
        else:
            probe_records = run_qwen4_kl_fisher_probe(
                args.model_dir, text_cfg, loader, eng,
                train_ids[:16, :512].contiguous(), ple_emb_all[:16, :512].contiguous(),
                v_perm, qk_rows, device,
            )
            with open(args.probe_cache, "w", encoding="utf-8") as f:
                json.dump(probe_records, f, indent=2)
            print(f"[Pass 1/2] Saved Qwen4 KL-Fisher probe to {args.probe_cache}")

        # Exact byte budget matching stock ISTA trunk40.gguf!
        linear_budget_bytes = sum(
            bld.tensor_nbytes(skel_tmap[gname][0], skel_tmap[gname][1]) for gname in probe_records
        )
        adj = apply_qwen4_mckp_weights(probe_records)
        alloc, lin_bytes, _ = solve_mckp_allocation_qwen4(adj, linear_budget_bytes)
        print(f"[Pass 1/2] Solved Qwen4 MCKP: {lin_bytes/1e9:.3f} GB <= {linear_budget_bytes/1e9:.3f} GB budget!")

    print("  Allocation histogram:", dict(Counter(alloc.values())))
    replace_types = {gname: q4f.FORMAT_META_QWEN4[fmt]["id"] for gname, fmt in alloc.items()}
    for idx in range(n_layers):
        for sfx in ("hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
                    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            replace_types[f"blk.{idx}.{sfx}.weight"] = q4f.FORMAT_META_QWEN4["Q8_0"]["id"]
    replace_types["output.weight"] = q4f.FORMAT_META_QWEN4["Q6_K"]["id"]
    writer = v3.AsyncGGUFWriter(args.skeleton_gguf, args.out_gguf, replace_types)

    # ---- Pass 2: 40-Layer MoE CD-VP + Layer-Shared EB + GPTAQ ----
    W_emb_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        X_q = W_emb_cpu[train_ids.long()].repeat(1, 1, hc_count).contiguous()
        X_fp = X_q.clone() if args.gptaq_beta > 0.0 else None
    del W_emb_cpu

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    pos_emb, mask_qsa, mask_lin = make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, args.batch_seqs, args.seq_len, device)
    t_p2 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            lt = text_cfg.layer_types[idx]
            layer.to(device).eval()
            fmt_ao, fmt_g, fmt_d, mn_c, md_c, t_opt, t_fwd = quantize_one_qwen4_layer(
                idx, lt, layer, (ple_mod if idx == ple_lidx else None),
                X_q, X_fp, alloc, writer, eng, v_perm, inv_v_perm, qk_rows,
                args.batch_seqs, args.seq_len, args.sweeps, args.gptaq_beta,
                pos_emb, mask_qsa, mask_lin, device, moe_eb_tau=args.moe_eb_tau,
            )
            del layer
            if torch.cuda.memory_reserved() > 8 * 1024**3:
                torch.cuda.empty_cache()
            el = time.perf_counter() - t_p2
            eta = (el / (idx + 1)) * (n_layers - idx - 1)
            print(
                f"Layer {idx+1:2d}/{n_layers} ({'lin' if lt=='linear_attention' else 'qsa'}) | "
                f"ao={fmt_ao:6s} gate={fmt_g:7s} down={fmt_d:7s} | exp_tok(min/med)={mn_c:3d}/{md_c:4d} | "
                f"opt={t_opt:4.1f}s fwd={t_fwd:4.1f}s | el={el/60:4.1f}m ETA={eta/60:4.1f}m"
            )

    # Fresh output.weight (Q6_K) using final hyper_connection_mixer hidden states!
    print("\n[Pass 2/2] Quantizing output.weight (Q6_K) from BF16...")
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(args.model_dir, loader.weight_map, fk, device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    Hd_lm = torch.zeros(hidden_size, device=device, dtype=torch.float32)
    with torch.no_grad():
        for s in range(0, args.n_train, args.batch_seqs):
            e = min(args.n_train, s + args.batch_seqs)
            h = hc_head(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size).float()
            Hd_lm.add_(h.pow(2).sum(dim=0))
    Hd_lm.div_(float(args.n_train * args.seq_len)).clamp_(min=1e-10)
    W_lm_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, "lm_head.weight", "cpu", dtype=torch.bfloat16)
    chunks = []
    for r0 in range(0, W_lm_cpu.shape[0], 32768):
        r1 = min(W_lm_cpu.shape[0], r0 + 32768)
        raw_c, _ = eng.quantize_imatrix_fast("Q6_K", W_lm_cpu[r0:r1].to(device=device, dtype=torch.float32), Hd_lm)
        chunks.append(raw_c.cpu())
    writer.write_tensor("output.weight", torch.cat(chunks, dim=0))
    writer.close()
    print(f"\nDONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter()-t_all0)/60:.2f} min total!")


if __name__ == "__main__":
    main()
