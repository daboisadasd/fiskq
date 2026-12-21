#!/usr/bin/env python3
"""FiskQ — Universal Apples-to-Apples Qwen4-35B-A3B Stock-GGUF Evaluator.

Evaluates ANY stock Qwen4-35B-A3B GGUF — including both unmerged trunk40 GGUFs AND
merged-tensor GGUFs from mainline llama.cpp / Unsloth Dynamic / bartowski — under
100% identical, apples-to-apples conditions:
  1. Exact BF16 Per-Layer Embedding (PLE) table (`Qwen4-35B-A3B-ngram-BF16.gguf`)
     for every evaluated model (never Q8_0 or quantized PLE).
  2. Exact FP32 MoE routing (matching llama.cpp / Strata).
  3. Exact 248,320-vocab full-vocabulary KL divergence & Top-1 token agreement
     against the BF16 teacher across 6 held-out / blind domains:
       - FineWeb Val (16 x 512)
       - WikiText-2 Blind OOD (12 x 512)
       - Math Val (16 x 512, strictly disjoint)
       - Code Val (16 x 512, strictly disjoint)
       - Causal Chat / Reasoning Val (held-out + `</think>` & `<|im_end|>` closure KL)
       - LongCtx 4096 (16 x 4096)
  4. Optional stock `llama-perplexity` 100-chunk WT2 PPL using the exact same BF16 PLE.
     For third-party split GGUFs (e.g., Unsloth `00001-of-00002`) or single-file GGUFs
     with an embedded quantized PLE (e.g., bartowski), we transparently extract a
     temporary 40-layer trunk view (zero weight modifications, bit-exact copy) so
     `llama-perplexity --ple BF16` runs apples-to-apples on all models.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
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

_CODE_ROOT = Path(__file__).resolve().parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from fiskq import runtime as rt

rt.add_engine_to_syspath()
import qwen4_v9_core as v9
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import build_qwen38_v2_sm120 as v2
import build_qwen4_v6_sm120 as q4b
import tune_kl_recovery_sm120 as tkr
import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
import tune_kl_recovery_qwen4_v7_sm120 as tkrq4v7
import qwen4_stage2_fast as s2
import qwen4_v85_closure as closure
import qwen4_v85_prefix as prefix
import qwen4_v85_recovery as rec85
import qwen4_v86_core as v86

torch.set_float32_matmul_precision("high")

# Standard GGML quantization block sizes & bytes per block for fallback CPU dequant
# (IQ4_NL=20, Q4_0=2 — rare tensors like token_embd.weight in third-party GGUFs)
_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _dequant_q4_0_cpu(raw: np.ndarray, shape: tuple[int, ...]) -> torch.Tensor:
    # GGML Q4_0: block=32, 2B f16 scale + 16B nibbles (low 16 then high 16, offset -8)
    n_blk = int(np.prod(shape)) // 32
    b = raw.reshape(n_blk, 18)
    d = b[:, :2].view(np.float16).astype(np.float32)  # [n_blk, 1]
    qs = b[:, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return torch.from_numpy((q * d).reshape(shape))


def _dequant_iq4_nl_cpu(raw: np.ndarray, shape: tuple[int, ...]) -> torch.Tensor:
    # GGML IQ4_NL: block=32, 2B f16 scale + 16B nibbles (low 16 then high 16 -> 16-entry LUT)
    n_blk = int(np.prod(shape)) // 32
    b = raw.reshape(n_blk, 18)
    d = b[:, :2].view(np.float16).astype(np.float32)  # [n_blk, 1]
    qs = b[:, 2:]
    lo = _IQ4_NL_LUT[qs & 0x0F]
    hi = _IQ4_NL_LUT[qs >> 4]
    q = np.concatenate([lo, hi], axis=1)
    return torch.from_numpy((q * d).reshape(shape))


def _apply_gguf_to_hf_perm(W: torch.Tensor, perm_mode: int, inv_perm_i32, qk_rows: int) -> torch.Tensor:
    """Maps GGUF V-head layout -> HF layout: W_hf[perm[r]] = W_g[r] <=> W_hf = W_g[argsort(perm)]."""
    if perm_mode == 0 or inv_perm_i32 is None:
        return W
    ivp = torch.argsort(inv_perm_i32.long()).to(W.device)
    if perm_mode == 1:
        return W[ivp]
    if perm_mode == 2:
        return torch.cat([W[:qk_rows], W[qk_rows:][ivp]], dim=0)
    if perm_mode == 3:
        return W[:, ivp]
    return W


def _load_any_2d_tensor(
    eng, gguf_path: str, data_start: int, tmap: dict, gname: str, device: torch.device,
    *, fh=None, dtype: torch.dtype = torch.bfloat16, perm_mode: int = 0,
    inv_perm_i32=None, qk_rows: int = 0,
) -> torch.Tensor:
    """Universal loader for any GGUF tensor (unquantized F32/F16/BF16, Q8_0, K/IQ quants, IQ4_NL, Q4_0)."""
    dims, gtype, off = tmap[gname]
    # Unquantized: F32=0, F16=1, BF16=30
    if gtype in (0, 1, 30):
        t = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname)
        t = _apply_gguf_to_hf_perm(t, perm_mode, inv_perm_i32, qk_rows)
        return t.to(device=device, dtype=dtype).contiguous()

    # Rare 32-weight block formats used on embeddings/small tensors in third-party GGUFs
    if gtype in (2, 20):
        shape_py = tuple(reversed(dims))
        n_blk = int(np.prod(shape_py)) // 32
        nbytes = n_blk * 18
        if fh is not None:
            fh.seek(data_start + off)
            buf = fh.read(nbytes)
        else:
            with open(gguf_path, "rb") as f2:
                f2.seek(data_start + off)
                buf = f2.read(nbytes)
        arr = np.frombuffer(buf, dtype=np.uint8)
        t = _dequant_q4_0_cpu(arr, shape_py) if gtype == 2 else _dequant_iq4_nl_cpu(arr, shape_py)
        t = _apply_gguf_to_hf_perm(t, perm_mode, inv_perm_i32, qk_rows)
        return t.to(device=device, dtype=dtype).contiguous()

    # Standard Q8_0 (8) and 256-weight K/IQ formats via fast CUDA unpacker
    raw, fmt, _, _ = tkrq4v7.read_gguf_quant_v7(gguf_path, data_start, tmap, gname, fh=fh)
    unpack_dev = eng.device
    if fmt == "Q8_0":
        W = q4f.unpack_q8_0(raw.to(unpack_dev))
        W = _apply_gguf_to_hf_perm(W, perm_mode, inv_perm_i32, qk_rows)
        return W.to(device=device, dtype=dtype).contiguous()

    if raw.shape[0] > 32768:
        out = torch.empty((raw.shape[0], raw.shape[1] * 256), device=device, dtype=dtype)
        for r0 in range(0, raw.shape[0], 32768):
            r1 = min(raw.shape[0], r0 + 32768)
            out[r0:r1].copy_(eng.unpack_scaled_bf16_any(fmt, raw[r0:r1].to(unpack_dev), want_hf=True)[0].to(device=device, dtype=dtype))
        return out

    W_hf, _, _ = eng.unpack_scaled_bf16_any(
        fmt, raw.to(unpack_dev), perm_mode=perm_mode, inv_perm_i32=inv_perm_i32, qk_rows=qk_rows, want_hf=True
    )
    return W_hf.to(device=device, dtype=dtype).contiguous()


def _trunk40_bytes(tmap: dict) -> int:
    """Computes exact 40-layer trunk payload bytes (excluding blk.40.* MTP & embedded PLE)."""
    import build_qwen38_iq3xxs_gguf as bld
    total = 0
    for name, (dims, gtype, _off) in tmap.items():
        if name.startswith("blk.40.") or "per_layer_token_embd" in name:
            continue
        if gtype in (2, 20):
            n_el = 1
            for d in dims:
                n_el *= int(d)
            total += (n_el // 32) * 18
        else:
            total += bld.tensor_nbytes(dims, gtype)
    return total


def _resolve_cache_file(croot: Path, base_name: str) -> Path:
    """Finds teacher caches under either clean V11 names or tagged single-PC names."""
    direct = croot / base_name
    if direct.exists():
        return direct
    stem = base_name.replace("teacher_v86_bf16ple_", "")
    matches = sorted(croot.glob(f"*{stem}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find teacher cache {base_name!r} inside {croot}")


@torch.no_grad()
def evaluate_ggufs_bf16ple(
    models: list[tuple[str, str]],
    model_dir: str,
    ple_gguf: str,
    cache_dir: str,
    *,
    include_longctx: bool = True,
    mc_val_per_domain: int = v9.DEFAULT_MC_VAL_PER_DOMAIN,
) -> dict[str, dict]:
    rt.assert_bf16_ple(ple_gguf, check_header=True)
    device = torch.device("cuda")
    v9.install_v9_fast_ops()
    eng = q4f.SM120Qwen4FormatEngine(device)
    config = AutoConfig.from_pretrained(model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    hc_lowrank = int(text_cfg.hc_lowrank)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    v_perm, inv_v_perm, qk_rows = q4b.get_qwen4_v_perm(text_cfg, device)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    _, inv_hperm_cpu = tkrq4.get_qwen4_hperm(text_cfg)
    inv_hperm_gpu = inv_hperm_cpu.to(device)
    loader = core.ShardedWeightsLoader(model_dir)

    nv_heads = int(text_cfg.linear_num_value_heads)
    dv_head = int(text_cfg.linear_value_head_dim)
    qkv_rows = qk_rows + nv_heads * dv_head

    croot = Path(cache_dir)
    fw = torch.load(_resolve_cache_file(croot, "teacher_v86_bf16ple_fineweb_512x512.pt"), map_location="cpu", weights_only=True)
    wt = torch.load(_resolve_cache_file(croot, "teacher_v86_bf16ple_wikitext_12x512.pt"), map_location="cpu", weights_only=True)
    mc = torch.load(_resolve_cache_file(croot, "teacher_v86_bf16ple_mathcode_128x512.pt"), map_location="cpu", weights_only=True)
    chat = closure.load_chat(str(_resolve_cache_file(croot, "teacher_v86_bf16ple_chat_prefix.pt")), require_pairs=True)
    prefix.validate(chat, scored=True)
    lc = (
        torch.load(_resolve_cache_file(croot, "teacher_v86_bf16ple_longctx_16x4096.pt"), map_location="cpu", weights_only=True)
        if include_longctx else None
    )

    vm_sl, _, vc_sl, _ = v9.split_mathcode_indices(len(mc["input_ids"]), int(mc.get("n_math", 64)), mc_val_per_domain)
    n_chat_val = closure.split(chat)
    chat_lp_all = rec85.attach(chat, adaptive=False)
    close_m, end_m, _ = closure.masks(chat)
    close_val, end_val = close_m[:n_chat_val], end_m[:n_chat_val]

    fw_ids, fw_idx, fw_lp, fw_h = fw["input_ids"][:16].long(), fw["topk_idx"][:16].long(), fw["topk_logp"][:16].float(), fw["h_pre_lm"][:16]
    wt_ids, wt_idx, wt_lp, wt_h = wt["input_ids"].long(), wt["topk_idx"].long(), wt["topk_logp"].float(), wt["h_pre_lm"]
    m_ids, m_idx, m_lp, m_h = mc["input_ids"][vm_sl].long(), mc["topk_idx"][vm_sl].long(), mc["topk_logp"][vm_sl].float(), mc["h_pre_lm"][vm_sl]
    c_ids, c_idx, c_lp, c_h = mc["input_ids"][vc_sl].long(), mc["topk_idx"][vc_sl].long(), mc["topk_logp"][vc_sl].float(), mc["h_pre_lm"][vc_sl]
    ch_idx, ch_lp, ch_h = chat["topk_idx"][:n_chat_val].long(), chat_lp_all[:n_chat_val, :, :65].contiguous(), chat["h_pre_lm"][:n_chat_val]
    chat_turns = prefix.inputs(chat, range(n_chat_val))
    if lc is not None:
        n_lc_val = int(lc.get("n_val", min(8, len(lc["input_ids"]) // 2)))
        lc_ids = lc["input_ids"][:n_lc_val].long()
        lc_idx = lc["topk_idx"][:n_lc_val].long()
        lc_lp = lc["topk_logp"][:n_lc_val].float()
        lc_h = lc["h_pre_lm"][:n_lc_val]
    del fw, wt, mc, lc

    all_512 = torch.cat([fw_ids, wt_ids, m_ids, c_ids], dim=0)
    ple_batches = [all_512] + ([lc_ids] if include_longctx else []) + list(chat_turns.values())
    gathered = s2.precompute_ple(q4f, model_dir, loader, text_cfg, ple_gguf, ple_batches, device)
    ple_512 = gathered[0]
    ple_lc = gathered[1] if include_longctx else None
    ple_chat_list = gathered[2:] if include_longctx else gathered[1:]
    del gathered, ple_batches

    off = 0
    ple_fw = ple_512[off:off + len(fw_ids)]; off += len(fw_ids)
    ple_wt = ple_512[off:off + len(wt_ids)]; off += len(wt_ids)
    ple_m  = ple_512[off:off + len(m_ids)];  off += len(m_ids)
    ple_c  = ple_512[off:off + len(c_ids)];  off += len(c_ids)
    del ple_512

    W_lm_bf16_gpu = v86.load_bf16_lm_head(model_dir).to(device=device, dtype=torch.bfloat16)
    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    pos_512, mq_512, ml_512 = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 8, 512, device)
    pos_lc, mq_lc, ml_lc = (
        q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 2, int(lc_ids.shape[1]), device)
        if include_longctx else (None, None, None)
    )
    _chat_mask_cache = {}
    def chat_masks(n):
        c = _chat_mask_cache.get(n)
        if c is None:
            if len(_chat_mask_cache) >= 4:
                _chat_mask_cache.clear()
            c = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 1, n, device)
            _chat_mask_cache[n] = c
        return c

    def score_hidden(X_cpu, hc_head, W_lm_g, idx_cpu, lp_cpu, h_t_cpu, event_masks=None, input_ids_cpu=None):
        n_s, sl, _ = X_cpu.shape
        kl65_wsum, klfull_wsum, top1_hit, top1_p_sum, n_valid = 0.0, 0.0, 0, 0.0, 0
        n_rows = n_s * sl
        ev_losses = [[] for _ in (event_masks or ())]
        nll_chunks: list[float] = []
        s_step = 4 if sl <= 512 else 1
        for s0 in range(0, n_s, s_step):
            s1 = min(n_s, s0 + s_step)
            hf = hc_head(X_cpu[s0:s1].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
            ix = idx_cpu[s0:s1].reshape(-1, 64)
            lp = lp_cpu[s0:s1].reshape(-1, lp_cpu.size(-1))
            ht = h_t_cpu[s0:s1].reshape(-1, hidden_size)
            has_exp = (lp.size(-1) > 64)
            seq_nll = torch.zeros((s1 - s0, sl), device=device, dtype=torch.float32) if input_ids_cpu is not None else None
            ids_blk = input_ids_cpu[s0:s1].to(device=device, dtype=torch.long) if input_ids_cpu is not None else None
            for c0 in range(0, hf.shape[0], 512):
                c1 = min(hf.shape[0], c0 + 512)
                logits = torch.mm(hf[c0:c1], W_lm_g.T).float()
                if seq_nll is not None and ids_blk is not None:
                    # Exact next-token NLL on positions 0..sl-2 within each sequence (zero extra forward pass!)
                    flat_pos = torch.arange(c0, c1, device=device)
                    s_loc = flat_pos // sl
                    t_loc = flat_pos % sl
                    valid_nt = t_loc < (sl - 1)
                    if valid_nt.any():
                        tgt = ids_blk[s_loc[valid_nt], t_loc[valid_nt] + 1]
                        ce = F.cross_entropy(logits[valid_nt], tgt, reduction="none")
                        seq_nll[s_loc[valid_nt], t_loc[valid_nt]] = ce
                ix_c, lp_c = ix[c0:c1].to(device), lp[c0:c1].to(device)
                exp_c = lp_c[:, 64] if has_exp else None
                klf_w, _ = v9.full_vocab_hybrid_kl_tiled_inplace(
                    logits.clone(), ht[c0:c1], W_lm_bf16_gpu, exposure=exp_c, backward=False, rkl_weight=0.0, tile=256
                )
                klfull_wsum += klf_w * (c1 - c0)
                pred1 = logits.argmax(dim=-1)
                t1_tok = ix_c.gather(1, lp_c[:, :64].argmax(dim=-1, keepdim=True)).squeeze(1)
                q_t1 = F.log_softmax(logits, dim=-1).gather(1, t1_tok[:, None]).squeeze(1).exp()
                valid = (exp_c > 0) if has_exp else torch.ones(c1 - c0, device=device, dtype=torch.bool)
                top1_hit += int(((pred1 == t1_tok) & valid).sum().item())
                top1_p_sum += float(q_t1[valid].sum().item())
                n_valid += int(valid.sum().item())
                vals_w, _ = rec85.partition(logits.clone(), ix_c, lp_c[:, :65] if has_exp else lp_c[:, :64], 1.0, False, tail=False)
                kl65_wsum += float(vals_w.sum().item())
                if event_masks:
                    vals_u, _ = rec85.partition(logits, ix_c, lp_c[:, :64], 1.0, False, tail=False)
                    for ei, em in enumerate(event_masks):
                        em_c = em[s0:s1].reshape(-1)[c0:c1].to(device)
                        if em_c.any():
                            ev_losses[ei].append(vals_u[em_c].cpu())
            if seq_nll is not None:
                for bi_s in range(s1 - s0):
                    nll_chunks.append(float(seq_nll[bi_s, :-1].mean().item()))
        out = {
            "kl65": round(kl65_wsum / max(1, n_rows), 6),
            "kl248k": round(klfull_wsum / max(1, n_rows), 6),
            "top1_acc": round(100.0 * top1_hit / max(1, n_valid), 2),
            "q_t1": round(top1_p_sum / max(1, n_valid), 5),
        }
        if nll_chunks:
            import math as _m
            mean_nll = float(np.mean(nll_chunks))
            se_nll = float(np.std(nll_chunks, ddof=1) / _m.sqrt(len(nll_chunks))) if len(nll_chunks) > 1 else 0.0
            ppl_v = _m.exp(min(mean_nll, 20.0))
            out["ppl"] = round(ppl_v, 4)
            out["ppl_se"] = round(ppl_v * se_nll, 5)
        if event_masks:
            out["close_kl"] = round(float(torch.cat(ev_losses[0]).mean().item()), 5) if ev_losses[0] else None
            out["end_kl"] = round(float(torch.cat(ev_losses[1]).mean().item()), 5) if ev_losses[1] else None
        return out

    all_results: dict[str, dict] = {}
    for tag, gguf_path in models:
        tm0 = time.perf_counter()
        data_start, tmap = v2.read_gguf_tensor_map(gguf_path)
        trunk_gb = round(_trunk40_bytes(tmap) / 1e9, 4)

        W_emb = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, "token_embd.weight", torch.device("cpu"), dtype=torch.bfloat16)
        X_fw = W_emb[fw_ids].repeat(1, 1, hc_count).contiguous()
        X_wt = W_emb[wt_ids].repeat(1, 1, hc_count).contiguous()
        X_m  = W_emb[m_ids].repeat(1, 1, hc_count).contiguous()
        X_c  = W_emb[c_ids].repeat(1, 1, hc_count).contiguous()
        X_lc = W_emb[lc_ids].repeat(1, 1, hc_count).contiguous() if include_longctx else None
        chat_batch = prefix.Corpus(chat, chat_turns, W_emb, ple_chat_list, hc_count).batch(range(n_chat_val))
        del W_emb

        W_lm_g = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, "output.weight", device, dtype=torch.bfloat16)

        with torch.device("meta"):
            hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
        out_hc_norm = (v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, "output_hc_norm.weight").float() - 1.0).contiguous()
        hc_head.hc_norm = Qwen4ExpTextRMSNorm(hidden_size * hc_count, group_size=hidden_size, eps=text_cfg.rms_norm_eps).to(device)
        hc_head.hc_norm.weight = nn.Parameter(out_hc_norm.to(device=device, dtype=torch.float32), requires_grad=False)
        hc_head.input_mix_weight_down = nn.Linear(hidden_size * hc_count, hc_lowrank, bias=False)
        hc_head.input_mix_weight_up = nn.Linear(hc_lowrank, hidden_size * hc_count, bias=False)
        hc_head.input_mix_weight_down.weight = nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, "output_hc_down.weight", device, dtype=torch.bfloat16), requires_grad=False)
        hc_head.input_mix_weight_up.weight = nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, "output_hc_up.weight", device, dtype=torch.bfloat16), requires_grad=False)
        hc_head.eval()

        ple_mod = q4f.PrecomputedPLEEmbedding(ple_fw)
        with open(gguf_path, "rb") as fh:
            for idx in range(n_layers):
                lt = text_cfg.layer_types[idx]
                is_lin = (lt == "linear_attention")
                with torch.device("meta"):
                    blk = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=idx)
                if blk.ple is not None:
                    blk.ple.ple_embedding = ple_mod

                for pname, gname in [("attn_hyper_connection.hc_norm.weight", f"blk.{idx}.hc_attn_norm.weight"),
                                     ("mlp_hyper_connection.hc_norm.weight", f"blk.{idx}.hc_ffn_norm.weight")]:
                    tkr.set_param_attr(blk, pname, nn.Parameter((v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float() - 1.0).to(device), requires_grad=False))

                # Hyper-connections: support BOTH unmerged (`hc_*_down` + `hc_*_inject`) AND merged (`hc_*_down_inject`)!
                for hc_attr, hc_pfx in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
                    merged_k = f"blk.{idx}.{hc_pfx}_down_inject.weight"
                    if merged_k in tmap:
                        W_di = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, merged_k, device, fh=fh, dtype=torch.bfloat16)
                        tkr.set_param_attr(blk, f"{hc_attr}.input_mix_weight_down.weight", nn.Parameter(W_di[:hc_lowrank].contiguous(), requires_grad=False))
                        tkr.set_param_attr(blk, f"{hc_attr}.block_inject_weight.weight", nn.Parameter(W_di[hc_lowrank:].contiguous(), requires_grad=False))
                    else:
                        tkr.set_param_attr(blk, f"{hc_attr}.input_mix_weight_down.weight", nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.{hc_pfx}_down.weight", device, fh=fh, dtype=torch.bfloat16), requires_grad=False))
                        tkr.set_param_attr(blk, f"{hc_attr}.block_inject_weight.weight", nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.{hc_pfx}_inject.weight", device, fh=fh, dtype=torch.bfloat16), requires_grad=False))
                    tkr.set_param_attr(blk, f"{hc_attr}.input_mix_weight_up.weight", nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.{hc_pfx}_up.weight", device, fh=fh, dtype=torch.bfloat16), requires_grad=False))

                # Shared expert (may be Q8_0, Q5_K, Q6_K, BF16, etc.)
                for pname, gname in [
                    ("mlp.shared_expert.gate_proj.weight", f"blk.{idx}.ffn_gate_shexp.weight"),
                    ("mlp.shared_expert.up_proj.weight", f"blk.{idx}.ffn_up_shexp.weight"),
                    ("mlp.shared_expert.down_proj.weight", f"blk.{idx}.ffn_down_shexp.weight"),
                ]:
                    tkr.set_param_attr(blk, pname, nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, gname, device, fh=fh, dtype=torch.bfloat16), requires_grad=False))

                tkr.set_param_attr(blk, "mlp.gate.weight", nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.ffn_gate_inp.weight", device, fh=fh, dtype=torch.bfloat16), requires_grad=False))
                tkr.set_param_attr(blk, "mlp.shared_expert_gate.weight", nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.ffn_gate_inp_shexp.weight", device, fh=fh, dtype=torch.bfloat16).view(1, -1), requires_grad=False))

                if idx == ple_lidx:
                    for pname, gname, off_n in [
                        ("ple.key_proj.weight", f"blk.{idx}.ple_key.weight", 0.0),
                        ("ple.value_proj.weight", f"blk.{idx}.ple_value.weight", 0.0),
                        ("ple.norm_key.weight", f"blk.{idx}.ple_norm_key.weight", 1.0),
                        ("ple.norm_query.weight", f"blk.{idx}.ple_norm_query.weight", 1.0),
                        ("ple.norm_conv.weight", f"blk.{idx}.ple_norm_conv.weight", 1.0),
                    ]:
                        if off_n == 0.0:
                            tv = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, gname, device, fh=fh, dtype=torch.bfloat16)
                        else:
                            tv = (v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float() - off_n).to(device=device, dtype=torch.float32)
                        tkr.set_param_attr(blk, pname, nn.Parameter(tv, requires_grad=False))
                    tkr.set_param_attr(blk, "ple.conv1d.weight", nn.Parameter(v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, f"blk.{idx}.ple_conv1d.weight").to(device=device, dtype=torch.bfloat16).unsqueeze(1).contiguous(), requires_grad=False))

                if is_lin:
                    # Support BOTH unmerged (`ssm_alpha` + `ssm_beta`) AND merged (`ssm_beta_alpha` = [beta | alpha])!
                    merged_ba = f"blk.{idx}.ssm_beta_alpha.weight"
                    if merged_ba in tmap:
                        W_ba = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, merged_ba, device, fh=fh, dtype=torch.bfloat16)
                        W_b = W_ba[:nv_heads][inv_hperm_gpu].contiguous()
                        W_a = W_ba[nv_heads:][inv_hperm_gpu].contiguous()
                        tkr.set_param_attr(blk, "linear_attn.in_proj_b.weight", nn.Parameter(W_b, requires_grad=False))
                        tkr.set_param_attr(blk, "linear_attn.in_proj_a.weight", nn.Parameter(W_a, requires_grad=False))
                    else:
                        for pname, gname in [("linear_attn.in_proj_a.weight", f"blk.{idx}.ssm_alpha.weight"),
                                             ("linear_attn.in_proj_b.weight", f"blk.{idx}.ssm_beta.weight")]:
                            W_ab = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, gname, device, fh=fh, dtype=torch.bfloat16)[inv_hperm_gpu].contiguous()
                            tkr.set_param_attr(blk, pname, nn.Parameter(W_ab, requires_grad=False))

                    tkr.set_param_attr(blk, "linear_attn.dt_bias", nn.Parameter(v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, f"blk.{idx}.ssm_dt.bias").float()[inv_hperm_cpu].to(device), requires_grad=False))
                    tkr.set_param_attr(blk, "linear_attn.A_log", nn.Parameter((-v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, f"blk.{idx}.ssm_a").float()[inv_hperm_cpu]).clamp(min=1e-12).log().to(device), requires_grad=False))
                    tkr.set_param_attr(blk, "linear_attn.norm.weight", nn.Parameter(v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, f"blk.{idx}.ssm_norm.weight").float().to(device), requires_grad=False))
                    sc_g = v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, f"blk.{idx}.ssm_conv1d.weight").float()
                    tkr.set_param_attr(blk, "linear_attn.conv1d.weight", nn.Parameter(torch.cat([sc_g[:qk_rows], sc_g[qk_rows:][inv_v_perm.cpu()]], dim=0).unsqueeze(1).to(device), requires_grad=False))

                    # Support BOTH unmerged (`attn_qkv` + `attn_gate`) AND merged (`attn_qkv_gate` = [qkv | gate])!
                    merged_qg = f"blk.{idx}.attn_qkv_gate.weight"
                    if merged_qg in tmap:
                        W_qg = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, merged_qg, device, fh=fh, dtype=torch.bfloat16)
                        W_qkv_raw = W_qg[:qkv_rows]
                        W_z_raw = W_qg[qkv_rows:]
                        W_qkv = _apply_gguf_to_hf_perm(W_qkv_raw, 2, v_perm_i32, qk_rows).contiguous()
                        W_z = _apply_gguf_to_hf_perm(W_z_raw, 1, v_perm_i32, qk_rows).contiguous()
                        tkr.set_submodule_attr(blk, "linear_attn.in_proj_qkv", tkr._FixedLinear(W_qkv))
                        tkr.set_submodule_attr(blk, "linear_attn.in_proj_z", tkr._FixedLinear(W_z))
                    else:
                        W_qkv = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.attn_qkv.weight", device, fh=fh, dtype=torch.bfloat16, perm_mode=2, inv_perm_i32=v_perm_i32, qk_rows=qk_rows)
                        W_z = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.attn_gate.weight", device, fh=fh, dtype=torch.bfloat16, perm_mode=1, inv_perm_i32=v_perm_i32, qk_rows=qk_rows)
                        tkr.set_submodule_attr(blk, "linear_attn.in_proj_qkv", tkr._FixedLinear(W_qkv))
                        tkr.set_submodule_attr(blk, "linear_attn.in_proj_z", tkr._FixedLinear(W_z))

                    W_out = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.ssm_out.weight", device, fh=fh, dtype=torch.bfloat16, perm_mode=3, inv_perm_i32=v_perm_i32, qk_rows=qk_rows)
                    tkr.set_submodule_attr(blk, "linear_attn.out_proj", tkr._FixedLinear(W_out))
                else:
                    for pname, gname in [("self_attn.k_proj.weight", f"blk.{idx}.attn_k.weight"),
                                         ("self_attn.v_proj.weight", f"blk.{idx}.attn_v.weight")]:
                        tkr.set_param_attr(blk, pname, nn.Parameter(_load_any_2d_tensor(eng, gguf_path, data_start, tmap, gname, device, fh=fh, dtype=torch.bfloat16), requires_grad=False))
                    iq = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.indexer.q_proj.weight", device, fh=fh, dtype=torch.bfloat16)
                    ik = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.indexer.k_proj.weight", device, fh=fh, dtype=torch.bfloat16)
                    tkr.set_param_attr(blk, "self_attn.indexer.index_qk_proj.weight", nn.Parameter(torch.cat([iq, ik], dim=0).contiguous(), requires_grad=False))
                    for pname, gname in [("self_attn.indexer.q_layernorm.weight", f"blk.{idx}.indexer.q_norm.weight"),
                                         ("self_attn.indexer.k_layernorm.weight", f"blk.{idx}.indexer.k_norm.weight"),
                                         ("self_attn.q_norm.weight", f"blk.{idx}.attn_q_norm.weight"),
                                         ("self_attn.k_norm.weight", f"blk.{idx}.attn_k_norm.weight")]:
                        tkr.set_param_attr(blk, pname, nn.Parameter((v2.load_gguf_unquantized_tensor(gguf_path, data_start, tmap, gname).float() - 1.0).to(device), requires_grad=False))
                    W_q = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.attn_q.weight", device, fh=fh, dtype=torch.bfloat16)
                    W_o = _load_any_2d_tensor(eng, gguf_path, data_start, tmap, f"blk.{idx}.attn_output.weight", device, fh=fh, dtype=torch.bfloat16)
                    tkr.set_submodule_attr(blk, "self_attn.q_proj", tkr._FixedLinear(W_q))
                    tkr.set_submodule_attr(blk, "self_attn.o_proj", tkr._FixedLinear(W_o))

                moe_w = []
                for gname in (f"blk.{idx}.ffn_gate_exps.weight", f"blk.{idx}.ffn_up_exps.weight", f"blk.{idx}.ffn_down_exps.weight"):
                    raw, fmt, _, _ = tkrq4v7.read_gguf_quant_v7(gguf_path, data_start, tmap, gname, fh=fh)
                    E, R, n_sb, bb = raw.shape
                    Wf, _, _ = eng.unpack_scaled_bf16_any(fmt, raw.to(device).view(E * R, n_sb, bb), want_hf=True)
                    moe_w.append(Wf.view(E, R, n_sb * 256))
                blk.mlp.experts = s2.FixedExperts(*moe_w)
                v86.install_fp32_router(blk)
                blk.eval()

                for X_cur, p_cur in ((X_fw, ple_fw), (X_wt, ple_wt), (X_m, ple_m), (X_c, ple_c)):
                    if idx == ple_lidx:
                        ple_mod.ple_emb_cpu = p_cur
                    for s in range(0, len(X_cur), 8):
                        e = min(len(X_cur), s + 8)
                        if idx == ple_lidx:
                            ple_mod.active_slice = (s, e)
                        pe, mq, ml = q4b.slice_qwen4_hoisted(pos_512, mq_512, ml_512, e - s, 8)
                        dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                        X_cur[s:e].copy_(blk(X_cur[s:e].to(device), position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum).cpu())
                if include_longctx:
                    if idx == ple_lidx:
                        ple_mod.ple_emb_cpu = ple_lc
                    for s in range(0, len(X_lc), 2):
                        e = min(len(X_lc), s + 2)
                        if idx == ple_lidx:
                            ple_mod.active_slice = (s, e)
                        pe, mq, ml = q4b.slice_qwen4_hoisted(pos_lc, mq_lc, ml_lc, e - s, 2)
                        dum = torch.zeros((e - s, int(lc_ids.shape[1])), device=device, dtype=torch.long)
                        X_lc[s:e].copy_(blk(X_lc[s:e].to(device), position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum).cpu())
                chat_batch.advance(blk, ple_mod, chat_masks, device)
                del blk, moe_w

        res = {
            "size_gb": round(os.path.getsize(gguf_path) / 1e9, 4),
            "trunk40_gb": trunk_gb,
            "fineweb_val": score_hidden(X_fw, hc_head, W_lm_g, fw_idx, fw_lp, fw_h),
            "wt2_12c":     score_hidden(X_wt, hc_head, W_lm_g, wt_idx, wt_lp, wt_h, input_ids_cpu=wt_ids),
            "math_val":    score_hidden(X_m,  hc_head, W_lm_g, m_idx,  m_lp,  m_h),
            "code_val":    score_hidden(X_c,  hc_head, W_lm_g, c_idx,  c_lp,  c_h),
            "chat_val":    score_hidden(chat_batch.gather(), hc_head, W_lm_g, ch_idx, ch_lp, ch_h, event_masks=(close_val, end_val)),
        }
        if "ppl" in res["wt2_12c"]:
            res["wt2_ppl"] = {"ppl_12c": res["wt2_12c"]["ppl"], "ppl_se": res["wt2_12c"]["ppl_se"]}
        if include_longctx:
            res["longctx"] = score_hidden(X_lc, hc_head, W_lm_g, lc_idx, lc_lp, lc_h)
        doms = ["fineweb_val", "wt2_12c", "math_val", "code_val", "chat_val"] + (["longctx"] if include_longctx else [])
        res["mean_kl248k"] = round(sum(res[d]["kl248k"] for d in doms) / len(doms), 6)
        res["mean_top1_acc"] = round(sum(res[d]["top1_acc"] for d in doms) / len(doms), 2)
        all_results[tag] = res
        print(f"\n=== [FiskQ BF16-PLE Eval] {tag} (file={res['size_gb']} GB, trunk40={trunk_gb} GB, {time.perf_counter()-tm0:.1f}s) ===", flush=True)
        for k in doms:
            r = res[k]
            ev = f" | close={r['close_kl']} end={r['end_kl']}" if "close_kl" in r else ""
            ppl_s = f" | PPL={r['ppl']:.4f}±{r['ppl_se']:.4f}" if "ppl" in r else ""
            print(f"  {k:12s}: KL65={r['kl65']:.6f} | KL248k={r['kl248k']:.6f} | Top1={r['top1_acc']:6.2f}% | q(t1)={r['q_t1']:.5f}{ev}{ppl_s}", flush=True)
        print(f"  --> 6-Domain Mean KL248k = {res['mean_kl248k']:.6f} | Mean Top-1 = {res['mean_top1_acc']:.2f}%", flush=True)
        del X_fw, X_wt, X_m, X_c, X_lc, chat_batch, W_lm_g, hc_head
        gc.collect()
        torch.cuda.empty_cache()

    return all_results


def eval_wt2_ppl(
    gguf_path: str, ple_gguf: str, llama_ppl_bin: str, wiki_file: str, chunks: int = 100
) -> dict:
    proc = subprocess.run(
        [llama_ppl_bin, "-m", gguf_path, "--ple", ple_gguf, "-f", wiki_file, "-ngl", "99", "-c", "512", "--chunks", str(chunks)],
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    m12 = re.search(r"\[12\]\s*([0-9.]+)", out)
    mfin = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    return {
        "ppl_12c": float(m12.group(1)) if m12 else None,
        "ppl_final": float(mfin.group(1)) if mfin else None,
        "ppl_se": float(mfin.group(2)) if mfin else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="FiskQ Universal 6-Domain BF16-PLE Stock-GGUF Evaluator.")
    p.add_argument("--models", nargs="+", required=True, help="List of tag=path_to_gguf entries")
    p.add_argument("--model-dir", type=str, required=True, help="BF16 HF model directory (config + lm_head)")
    p.add_argument("--cache-dir", type=str, required=True, help="Directory holding BF16-PLE teacher caches")
    p.add_argument("--ple-gguf", type=str, required=True, help="Exact BF16 PLE GGUF path (never Q8_0)")
    p.add_argument("--no-longctx", action="store_true")
    p.add_argument("--llama-perplexity", type=str, default="", help="Optional path to llama-perplexity binary")
    p.add_argument("--wiki-file", type=str, default="", help="Path to wiki.test.raw (when --llama-perplexity is set)")
    p.add_argument("--llama-chunks", type=int, default=100)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    pairs = []
    for item in args.models:
        if "=" in item:
            tag, path = item.split("=", 1)
        else:
            path = item
            tag = Path(path).stem
        pairs.append((tag, path))

    res = evaluate_ggufs_bf16ple(
        pairs,
        model_dir=args.model_dir,
        ple_gguf=args.ple_gguf,
        cache_dir=args.cache_dir,
        include_longctx=not args.no_longctx,
    )
    if args.llama_perplexity and args.wiki_file:
        for tag, path in pairs:
            ppl = eval_wt2_ppl(path, args.ple_gguf, args.llama_perplexity, args.wiki_file, chunks=args.llama_chunks)
            res[tag]["wt2_ppl"] = ppl
            print(f"  [WT2 PPL BF16-PLE] {tag}: [12]={ppl['ppl_12c']} | [{args.llama_chunks}]={ppl['ppl_final']} +/- {ppl['ppl_se']}", flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
