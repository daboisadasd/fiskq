"""Leak-free F07 FP32 teacher cache builder, F03 640x512 calib builder, and F01/F02 allocator.

Engineering invariants verified by audit:
  - Strictly BF16 PLE only (Q8_0 PLE is hard-rejected).
  - F07 FP32 teacher log-probabilities: stores topk_logp and tail16 in FP32 to prevent
    FP16 tail underflow on sharp reasoning distributions.
  - F01+F02 Train-only, causal/masked Chat profiling: sensitivity profiling uses strictly
    disjoint training rows (0% overlap with val/eval splits) and replays full causal chat
    prefixes with assistant-only loss masking.
  - F03 Zero cross-document joins: every 512-token Stage 1 calibration row comes from a
    single contiguous document so DeltaNet recurrent state never mixes unrelated documents.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fiskq import runtime as rt

rt.add_engine_to_syspath()


DEFAULT_IQ_TIERS: dict[str, dict[str, Any]] = {
    "IQ2_S": {
        "target_bytes": 13_400_000_000,
        "min_moe_fmt": "IQ2_XXS",
        "max_moe_fmt": "IQ3_S",
        "late_floor": "IQ2_S",
        "k_only": False,
        "label": "FiskQ-IQ2_S (~13.40 GB)",
    },
    "IQ3_XXS": {
        "target_bytes": 15_147_000_000,
        "min_moe_fmt": "IQ2_S",
        "max_moe_fmt": "IQ3_S",
        "late_floor": "IQ3_XXS",
        "k_only": False,
        "label": "FiskQ-IQ3_XXS (~15.15 GB)",
    },
    "IQ3_S": {
        "target_bytes": 16_600_000_000,
        "min_moe_fmt": "IQ2_S",
        "max_moe_fmt": "IQ4_XS",
        "late_floor": "IQ3_S",
        "k_only": False,
        "label": "FiskQ-IQ3_S (~16.60 GB)",
    },
    "IQ4_XS": {
        "target_bytes": 18_800_000_000,
        "min_moe_fmt": "IQ3_XXS",
        "max_moe_fmt": "Q4_K",
        "late_floor": "IQ4_XS",
        "k_only": False,
        "label": "FiskQ-IQ4_XS (~18.80 GB)",
    },
}

# Pure K-quant tiers (Q2_K / Q3_K / Q4_K / Q5_K / Q6_K only — zero IQ LUTs for faster dequant)
DEFAULT_K_TIERS: dict[str, dict[str, Any]] = {
    "Q2_K_XL": {
        "target_bytes": 14_200_000_000,
        "min_moe_fmt": "Q2_K",
        "max_moe_fmt": "Q3_K",
        "late_floor": "Q2_K",
        "k_only": True,
        "label": "FiskQ-Q2_K_XL (~14.20 GB, K-quant only)",
    },
    "Q3_K_XXS": {
        "target_bytes": 15_147_000_000,
        "min_moe_fmt": "Q2_K",
        "max_moe_fmt": "Q3_K",
        "late_floor": "Q3_K",
        "k_only": True,
        "label": "FiskQ-Q3_K_XXS (~15.15 GB, K-quant only)",
    },
    "Q3_K": {
        "target_bytes": 16_600_000_000,
        "min_moe_fmt": "Q2_K",
        "max_moe_fmt": "Q4_K",
        "late_floor": "Q3_K",
        "k_only": True,
        "label": "FiskQ-Q3_K (~16.60 GB, K-quant only)",
    },
    "Q4_K_S": {
        "target_bytes": 19_500_000_000,
        "min_moe_fmt": "Q3_K",
        "max_moe_fmt": "Q4_K",
        "late_floor": "Q4_K",
        "k_only": True,
        "label": "FiskQ-Q4_K_S (~19.50 GB, K-quant only)",
    },
    "Q4_K_M": {
        "target_bytes": 20_800_000_000,
        "min_moe_fmt": "Q3_K",
        "max_moe_fmt": "Q4_K",
        "late_floor": "Q4_K",
        "k_only": True,
        "label": "FiskQ-Q4_K_M (~20.80 GB, K-quant only)",
    },
}

DEFAULT_ALL_TIERS: dict[str, dict[str, Any]] = {**DEFAULT_IQ_TIERS, **DEFAULT_K_TIERS}


def _row_sha256(row_t: torch.Tensor) -> str:
    return hashlib.sha256(row_t.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def _stream_unconcatenated_docs(
    ds_name: str,
    cfg_name: str | None,
    text_key: str,
    tokenizer,
    n_seqs: int,
    seq_len: int,
    *,
    split: str = "train",
    skip_docs: int = 0,
    min_chars: int = 400,
) -> torch.Tensor:
    """F03-safe streaming: each row comes strictly from a SINGLE document >= seq_len tokens (zero cross-doc joins)."""
    from datasets import load_dataset

    ds = (
        load_dataset(ds_name, cfg_name, split=split, streaming=True)
        if cfg_name
        else load_dataset(ds_name, split=split, streaming=True)
    )
    rows: list[list[int]] = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= skip_docs:
            continue
        txt = row.get(text_key, "")
        if not txt or len(txt) < min_chars:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= seq_len:
            rows.append(ids[:seq_len])
            if len(rows) >= n_seqs:
                break
    if len(rows) < n_seqs:
        raise RuntimeError(f"Only collected {len(rows)}/{n_seqs} single-doc {seq_len}-tok rows from {ds_name}")
    return torch.tensor(rows, dtype=torch.int32).contiguous()


def _stream_wikitext2_test(tokenizer, n_seqs: int = 12, seq_len: int = 512) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(x["text"] for x in ds if x.get("text"))
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    rows = [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)]
    if len(rows) < n_seqs or any(len(r) != seq_len for r in rows):
        raise RuntimeError("WikiText-2 test split too short for 12x512")
    return torch.tensor(rows, dtype=torch.int32).contiguous()


def _build_causal_chat_unscored(
    tokenizer,
    n_sources: int = 64,
    val_sources: int = 16,
    max_turn_tokens: int = 1400,
    raw_pairs: list[tuple[str, str, str]] | None = None,
) -> dict:
    """Streams clean public reasoning chat turns (OpenThoughts-114k with UltraChat fallback),
    formats exact Qwen4 ASSISTANT/<think>/CLOSE/END token sequences, and packs via
    qwen4_v85_closure.pack() + qwen4_v85_prefix.retain()."""
    import qwen4_v85_closure as closure
    import qwen4_v85_prefix as prefix

    prompts: list[list[int]] = []
    responses: list[list[int]] = []
    seen_hashes: set[str] = set()
    forbidden_body = {closure.START, closure.OPEN, closure.CLOSE, closure.END, closure.EOT}

    def _clean_ids(text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(t) for t in ids if 0 <= int(t) < 248320 and int(t) not in forbidden_body]

    def _try_add(user_txt: str, think_txt: str, ans_txt: str) -> bool:
        if not user_txt or not ans_txt:
            return False
        u_ids = _clean_ids(user_txt.strip())[:384]
        if len(u_ids) < 8:
            return False
        # Exact Qwen4 prompt ending in closure.ASSISTANT = (START, 74455, 198, OPEN)
        # Prefix: <|im_start|>user\n <u_ids> <|im_end|>\n <|im_start|>assistant\n<think>
        u_hdr = _clean_ids("user\n")
        prompt = [closure.START] + u_hdr + u_ids + [closure.END, 198] + list(closure.ASSISTANT)
        ph = closure.digest(prompt)
        if ph in seen_hashes:
            return False

        th_ids = _clean_ids(think_txt.strip() if think_txt else "Let us reason through this carefully step by step.")
        an_ids = _clean_ids(ans_txt.strip())
        if len(th_ids) < 16 or len(an_ids) < 16:
            return False

        budget = max_turn_tokens - len(prompt) - 4
        if budget < 96:
            return False
        th_cap = min(len(th_ids), int(budget * 0.65))
        an_cap = min(len(an_ids), budget - th_cap)
        if th_cap < 16 or an_cap < 16:
            return False

        # Exact Qwen4 assistant response: \n <thought> \n </think> \n <answer> <|im_end|>
        response = [198] + th_ids[:th_cap] + [198, closure.CLOSE, 198] + an_ids[:an_cap] + [closure.END]
        seen_hashes.add(ph)
        prompts.append(prompt)
        responses.append(response)
        return True

    if raw_pairs is not None:
        for u_txt, th_txt, a_txt in raw_pairs:
            _try_add(u_txt, th_txt, a_txt)
            if len(prompts) >= n_sources:
                break
    else:
        from datasets import load_dataset

        # Primary: open-thoughts/OpenThoughts-114k (authentic <think>...</think> reasoning traces!)
        try:
            ds = load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True)
            for row in ds:
                convs = row.get("conversations") or []
                u_txt, a_raw = "", ""
                for m in convs:
                    frm = (m.get("from") or m.get("role") or "").lower()
                    val = m.get("value") or m.get("content") or ""
                    if frm in ("user", "human") and not u_txt:
                        u_txt = val
                    elif frm in ("assistant", "gpt") and u_txt:
                        a_raw = val
                        break
                if not u_txt or not a_raw:
                    continue
                think_txt, ans_txt = "", a_raw
                if "<|begin_of_thought|>" in a_raw and "<|end_of_thought|>" in a_raw:
                    t0 = a_raw.split("<|begin_of_thought|>", 1)[1]
                    think_txt, rest = t0.split("<|end_of_thought|>", 1)
                    ans_txt = rest.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
                elif "<think>" in a_raw and "</think>" in a_raw:
                    t0 = a_raw.split("<think>", 1)[1]
                    think_txt, ans_txt = t0.split("</think>", 1)
                _try_add(u_txt, think_txt, ans_txt)
                if len(prompts) >= n_sources:
                    break
        except Exception as exc:
            print(f"[Teacher] OpenThoughts stream note ({exc}); topping up from UltraChat-200k...", flush=True)

        # Fallback / top-up: HuggingFaceH4/ultrachat_200k
        if len(prompts) < n_sources:
            ds2 = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
            for row in ds2:
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                u_txt = msgs[0].get("content", "")
                a_txt = msgs[1].get("content", "")
                _try_add(u_txt, "", a_txt)
                if len(prompts) >= n_sources:
                    break

    if len(prompts) < n_sources:
        raise RuntimeError(f"Only built {len(prompts)}/{n_sources} chat sources")

    chat = closure.pack(prompts, responses, validation_sources=val_sources)
    prefix.retain(chat, prompts, responses)
    closure.validate(chat, require_pairs=True)
    return chat


@torch.no_grad()
def capture_f07_teacher_caches(
    model_dir: str | Path,
    ple_gguf: str | Path,
    cache_dir: str | Path,
    tag: str,
    profile: rt.GpuProfile | None = None,
) -> dict[str, Path]:
    """Single-pass GPU BF16 + BF16-PLE + FP32-router teacher capture with F07 FP32 topk_logp & tail16."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextRotaryEmbedding,
    )
    import test_iq3xxs_vs_ista as core
    import sm120_gguf_qwen4_formats as q4f
    import build_qwen38_v2_sm120 as v2
    import build_qwen4_v6_sm120 as q4b
    import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
    import qwen4_stage2_fast as s2
    import qwen4_v7_data_builder as v7
    import qwen4_v85_closure as closure
    import qwen4_v85_prefix as prefix
    import qwen4_v85_recovery as rec
    import qwen4_v86_core as v86
    import qwen4_v9_core as v9

    rt.assert_bf16_ple(ple_gguf, check_header=True)
    if profile is None:
        profile = rt.detect_gpu()
    device = torch.device("cuda")

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    paths = {
        "fineweb": cdir / "teacher_v86_bf16ple_fineweb_512x512.pt",
        "mathcode": cdir / "teacher_v86_bf16ple_mathcode_128x512.pt",
        "wikitext": cdir / "teacher_v86_bf16ple_wikitext_12x512.pt",
        "longctx": cdir / "teacher_v86_bf16ple_longctx_16x4096.pt",
        "chat": cdir / "teacher_v86_bf16ple_chat_prefix.pt",
        "calib_s1": cdir / "calib_qwen4_v11_multidomain_640x512.pt",
    }

    def _save_atomic(obj: dict, path: Path):
        tmp = path.with_suffix(".pt.tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _rescore_h_pre_lm_forced(h_pre: torch.Tensor, W_lm_dev: torch.Tensor, want_tail16: bool):
        N_s, T_s, H_s = int(h_pre.shape[0]), int(h_pre.shape[1]), int(h_pre.shape[2])
        ti_out = torch.empty((N_s, T_s, 64), dtype=torch.int32)
        tl_out = torch.empty((N_s, T_s, 64), dtype=torch.float32)
        t16_out = torch.empty((N_s, T_s, rec.BUCKETS), dtype=torch.float32) if want_tail16 else None
        chunk_tok = profile.s2_vocab_chunk
        row_step = max(1, 8 if T_s <= 512 else 2)
        for s in range(0, N_s, row_step):
            e = min(N_s, s + row_step)
            h2 = h_pre[s:e].to(device=device, dtype=torch.bfloat16).reshape(-1, H_s)
            ti_l, tl_l, t16_l = [], [], []
            for c0 in range(0, h2.shape[0], chunk_tok):
                c1 = min(h2.shape[0], c0 + chunk_tok)
                logits = torch.mm(h2[c0:c1], W_lm_dev.T, out_dtype=torch.float32)
                lp = F.log_softmax(logits, dim=-1)
                tv, ti = v7.topk_with_forced_tokens(lp, k=64, forced_ids=v7.QWEN4_FORCED_KL_TOKEN_IDS)
                ti_l.append(ti.to("cpu", dtype=torch.int32))
                tl_l.append(tv.to("cpu", dtype=torch.float32))
                if want_tail16:
                    t16_l.append(rec.teacher_tail(lp, ti, fp32=True).cpu())
                del logits, lp, tv, ti
            ti_out[s:e] = torch.cat(ti_l, dim=0).view(e - s, T_s, 64)
            tl_out[s:e] = torch.cat(tl_l, dim=0).view(e - s, T_s, 64)
            if want_tail16:
                t16_out[s:e] = torch.cat(t16_l, dim=0).view(e - s, T_s, rec.BUCKETS)
        return ti_out, tl_out, t16_out

    # Verify resumability: skip if ALL 6 files exist AND match this exact model tag AND have FP32 topk_logp.
    # If an existing chat/longctx cache lacks forced termination IDs (CLOSE/END/EOT), upgrade it in ~3s from saved h_pre_lm!
    if all(p.exists() for p in paths.values()):
        fw_chk = torch.load(paths["fineweb"], map_location="cpu", weights_only=True)
        if fw_chk.get("model_tag") == tag and fw_chk["topk_logp"].dtype == torch.float32:
            chat_chk = torch.load(paths["chat"], map_location="cpu", weights_only=True)
            need_chat_fix = False
            try:
                v7.validate_cache(chat_chk, "chat")
                closure.validate(chat_chk, require_pairs=True)
                prefix.validate(chat_chk, scored=True)
                rec.attach(chat_chk, adaptive=True)
            except Exception as exc:
                if "h_pre_lm" in chat_chk:
                    print(f"[Teacher] Upgrading cached chat forced termination IDs from saved h_pre_lm ({exc})...", flush=True)
                    need_chat_fix = True
                else:
                    raise
            lc_chk = torch.load(paths["longctx"], map_location="cpu", weights_only=True)
            need_lc_fix = False
            try:
                v7.validate_cache(lc_chk, "long")
            except Exception:
                if "h_pre_lm" in lc_chk:
                    need_lc_fix = True
            if need_chat_fix or need_lc_fix:
                t_up = time.perf_counter()
                loader_up = core.ShardedWeightsLoader(str(model_dir))
                W_lm_up = v2.load_hf_tensor(str(model_dir), loader_up.weight_map, "lm_head.weight", device, dtype=torch.bfloat16)
                if need_chat_fix:
                    ti_c, tl_c, t16_c = _rescore_h_pre_lm_forced(chat_chk["h_pre_lm"], W_lm_up, want_tail16=True)
                    chat_chk["topk_idx"] = ti_c.contiguous()
                    chat_chk["topk_logp"] = tl_c.contiguous()
                    chat_chk["tail16"] = t16_c.contiguous()
                    chat_chk["tail_rule"] = rec.TAIL_RULE
                    chat_chk["forced_ids"] = list(v7.QWEN4_FORCED_KL_TOKEN_IDS)
                    chat_chk["causal_sha256"] = prefix.digest(chat_chk)
                    v7.validate_cache(chat_chk, "chat")
                    closure.validate(chat_chk, require_pairs=True)
                    prefix.validate(chat_chk, scored=True)
                    rec.attach(chat_chk, adaptive=True)
                    _save_atomic(chat_chk, paths["chat"])
                if need_lc_fix:
                    ti_l, tl_l, _ = _rescore_h_pre_lm_forced(lc_chk["h_pre_lm"], W_lm_up, want_tail16=False)
                    lc_chk["topk_idx"] = ti_l.contiguous()
                    lc_chk["topk_logp"] = tl_l.contiguous()
                    lc_chk["forced_ids"] = list(v7.QWEN4_FORCED_KL_TOKEN_IDS)
                    v7.validate_cache(lc_chk, "long")
                    _save_atomic(lc_chk, paths["longctx"])
                del W_lm_up, loader_up
                torch.cuda.empty_cache()
                print(f"[Teacher] Upgraded forced termination IDs in {time.perf_counter() - t_up:.1f}s (reused 40-layer pass!)", flush=True)
            print(f"[Teacher] Reusing verified fresh F07 FP32 caches for {tag} in {cdir}", flush=True)
            return paths
        print(f"[Teacher] Existing caches in {cdir} do not match tag={tag} or FP32 F07; rebuilding fresh!", flush=True)

    t0 = time.perf_counter()
    q4f.install_sm120_deltanet_qwen4()
    v9.install_v9_fast_ops()
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    print(f"[Teacher:{tag}] Streaming leak-free public corpora (F03 zero cross-doc joins)...", flush=True)
    fw_ids = _stream_unconcatenated_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", tok, 512, 512, skip_docs=0)
    math_ids = _stream_unconcatenated_docs("HuggingFaceTB/finemath", "finemath-4plus", "text", tok, 80, 512, skip_docs=100)
    code_ids = _stream_unconcatenated_docs("codeparrot/codeparrot-clean-valid", None, "content", tok, 80, 512, skip_docs=100)
    wt_ids = _stream_wikitext2_test(tok, 12, 512)
    lc_ids = _stream_unconcatenated_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", tok, 16, 4096, skip_docs=5000, min_chars=12000)
    chat_src = _build_causal_chat_unscored(tok, n_sources=64, val_sources=16)

    # First 64 math + first 64 code go into teacher mathcode cache (0:16 val, 16:64 train each);
    # remaining 16 math + 16 code provide extra F03 Stage 1 train rows!
    mc_ids = torch.cat([math_ids[:64], code_ids[:64]], dim=0).contiguous()
    extra_math_s1 = math_ids[64:80].contiguous()
    extra_code_s1 = code_ids[64:80].contiguous()

    all_512 = torch.cat([fw_ids, mc_ids, wt_ids], dim=0).long()
    n_fw, n_mc, n_wt = len(fw_ids), len(mc_ids), len(wt_ids)
    n_512 = len(all_512)
    lc_ids_l = lc_ids.long()
    chat_rows = range(len(chat_src["input_ids"]))
    chat_turns = prefix.inputs(chat_src, chat_rows)

    config = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    inter = int(text_cfg.moe_intermediate_size)
    loader = core.ShardedWeightsLoader(str(model_dir))

    print(f"[Teacher:{tag}] Gathering exact BF16 PLE ({Path(ple_gguf).name}) once for all 5 datasets...", flush=True)
    ple_batches = [all_512, lc_ids_l] + list(chat_turns.values())
    gathered = s2.precompute_ple(q4f, str(model_dir), loader, text_cfg, str(ple_gguf), ple_batches, device)
    ple_512, ple_lc, ple_chat_list = gathered[0], gathered[1], gathered[2:]
    del gathered, ple_batches

    W_emb = v2.load_hf_tensor(str(model_dir), loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X_512 = W_emb[all_512].repeat(1, 1, hc_count).contiguous()
    X_lc = W_emb[lc_ids_l].repeat(1, 1, hc_count).contiguous()
    chat_states = prefix.Corpus(chat_src, chat_turns, W_emb, ple_chat_list, hc_count).batch(chat_rows)
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_512)
    del W_emb, ple_chat_list
    gc.collect()

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    bs_512 = profile.teacher_bs_512
    bs_lc = profile.teacher_bs_4096
    pos_512, mq_512, ml_512 = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_512, 512, device)
    pos_lc, mq_lc, ml_lc = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_lc, int(lc_ids_l.shape[1]), device)
    _chat_mask_cache: dict[int, tuple] = {}

    def chat_masks(n: int):
        cached = _chat_mask_cache.get(n)
        if cached is None:
            if len(_chat_mask_cache) >= 2:
                _chat_mask_cache.clear()
            cached = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 1, n, device)
            _chat_mask_cache[n] = cached
        return cached

    print(
        f"[Teacher:{tag}] Streaming 40 BF16 layers ONCE (FP32 router, bs_512={bs_512}, bs_lc={bs_lc}, "
        f"512-tok={n_512}, longctx={len(lc_ids_l)}, chat_turns={len(chat_turns)})...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(
                    q4b.load_qwen4_layer_cpu, text_cfg, loader, idx + 1,
                    ple_mod if (idx + 1) == ple_lidx else None,
                )
            layer.to(device).eval()
            v86.install_fp32_router(layer)
            Wg = layer.mlp.experts.gate_up_proj[:, :inter, :].contiguous()
            Wu = layer.mlp.experts.gate_up_proj[:, inter:, :].contiguous()
            Wd = layer.mlp.experts.down_proj.contiguous()
            layer.mlp.experts = tkrq4._FixedMoEExperts(Wg, Wu, Wd)

            if idx == ple_lidx:
                ple_mod.ple_emb_cpu = ple_512
            for s in range(0, n_512, bs_512):
                e = min(n_512, s + bs_512)
                if idx == ple_lidx:
                    ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_512, mq_512, ml_512, e - s, bs_512)
                dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                xg = X_512[s:e].to(device=device, dtype=torch.bfloat16)
                X_512[s:e].copy_(layer(xg, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum).cpu())

            if idx == ple_lidx:
                ple_mod.ple_emb_cpu = ple_lc
            for s in range(0, len(lc_ids_l), bs_lc):
                e = min(len(lc_ids_l), s + bs_lc)
                if idx == ple_lidx:
                    ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_lc, mq_lc, ml_lc, e - s, bs_lc)
                dum = torch.zeros((e - s, int(lc_ids_l.shape[1])), device=device, dtype=torch.long)
                xg = X_lc[s:e].to(device=device, dtype=torch.bfloat16)
                X_lc[s:e].copy_(layer(xg, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum).cpu())

            chat_states.advance(layer, ple_mod, chat_masks, device)
            _chat_mask_cache.clear()
            del layer, Wg, Wu, Wd
            if (idx + 1) % 10 == 0 or idx == n_layers - 1:
                torch.cuda.empty_cache()
                print(f"  [Teacher:{tag}] Layer {idx + 1:2d}/{n_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Head projection + exact F07 FP32 topk_logp + FP32 tail16 + BF16 h_pre_lm
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        t = v2.load_hf_tensor(str(model_dir), loader.weight_map, f"model.language_model.hyper_connection_mixer.{nm}", device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm = v2.load_hf_tensor(str(model_dir), loader.weight_map, "lm_head.weight", device, dtype=torch.bfloat16)

    def _score_states_f07(X_st: torch.Tensor, want_tail16: bool = False, forced_ids: tuple[int, ...] | None = None):
        """Scores pre-head states in FP32 (F07 fix). When forced_ids is provided,
        uses v7.topk_with_forced_tokens so every position includes all forced termination candidates."""
        N_s, T_s = int(X_st.shape[0]), int(X_st.shape[1])
        h_out = torch.empty((N_s, T_s, hidden_size), dtype=torch.bfloat16)
        ti_out = torch.empty((N_s, T_s, 64), dtype=torch.int32)
        tl_out = torch.empty((N_s, T_s, 64), dtype=torch.float32)  # F07 FP32!
        t16_out = torch.empty((N_s, T_s, rec.BUCKETS), dtype=torch.float32) if want_tail16 else None
        chunk_tok = profile.s2_vocab_chunk
        for s in range(0, N_s, max(1, 8 if T_s <= 512 else 2)):
            e = min(N_s, s + max(1, 8 if T_s <= 512 else 2))
            h = hc_head(X_st[s:e].to(device=device, dtype=torch.bfloat16))
            h_out[s:e].copy_(h.cpu())
            h2 = h.reshape(-1, hidden_size)
            ti_l, tl_l, t16_l = [], [], []
            for c0 in range(0, h2.shape[0], chunk_tok):
                c1 = min(h2.shape[0], c0 + chunk_tok)
                logits = torch.mm(h2[c0:c1], W_lm.T, out_dtype=torch.float32)
                lp = F.log_softmax(logits, dim=-1)
                if forced_ids is not None:
                    tv, ti = v7.topk_with_forced_tokens(lp, k=64, forced_ids=forced_ids)
                else:
                    tv, ti = torch.topk(lp, 64, dim=-1)
                ti_l.append(ti.to("cpu", dtype=torch.int32))
                tl_l.append(tv.to("cpu", dtype=torch.float32))
                if want_tail16:
                    t16_l.append(rec.teacher_tail(lp, ti, fp32=True).cpu())
                del logits, lp, tv, ti
            ti_out[s:e] = torch.cat(ti_l, dim=0).view(e - s, T_s, 64)
            tl_out[s:e] = torch.cat(tl_l, dim=0).view(e - s, T_s, 64)
            if want_tail16:
                t16_out[s:e] = torch.cat(t16_l, dim=0).view(e - s, T_s, rec.BUCKETS)
        return h_out, ti_out, tl_out, t16_out

    print(f"[Teacher:{tag}] Projecting head & saving F07 FP32 top-64 + h_pre_lm caches...", flush=True)
    h_512, ti_512, tl_512, _ = _score_states_f07(X_512, want_tail16=False)
    h_lc, ti_lc, tl_lc, _ = _score_states_f07(X_lc, want_tail16=False, forced_ids=v7.QWEN4_FORCED_KL_TOKEN_IDS)
    X_chat_win = chat_states.gather()
    h_ch, ti_ch, tl_ch, t16_ch = _score_states_f07(X_chat_win, want_tail16=True, forced_ids=v7.QWEN4_FORCED_KL_TOKEN_IDS)

    meta_common = {
        "model_tag": tag,
        "model_dir": str(model_dir),
        "ple_type": "BF16",
        "fp32_router": True,
        "f07_fp32_topk_logp": True,
    }

    _save_atomic({
        **meta_common,
        "input_ids": fw_ids.to(torch.int32),
        "topk_idx": ti_512[:n_fw].contiguous(),
        "topk_logp": tl_512[:n_fw].contiguous(),
        "h_pre_lm": h_512[:n_fw].contiguous(),
    }, paths["fineweb"])

    _save_atomic({
        **meta_common,
        "n_math": 64,
        "input_ids": mc_ids.to(torch.int32),
        "topk_idx": ti_512[n_fw : n_fw + n_mc].contiguous(),
        "topk_logp": tl_512[n_fw : n_fw + n_mc].contiguous(),
        "h_pre_lm": h_512[n_fw : n_fw + n_mc].contiguous(),
    }, paths["mathcode"])

    _save_atomic({
        **meta_common,
        "input_ids": wt_ids.to(torch.int32),
        "topk_idx": ti_512[n_fw + n_mc :].contiguous(),
        "topk_logp": tl_512[n_fw + n_mc :].contiguous(),
        "h_pre_lm": h_512[n_fw + n_mc :].contiguous(),
    }, paths["wikitext"])

    n_lc_val = min(8, len(lc_ids) // 2)
    lc_out = {
        **meta_common,
        "n_val": n_lc_val,
        "input_ids": lc_ids.to(torch.int32),
        "topk_idx": ti_lc.contiguous(),
        "topk_logp": tl_lc.contiguous(),
        "forced_ids": list(v7.QWEN4_FORCED_KL_TOKEN_IDS),
        "h_pre_lm": h_lc.contiguous(),
    }
    v7.validate_cache(lc_out, "long")
    _save_atomic(lc_out, paths["longctx"])

    chat_out = {
        **chat_src,
        **meta_common,
        "scoring": prefix.SCHEME,
        "topk_idx": ti_ch.contiguous(),
        "topk_logp": tl_ch.contiguous(),
        "forced_ids": list(v7.QWEN4_FORCED_KL_TOKEN_IDS),
        "tail16": t16_ch.contiguous(),
        "tail_rule": rec.TAIL_RULE,
        "h_pre_lm": h_ch.contiguous(),
    }
    chat_out["causal_sha256"] = prefix.digest(chat_out)
    v7.validate_cache(chat_out, "chat")
    closure.validate(chat_out, require_pairs=True)
    prefix.validate(chat_out, scored=True)
    rec.attach(chat_out, adaptive=True)
    print(f"[Teacher:{tag}] Causal chat boundary support: {prefix.boundary_report(chat_out)}", flush=True)
    _save_atomic(chat_out, paths["chat"])

    # Build F03 unconcatenated 640x512 Stage 1 calibration cache (0% val overlap, 0 cross-doc joins!)
    build_f03_stage1_calib_640x512(
        out_path=paths["calib_s1"],
        fw_ids=fw_ids,
        mc_ids=mc_ids,
        extra_math=extra_math_s1,
        extra_code=extra_code_s1,
        lc_ids=lc_ids,
        wt_ids=wt_ids,
        chat_cache=chat_out,
        tag=tag,
    )

    del W_lm, hc_head, X_512, X_lc, X_chat_win, chat_states, h_512, h_lc, h_ch
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher:{tag}] All 5 F07 FP32 teacher caches + F03 640x512 calib ready in {(time.perf_counter() - t0) / 60:.2f} min!", flush=True)
    return paths


def build_f03_stage1_calib_640x512(
    *,
    out_path: str | Path,
    fw_ids: torch.Tensor,
    mc_ids: torch.Tensor,
    extra_math: torch.Tensor,
    extra_code: torch.Tensor,
    lc_ids: torch.Tensor,
    wt_ids: torch.Tensor,
    chat_cache: dict,
    tag: str,
) -> Path:
    """Builds exact F03 (640, 512) Stage 1 calibration tensor with 0% val overlap & 0 cross-doc joins:
      - 448 FineWeb train (rows 16:464; reported eval is 0:16)
      -  64 Math train (rows 16:64 + 16 extra single-doc)
      -  64 Code train (rows 80:128 + 16 extra single-doc)
      -  32 LongCtx train ONLY (four 512-tok blocks from each of 8 train long docs `8:16`; held-out eval `0:8` excluded!)
      -  32 Causal Chat train (strictly source_ids >= val_sources)
    """
    import qwen4_v85_closure as closure

    n_lc_val = min(8, len(lc_ids) // 2)
    val_hashes: set[str] = set()
    for t_val in (fw_ids[:16], wt_ids, mc_ids[:16], mc_ids[64:80], lc_ids[:n_lc_val].reshape(-1, 512)):
        for r in t_val:
            val_hashes.add(_row_sha256(r))
    val_rows = int(chat_cache["val_rows"])
    val_sources = int(chat_cache["val_sources"])
    for r in chat_cache["input_ids"][:val_rows]:
        val_hashes.add(_row_sha256(r))

    fw_s1 = fw_ids[16:464].to(torch.int32)
    math_s1 = torch.cat([mc_ids[16:64], extra_math[:16]], dim=0).to(torch.int32)
    code_s1 = torch.cat([mc_ids[80:128], extra_code[:16]], dim=0).to(torch.int32)
    lc_tr_docs = lc_ids[n_lc_val:]
    lc_s1 = lc_tr_docs[:, :2048].reshape(-1, 512)[:32].to(torch.int32)

    # 32 train-only Chat rows (distinct/non-val sources, prioritizing closing windows)
    chat_tr_rows = []
    close_m, end_m = closure.masks(chat_cache)[:2]
    cands = []
    for r in range(val_rows, len(chat_cache["input_ids"])):
        sid = int(chat_cache["source_ids"][r])
        if sid < val_sources:
            continue
        cands.append((bool(close_m[r].any()) and bool(end_m[r].any()), bool(close_m[r].any() or end_m[r].any()), -r, r))
    cands.sort(reverse=True)
    for _, _, _, r in cands[:32]:
        chat_tr_rows.append(chat_cache["input_ids"][r, :512].to(torch.int32))
    while len(chat_tr_rows) < 32:
        chat_tr_rows.append(fw_ids[464 + len(chat_tr_rows), :512].to(torch.int32))
    chat_s1 = torch.stack(chat_tr_rows[:32], dim=0)

    tokens = torch.cat([fw_s1, math_s1, code_s1, lc_s1, chat_s1], dim=0).contiguous()
    assert tokens.shape == (640, 512), f"Expected (640, 512), got {tuple(tokens.shape)}"

    for i in range(tokens.shape[0]):
        if _row_sha256(tokens[i]) in val_hashes:
            raise ValueError(f"F01/F03 leak detected on Stage 1 calibration row {i}!")

    out = Path(out_path)
    tmp = out.with_suffix(".pt.tmp")
    torch.save({
        "model_tag": tag,
        "tokens": tokens,
        "f03_unconcatenated": True,
        "zero_cross_doc_joins": True,
        "val_overlap_verified": True,
        "composition": {"fineweb": 448, "math": 64, "code": 64, "longctx": 32, "chat_train": 32},
    }, tmp)
    os.replace(tmp, out)
    print(f"[Calib:{tag}] Wrote F03 leak-free {out} ({tuple(tokens.shape)}, 0% val overlap)", flush=True)
    return out


def run_profile_and_solve_tiers(
    model_dir: str | Path,
    skeleton_gguf: str | Path,
    ple_gguf: str | Path,
    cache_dir: str | Path,
    alloc_dir: str | Path,
    tag: str,
    tiers: list[str],
    tier_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Runs F01+F02 leak-free BF16-PLE sensitivity profiling and solves exact-budget IQ tier allocations."""
    import qwen4_v9_allocator as alloc_mod

    rt.assert_bf16_ple(ple_gguf, check_header=True)
    adir = Path(alloc_dir)
    adir.mkdir(parents=True, exist_ok=True)
    table_json = adir / f"{tag}_sensitivity_table_bf16ple.json"

    tier_specs = dict(DEFAULT_ALL_TIERS)
    if tier_overrides:
        tier_specs.update(tier_overrides)

    need_profile = not table_json.exists()
    if not need_profile:
        # Verify cached table actually contains all MoE formats required by requested tiers (e.g. Q3_K / Q4_K)
        cached = json.loads(table_json.read_text(encoding="utf-8"))
        moe_entries = [e for k, e in cached.get("table", {}).items() if k.endswith("_exps.weight")]
        req_fmts: set[str] = set()
        for t in tiers:
            if t in tier_specs:
                sp = tier_specs[t]
                if sp.get("k_only"):
                    req_fmts.update(["Q2_K", "Q3_K"])
                if sp.get("max_moe_fmt") == "Q4_K" or sp.get("late_floor") == "Q4_K":
                    req_fmts.add("Q4_K")
        if moe_entries and any(f not in moe_entries[0].get("formats", {}) for f in req_fmts):
            print(f"[Alloc:{tag}] Cached sensitivity table lacks {sorted(req_fmts)}; re-profiling with full K+IQ ladder...", flush=True)
            need_profile = True

    if need_profile:
        alloc_mod.profile_sensitivity_bf16ple(
            model_dir=model_dir,
            skeleton_gguf=skeleton_gguf,
            ple_gguf=ple_gguf,
            out_table_json=table_json,
            n_fw=12,
            n_wt=0,
            n_mc=12,
            n_chat=8,
            n_fisher_probes=4,
            max_moe_fmt="Q4_K",
            cache_dir=cache_dir,
        )
    else:
        print(f"[Alloc:{tag}] Reusing existing sensitivity table: {table_json}", flush=True)

    data = json.loads(table_json.read_text(encoding="utf-8"))
    table = data["table"]
    if data.get("token_embd_fmt") == "Q6_K":
        base_ov = int(data["base_overhead_bytes"])
    else:
        base_ov = alloc_mod.compute_base_overhead_bytes(skeleton_gguf, set(table.keys()), token_embd_fmt="Q6_K")
        print(f"[Alloc:{tag}] Recomputed base overhead with Q6_K token_embd.weight: {base_ov/1e9:.3f} GB (was {int(data['base_overhead_bytes'])/1e9:.3f} GB)", flush=True)
    cal_table, mults = alloc_mod.apply_v10_h50_calibration(table, normalize_mean=True)

    solved_paths: dict[str, Path] = {}
    for tier in tiers:
        if tier not in tier_specs:
            raise ValueError(f"Unknown tier {tier!r}; available: {sorted(tier_specs)}")
        spec = tier_specs[tier]
        late_floors = {l: spec["late_floor"] for l in (36, 37, 38, 39)}
        sol = alloc_mod.solve_mckp_exact_budget(
            cal_table,
            int(spec["target_bytes"]),
            base_ov,
            max_moe_fmt=spec["max_moe_fmt"],
            min_moe_fmt=spec["min_moe_fmt"],
            pair_gate_up=True,
            layer_min_moe_fmt=late_floors,
            k_only=bool(spec.get("k_only", False)),
        )
        out_p = adir / f"{tag}_alloc_{tier}.json"
        out_p.write_text(json.dumps({
            "meta": {
                "model_tag": tag,
                "tier": tier,
                "label": spec["label"],
                "total_bytes": int(sol["total_bytes"]),
                "total_gb": round(float(sol["total_gb"]), 4),
                "pred_kl_h50_norm": float(sol["pred_kl"]),
                "val_overlap_verified": bool(data.get("val_overlap_verified", False)),
                "min_moe_fmt": spec["min_moe_fmt"],
                "max_moe_fmt": spec["max_moe_fmt"],
                "late_floor": spec["late_floor"],
                "format_counts": dict(Counter(sol["alloc"].values())),
            },
            "alloc": sol["alloc"],
        }, indent=2), encoding="utf-8")
        solved_paths[tier] = out_p
        print(
            f"  [Alloc:{tag}:{tier:7s}] {sol['total_gb']:.3f} GB | pred_KL={sol['pred_kl']:.5f} | "
            f"{dict(Counter(sol['alloc'].values()))} -> {out_p.name}",
            flush=True,
        )

    return {"table_json": table_json, "alloc_paths": solved_paths}


def main():
    p = argparse.ArgumentParser(description="Build fresh per-base F07 FP32 teacher caches, F03 calib, and multi-tier allocations.")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--skeleton-gguf", type=str, required=True)
    p.add_argument("--ple-gguf", type=str, required=True)
    p.add_argument("--cache-dir", type=str, required=True)
    p.add_argument("--alloc-dir", type=str, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--tiers", nargs="+", default=["IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"])
    args = p.parse_args()

    profile = rt.detect_gpu()
    capture_f07_teacher_caches(args.model_dir, args.ple_gguf, args.cache_dir, args.tag, profile=profile)
    run_profile_and_solve_tiers(
        args.model_dir, args.skeleton_gguf, args.ple_gguf,
        args.cache_dir, args.alloc_dir, args.tag, args.tiers,
    )


if __name__ == "__main__":
    main()
