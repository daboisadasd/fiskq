"""
Leak-Free F03/F07 FP32 Teacher Cache & Calibration Builder for NemoChonk-Nano-95B-A7B.
Streams all 40 trunk blocks of native MXFP4 GGUF ONCE across all 5 evaluation + training
domains simultaneously:
  1. FineWeb-Edu (train + val, 0% overlap, zero cross-doc joins)
  2. WikiText-2 (val only, held-out)
  3. Code + Math (train + val, 0% overlap)
  4. Long-Context 4096 (train + val, exercises exact DSA Lightning Indexer top-2048!)
  5. Causal Multi-Turn Reasoning Chat (train + val, with exact [THINK]=34 / [/THINK]=35 / </s>=2 boundaries!)

Saves:
  - calib_nemochonk_multidomain_640x512.pt  (Stage 1 Hessian calibration, 0% val overlap)
  - teacher_nemochonk_f07_val.pt            (6-domain held-out val FP32 top-64 logprobs + ids)
  - teacher_nemochonk_f07_train.pt          (Stage 2 training FP32 top-64 logprobs + h_pre_lm + chat closure masks)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from nemochonk_model import (
    NemoChonkGGUF,
    forward_block,
    load_block_weights,
    wide_read,
)
from nemochonk_tokenizer import NemoChonkTokenizer
from fiskq import v11_upgrades as v11

DEFAULT_GGUF = Path(os.environ.get("NEMOCHONK_MXFP4_GGUF", "/content/prep_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"))
DEFAULT_MODEL_DIR = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/content/prep_nemochonk"))
DEFAULT_CACHE_DIR = Path(os.environ.get("NEMOCHONK_CACHE_DIR", "/content/caches_nemochonk"))


def _stream_doc_chunks(
    ds_iter,
    tok: NemoChonkTokenizer,
    text_fn,
    seq_len: int,
    n_seqs: int,
    *,
    skip_docs: int = 0,
) -> tuple[torch.Tensor, int]:
    """F03 zero cross-document joins: every sequence comes strictly from one single document."""
    seqs: list[list[int]] = []
    docs_seen = 0
    for row in ds_iter:
        docs_seen += 1
        if docs_seen <= skip_docs:
            continue
        txt = text_fn(row)
        if not txt or len(txt) < seq_len * 2:
            continue
        ids = [tok.bos_token_id] + tok.encode_plain(txt)
        if len(ids) < seq_len:
            continue
        seqs.append(ids[:seq_len])
        if len(seqs) >= n_seqs:
            break
    assert len(seqs) == n_seqs, f"Only collected {len(seqs)}/{n_seqs} seqs of len {seq_len}"
    return torch.tensor(seqs, dtype=torch.long), docs_seen


def _build_wikitext2_val(tok: NemoChonkTokenizer, seq_len: int = 512, n_seqs: int = 16) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tok.encode_plain(full_text)
    seqs = []
    for i in range(n_seqs):
        s0 = i * seq_len
        seqs.append([tok.bos_token_id] + ids[s0 : s0 + seq_len - 1])
    return torch.tensor(seqs, dtype=torch.long)


def _build_causal_chat_sequences(
    tok: NemoChonkTokenizer,
    n_train: int = 48,
    n_val: int = 16,
    max_len: int = 1536,
) -> tuple[list[dict], list[dict]]:
    """
    Build real reasoning chat sequences formatted with NemoChonk's exact Tekken chat template
    ([MODEL_SETTINGS]...[INST]...[/INST][THINK]...[/THINK]...</s>) with explicit masks for:
      - assistant_mask (all supervised assistant tokens after [/INST])
      - close_pos      (position predicting [/THINK] = 35)
      - end_pos        (position predicting </s> = 2)
    """
    ds = load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True)
    items: list[dict] = []
    need = n_train + n_val
    for row in ds:
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        prob = (convs[0].get("value") or "").strip()
        gen = (convs[1].get("value") or "").strip()
        if not prob or not gen:
            continue
        # Extract <|begin_of_thought|>...<|end_of_thought|> or <think>...</think>
        if "<|end_of_thought|>" in gen:
            think_part, ans_part = gen.split("<|end_of_thought|>", 1)
            think_part = think_part.replace("<|begin_of_thought|>", "").strip()
            ans_part = ans_part.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
        elif "</think>" in gen:
            think_part, ans_part = gen.split("</think>", 1)
            think_part = think_part.replace("<think>", "").strip()
            ans_part = ans_part.strip()
        else:
            continue
        if len(think_part) < 80 or len(ans_part) < 10:
            continue
        # Truncate overly long thinking cleanly so full [THINK]...[/THINK] + answer + </s> fits inside max_len
        prompt_ids = tok.format_chat_tokens(
            [{"role": "user", "content": prob}],
            reasoning_effort="high",
            add_generation_prompt=False,
        )
        ans_ids = tok.encode_plain(ans_part)
        think_ids = tok.encode_plain(think_part)
        # Reserve space for prompt + [THINK] + [/THINK] + ans + </s>
        avail_think = max_len - len(prompt_ids) - len(ans_ids) - 3
        if avail_think < 64 or len(ans_ids) > 384:
            continue
        if len(think_ids) > avail_think:
            # Keep start and end of thinking so the natural closing phrase before [/THINK] is preserved!
            half_a = avail_think // 2
            half_b = avail_think - half_a
            think_ids = think_ids[:half_a] + think_ids[-half_b:]
        full_ids = (
            prompt_ids
            + [tok.think_open_id]
            + think_ids
            + [tok.think_close_id]
            + ans_ids
            + [tok.eos_token_id]
        )
        if len(full_ids) > max_len:
            continue
        p_len = len(prompt_ids)
        close_idx = p_len + 1 + len(think_ids)     # token AT close_idx is [/THINK], predicted by pos close_idx - 1
        end_idx = len(full_ids) - 1                # token AT end_idx is </s>, predicted by pos end_idx - 1
        assert full_ids[close_idx] == tok.think_close_id
        assert full_ids[end_idx] == tok.eos_token_id
        items.append({
            "ids": full_ids,
            "prompt_len": p_len,
            "close_pred_pos": close_idx - 1,
            "end_pred_pos": end_idx - 1,
        })
        if len(items) >= need:
            break
    assert len(items) == need, f"Only built {len(items)}/{need} reasoning chat turns"
    return items[:n_train], items[n_train:]


def _pack_padded(items: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int], list[int]]:
    max_t = max(len(x["ids"]) for x in items)
    # Round up to multiple of 64 for optimal DeltaNet chunking
    max_t = ((max_t + 63) // 64) * 64
    B = len(items)
    ids = torch.full((B, max_t), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_t), dtype=torch.bool)
    lens, close_pos, end_pos = [], [], []
    for i, x in enumerate(items):
        L = len(x["ids"])
        ids[i, :L] = torch.tensor(x["ids"], dtype=torch.long)
        # Supervised positions predicting assistant tokens (from prompt_len-1 to L-2)
        mask[i, x["prompt_len"] - 1 : L - 1] = True
        lens.append(L)
        close_pos.append(x["close_pred_pos"])
        end_pos.append(x["end_pred_pos"])
    return ids, mask, lens, close_pos, end_pos


@torch.no_grad()
def _project_topk(
    h_pre_lm_cpu: torch.Tensor,
    out_w_gpu: torch.Tensor,
    k: int = 64,
    chunk_tokens: int = 2048,
    with_tail16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact FP32 top-k logprobs (F07 fix) + optional 16-bucket tail over 262,144 vocab."""
    B, T, D = h_pre_lm_cpu.shape
    N = B * T
    h_flat = h_pre_lm_cpu.reshape(N, D)
    top_idx = torch.empty((N, k), dtype=torch.int32)
    top_lp = torch.empty((N, k), dtype=torch.float32)
    tail16 = torch.empty((N, v11.TAIL_BUCKETS), dtype=torch.float16) if (with_tail16 and out_w_gpu.shape[0] % v11.TAIL_BUCKETS == 0) else None
    out_w_f = out_w_gpu.float()
    for s0 in range(0, N, chunk_tokens):
        s1 = min(s0 + chunk_tokens, N)
        hg = h_flat[s0:s1].to(device=out_w_gpu.device, dtype=torch.float32)
        logits = F.linear(hg, out_w_f)
        lp = F.log_softmax(logits, dim=-1)
        vals, idx = torch.topk(lp, k=k, dim=-1)
        top_idx[s0:s1] = idx.to(torch.int32).cpu()
        top_lp[s0:s1] = vals.cpu()
        if tail16 is not None:
            tb = v11.compute_tail16(lp, idx)
            if tb is not None:
                tail16[s0:s1] = tb.to(torch.float16).cpu()
    t16_out = tail16.view(B, T, v11.TAIL_BUCKETS) if tail16 is not None else None
    return top_idx.view(B, T, k), top_lp.view(B, T, k), t16_out


@torch.no_grad()
def build_all_teacher_caches(
    gguf_path: Path = DEFAULT_GGUF,
    model_dir: Path = DEFAULT_MODEL_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    topk: int = 64,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    calib_path = cache_dir / "calib_nemochonk_multidomain_640x512.pt"
    val_path = cache_dir / "teacher_nemochonk_f07_val.pt"
    train_path = cache_dir / "teacher_nemochonk_f07_train.pt"
    if calib_path.exists() and val_path.exists() and train_path.exists():
        tr_chk = torch.load(train_path, map_location="cpu", weights_only=False)
        if int(tr_chk.get("fineweb", {}).get("ids", torch.empty(0)).shape[0]) >= 160:
            print(f"[Teacher] Reusing existing V18 NemoChonk caches (256 unique S2 seqs) in {cache_dir}")
            return {"calib": calib_path, "val": val_path, "train": train_path}
        print(f"[Teacher] Upgrading NemoChonk caches in {cache_dir} to V18 (256 unique S2 seqs)...")

    t_start = time.time()
    tok = NemoChonkTokenizer(model_dir / "tekken.json")
    print("[Teacher] Streaming leak-free public corpora (F03 zero cross-doc joins)...")

    # 1. FineWeb-Edu: 256 calib + 160 S2 train (V18 256-seq teacher cache!) + 16 held-out val (exact val rows preserved!)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_all, _ = _stream_doc_chunks(fw_ds, tok, lambda r: r.get("text", ""), seq_len=512, n_seqs=256 + 48 + 16 + 112)
    fw_calib = fw_all[:256]
    fw_s2_train = torch.cat([fw_all[256:304], fw_all[320:432]], dim=0)  # 160 unique disjoint FW train seqs
    fw_val = fw_all[304:320]

    # 2. WikiText-2 held-out val (16 x 512)
    wt2_val = _build_wikitext2_val(tok, seq_len=512, n_seqs=16)

    # 3. Code + Math: 256 calib (128 code + 128 math) + 96 S2 train (48+48) + 16 held-out val (exact val rows preserved!)
    code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    code_all, _ = _stream_doc_chunks(code_ds, tok, lambda r: r.get("content", ""), seq_len=512, n_seqs=128 + 16 + 8 + 32)
    math_ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
    math_all, _ = _stream_doc_chunks(
        math_ds, tok,
        lambda r: r.get("text", ""),
        seq_len=512, n_seqs=128 + 16 + 8 + 32, skip_docs=100,
    )
    cm_calib = torch.cat([code_all[:128], math_all[:128]], dim=0)
    cm_s2_train = torch.cat([code_all[128:144], code_all[152:184], math_all[128:144], math_all[152:184]], dim=0)  # 96 unique seqs
    cm_val = torch.cat([code_all[144:152], math_all[144:152]], dim=0)

    # 4. Long-Context 4096 (exercises exact DSA Lightning Indexer top-2048!): 8 S2 train + 8 val
    fw_lc_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    lc_all, _ = _stream_doc_chunks(fw_lc_ds, tok, lambda r: r.get("text", ""), seq_len=4096, n_seqs=16, skip_docs=5000)
    lc_s2_train = lc_all[:8]
    lc_val = lc_all[8:16]

    # 5. Causal Multi-Turn Reasoning Chat (48 train + 16 val)
    chat_train_items, chat_val_items = _build_causal_chat_sequences(tok, n_train=48, n_val=16, max_len=1536)
    chat_tr_ids, chat_tr_mask, chat_tr_lens, chat_tr_close, chat_tr_end = _pack_padded(chat_train_items, tok.pad_token_id)
    chat_va_ids, chat_va_mask, chat_va_lens, chat_va_close, chat_va_end = _pack_padded(chat_val_items, tok.pad_token_id)

    # Also build 128 chat-style 512-tok slices for Stage 1 Hessian calib (from chat_train ONLY, 0% val overlap!)
    chat_calib_rows = []
    for x in chat_train_items:
        ids = x["ids"]
        for s0 in range(0, len(ids) - 512 + 1, 256):
            chat_calib_rows.append(ids[s0 : s0 + 512])
            if len(chat_calib_rows) >= 128:
                break
        if len(chat_calib_rows) >= 128:
            break
    while len(chat_calib_rows) < 128:
        # Pad remaining from FineWeb train-only (skip 8000 docs)
        extra, _ = _stream_doc_chunks(
            load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True),
            tok, lambda r: r.get("text", ""), seq_len=512, n_seqs=128 - len(chat_calib_rows), skip_docs=8000,
        )
        chat_calib_rows.extend(extra.tolist())
    chat_calib = torch.tensor(chat_calib_rows[:128], dtype=torch.long)

    # Save 640x512 multi-domain Stage 1 calibration (256 FineWeb + 256 Code/Math + 128 Reasoning Chat)
    calib_640 = torch.cat([fw_calib, cm_calib, chat_calib], dim=0)
    assert calib_640.shape == (640, 512)
    torch.save(calib_640, calib_path)
    print(f"[Teacher] Wrote leak-free Stage 1 calib: {calib_path} {tuple(calib_640.shape)}")

    # Organize batches to push through all 40 BF16+MXFP4 layers ONCE!
    # All 512-tok datasets stacked: fw_s2_train(48) + cm_s2_train(32) + fw_val(16) + wt2_val(16) + cm_val(16) = 128 seqs
    seq512_all = torch.cat([fw_s2_train, cm_s2_train, fw_val, wt2_val, cm_val], dim=0)  # [128, 512]
    lc_both = torch.cat([lc_s2_train, lc_val], dim=0)                                    # [16, 4096]

    gg = NemoChonkGGUF(gguf_path)
    dev = torch.device("cuda")
    tok_embd = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    def make_streams(ids: torch.Tensor) -> torch.Tensor:
        e = tok_embd[ids]  # [B, T, 3072] BF16 on CPU
        return e.unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()

    st_512 = make_streams(seq512_all)      # [128, 512, 3, 3072] = 1.2 GB CPU
    st_lc = make_streams(lc_both)          # [16, 4096, 3, 3072] = 1.2 GB CPU
    st_ctr = make_streams(chat_tr_ids)     # [48, <=1536, 3, 3072] ~ 1.3 GB CPU
    st_cva = make_streams(chat_va_ids)     # [16, <=1536, 3, 3072] ~ 0.4 GB CPU
    del tok_embd

    print(f"[Teacher] Streaming {gg.n_trunk} NemoChonk blocks ONCE (512={len(st_512)}, lc4096={len(st_lc)}, chat_tr={len(st_ctr)}, chat_va={len(st_cva)})...")

    def run_cpu_tensor(st_cpu: torch.Tensor, w: dict, il: int, bs: int):
        for s0 in range(0, st_cpu.shape[0], bs):
            s1 = min(s0 + bs, st_cpu.shape[0])
            xg = st_cpu[s0:s1].to(device=dev, non_blocking=True)
            yg = forward_block(xg, w, gg, il)
            st_cpu[s0:s1].copy_(yg.cpu())
            del xg, yg

    for il in range(gg.n_trunk):
        t_l = time.time()
        w = load_block_weights(gg, il, device=dev, dtype=torch.bfloat16)
        run_cpu_tensor(st_512, w, il, bs=16)
        run_cpu_tensor(st_lc, w, il, bs=2)
        run_cpu_tensor(st_ctr, w, il, bs=8)
        run_cpu_tensor(st_cva, w, il, bs=8)
        del w
        if (il + 1) % 8 == 0 or il == gg.n_trunk - 1:
            print(f"  [Teacher] Block {il+1:02d}/{gg.n_trunk} ({time.time() - t_start:.1f}s elapsed, last={time.time()-t_l:.1f}s)")

    # Final readout -> h_pre_lm -> exact FP32 top-64 logprobs
    hc_head = gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)

    def finalize(st_cpu: torch.Tensor, bs: int, with_tail16: bool = False):
        B, T, _, D = st_cpu.shape
        h_cpu = torch.empty((B, T, D), dtype=torch.bfloat16)
        for s0 in range(0, B, bs):
            s1 = min(s0 + bs, B)
            sg = st_cpu[s0:s1].to(device=dev)
            h_cpu[s0:s1].copy_(wide_read(sg, hc_head, out_norm, gg.rms_eps).cpu())
        top_idx, top_lp, t16 = _project_topk(h_cpu, out_w, k=topk, with_tail16=with_tail16)
        return h_cpu, top_idx, top_lp, t16

    print("[Teacher] Projecting LM head (262k vocab FP32 + V11+ tail16) & saving F07 caches...")
    h_512, idx_512, lp_512, t16_512 = finalize(st_512, bs=16, with_tail16=True)
    del st_512
    h_lc, idx_lc, lp_lc, _ = finalize(st_lc, bs=4, with_tail16=False)
    del st_lc
    h_ctr, idx_ctr, lp_ctr, t16_ctr = finalize(st_ctr, bs=8, with_tail16=True)
    del st_ctr
    h_cva, idx_cva, lp_cva, _ = finalize(st_cva, bs=8, with_tail16=False)
    del st_cva, out_w, hc_head, out_norm
    gg.close()

    # Check causal chat boundary probabilities ([/THINK]=35 and </s>=2)
    def check_boundary(idx_t, lp_t, pos_list, target_id):
        probs = []
        top1 = 0
        for i, pos in enumerate(pos_list):
            row_idx = idx_t[i, pos]
            row_lp = lp_t[i, pos]
            if int(row_idx[0].item()) == target_id:
                top1 += 1
            m = (row_idx == target_id).nonzero(as_tuple=False)
            probs.append(float(torch.exp(row_lp[m[0, 0]]).item()) if m.numel() > 0 else 0.0)
        probs.sort()
        return {"n": len(probs), "median": probs[len(probs) // 2], "top1": top1}

    b_close = check_boundary(idx_cva, lp_cva, chat_va_close, tok.think_close_id)
    b_end = check_boundary(idx_cva, lp_cva, chat_va_end, tok.eos_token_id)
    print(f"[Teacher] Chat val boundary support: [/THINK](35)={b_close} | </s>(2)={b_end}")

    n_fw_tr, n_cm_tr = int(fw_s2_train.shape[0]), int(cm_s2_train.shape[0])
    n_tr_512 = n_fw_tr + n_cm_tr  # 256
    val_payload = {
        "meta": {"model": str(gguf_path), "topk": topk, "think_close_id": tok.think_close_id, "eos_id": tok.eos_token_id},
        "fineweb": {"ids": fw_val, "top_idx": idx_512[n_tr_512 : n_tr_512 + 16], "top_lp": lp_512[n_tr_512 : n_tr_512 + 16]},
        "wikitext2": {"ids": wt2_val, "top_idx": idx_512[n_tr_512 + 16 : n_tr_512 + 32], "top_lp": lp_512[n_tr_512 + 16 : n_tr_512 + 32]},
        "code_math": {"ids": cm_val, "top_idx": idx_512[n_tr_512 + 32 : n_tr_512 + 48], "top_lp": lp_512[n_tr_512 + 32 : n_tr_512 + 48]},
        "longctx": {"ids": lc_val, "top_idx": idx_lc[8:16], "top_lp": lp_lc[8:16]},
        "chat": {
            "ids": chat_va_ids, "mask": chat_va_mask, "lens": chat_va_lens,
            "close_pos": chat_va_close, "end_pos": chat_va_end,
            "top_idx": idx_cva, "top_lp": lp_cva,
        },
    }
    torch.save(val_payload, val_path)

    train_payload = {
        "meta": {"model": str(gguf_path), "topk": topk, "think_close_id": tok.think_close_id, "eos_id": tok.eos_token_id},
        "fineweb": {"ids": fw_s2_train, "h_pre_lm": h_512[0:n_fw_tr], "top_idx": idx_512[0:n_fw_tr], "top_lp": lp_512[0:n_fw_tr]},
        "code_math": {"ids": cm_s2_train, "h_pre_lm": h_512[n_fw_tr:n_tr_512], "top_idx": idx_512[n_fw_tr:n_tr_512], "top_lp": lp_512[n_fw_tr:n_tr_512]},
        "longctx": {"ids": lc_s2_train, "h_pre_lm": h_lc[0:8], "top_idx": idx_lc[0:8], "top_lp": lp_lc[0:8]},
        "chat": {
            "ids": chat_tr_ids, "mask": chat_tr_mask, "lens": chat_tr_lens,
            "close_pos": chat_tr_close, "end_pos": chat_tr_end,
            "h_pre_lm": h_ctr, "top_idx": idx_ctr, "top_lp": lp_ctr,
        },
    }
    if t16_512 is not None:
        train_payload["fineweb"]["tail16"] = t16_512[0:n_fw_tr]
        train_payload["code_math"]["tail16"] = t16_512[n_fw_tr:n_tr_512]
    if t16_ctr is not None:
        train_payload["chat"]["tail16"] = t16_ctr
    torch.save(train_payload, train_path)
    print(f"[Teacher] ALL NemoChonk F07 FP32 caches + F03 640x512 calib ready in {(time.time()-t_start)/60:.2f} min!")
    return {"calib": calib_path, "val": val_path, "train": train_path}


if __name__ == "__main__":
    build_all_teacher_caches()
