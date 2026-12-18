"""V8.5 supervised chat cache validation and forced-token top-k helper (Linux/Colab clean copy)."""
import argparse
import hashlib
import tempfile
import json
import os
import time
import uuid
import gc
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn
import torch.nn.functional as F

import qwen4_v85_closure as closure
import qwen4_v85_recovery as rec
import qwen4_v85_prefix as prefix

ROOT = Path(".")
SOURCES = ROOT / "teacher_top64_qwen4_gkd_chat_think_64x512.pt"
OUTPUT = ROOT / "teacher_top64_qwen4_v85_prefix.pt"
RESPONSES = ROOT / "qwen4_v85_responses.jsonl"
QWEN4_FORCED_KL_TOKEN_IDS = (closure.CLOSE, closure.END, closure.EOT)


def assistant_events(ids):
    return closure.events(ids)[:2]


def validate_cache(cache, kind):
    ids, ix, lp = (cache[k] for k in ("input_ids", "topk_idx", "topk_logp"))
    length = 512 if kind == "chat" else 4096
    if (ids.ndim != 2 or ids.size(1) != length or len(ids) < (17 if kind == "chat" else 1)
            or ix.shape != (*ids.shape, 64) or lp.shape != ix.shape):
        raise ValueError(f"Bad {kind} cache geometry")
    if ids.dtype not in (torch.int32, torch.int64) or ix.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer token IDs")
    if not torch.isfinite(lp).all() or (lp > 1e-5).any() or min(ids.min(), ix.min()) < 0 or max(ids.max(), ix.max()) >= 248320:
        raise ValueError("Invalid teacher values or token IDs")
    if (ix.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Duplicate top-k IDs")
    if not all((ix == v).any(-1).all() for v in QWEN4_FORCED_KL_TOKEN_IDS):
        raise ValueError("Missing forced termination candidates")


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_key(source_hash, kind, identity, student=None):
    description = dict(kind=kind, ids_source=source_hash, teacher=identity, student=student)
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def payload_hash(cache):
    digest = hashlib.sha256()
    for key in ("input_ids", "topk_idx", "topk_logp"):
        x = cache[key].contiguous()
        digest.update(str((tuple(x.shape), x.dtype)).encode())
        digest.update(memoryview(x.view(torch.uint8).numpy()))
    return digest.hexdigest()


def prepare_cache(source, dest, kind, identity, scorer, *, student=None, refresh=False, check=False):
    if source.resolve() == dest.resolve():
        raise ValueError("Cache destination must differ from source")
    source_hash = fingerprint(source)
    key = cache_key(source_hash, kind, identity, student)
    if dest.exists() and not refresh:
        prior = torch.load(dest, weights_only=True, map_location="cpu")
        if prior.get("cache_key") == key and prior.get("payload_sha256") == payload_hash(prior):
            validate_cache(prior, kind)
            return prior
    original = torch.load(source, weights_only=True, map_location="cpu")
    if check:
        raise ValueError(f"{kind} cache missing or stale for the supplied inputs")
    ids = torch.as_tensor(original["input_ids"], dtype=torch.int32).contiguous()
    ix, lp = scorer(ids)
    out = dict(input_ids=ids, topk_idx=ix, topk_logp=lp,
               forced_ids=list(QWEN4_FORCED_KL_TOKEN_IDS), origin="rescored retained IDs")
    validate_cache(out, kind)
    out.update(cache_key=key, source_sha256=source_hash, payload_sha256=payload_hash(out))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(out, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)
    return out


@torch.no_grad()
def topk_with_forced_tokens(
    lp: torch.Tensor,
    k: int = 64,
    forced_ids: tuple[int, ...] = QWEN4_FORCED_KL_TOKEN_IDS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Selects top-k log-probs while ensuring every token ID in `forced_ids` appears once outside tail."""
    orig_prefix = lp.shape[:-1]
    vocab = lp.shape[-1]
    lp_2d = lp.reshape(-1, vocab)
    vals, inds = torch.topk(lp_2d, k=k, dim=-1)
    valid_forced = [int(fid) for fid in dict.fromkeys(forced_ids) if 0 <= int(fid) < vocab][:k]
    if valid_forced:
        is_forced = torch.zeros_like(inds, dtype=torch.bool)
        for fid in valid_forced:
            is_forced |= (inds == fid)
        col_weights = torch.arange(1, k + 1, device=lp.device, dtype=torch.int64)
        for fid in valid_forced:
            missing = ~(inds == fid).any(dim=-1)
            if not bool(missing.any().item()):
                continue
            avail = (~is_forced[missing]).to(torch.int64) * col_weights
            pos = avail.argmax(dim=-1)
            row_idx = missing.nonzero(as_tuple=False).squeeze(-1)
            inds[row_idx, pos] = fid
            vals[row_idx, pos] = lp_2d[row_idx, fid]
            is_forced[row_idx, pos] = True
    return vals.view(*orig_prefix, k), inds.view(*orig_prefix, k)


def load_prompts(source):
    old = torch.load(source, weights_only=True, map_location="cpu")
    if tuple(old["input_ids"].shape) != (64, 512):
        raise ValueError("Expected the original 16 validation and 48 training prompts")
    prompts = closure.prefixes(old["input_ids"])
    if len(set(map(closure.digest, prompts))) != 64:
        raise ValueError("Duplicate prompts across the source pool")
    return prompts


def require_answers(records, model_dir):
    """Check actual answer payloads. A newline between close and EOS is not an answer."""
    import base64
    vocab = Path(model_dir) / "tiktoken.model"
    needed = set()
    spans = []
    for row in records:
        ids = row["generated_ids"]
        if ids and ids[-1] in closure.EOS and closure.CLOSE in ids:
            answer = ids[ids.index(closure.CLOSE) + 1 : -1]
            needed.update(answer)
            spans.append((row["source_id"], answer))
    table = {}
    if spans:
        with vocab.open("rb") as f:
            for line in f:
                payload, number = line.split()
                number = int(number)
                if number in needed:
                    table[number] = base64.b64decode(payload)
    for i, ids in spans:
        text = b"".join(table.get(t, b"") for t in ids).decode("utf-8", "replace")
        if not text.strip():
            raise ValueError(f"Source {i} has no answer text between closure and EOS")


def read_responses(path, prompts, model_dir):
    by_id = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            i = item["source_id"]
            if type(i) != int or not 0 <= i < len(prompts) or i in by_id:
                raise ValueError(f"Unexpected or duplicate source ID {i}")
            if item["prompt_sha256"] != closure.digest(prompts[i]):
                raise ValueError(f"Response belongs to another prompt at source {i}")
            if item.get("truncated_prompt"):
                raise ValueError(f"Prompt truncation at source {i}")
            by_id[i] = item
    if len(by_id) != len(prompts):
        raise ValueError(f"Need one continuation per source. Found {len(by_id)} of {len(prompts)}")
    records = [by_id[i] for i in range(len(prompts))]
    packed = closure.pack(prompts, [row["generated_ids"] for row in records])
    require_answers(records, model_dir)
    prefix.retain(packed, prompts, [row["generated_ids"] for row in records])
    packed["stop_types"] = [str(row.get("stop_type", "unknown")) for row in records]
    return packed


def publish(path, write):
    """Do not replace the original cache or a prior candidate."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with tmp.open("xb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.rename(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
