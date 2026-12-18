"""V8.5 assistant boundaries, window provenance and routing. CPU-only utilities."""
import hashlib
import torch

START, END, EOT, OPEN, CLOSE = 248045, 248046, 248044, 248068, 248069
ASSISTANT = (START, 74455, 198, OPEN)
EOS = (END, EOT)
SCHEMA = "qwen4-closure-85.1"
WIDTH = 512


def prefixes(ids):
    """Recover the original prompts up to and including assistant <think>."""
    result = []
    for row in ids.tolist():
        loc = [i for i in range(len(row)-3) if tuple(row[i:i+4]) == ASSISTANT]
        if len(loc) != 1:
            raise ValueError("Need one unambiguous Qwen4 assistant opening per source row")
        result.append(row[:loc[0]+4])
    return result


def digest(ids):
    return hashlib.sha256(torch.tensor(ids, dtype=torch.int64).numpy().tobytes()).hexdigest()


def events(ids):
    """Legacy cache fallback. Only count events inside an assistant turn."""
    close, end, inside = (torch.zeros_like(ids, dtype=torch.bool) for _ in range(3))
    for r, row in enumerate(ids.tolist()):
        state = 0
        for pos, tok in enumerate(row):
            if tok == START:
                state = 0
            elif pos >= 3 and tuple(row[pos-3:pos+1]) == ASSISTANT:
                state = 1
            elif tok == CLOSE and state == 1:
                close[r, pos-1] = True
                state = 2
            elif tok in EOS:
                if state == 2 and pos > 0:
                    end[r, pos-1] = True
                state = 0
            inside[r, pos] = state == 1
    return close, end, inside


def _windows(total, c, e):
    """Predictor ranges [lo,hi). Split overlapping answer targets between views."""
    limit = max(0, total-WIDTH)
    focus = max(0, min(c-332, limit)) if c is not None else 0
    if e is None:
        return [(focus,0,total)]
    if not limit or e-c <= WIDTH-65:
        return [(limit,0,total)]
    # Keep at least the true closure predictor in the first view. Splitting
    # ownership in the middle avoids giving all the second view's weight to
    # just one tail token when the two windows overlap almost completely.
    cut = max(c, (focus+WIDTH-1+limit)//2)
    return [(focus,0,cut),(limit,cut,total)]


def pack(prompts, responses, validation_sources=16):
    """One rollout per prompt. Never concatenate examples to fill a short row."""
    if len(prompts) != len(responses) or not 0 < validation_sources < len(prompts):
        raise ValueError("Expected independent validation and training sources")
    hashes = [digest(p) for p in prompts]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate source prompts, refusing to mix partitions")
    windows, records = [], []
    for src, (prompt, response) in enumerate(zip(prompts, responses)):
        if tuple(prompt[-4:]) != ASSISTANT or not response:
            raise ValueError(f"Invalid assistant prefix or empty generation at source {src}")
        if any(type(t) != int or not 0 <= t < 248320 for t in response):
            raise ValueError("Invalid generated token IDs")
        if any(t in (OPEN, START) for t in response) or response.count(CLOSE) > 1:
            raise ValueError(f"Ambiguous assistant turn at source {src}")
        if any(t in EOS for t in response[:-1]):
            raise ValueError(f"Unexpected tokens after assistant stop at source {src}")
        full = prompt + response
        split = len(prompt)
        c = full.index(CLOSE, split) if CLOSE in response else None
        # An empty answer is never a completed example.
        e = len(full)-1 if response[-1] in EOS and c is not None and len(full)-1 > c+1 else None
        if e is None and c is not None and response[-1] in EOS:
            raise ValueError(f"Empty final answer at source {src}")
        if c is None and response[-1] in EOS:
            raise ValueError(f"Assistant stopped before closing reasoning at source {src}")
        records.append((len(full), split, c, e))
        for start,lo,hi in _windows(len(full),c,e):
            tokens = full[start:start+WIDTH]
            n = len(tokens)
            row = torch.full((WIDTH,), EOT, dtype=torch.int32)
            row[:n] = torch.tensor(tokens, dtype=torch.int32)
            # These masks refer to the logits immediately before each target.
            p = torch.arange(WIDTH) + start
            valid = (p >= max(split-1,lo)) & (p < min(start+n-1,hi))
            closing = valid & (p == (c-1 if c is not None else -1))
            ended = valid & (p == (e-1 if e is not None else -1))
            interior = valid & (p < (c if c is not None else len(full)))
            if not valid.any():
                raise ValueError("Window contains no assistant target")
            windows.append((src,start,n,row,closing,ended,interior,valid))
    src, start, n, row, close, end, inside, valid = zip(*windows)
    return dict(schema=SCHEMA, input_ids=torch.stack(row), source_ids=torch.tensor(src),
                prompt_hashes=hashes, records=records, starts=torch.tensor(start),
                lengths=torch.tensor(n), val_sources=validation_sources,
                val_rows=sum(i < validation_sources for i in src),
                close_mask=torch.stack(close), end_mask=torch.stack(end),
                inside_mask=torch.stack(inside), valid_mask=torch.stack(valid))


def split(cache):
    return int(cache.get("val_rows",16))


def masks(cache):
    if cache.get("schema") == SCHEMA:
        return cache["close_mask"], cache["end_mask"], cache["inside_mask"]
    return events(cache["input_ids"])


def report(cache):
    close, end, _ = masks(cache)
    ids = cache.get("source_ids",torch.arange(len(close)))
    results = {}
    for name, part in (("validation", slice(None,split(cache))), ("training",slice(split(cache),None))):
        ci = set(ids[part][close[part].any(1)].tolist())
        ei = set(ids[part][end[part].any(1)].tolist())
        results[name] = dict(sources=len(set(ids[part].tolist())), rows=len(close[part]),
                             closes=len(ci), ends=len(ei), complete=len(ci & ei))
    return results


def validate(cache, *, require_pairs=True):
    ids = cache["input_ids"]
    if ids.ndim != 2 or ids.shape[1] != WIDTH or not 0 < split(cache) < len(ids):
        raise ValueError("Invalid chat geometry or split")
    if ids.dtype not in (torch.int32,torch.int64) or ids.min() < 0 or ids.max() >= 248320:
        raise ValueError("Invalid chat token IDs")
    if "schema" in cache and cache["schema"] != SCHEMA:
        raise ValueError("Unknown V8.5 chat schema")
    if cache.get("schema") == SCHEMA:
        src, lengths, starts = [cache[k] for k in ("source_ids","lengths","starts")]
        hashes, records = cache["prompt_hashes"], cache["records"]
        if (len(set(hashes)) != len(hashes) or len(records) != len(hashes)
                or any(t.shape != (len(ids),) for t in (src,lengths,starts))
                or set(src.tolist()) != set(range(len(hashes)))
                or not (src[:split(cache)] < cache["val_sources"]).all()
                or not (src[split(cache):] >= cache["val_sources"]).all()):
            raise ValueError("Missing or overlapping prompt partitions")
        close,end,inside = masks(cache)
        valid = cache["valid_mask"]
        for m in (close,end,inside,valid):
            if m.dtype != torch.bool or m.shape != ids.shape:
                raise ValueError("Invalid event mask")
        expected_windows = {(i,s):(lo,hi) for i,(total,_,c,e) in enumerate(records)
                            for s,lo,hi in _windows(total,c,e)}
        for r, source in enumerate(src.tolist()):
            total, first, c, e = records[source]
            start, length = int(starts[r]), int(lengths[r])
            if not (0 <= start < total and 2 <= length == min(WIDTH,total-start)):
                raise ValueError("Bad window bounds")
            p = torch.arange(WIDTH)+start
            if (source,start) not in expected_windows:
                raise ValueError("Repeated or unexpected window")
            lo,hi = expected_windows.pop((source,start))
            wanted = (p >= max(first-1,lo)) & (p < min(start+length-1,hi))
            if not wanted.any() or not torch.equal(wanted,valid[r]) or (ids[r,length:] != EOT).any():
                raise ValueError("Overlapping, empty or padded training targets")
            if not torch.equal(inside[r],wanted & (p < (c if c is not None else total))):
                raise ValueError("Bad reasoning mask")
            for mask, pos, tokens in ((close,c,(CLOSE,)),(end,e,EOS)):
                expected = wanted & (p == (pos-1 if pos is not None else -1))
                if not torch.equal(mask[r],expected):
                    raise ValueError("Incorrect transition predictor")
                if expected.any() and int(ids[r,pos-start]) not in tokens:
                    raise ValueError("Event marker does not match raw tokens")
        if expected_windows:
            raise ValueError("Missing answer or closure window")
        for i, (_, first, c, e) in enumerate(records):
            if c is not None and c < first or e is not None and (c is None or e <= c+1):
                raise ValueError("Invalid assistant event order")
            if int(close[src==i].sum()) != int(c is not None) or int(end[src==i].sum()) != int(e is not None):
                raise ValueError("Dropped or duplicated transition")
    stats = report(cache)
    if require_pairs and any(x["complete"] == 0 for x in stats.values()):
        raise ValueError(f"Need genuine closure and answer EOS in both splits, found {stats}")
    return stats


def profile(cache, observed_only=False):
    """Training-only. Preserve proxies on rows without an observed close."""
    close, _, inside = masks(cache)
    part = slice(split(cache),None)
    real = close[part]
    score = real.float()
    if not observed_only:
        ix, lp = cache["topk_idx"][part], cache["topk_logp"][part]
        p = torch.where(ix==CLOSE,lp.float().exp(),0.).sum(-1)
        peak, col = p.masked_fill(~inside[part],0.).max(1)
        eligible = (~real.any(1)) & (peak>=1e-4)
        rows = eligible.nonzero().flatten()
        # A proxy can contribute at most a quarter of a real transition.
        score[rows,col[rows]] = .25*(peak[rows]/.01).sqrt().clamp(max=1.)
    return score


def priority_experts(route_ids, score):
    """Protect frequent observed routes independently of the proxy population."""
    routes = route_ids.reshape(-1,route_ids.size(-1)).long().cpu()
    w = score.flatten().float().cpu()
    if len(routes) != len(w):
        raise ValueError("Router positions and closure scores disagree")
    hit = w > 0
    if not hit.any():
        return []
    routes,w = routes[hit],w[hit]
    freq = torch.bincount(routes.flatten(),weights=w[:,None].expand_as(routes).reshape(-1))
    selected = freq >= .25*w.sum()
    real = routes[w == 1.]
    if len(real):
        # Union with a real-only frequency test. One hit is sufficient at
        # 1..4 real events, even if the proxy weight grows arbitrarily large.
        real_count = torch.bincount(real.flatten(), minlength=len(freq))
        selected |= (4*real_count >= len(real))
    return selected.nonzero().flatten().tolist()

def load_chat(path, *, legacy=False, require_pairs=True):
    import qwen4_v7_data_builder as v7
    cache = torch.load(path, map_location="cpu", weights_only=True)
    v7.validate_cache(cache, "chat")
    if cache.get("schema") != SCHEMA and not legacy:
        raise ValueError("V8.5 needs the chat cache with source and mask metadata. "
                         "Use --allow-legacy-chat only for a baseline comparison.")
    coverage = validate(cache, require_pairs=require_pairs)
    print("[V8.5] Assistant boundaries", coverage, flush=True)
    return cache

