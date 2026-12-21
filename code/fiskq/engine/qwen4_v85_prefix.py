"""Shared causal chat views. A window selects targets, never the initial state."""
import hashlib
import torch
import qwen4_v85_closure as closure

SCHEME = "qwen4-causal-prefix-v1"
WIDTH = closure.WIDTH


def retain(cache, prompts, responses):
    cache["turn_ids"] = [torch.tensor(p + r, dtype=torch.int32)
                         for p, r in zip(prompts, responses, strict=True)]
    validate(cache, scored=False)


def digest(cache):
    h = hashlib.sha256(SCHEME.encode())
    for t in [*cache["turn_ids"], cache["input_ids"], cache["starts"], cache["source_ids"],
              cache["topk_idx"], cache["topk_logp"], cache["tail16"]]:
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(memoryview(t.contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


def validate(cache, scored=True):
    if "turn_ids" not in cache:
        raise ValueError("Reset-window chat cache. Rescore the retained turns with the prefix builder.")
    if scored and cache.get("scoring") != SCHEME:
        raise ValueError("Missing causal teacher provenance")
    turns = cache["turn_ids"]
    if len(turns) != len(cache["records"]):
        raise ValueError("Missing chat source")
    prompts, responses = [], []
    for ids, (total, first, _, _) in zip(turns, cache["records"]):
        if (ids.ndim != 1 or ids.dtype != torch.int32 or len(ids) != total
                or not 4 <= first < total or ids.min() < 0 or ids.max() >= 248320):
            raise ValueError("Bad retained turn")
        prompts.append(ids[:first].tolist())
        responses.append(ids[first:].tolist())
    expected = closure.pack(prompts, responses, cache["val_sources"])
    for key, value in expected.items():
        if key not in cache or (not torch.equal(cache[key], value) if torch.is_tensor(value)
                                else cache[key] != value):
            raise ValueError(f"Retained turns disagree with {key}")
    if scored and cache.get("causal_sha256") != digest(cache):
        raise ValueError("Causal cache payload changed")


def boundary_report(cache):
    """Summarize the actual next-token support without inventing a target."""
    report = {}
    for name, mask in zip(("close", "end"), closure.masks(cache)[:2]):
        r, col = mask.nonzero(as_tuple=True)
        if not len(r):
            continue
        target = cache["input_ids"][r, col+1]
        idx = cache["topk_idx"][r, col]
        lp = cache["topk_logp"][r, col].float()
        hit = idx == target[:, None]
        if not hit.sum(1).eq(1).all():
            raise ValueError("Missing forced boundary probability")
        prob = lp[hit].exp()
        report[name] = dict(n=len(r), median=float(prob.quantile(.5)),
                            top1=int((lp[hit] == lp.max(1).values).sum()))
    return report


def limit(cache, row):
    # Align to kernel tiles with right padding only. No left crop, including for long turns.
    end = int(cache["starts"][row]) + WIDTH
    return (end + 255) // 256 * 256


def inputs(cache, rows):
    sizes = {}
    for row in rows:
        src = int(cache["source_ids"][row])
        sizes[src] = max(sizes.get(src, 0), limit(cache, row))
    result = {}
    for src, n in sizes.items():
        t = cache["turn_ids"][src][:n].long()
        result[src] = torch.nn.functional.pad(t, (0, n-len(t)), value=closure.EOT)[None]
    return result


class Corpus:
    """Compact immutable embeddings and independent n-gram lookups for each turn."""
    def __init__(self, cache, ids, table, gathered, streams):
        self.cache, self.streams = cache, streams
        self.x = {s: table[t] for s, t in ids.items()}
        self.ple = dict(zip(ids, gathered, strict=True))
        for s, t in ids.items():
            if t.shape != self.ple[s].shape[:2]:
                raise ValueError("PLE length mismatch")

    def batch(self, rows, device=None):
        return Batch(self, rows, device=device)


class Batch:
    def __init__(self, corpus, rows, device=None):
        self.corpus = corpus
        c = corpus.cache
        self.views = []
        self.sizes = {}
        for r in rows:
            src, start = int(c["source_ids"][r]), int(c["starts"][r])
            self.views.append((src, start))
            self.sizes[src] = max(self.sizes.get(src, 0), limit(c, r))
        # Part 1 #6: Keep Causal Chat state GPU-resident when safe VRAM headroom exists;
        # automatically fall back to CPU for oversized turns!
        self._gpu_dev = None
        avail_b = 0
        margin_b = int(3.0 * 2**30)
        if device is not None and torch.device(device).type == "cuda":
            self._gpu_dev = torch.device(device)
            free_b, _ = torch.cuda.mem_get_info(self._gpu_dev)
            slack_b = torch.cuda.memory_reserved(self._gpu_dev) - torch.cuda.memory_allocated(self._gpu_dev)
            avail_b = max(0, free_b + slack_b - margin_b)
        self.x = {}
        used_b = 0
        for s, n in self.sizes.items():
            x_cpu = corpus.x[s][:, :n].repeat(1, 1, corpus.streams)
            sz_b = x_cpu.numel() * x_cpu.element_size()
            if self._gpu_dev is not None and (used_b + sz_b) <= avail_b:
                try:
                    self.x[s] = x_cpu.to(self._gpu_dev)
                    used_b += sz_b
                    continue
                except torch.cuda.OutOfMemoryError:
                    avail_b = used_b
            self.x[s] = x_cpu
        self.grad = {}

    def gather(self, states=None, device=None):
        states = self.x if states is None else states
        if device is not None:
            target_dev = torch.device(device)
            return torch.stack([states[s][0, start:start+WIDTH].to(target_dev) for s, start in self.views])
        first_dev = next(iter(states.values())).device
        return torch.stack([
            states[s][0, start:start+WIDTH] if states[s].device == first_dev
            else states[s][0, start:start+WIDTH].to(first_dev)
            for s, start in self.views
        ])

    def seed(self, grad):
        # The adjoint of gather must ADD when views of one source overlap.
        # Part 1 #6: Keep backward FP32 gradients GPU-resident when safe VRAM headroom exists!
        avail_b = 0
        margin_b = int(3.0 * 2**30)
        if self._gpu_dev is not None:
            free_b, _ = torch.cuda.mem_get_info(self._gpu_dev)
            slack_b = torch.cuda.memory_reserved(self._gpu_dev) - torch.cuda.memory_allocated(self._gpu_dev)
            avail_b = max(0, free_b + slack_b - margin_b)
        self.grad = {}
        used_b = 0
        elem_b = torch.empty((), dtype=grad.dtype).element_size()
        for s, x in self.x.items():
            sz_b = x.numel() * elem_b
            if self._gpu_dev is not None and (used_b + sz_b) <= avail_b:
                try:
                    self.grad[s] = torch.zeros(x.shape, device=self._gpu_dev, dtype=grad.dtype)
                    used_b += sz_b
                    continue
                except torch.cuda.OutOfMemoryError:
                    avail_b = used_b
            self.grad[s] = torch.zeros(x.shape, device="cpu", dtype=grad.dtype)
        for (s, start), g in zip(self.views, grad, strict=True):
            dst = self.grad[s]
            dst[0, start:start+WIDTH].add_(g if g.device == dst.device else g.to(dst.device))

    def slices(self, storage):
        offset = 0
        for s, n in self.sizes.items():
            yield s, storage[offset:offset+n].unsqueeze(0)
            offset += n

    def apply(self, blk, x, src, ple, masks, device):
        saved = ple.ple_emb_cpu, ple.active_slice
        try:
            n = self.sizes[src]
            ple.ple_emb_cpu, ple.active_slice = self.corpus.ple[src][:, :n], (0, 1)
            pe, mq, ml = masks(n)
            dummy = torch.zeros((1, n), dtype=torch.long, device=device)
            return blk(x, position_embeddings=pe, attention_mask=mq, conv_mask=ml,
                       cache=None, ple_input_ids=dummy)
        finally:
            ple.ple_emb_cpu, ple.active_slice = saved

    @torch.no_grad()
    def advance(self, blk, ple, masks, device, storage=None):
        if storage is not None:
            for s, buf in self.slices(storage):
                buf.copy_(self.x[s])
        for s, x in self.x.items():
            xin = x if x.device == device else x.to(device)
            out = self.apply(blk, xin, s, ple, masks, device)
            x.copy_(out if x.device == device else out.cpu())

    def routes(self, captured):
        states = {}
        for (s, n), ids in zip(self.sizes.items(), captured, strict=True):
            states[s] = ids.reshape(1, n, ids.size(-1))
        return self.gather(states)


def training_plan(cache, count, batches, seed=8502, start_row=None):
    """Group long views with short ones. Never drop a partial epoch.

    For an odd number of rows, bridge epochs with two distinct short rows.
    Every complete epoch is a permutation, even when a batch straddles it.
    """
    if not count or not batches:
        return [], 0
    offset = closure.split(cache) if start_row is None else int(start_row)
    lengths = [limit(cache, r) for r in range(offset, len(cache["input_ids"]))]
    n = len(lengths)
    if not 0 < count <= n:
        raise ValueError("Insufficient chat rows for the batch")
    rng = torch.Generator().manual_seed(seed)
    stream = []
    while len(stream) < batches * count:
        order = torch.randperm(n, generator=rng).tolist()
        carried = len(stream) % count
        if count == 2:
            order.sort(key=lengths.__getitem__)
            if carried:
                bridge = order[0] if order[0] != stream[-1] else order[1]
                order.remove(bridge)
                stream.append(bridge)
            last = order.pop(0) if len(order) % 2 else None
            for j in torch.randperm(len(order)//2, generator=rng).tolist():
                stream.extend((order[j], order[-1-j]))
            if last is not None:
                stream.append(last)
        else:
            if carried:
                prev = set(stream[-carried:])
                order.sort(key=prev.__contains__)
            stream.extend(order)
    plan = torch.tensor(stream[:batches*count]).view(batches, count)
    cap = max(sum(lengths[i] for i in pair) for pair in plan.tolist())
    return list(plan), cap


def storage_plan(local, count, cap, layers, width):
    # Ordinary and chat states occupy disjoint slices of the same short-step
    # bank. Existing long steps also reuse that bank on the fast path.
    if not cap:
        return local
    rows = local - count + (cap + WIDTH - 1) // WIDTH
    size = 2 * rows * WIDTH * width * layers
    print(f"[Causal chat] short-step bank {size / 2**30:.2f} GiB, "
          f"{cap} prefix tokens maximum", flush=True)
    import psutil
    if psutil.virtual_memory().available < size + 2 * 2**30:
        raise MemoryError("Insufficient host RAM for intact chat prefixes. Reduce --gkd-per-batch.")
    return rows


def local_order(tags, local):
    """Keep ragged chat on the host with the corpus. Preserve shuffled ordinary order."""
    chat = (tags >= 0).nonzero().flatten()
    ordinary = (tags < 0).nonzero().flatten()
    cut = local - len(chat)
    if not 0 < cut <= len(ordinary):
        raise ValueError("Need at least one ordinary sequence locally alongside all chat rows")
    return torch.cat((ordinary[:cut], chat, ordinary[cut:])), tags[chat]
