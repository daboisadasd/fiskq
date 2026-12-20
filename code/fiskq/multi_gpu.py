"""
Experimental Same-Machine Multi-GPU Support for FiskQ
=====================================================

Provides clean, thread-safe primitives for:
  1. Stage 1 data/projection/expert parallelism across 2+ local CUDA GPUs
     (pre-compiling per-device NVRTC CUBINs sequentially on the main thread to avoid
     libnvrtc thread-safety races, then dispatching work concurrently with strict
     per-device CUDA context binding and stream synchronization).
  2. Stage 2 VRAM-weighted layer-split pipeline parallelism across 2+ local CUDA GPUs
     (accounting for the LM head & logits on the final GPU, doubling effective VRAM
     without requiring NVLink or distributed process groups).

NOTE: Verified via single-GPU multi-shard emulation tests (`code/tests/test_v11_upgrades.py`).
The author does not currently have a physical multi-GPU rig to test end-to-end;
treat `--multi-gpu` / `--devices` as experimental and please report any edge cases!
"""
from __future__ import annotations

import concurrent.futures
from typing import Any, Callable, Sequence

import torch


def resolve_devices(
    devices: Sequence[int] | None = None,
    multi_gpu: bool = False,
    *,
    allow_duplicate_for_test: bool = False,
) -> list[torch.device]:
    """Resolve CLI `--devices` / `--multi-gpu` flags into explicit `cuda:<idx>` devices."""
    if not torch.cuda.is_available():
        raise RuntimeError("FiskQ quantization requires at least one CUDA GPU.")
    n_avail = torch.cuda.device_count()
    if devices is not None and len(devices) > 0:
        out: list[torch.device] = []
        seen: set[int] = set()
        for raw_idx in devices:
            idx = int(raw_idx)
            if idx < 0 or idx >= n_avail:
                raise ValueError(f"Requested CUDA device {idx}, but only {n_avail} device(s) visible (0..{n_avail - 1}).")
            if not allow_duplicate_for_test and idx in seen:
                continue
            seen.add(idx)
            out.append(torch.device(f"cuda:{idx}"))
        return out or [torch.device("cuda:0")]

    if multi_gpu:
        if n_avail < 2:
            print(f"[Multi-GPU] --multi-gpu requested, but only {n_avail} CUDA GPU visible -> running on cuda:0.", flush=True)
            return [torch.device("cuda:0")]
        return [torch.device(f"cuda:{i}") for i in range(n_avail)]

    return [torch.device("cuda:0")]


def announce_multi_gpu(devices: Sequence[torch.device]) -> None:
    """Print an honest experimental notice whenever 2+ GPUs are active."""
    if len(devices) <= 1:
        return
    desc = []
    for d in devices:
        idx = d.index if d.index is not None else 0
        cap = torch.cuda.get_device_capability(idx)
        vram = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        desc.append(f"cuda:{idx}={torch.cuda.get_device_name(idx)} (sm_{cap[0]}{cap[1]}, {vram:.1f} GiB)")
    print(
        f"[Multi-GPU] EXPERIMENTAL same-machine {len(devices)}-GPU mode active: "
        + " | ".join(desc),
        flush=True,
    )
    print(
        "[Multi-GPU] Note: Multi-GPU paths are verified via single-GPU emulation only "
        "(author lacks a physical multi-GPU machine for end-to-end verification). "
        "Please report any issues or results!",
        flush=True,
    )


def split_layer_devices(
    n_layers: int,
    devices: Sequence[torch.device],
    *,
    head_vram_reserve_frac: float = 0.25,
) -> list[torch.device]:
    """Partition `n_layers` contiguously across `devices` weighted by each GPU's VRAM.
    Reserves `head_vram_reserve_frac` of the final GPU's capacity for `output_norm`,
    the LM head (`output.weight`), and full-vocabulary logits."""
    devs = list(devices)
    assert n_layers > 0 and len(devs) >= 1
    if len(devs) == 1:
        return [devs[0]] * n_layers

    weights = []
    for i, d in enumerate(devs):
        idx = d.index if d.index is not None else 0
        mem = float(torch.cuda.get_device_properties(idx).total_memory)
        if i == len(devs) - 1:
            mem *= max(0.25, 1.0 - float(head_vram_reserve_frac))
        weights.append(mem)

    tot_w = sum(weights)
    # Allocate integer layer counts summing to n_layers (at least 1 per GPU if n_layers >= len(devs))
    raw_counts = [n_layers * (w / tot_w) for w in weights]
    counts = [max(1, int(c)) if n_layers >= len(devs) else int(round(c)) for c in raw_counts]
    while sum(counts) > n_layers:
        # Trim from the GPU with the largest surplus over its ideal float quota
        j = max(
            (i for i in range(len(counts)) if counts[i] > (1 if n_layers >= len(devs) else 0)),
            key=lambda i: counts[i] - raw_counts[i],
        )
        counts[j] -= 1
    while sum(counts) < n_layers:
        j = max(range(len(counts)), key=lambda i: raw_counts[i] - counts[i])
        counts[j] += 1

    mapping: list[torch.device] = []
    for d, cnt in zip(devs, counts):
        mapping.extend([d] * cnt)
    assert len(mapping) == n_layers
    return mapping


def move_tensor(x: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Autograd-safe cross-device move (no-op when already on target device)."""
    return x if x.device == dev else x.to(device=dev)


@torch.no_grad()
def clip_grad_norm_multi_device(params: Sequence[torch.nn.Parameter], max_norm: float) -> float:
    """Device-safe global L2 gradient clipping identical to `torch.nn.utils.clip_grad_norm_`,
    without failing when parameters live on multiple CUDA devices."""
    import math
    total_sq = 0.0
    grads = []
    for p in params:
        if p.grad is not None:
            g = p.grad
            grads.append(g)
            total_sq += float(g.detach().float().pow(2).sum().item())
    total_norm = math.sqrt(total_sq)
    if total_norm > float(max_norm) and total_norm > 0.0:
        scale = float(max_norm) / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total_norm


class EnginePool:
    """Pre-initializes one `SM120Qwen4FormatEngine` (and optional `NVRTCNVFP4Engine`) per GPU
    sequentially on the main thread so concurrent worker threads NEVER race inside libnvrtc."""

    def __init__(
        self,
        devices: Sequence[torch.device],
        *,
        correction_passes: int = 3,
        need_nvfp4: bool = False,
    ):
        from fiskq import runtime as rt
        rt.add_engine_to_syspath()
        import sm120_gguf_qwen4_formats as q4f

        self.devices = list(devices)
        self._fmt_engines: dict[int, Any] = {}
        self._nv4_engines: dict[int, Any] = {}

        nv4_mod = None
        if need_nvfp4:
            from fiskq.engine import nvrtc_nvfp4 as nv4_mod

        for d in self.devices:
            idx = d.index if d.index is not None else 0
            if idx not in self._fmt_engines:
                with torch.cuda.device(idx):
                    eng = q4f.SM120Qwen4FormatEngine(torch.device(f"cuda:{idx}"))
                    eng.correction_passes = correction_passes
                    self._fmt_engines[idx] = eng
            if nv4_mod is not None and idx not in self._nv4_engines:
                with torch.cuda.device(idx):
                    self._nv4_engines[idx] = nv4_mod.NVRTCNVFP4Engine.get(torch.device(f"cuda:{idx}"))

    def fmt_engine(self, dev: torch.device) -> Any:
        idx = dev.index if dev.index is not None else 0
        return self._fmt_engines[idx]

    def nv4_engine(self, dev: torch.device) -> Any:
        idx = dev.index if dev.index is not None else 0
        return self._nv4_engines[idx]


def parallel_device_map(
    devices: Sequence[torch.device],
    worker_fn: Callable[[torch.device, Any], Any],
    items: Sequence[Any],
) -> list[Any]:
    """Run `worker_fn(dev, item)` across `devices` with one worker thread per device.
    Guarantees deterministic result order, per-thread `torch.cuda.set_device`, stream
    synchronization before returning, and clean exception propagation."""
    devs = list(devices)
    n_items = len(items)
    if n_items == 0:
        return []
    if len(devs) == 1 or n_items == 1:
        d0 = devs[0]
        with torch.cuda.device(d0):
            res = [worker_fn(d0, it) for it in items]
            torch.cuda.synchronize(d0)
            return res

    # Partition items evenly across devices while preserving exact indices
    n_workers = min(len(devs), n_items)
    buckets: list[list[tuple[int, Any]]] = [[] for _ in range(n_workers)]
    for pos, it in enumerate(items):
        buckets[pos % n_workers].append((pos, it))

    results: list[Any] = [None] * n_items

    def _run_bucket(dev: torch.device, bucket: list[tuple[int, Any]]) -> list[tuple[int, Any]]:
        torch.cuda.set_device(dev)
        out_local = []
        with torch.cuda.device(dev):
            for pos, it in bucket:
                out_local.append((pos, worker_fn(dev, it)))
            torch.cuda.synchronize(dev)
        return out_local

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_bucket, devs[w], buckets[w]) for w in range(n_workers)]
        for fut in futs:
            for pos, val in fut.result():
                results[pos] = val

    return results


def shard_range(total: int, n_shards: int) -> list[tuple[int, int]]:
    """Split `range(0, total)` into `n_shards` contiguous non-empty slices `(start, end)`."""
    if total <= 0:
        return []
    k = max(1, min(int(n_shards), int(total)))
    base, rem = divmod(total, k)
    out = []
    cur = 0
    for i in range(k):
        nxt = cur + base + (1 if i < rem else 0)
        out.append((cur, nxt))
        cur = nxt
    return out
