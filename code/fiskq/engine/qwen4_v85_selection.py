"""Stage 2 development selection. No blind scores enter these functions."""
import atexit
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import torch


def safe(values, limits):
    return len(values) == len(limits) and all(
        math.isfinite(v) and 0 <= v <= lim and math.isfinite(lim)
        for v, lim in zip(values, limits))


def rank(values, baseline):
    if not safe(values, baseline):
        return (math.inf, math.inf)
    ratios = [v / max(base, 1e-12) for v, base in zip(values, baseline)]
    return max(ratios), sum(ratios) / len(ratios)


class Champions:
    """One durable CPU snapshot per distinct winning state, in a new run directory."""
    def __init__(self, output, baseline):
        self.baseline = tuple(baseline)
        if len(baseline) not in (1, 2) or not safe(baseline, baseline) or min(baseline) <= 0:
            raise ValueError("Bad development KL baseline")
        out = Path(output).resolve()
        # Prefer RAM disk (/dev/shm) when >= 16 GiB free so multi-GB snapshots never stall on throttled cloud disks!
        snap_parent = out.parent
        shm = Path("/dev/shm")
        if shm.is_dir():
            try:
                if shutil.disk_usage(shm).free >= 16 * (1024 ** 3):
                    snap_parent = shm
            except OSError:
                pass
        self.root = Path(tempfile.mkdtemp(dir=snap_parent, prefix=out.stem + "-selection-"))
        if snap_parent == shm:
            atexit.register(shutil.rmtree, self.root, True)
        self.roles, self.history = {}, {}
        print(f"[Selection] pre-head snapshots in {self.root}", flush=True)

    def consider(self, name, values, snapshot):
        if not name.isalnum() or name in self.history:
            raise ValueError("Expected a unique checkpoint label")
        values = tuple(float(v) for v in values)
        if not safe(values, self.baseline):
            print(f"[Selection] rejected {name} {values}", flush=True)
            return False
        roles = dict(self.roles)
        for i, key in enumerate(("fineweb", "chat")[:len(values)]):
            if key not in roles or values[i] < self.history[roles[key]][i]:
                roles[key] = name
        if ("selected" not in roles or
                rank(values, self.baseline) < rank(self.history[roles["selected"]], self.baseline)):
            roles["selected"] = name
        self.history[name] = values
        if name in roles.values():
            tmp = self.root / (name + ".tmp")
            torch.save(snapshot(), tmp)
            os.replace(tmp, self.root / (name + ".pt"))
        meta = self.root / "selection.json"
        tmp = meta.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(baseline=self.baseline, roles=roles,
                                       scores=self.history), indent=2, allow_nan=False), encoding="utf8")
        os.replace(tmp, meta)
        for label in set(self.roles.values()) - set(roles.values()):
            (self.root / (label + ".pt")).unlink()
        self.roles = roles
        return roles["selected"] == name

    def chosen(self):
        return self.history[self.roles["selected"]]

    def load(self):
        print(f"[Selection] {self.roles}, chosen metrics {self.chosen()}", flush=True)
        return torch.load(self.root / (self.roles["selected"] + ".pt"),
                          weights_only=True, map_location="cpu", mmap=True)


def polish_rows(cache, count, start_row=None):
    """Relative to the training split. Prefer different prompts and balance events."""
    import qwen4_v85_closure as closure
    val = closure.split(cache) if start_row is None else int(start_row)
    close, end = [m[val:].any(1).tolist() for m in closure.masks(cache)[:2]]
    sources = cache.get("source_ids", torch.arange(len(cache["input_ids"])))[val:].tolist()
    chosen, seen = [], set()
    # Take scarce end events first, then close-only sources. Dual events
    # satisfy both tallies. Fall back to ordinary chat only after real events.
    nc = ne = 0
    while len(chosen) < min(count, len(sources)):
        def priority(i):
            want = end[i] if ne <= nc else close[i]
            return (sources[i] not in seen, want, close[i] or end[i], end[i] and close[i], -i)
        row = max((i for i in range(len(sources)) if i not in chosen), key=priority)
        chosen.append(row)
        seen.add(sources[row])
        nc += int(close[row])
        ne += int(end[row])
    return torch.tensor(chosen, dtype=torch.long)

def head_metrics(loss, exposure, weights, split, events):
    """Score the candidate on separate domains, tails and observed transitions."""
    if loss.shape != exposure.shape or loss.ndim != 2:
        raise ValueError("Mismatched validation exposure")
    totals = loss.double() * exposure.double()
    weighted = totals
    groups = [slice(None)]
    if weights is not None:
        if not split or split >= len(loss) or len(weights) != len(loss):
            raise ValueError("Need separate nonempty head validation domains")
        weighted = totals * torch.tensor(weights, dtype=torch.float64)[:, None]
        groups = [slice(None, split), slice(split, None)]
    checks = []
    for group in groups:
        valid = loss[group][exposure[group] > 0]
        checks.extend((float(totals[group].mean()), float(valid.float().quantile(.999))))
    for mask in events:
        if mask.any():
            if not (exposure[split:][mask] > 0).all():
                raise ValueError("Unsupervised validation event")
            checks.append(float(loss[split:][mask].double().mean()))
    return float(weighted.mean()), tuple(checks)
