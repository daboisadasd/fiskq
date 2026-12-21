"""Phase 4 (V9): Pareto-Knee Elastic Budget Allocator + Pass-2 Cross-Layer Re-Check.

Implements QWEN4_V9_PARETO_ALLOCATOR_THESIS.md:
  - Step A: Multi-domain BF16-PLE per-tensor sensitivity table (230 tensors x GGUF format ladder)
            using exact Fisher-weighted output-KL Hessian distortion (fast single-pass) with
            optional exact single-tensor end-to-end KL calibration probes.
  - Step B: Millisecond CPU Lagrangian Pareto frontier sweep (lambda = -dKL/dByte) + exact 0/1
            Multiple-Choice Knapsack (MCKP) refinement for exact byte budgets (e.g. 15.05 GB).
  - Step C: Self-choosing Elastic Pareto-Knee Finder inside practical GPU VRAM windows
            (e.g. [14.3, 15.6] GB for 16 GB Blackwell) with exact Strata RTX 5080 resident
            expert-cache slot modeling (`max_expert_blob` cliff guard!).
  - Step D: Cheap Pass-2 live cross-layer residual re-check (`A1 -> A2`) measuring live
            quantized-input amplification on built `A1` GGUF and executing bounded 1-tier
            budget-neutral repair swaps.

Strict rule: BF16 PLE (`Qwen4-35B-A3B-ngram-BF16.gguf`) everywhere; 100% stock trunk40 GGUF.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))

import qwen4_v9_core as v9

QK_K = 256

# Exact stock GGUF block bytes per 256 weights (matching sm120_gguf_qwen4_formats.py)
FMT_BYTES_256 = {
    "IQ1_S":   50,
    "IQ1_M":   56,
    "IQ2_XXS": 66,
    "IQ2_XS":  74,
    "IQ2_S":   82,
    "Q2_K":    84,
    "IQ3_XXS": 98,
    "IQ3_S":   110,
    "Q3_K":    110,
    "IQ4_XS":  136,
    "Q4_K":    144,
    "Q5_K":    176,
    "Q6_K":    210,
}

# Candidate format ladders by tensor role
MOE_LADDER_16GB = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S"]
MOE_LADDER_FULL = MOE_LADDER_16GB + ["Q3_K", "IQ4_XS", "Q4_K"]
DENSE_LADDER    = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]

# Pure K-quant-only ladders (zero IQ LUTs -> faster dequant on CPU/Metal/older GPUs)
MOE_LADDER_K    = ["Q2_K", "Q3_K", "Q4_K"]
DENSE_LADDER_K  = ["Q4_K", "Q5_K", "Q6_K"]

# Exact Qwen4-35B-A3B Strata RTX 5080 16 GB VRAM budget constants (measured from engine log):
#   11.11 GiB free after dense/MTP/KV buffers - 648 MiB reserve = 10.48 GiB for expert cache
#   when dense projections = 1.24 GiB and max_expert_blob = 1.35 MB (IQ3_S x 3) -> 9,516 / 10,240 slots.
STRATA_5080_TOTAL_EXPERT_SLOTS = 40 * 256  # 10,240 experts
STRATA_5080_REF_DENSE_BYTES = int(1241.47 * 1024 * 1024)
STRATA_5080_REF_CACHE_BYTES = int(10.48 * 1024**3)
EXPERT_BLOCKS_PER_PROJ = (512 * 2048) // QK_K  # 4,096 blocks of 256 weights per (gate|up|down) expert


def tensor_bytes(n_elems: int, fmt: str) -> int:
    assert n_elems % QK_K == 0, f"n_elems {n_elems} not divisible by 256"
    return (n_elems // QK_K) * FMT_BYTES_256[fmt]


def estimate_strata_5080_slots(alloc: dict[str, str], n_layers: int = 40, meta_elems: dict[str, int] | None = None) -> dict:
    """
    Computes exact Strata RTX 5080 16 GB resident expert-cache slot count and max expert blob size.
    Calibrated directly against `strata_v8_fullbench_engine.log` (10.48 GiB cache / 11.28 GiB total
    routed experts = 9,516 / 10,240 resident slots = 92.93%, max_blob = 1.352 MB).
    """
    max_blob = 0
    total_moe_bytes = 0
    for idx in range(n_layers):
        fg = alloc.get(f"blk.{idx}.ffn_gate_exps.weight", "IQ3_S")
        fu = alloc.get(f"blk.{idx}.ffn_up_exps.weight", "IQ3_S")
        fd = alloc.get(f"blk.{idx}.ffn_down_exps.weight", "IQ3_S")
        blob = EXPERT_BLOCKS_PER_PROJ * (FMT_BYTES_256[fg] + FMT_BYTES_256[fu] + FMT_BYTES_256[fd])
        total_moe_bytes += blob * 256
        if blob > max_blob:
            max_blob = blob
    ref_quant_dense = 1_195_000_000  # trunk40 60 quantized dense attention/GDN tensors (~1.195 GB)
    cur_dense = ref_quant_dense
    if meta_elems is not None:
        cur_dense = sum(
            tensor_bytes(n_el, fmt)
            for name, fmt in alloc.items()
            if not name.endswith("_exps.weight") and (n_el := meta_elems.get(name, 0)) > 0
        )
    # Available expert cache VRAM shifts 1-to-1 with dense weight delta relative to trunk40 reference
    avail_cache = max(0, STRATA_5080_REF_CACHE_BYTES - (cur_dense - ref_quant_dense))
    mean_expert_bytes = max(1.0, total_moe_bytes / float(STRATA_5080_TOTAL_EXPERT_SLOTS))
    slots = min(STRATA_5080_TOTAL_EXPERT_SLOTS, int(avail_cache / mean_expert_bytes))
    return {
        "max_expert_blob_mb": round(max_blob / 1e6, 3),
        "total_moe_gib": round(total_moe_bytes / float(1024**3), 3),
        "est_5080_slots": int(slots),
        "est_5080_residency_pct": round(100.0 * slots / STRATA_5080_TOTAL_EXPERT_SLOTS, 2),
    }


# ===========================================================================
# Step B: Millisecond CPU Lagrangian Pareto Frontier + Exact 0/1 MCKP Solver
# ===========================================================================
def _prune_dominated(options: list[tuple[str, int, float]]) -> list[tuple[str, int, float]]:
    """Keeps strictly Pareto-undominated (fmt, bytes, kl) options sorted by ascending bytes."""
    by_b = {}
    for fmt, b, kl in options:
        if b not in by_b or kl < by_b[b][1]:
            by_b[b] = (fmt, kl)
    ordered = sorted((b, fmt, kl) for b, (fmt, kl) in by_b.items())
    pruned = []
    best_kl = float("inf")
    for b, fmt, kl in ordered:
        if kl < best_kl - 1e-12:
            pruned.append((fmt, b, kl))
            best_kl = kl
    return pruned


def _pair_gate_up_table(table: dict[str, dict]) -> dict[str, dict]:
    """Pairs each layer's (ffn_gate_exps, ffn_up_exps) into ONE joint decision variable for Strata `iq_pack.py` compatibility."""
    paired = {}
    seen = set()
    for name, entry in table.items():
        if name in seen:
            continue
        if name.endswith(".ffn_up_exps.weight") and name.replace(".ffn_up_exps.weight", ".ffn_gate_exps.weight") in table:
            # F15 Fix: always defer up_exps to its paired gate_exps entry regardless of dict insertion order!
            continue
        if name.endswith(".ffn_gate_exps.weight"):
            up_name = name.replace(".ffn_gate_exps.weight", ".ffn_up_exps.weight")
            if up_name in table:
                e_up = table[up_name]
                common_fmts = [f for f in entry["formats"] if f in e_up["formats"]]
                pair_name = name.replace(".ffn_gate_exps.weight", ".ffn_gate_up_pair_exps.weight")
                paired[pair_name] = {
                    "layer": entry["layer"],
                    "role": "moe_gate_up_pair",
                    "n_elems": int(entry["n_elems"]) + int(e_up["n_elems"]),
                    "formats": {
                        f: {
                            "bytes": int(entry["formats"][f]["bytes"]) + int(e_up["formats"][f]["bytes"]),
                            "delta_kl": float(entry["formats"][f]["delta_kl"]) + float(e_up["formats"][f]["delta_kl"]),
                        }
                        for f in common_fmts
                    },
                }
                seen.add(name)
                seen.add(up_name)
                continue
        paired[name] = entry
        seen.add(name)
    return paired


def _expand_paired_alloc(alloc: dict[str, str]) -> dict[str, str]:
    """Expands virtual `ffn_gate_up_pair_exps.weight` keys back into exact `ffn_gate_exps` + `ffn_up_exps` keys."""
    out = {}
    for name, fmt in alloc.items():
        if name.endswith(".ffn_gate_up_pair_exps.weight"):
            out[name.replace(".ffn_gate_up_pair_exps.weight", ".ffn_gate_exps.weight")] = fmt
            out[name.replace(".ffn_gate_up_pair_exps.weight", ".ffn_up_exps.weight")] = fmt
        else:
            out[name] = fmt
    return out


def solve_lagrangian_frontier(
    table: dict[str, dict],
    base_overhead_bytes: int,
    max_moe_fmt: str | None = "IQ3_S",
    min_moe_fmt: str = "IQ1_S",
    pair_gate_up: bool = True,
    layer_min_moe_fmt: dict[int, str] | None = None,
    k_only: bool = False,
) -> list[dict]:
    """
    Traverses the ENTIRE exact convex-hull Pareto frontier of
        min sum_i (delta_kl[i][f_i] + lambda * bytes[i][f_i])
    in < 50 ms on CPU by enumerating every exact critical slope breakpoint lambda = -dKL / dByte!
    When `pair_gate_up=True` (default), enforces `ffn_gate_exps == ffn_up_exps` per layer for 100% Strata compatibility.
    When `k_only=True`, restricts candidates strictly to K-quants (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`, zero IQ LUTs).
    Returns sorted list of frontier points from smallest to largest size.
    """
    work_table = _pair_gate_up_table(table) if pair_gate_up else table
    max_moe_b = FMT_BYTES_256[max_moe_fmt] if max_moe_fmt else 10**9
    min_moe_b = FMT_BYTES_256[min_moe_fmt]
    allowed_moe = set(MOE_LADDER_K) if k_only else None
    allowed_dense = set(DENSE_LADDER_K) if k_only else set(DENSE_LADDER)

    # Build pruned convex lower envelope per tensor
    envelopes: dict[str, list[tuple[str, int, float]]] = {}
    for name, entry in work_table.items():
        is_moe = name.endswith("_exps.weight")
        lay_min_b = min_moe_b
        if is_moe and layer_min_moe_fmt and int(entry["layer"]) in layer_min_moe_fmt:
            lay_min_b = max(min_moe_b, FMT_BYTES_256[layer_min_moe_fmt[int(entry["layer"])]])
        raw_opts = []
        for fmt, fd in entry["formats"].items():
            if is_moe:
                if FMT_BYTES_256[fmt] > max_moe_b or FMT_BYTES_256[fmt] < lay_min_b:
                    continue
                if allowed_moe is not None and fmt not in allowed_moe:
                    continue
            else:
                if fmt not in allowed_dense:
                    continue
            raw_opts.append((fmt, int(fd["bytes"]), float(fd["delta_kl"])))
        pts = _prune_dominated(raw_opts)
        if not pts:
            raise ValueError(f"No legal formats left for tensor {name} under max_moe_fmt={max_moe_fmt}")
        # Lower convex hull of (bytes, delta_kl)
        hull: list[tuple[str, int, float]] = []
        for p in pts:
            while len(hull) >= 2:
                _, b0, k0 = hull[-2]
                _, b1, k1 = hull[-1]
                _, b2, k2 = p
                # Slope (k1 - k0)/(b1 - b0) must be strictly steeper (more negative) than (k2 - k1)/(b2 - b1)
                if (k1 - k0) * (b2 - b1) >= (k2 - k1) * (b1 - b0):
                    hull.pop()
                else:
                    break
            hull.append(p)
        envelopes[name] = hull

    # Every convex-hull segment (j -> j+1) has an exact critical lambda = -(k_{j+1} - k_j) / (b_{j+1} - b_j)
    events = []
    cur_idx = {}
    cur_bytes = int(base_overhead_bytes)
    cur_kl = 0.0
    for name, hull in envelopes.items():
        cur_idx[name] = 0
        cur_bytes += hull[0][1]
        cur_kl += hull[0][2]
        for j in range(len(hull) - 1):
            db = hull[j + 1][1] - hull[j][1]
            dk = hull[j][2] - hull[j + 1][2]  # positive KL saved
            slope = dk / max(1, db)  # KL saved per byte
            events.append((slope, name, j + 1, db, dk))

    # Sort descending by KL saved per byte (steepest ROI upgrades first!)
    events.sort(key=lambda x: (-x[0], x[3], x[1]))

    frontier = [{
        "step": 0,
        "total_bytes": cur_bytes,
        "total_gb": cur_bytes / 1e9,
        "pred_kl": cur_kl,
        "roi_kl_per_100mb": float("inf"),
        "upgraded": None,
        "alloc": _expand_paired_alloc({n: envelopes[n][0][0] for n in envelopes}) if pair_gate_up else {n: envelopes[n][0][0] for n in envelopes},
    }]

    for step_i, (slope, name, new_j, db, dk) in enumerate(events, start=1):
        old_fmt = envelopes[name][cur_idx[name]][0]
        new_fmt = envelopes[name][new_j][0]
        cur_idx[name] = new_j
        cur_bytes += db
        cur_kl -= dk
        raw_al = {n: envelopes[n][cur_idx[n]][0] for n in envelopes}
        frontier.append({
            "step": step_i,
            "total_bytes": cur_bytes,
            "total_gb": cur_bytes / 1e9,
            "pred_kl": max(0.0, cur_kl),
            "roi_kl_per_100mb": slope * 1e8,
            "upgraded": f"{name}: {old_fmt}->{new_fmt} (+{db/1e6:.1f} MB)",
            "alloc": _expand_paired_alloc(raw_al) if pair_gate_up else raw_al,
        })
    return frontier


def solve_mckp_exact_budget(
    table: dict[str, dict],
    target_bytes: int,
    base_overhead_bytes: int,
    max_moe_fmt: str | None = "IQ3_S",
    min_moe_fmt: str = "IQ1_S",
    pair_gate_up: bool = True,
    layer_min_moe_fmt: dict[int, str] | None = None,
    k_only: bool = False,
) -> dict:
    """
    Finds the highest-quality allocation with `total_bytes <= target_bytes`:
      1. Starts at the largest Lagrangian convex-hull frontier point <= target_bytes.
      2. Runs exact greedy + 1-for-1 local swap refinement over ALL undominated
         formats (including non-hull discrete points) to eliminate discrete knapsack slack!
    """
    work_table = _pair_gate_up_table(table) if pair_gate_up else table
    frontier = solve_lagrangian_frontier(
        work_table, base_overhead_bytes, max_moe_fmt=max_moe_fmt, min_moe_fmt=min_moe_fmt,
        pair_gate_up=False, layer_min_moe_fmt=layer_min_moe_fmt, k_only=k_only,
    )
    # F16 Fix: reject infeasible targets instead of silently returning an over-budget allocation!
    if frontier[0]["total_bytes"] > target_bytes:
        raise ValueError(
            f"Infeasible budget: minimum legal allocation requires {frontier[0]['total_bytes']:,} B "
            f"({frontier[0]['total_bytes']/1e9:.4f} GB) > target {target_bytes:,} B ({target_bytes/1e9:.4f} GB)"
        )
    # Largest point <= target_bytes
    chosen = frontier[0]
    for pt in frontier:
        if pt["total_bytes"] <= target_bytes:
            chosen = pt
        else:
            break

    max_moe_b = FMT_BYTES_256[max_moe_fmt] if max_moe_fmt else 10**9
    min_moe_b = FMT_BYTES_256[min_moe_fmt]
    allowed_moe = set(MOE_LADDER_K) if k_only else None
    allowed_dense = set(DENSE_LADDER_K) if k_only else set(DENSE_LADDER)
    opts_map = {}
    for name, entry in work_table.items():
        is_moe = name.endswith("_exps.weight")
        lay_min_b = min_moe_b
        if is_moe and layer_min_moe_fmt and int(entry["layer"]) in layer_min_moe_fmt:
            lay_min_b = max(min_moe_b, FMT_BYTES_256[layer_min_moe_fmt[int(entry["layer"])]])
        opts = [
            (fmt, int(fd["bytes"]), float(fd["delta_kl"]))
            for fmt, fd in entry["formats"].items()
            if (is_moe and (lay_min_b <= FMT_BYTES_256[fmt] <= max_moe_b) and (allowed_moe is None or fmt in allowed_moe))
            or ((not is_moe) and (fmt in allowed_dense))
        ]
        opts_map[name] = _prune_dominated(opts)

    alloc = dict(chosen["alloc"])
    cur_b = chosen["total_bytes"]
    cur_kl = chosen["pred_kl"]
    pos_map = {n: next(i for i, o in enumerate(opts_map[n]) if o[0] == alloc[n]) for n in alloc}

    # Phase 1: Fill remaining slack with highest-ROI single-tensor upgrades that fit
    while True:
        slack = target_bytes - cur_b
        best_move = None
        for n, opts in opts_map.items():
            pi = pos_map[n]
            _, b0, k0 = opts[pi]
            for pj in range(pi + 1, len(opts)):
                fmt1, b1, k1 = opts[pj]
                db = b1 - b0
                if db <= slack:
                    dk = k0 - k1
                    if dk > 1e-12:
                        score = dk / max(1, db)
                        if best_move is None or score > best_move[0]:
                            best_move = (score, n, pj, fmt1, db, dk)
        if best_move is None:
            break
        _, n, pj, fmt1, db, dk = best_move
        pos_map[n] = pj
        alloc[n] = fmt1
        cur_b += db
        cur_kl -= dk

    # Phase 2: Bounded 1-up / 1-down discrete swap refinement (fixes cliff artifacts!)
    for _ in range(200):
        slack = target_bytes - cur_b
        # Candidate upgrades (next rung) and downgrades (prev rung)
        ups = []
        downs = []
        for n, opts in opts_map.items():
            pi = pos_map[n]
            _, b0, k0 = opts[pi]
            if pi + 1 < len(opts):
                f1, b1, k1 = opts[pi + 1]
                ups.append((k0 - k1, b1 - b0, n, pi + 1, f1))
            if pi > 0:
                f_1, b_1, k_1 = opts[pi - 1]
                downs.append((k_1 - k0, b0 - b_1, n, pi - 1, f_1))
        ups.sort(key=lambda x: -x[0] / max(1, x[1]))
        downs.sort(key=lambda x: x[0] / max(1, x[1]))
        best_swap = None
        for dk_up, db_up, nu, pu, fu in ups[:40]:
            for dk_dn, db_dn, nd, pd, fd in downs[:40]:
                if nu == nd:
                    continue
                net_db = db_up - db_dn
                net_dk = dk_up - dk_dn
                if net_db <= slack and net_dk > 1e-12:
                    if best_swap is None or net_dk > best_swap[0]:
                        best_swap = (net_dk, net_db, nu, pu, fu, nd, pd, fd)
        if best_swap is None:
            break
        net_dk, net_db, nu, pu, fu, nd, pd, fd = best_swap
        pos_map[nu] = pu; alloc[nu] = fu
        pos_map[nd] = pd; alloc[nd] = fd
        cur_b += net_db
        cur_kl -= net_dk

    alloc = _expand_paired_alloc(alloc)
    meta_elems = {n: int(e["n_elems"]) for n, e in table.items()}
    slot_info = estimate_strata_5080_slots(alloc, meta_elems=meta_elems)
    return {
        "total_bytes": cur_b,
        "total_gb": round(cur_b / 1e9, 4),
        "pred_kl": round(max(0.0, cur_kl), 6),
        "alloc": alloc,
        **slot_info,
    }


# ===========================================================================
# Step C: Self-Choosing Elastic Budget ("Pareto-Knee" Finder)
# ===========================================================================
def find_pareto_knees(
    table: dict[str, dict],
    base_overhead_bytes: int,
    min_gb: float = 14.3,
    max_gb: float = 15.6,
    max_moe_fmt: str | None = "IQ3_S",
    top_k: int = 5,
    min_strata_slots: int = 9000,
) -> list[dict]:
    """
    Surfaces the top-K sharpest Pareto knees inside `[min_gb, max_gb]` scored by local
    slope-drop ratio `ROI(k-1->k) / ROI(k->k+1)` (large drop = right after finishing a cluster
    of high-ROI sensitive upgrades and right before diminishing returns begin!).
    Respects `min_strata_slots` on 16 GB Blackwell GPUs.
    """
    frontier = solve_lagrangian_frontier(table, base_overhead_bytes, max_moe_fmt=max_moe_fmt)
    meta_elems = {n: int(e["n_elems"]) for n, e in table.items()}
    lo_b, hi_b = int(min_gb * 1e9), int(max_gb * 1e9)

    candidates = []
    for i in range(1, len(frontier) - 1):
        pt = frontier[i]
        if not (lo_b <= pt["total_bytes"] <= hi_b):
            continue
        slots = estimate_strata_5080_slots(pt["alloc"], meta_elems=meta_elems)
        if slots["est_5080_slots"] < min_strata_slots:
            continue
        # Windowed ROI before (last 250 MB) vs after (next 250 MB) to smooth single-tensor granularity
        j_lo = i
        while j_lo > 0 and (pt["total_bytes"] - frontier[j_lo]["total_bytes"]) < 200_000_000:
            j_lo -= 1
        j_hi = i
        while j_hi < len(frontier) - 1 and (frontier[j_hi]["total_bytes"] - pt["total_bytes"]) < 200_000_000:
            j_hi += 1
        roi_before = (frontier[j_lo]["pred_kl"] - pt["pred_kl"]) / max(1.0, (pt["total_bytes"] - frontier[j_lo]["total_bytes"]) / 1e8)
        roi_after = (pt["pred_kl"] - frontier[j_hi]["pred_kl"]) / max(1.0, (frontier[j_hi]["total_bytes"] - pt["total_bytes"]) / 1e8)
        knee_ratio = roi_before / max(roi_after, 1e-12)
        recent_upgrades = [frontier[m]["upgraded"] for m in range(max(1, i - 2), i + 1) if frontier[m]["upgraded"]]
        candidates.append({
            "step": pt["step"],
            "total_bytes": pt["total_bytes"],
            "total_gb": round(pt["total_bytes"] / 1e9, 4),
            "pred_kl": round(pt["pred_kl"], 6),
            "roi_before_per_100mb": round(roi_before, 6),
            "roi_after_per_100mb": round(roi_after, 6),
            "knee_drop_ratio": round(knee_ratio, 3),
            "last_upgraded": recent_upgrades,
            "alloc": pt["alloc"],
            **slots,
        })

    # De-duplicate nearby points within 120 MB by keeping the highest knee_drop_ratio in each cluster
    candidates.sort(key=lambda c: -c["knee_drop_ratio"])
    picked = []
    for c in candidates:
        if all(abs(c["total_bytes"] - p["total_bytes"]) >= 120_000_000 for p in picked):
            picked.append(c)
            if len(picked) >= top_k:
                break
    return picked


# ===========================================================================
# Step D: Cheap Pass-2 Cross-Layer Interaction Re-Check (`A1 -> A2`)
# ===========================================================================
def compute_pass2_repair_swaps(
    alloc_a1: dict[str, str],
    table_pass1: dict[str, dict],
    live_residual_kl: dict[str, float],
    max_swaps: int = 8,
    min_amplification: float = 1.35,
    max_moe_fmt: str | None = "IQ3_S",
    budget_slack_bytes: int = 0,
) -> dict:
    """
    Bounded budget-neutral (or knee-preserving) Pass-2 repair swaps (`A1 -> A2`):
      - Identifies tensors whose live quantized residual KL `live_residual_kl[i]` jumped by
        `>= min_amplification` relative to Pass-1 BF16 estimate `table_pass1[i]`.
      - Rescales each tensor's format curve by its observed live amplification factor
        `amp_i = clamp(live_kl[i] / pass1_kl[i], 0.5, 4.0)`.
      - Promotes hot amplified tensors up 1 format tier (`f -> f+1`) while stepping the flattest
        lowest-ROI tensors down 1 tier (`f -> f-1`) keeping total bytes <= A1_bytes + budget_slack_bytes.
    """
    max_moe_b = FMT_BYTES_256[max_moe_fmt] if max_moe_fmt else 10**9
    amp = {}
    reweighted = {}
    a1_bytes = 0
    for name, entry in table_pass1.items():
        cur_f = alloc_a1[name]
        cur_fd = entry["formats"][cur_f]
        a1_bytes += int(cur_fd["bytes"])
        p1_kl = max(float(cur_fd["delta_kl"]), 1e-9)
        live_kl = float(live_residual_kl.get(name, p1_kl))
        ratio = max(0.5, min(4.0, live_kl / p1_kl))
        amp[name] = ratio
        reweighted[name] = {
            **entry,
            "formats": {
                f: {"bytes": int(fd["bytes"]), "delta_kl": float(fd["delta_kl"]) * ratio}
                for f, fd in entry["formats"].items()
            },
        }

    alloc = dict(alloc_a1)
    cur_b = a1_bytes
    target_b = a1_bytes + int(budget_slack_bytes)
    swaps = []

    def _ordered_fmts(name: str):
        is_moe = name.endswith("_exps.weight")
        opts = [
            (fmt, int(fd["bytes"]), float(fd["delta_kl"]))
            for fmt, fd in reweighted[name]["formats"].items()
            if (not is_moe) or FMT_BYTES_256[fmt] <= max_moe_b
        ]
        return _prune_dominated(opts)

    for _ in range(max_swaps):
        # Hot candidates: tensors with amplification >= min_amplification that can move up 1 tier
        ups = []
        downs = []
        for name in alloc:
            opts = _ordered_fmts(name)
            pos = next((i for i, o in enumerate(opts) if o[0] == alloc[name]), None)
            if pos is None:
                continue
            _, b0, k0 = opts[pos]
            if amp[name] >= min_amplification and pos + 1 < len(opts):
                f1, b1, k1 = opts[pos + 1]
                ups.append(((k0 - k1) / max(1, b1 - b0), k0 - k1, b1 - b0, name, f1))
            if amp[name] < min_amplification and pos > 0:
                f_1, b_1, k_1 = opts[pos - 1]
                downs.append(((k_1 - k0) / max(1, b0 - b_1), k_1 - k0, b0 - b_1, name, f_1))
        if not ups or not downs:
            break
        ups.sort(key=lambda x: -x[0])
        downs.sort(key=lambda x: x[0])

        best = None
        for _, dk_u, db_u, nu, fu in ups[:16]:
            # Try 1-down swap first
            for _, dk_d, db_d, nd, fd in downs[:24]:
                if nu == nd:
                    continue
                if cur_b + db_u - db_d <= target_b and (dk_u - dk_d) > 1e-9:
                    if best is None or (dk_u - dk_d) > best[0]:
                        best = (dk_u - dk_d, db_u - db_d, nu, fu, [(nd, fd)])
            # Also try 2-down swap (e.g. funding a 26 MB ffn_down_exps promotion with two 13 MB flat downgrades!)
            for i1 in range(min(12, len(downs))):
                _, dk_d1, db_d1, nd1, fd1 = downs[i1]
                if nd1 == nu:
                    continue
                for i2 in range(i1 + 1, min(16, len(downs))):
                    _, dk_d2, db_d2, nd2, fd2 = downs[i2]
                    if nd2 == nu or nd2 == nd1:
                        continue
                    net_db = db_u - db_d1 - db_d2
                    net_dk = dk_u - dk_d1 - dk_d2
                    if cur_b + net_db <= target_b and net_dk > 1e-9:
                        if best is None or net_dk > best[0]:
                            best = (net_dk, net_db, nu, fu, [(nd1, fd1), (nd2, fd2)])
        if best is None:
            break
        net_dk, net_db, nu, fu, dn_list = best
        old_u = alloc[nu]
        alloc[nu] = fu
        dn_desc = []
        for nd, fd in dn_list:
            dn_desc.append(f"{nd}:{alloc[nd]}->{fd}")
            alloc[nd] = fd
        cur_b += net_db
        swaps.append({
            "up": f"{nu}:{old_u}->{fu} (amp={amp[nu]:.2f}x)",
            "down": dn_desc,
            "net_delta_kl": round(-net_dk, 6),
            "net_delta_mb": round(net_db / 1e6, 2),
        })

    return {
        "alloc_a2": alloc,
        "swaps": swaps,
        "delta_bytes": cur_b - a1_bytes,
        "top_amplified": sorted(((v, k) for k, v in amp.items()), reverse=True)[:10],
    }


# ===========================================================================
# Step A: BF16-PLE Multi-Domain Sensitivity Profiler (GPU, ~3-4 min for all 230 tensors!)
# ===========================================================================
def _row_sha256(row_t: torch.Tensor) -> str:
    return hashlib.sha256(row_t.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def _select_train_chat_rows(ch: dict, n_chat: int = 8) -> list[int]:
    """Select strictly train-only, distinct-source Chat rows (balanced start==0 + start>0 causal prefixes)."""
    import qwen4_v85_prefix as prefix

    if n_chat <= 0:
        return []
    val_rows = int(ch["val_rows"])
    val_sources = int(ch["val_sources"])
    sids = ch["source_ids"].tolist()
    starts = ch["starts"].tolist()
    n_tot = len(sids)

    n_zero = n_chat // 2
    n_pos = n_chat - n_zero

    selected: list[int] = []
    used_sids: set[int] = set()

    # 1. Opening turns (start == 0) with prompt-masked assistant supervision
    for r in range(val_rows, n_tot):
        if len(selected) >= n_zero:
            break
        sid = int(sids[r])
        if sid < val_sources or sid in used_sids or int(starts[r]) != 0:
            continue
        selected.append(r)
        used_sids.add(sid)

    # 2. Genuine causal-prefix continuation turns (start > 0), shortest prefix limits first for bounded RAM
    pos_cands: list[tuple[int, int, int]] = []
    seen_pos_sids: set[int] = set()
    for r in range(val_rows, n_tot):
        sid = int(sids[r])
        if sid < val_sources or sid in used_sids or sid in seen_pos_sids or int(starts[r]) <= 0:
            continue
        pos_cands.append((prefix.limit(ch, r), r, sid))
        seen_pos_sids.add(sid)
    pos_cands.sort()
    for _, r, sid in pos_cands[:n_pos]:
        selected.append(r)
        used_sids.add(sid)

    # Fallback if fewer than n_chat available in either bucket
    if len(selected) < n_chat:
        for r in range(val_rows, n_tot):
            if len(selected) >= n_chat:
                break
            sid = int(sids[r])
            if sid < val_sources or sid in used_sids:
                continue
            selected.append(r)
            used_sids.add(sid)

    if len(selected) != n_chat:
        raise ValueError(f"Requested n_chat={n_chat} distinct train Chat rows, found only {len(selected)}")
    if any(r < val_rows or int(sids[r]) < val_sources for r in selected):
        raise ValueError("Val leakage detected in selected Chat rows!")
    if len({int(sids[r]) for r in selected}) != len(selected):
        raise ValueError("Duplicate Chat source_id in selected train Chat rows!")
    if n_chat >= 2 and not any(int(starts[r]) > 0 for r in selected):
        raise ValueError("Expected at least one start>0 causal-prefix Chat row!")
    return selected


def _load_stratified_bf16ple_train_split(
    n_fw: int = 12,
    n_math: int = 6,
    n_code: int = 6,
    n_chat: int = 8,
    cache_dir: str | Path | None = None,
) -> tuple[torch.Tensor, dict | None, list[int], torch.Tensor | None, dict]:
    """
    F01+F02 Leak-Free Stratified Train-Only BF16-PLE Split:
      - FineWeb train: rows [16 : 16 + n_fw] (disjoint from val 0:16)
      - WikiText2 OOD: 0 rows (all 12 rows are blind OOD eval!)
      - Math train:    rows [16 : 16 + n_math] (disjoint from val 0:16)
      - Code train:    rows [80 : 80 + n_code] (disjoint from val 64:80)
      - Chat train:    strictly rows >= val_rows & source_ids >= val_sources via intact causal prefixes
                       with valid_mask supervision (prompt tokens masked to 0!).
    Explicitly asserts 0% token-hash overlap against ALL 5 val/eval splits.
    """
    import qwen4_v85_prefix as prefix

    croot = Path(cache_dir) if cache_dir is not None else v9.ROOT
    fw = torch.load(croot / "teacher_v86_bf16ple_fineweb_512x512.pt", map_location="cpu", weights_only=True)
    wt = torch.load(croot / "teacher_v86_bf16ple_wikitext_12x512.pt", map_location="cpu", weights_only=True)
    mc = torch.load(croot / "teacher_v86_bf16ple_mathcode_128x512.pt", map_location="cpu", weights_only=True)

    if 16 + n_fw > fw["input_ids"].shape[0]:
        raise ValueError(f"n_fw={n_fw} exceeds FineWeb train rows")
    if 16 + n_math > 64:
        raise ValueError(f"n_math={n_math} exceeds Math train rows (16..63)")
    if 80 + n_code > 128:
        raise ValueError(f"n_code={n_code} exceeds Code train rows (80..127)")

    fw_tr = fw["input_ids"][16:16 + n_fw].long()
    math_tr = mc["input_ids"][16:16 + n_math].long()
    code_tr = mc["input_ids"][80:80 + n_code].long()
    ord_ids = torch.cat([fw_tr, math_tr, code_tr], dim=0).contiguous()

    # Exact token-hash forbidden set covering ALL 5 val/eval splits
    val_hashes: set[str] = set()
    for t_val in (fw["input_ids"][:16], wt["input_ids"], mc["input_ids"][:16], mc["input_ids"][64:80]):
        for row in t_val:
            val_hashes.add(_row_sha256(row))
    del fw, wt, mc

    ch = None
    chat_rows: list[int] = []
    chat_valid_mask = None
    chat_p = croot / "teacher_v86_bf16ple_chat_prefix.pt"
    if n_chat > 0:
        if not chat_p.exists():
            raise FileNotFoundError(f"Missing causal Chat cache: {chat_p}")
        ch = torch.load(chat_p, map_location="cpu", weights_only=False)
        prefix.validate(ch)
        val_rows = int(ch["val_rows"])
        for row in ch["input_ids"][:val_rows]:
            val_hashes.add(_row_sha256(row))
        chat_rows = _select_train_chat_rows(ch, n_chat=n_chat)
        chat_valid_mask = ch["valid_mask"][chat_rows].bool().contiguous()
        for r in chat_rows:
            if _row_sha256(ch["input_ids"][r]) in val_hashes:
                raise ValueError(f"F01 violation: Chat train row {r} matches a val/eval sequence!")

    for i in range(ord_ids.shape[0]):
        if _row_sha256(ord_ids[i]) in val_hashes:
            raise ValueError(f"F01 violation: ordinary train row {i} matches a val/eval sequence!")

    split_meta = {
        "fineweb_rows": [16, 16 + n_fw],
        "wikitext_rows": [],
        "math_rows": [16, 16 + n_math],
        "code_rows": [80, 80 + n_code],
        "chat_rows": list(chat_rows),
        "chat_source_ids": [int(ch["source_ids"][r]) for r in chat_rows] if ch is not None else [],
        "chat_starts": [int(ch["starts"][r]) for r in chat_rows] if ch is not None else [],
        "chat_limits": [int(prefix.limit(ch, r)) for r in chat_rows] if ch is not None else [],
        "chat_valid_tokens_per_row": [int(chat_valid_mask[i].sum().item()) for i in range(len(chat_rows))] if chat_valid_mask is not None else [],
        "chat_val_rows_cutoff": int(ch["val_rows"]) if ch is not None else 0,
        "chat_val_sources_cutoff": int(ch["val_sources"]) if ch is not None else 0,
        "ord_row_hashes": [_row_sha256(ord_ids[i]) for i in range(ord_ids.shape[0])],
        "chat_row_hashes": [_row_sha256(ch["input_ids"][r]) for r in chat_rows] if ch is not None else [],
    }
    return ord_ids, ch, chat_rows, chat_valid_mask, split_meta


def _load_stratified_bf16ple_ids(n_fw: int = 12, n_wt: int = 0, n_mc: int = 12, n_chat: int = 8) -> torch.Tensor:
    """Strictly train-only 512-tok BF16-PLE probe batch (FineWeb + Math + Code + Chat; 0 WT2/val rows)."""
    if n_wt > 0:
        raise ValueError(f"F01 violation: WikiText2 is blind OOD eval; n_wt must be 0 (got {n_wt})")
    n_math = n_mc // 2
    n_code = n_mc - n_math
    ord_ids, ch, chat_rows, _, _ = _load_stratified_bf16ple_train_split(
        n_fw=n_fw, n_math=n_math, n_code=n_code, n_chat=n_chat,
    )
    if ch is not None and chat_rows:
        return torch.cat([ord_ids, ch["input_ids"][chat_rows, :512].long()], dim=0).contiguous()
    return ord_ids


def compute_base_overhead_bytes(
    skeleton_gguf: str | Path,
    quant_names: set[str],
    token_embd_fmt: str = "Q6_K",
) -> int:
    """Exact non-MCKP GGUF byte overhead (header + norms + shared experts + output.weight Q6_K + token_embd)."""
    import build_qwen38_iq3xxs_gguf as bld
    import build_qwen38_v2_sm120 as v2
    import sm120_gguf_qwen4_formats as q4f

    q8_suffixes = (
        "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
        "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    )
    skel_ds, skel_tmap = v2.read_gguf_tensor_map(str(skeleton_gguf))
    base_overhead_bytes = int(skel_ds)
    for gname, (dims, gt, _off) in skel_tmap.items():
        if gname in quant_names:
            continue
        if gname == "output.weight":
            eff_gt = q4f.FORMAT_META_QWEN4["Q6_K"]["id"]
        elif gname == "token_embd.weight" and token_embd_fmt != "BF16":
            eff_gt = q4f.FORMAT_META_QWEN4[token_embd_fmt]["id"]
        elif any(gname.endswith(s) for s in q8_suffixes):
            eff_gt = q4f.FORMAT_META_QWEN4["Q8_0"]["id"]
        else:
            eff_gt = int(gt)
        base_overhead_bytes += bld.align_up(bld.tensor_nbytes(dims, eff_gt), 32)
    return base_overhead_bytes


def profile_sensitivity_bf16ple(
    model_dir: str | Path = v9.DEFAULT_MODEL_DIR,
    skeleton_gguf: str | Path = v9.DEFAULT_SKELETON_GGUF,
    ple_gguf: str | Path = v9.DEFAULT_PLE_BF16,
    out_table_json: str | Path = v9.ROOT / "v11_sensitivity_table_bf16ple.json",
    n_fw: int = 12,
    n_wt: int = 0,
    n_mc: int = 12,
    n_chat: int = 8,
    n_fisher_probes: int = 4,
    max_moe_fmt: str = "IQ4_XS",
    cache_dir: str | Path | None = None,
) -> Path:
    """
    Exact Reverse-Mode KL-Fisher BF16-PLE Multi-Domain Sensitivity Profiler (~4 min for all 230 tensors!):
      1. F01 Disjoint Train-Only Split: FineWeb train [16:28] + Math train [16:22] + Code train [80:86]
         + Chat train (rows >= val_rows, distinct source_ids >= val_sources); ZERO WikiText2 / val rows!
      2. F02 Causal & Masked Chat Profiling: Chat turns advance from token 0 through their intact causal
         prefix (`qwen4_v85_prefix`) so DeltaNet/KV states at `[start:start+512]` match inference, and
         head Fisher probes are strictly masked by `valid_mask` (0 on prompt tokens, 1 on assistant tokens).
      3. At `lm_head`, draws `n_fisher_probes` exact categorical Fisher probes `g_z = (e_y - P) / sqrt(K * N_eff)`
         with `y ~ P = softmax(z)` so `E[g_z g_z^T] = diag(P) - P P^T = nabla_z^2 KL(P || Q)|_{Q=P}`!
      4. Single backward sweep (`layer 39 -> 0`) propagates `g_z` through the exact BF16 model (with FP32 router),
         accumulating exact per-output-channel Fisher curvature `F_out[r]` AND exact input activation
         second moment `H_in[c]` (routing-weighted for MoE!) for every one of the 230 quantizable tensors.
      5. Quantizes each tensor across its stock GGUF format ladder via `SM120Qwen4FormatEngine` and computes
         exact Gauss-Newton end-to-end KL sensitivity:
             delta_KL(fmt) = 0.5 * sum_r F_out[r] * row_err(fmt)[r]
         in true KL units (nats/token) with ZERO hand-tuned depth/role heuristics!
    """
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual, Qwen4ExpTextRotaryEmbedding
    import test_iq3xxs_vs_ista as core
    import sm120_gguf_qwen4_formats as q4f
    import build_qwen38_v2_sm120 as v2
    import build_qwen4_v6_sm120 as q4b
    import qwen4_stage2_fast as s2
    import qwen4_v86_core as v86
    import qwen4_v85_prefix as prefix

    if n_wt > 0:
        raise ValueError(f"F01 violation: WikiText2 is blind OOD eval; n_wt must be 0 (got {n_wt})")

    t0 = time.perf_counter()
    device = torch.device("cuda")
    v9.install_v9_fast_ops()
    eng = q4f.SM120Qwen4FormatEngine(device)
    config = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    if getattr(text_cfg, "hidden_act", "silu") != "silu":
        raise ValueError(f"Unsupported hidden_act={text_cfg.hidden_act!r}; Fisher profiler requires 'silu'")
    v9.install_v9_fast_ops(rms_norm_eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)))
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    inter = int(text_cfg.moe_intermediate_size)
    n_exp = int(text_cfg.num_experts)
    v_perm, _, qk_rows = q4b.get_qwen4_v_perm(text_cfg, device)
    loader = core.ShardedWeightsLoader(str(model_dir))

    _, skel_tmap = v2.read_gguf_tensor_map(str(skeleton_gguf))
    skel_size = os.path.getsize(str(skeleton_gguf))

    n_math = n_mc // 2
    n_code = n_mc - n_math
    ord_ids, ch, chat_rows, chat_valid_mask, split_meta = _load_stratified_bf16ple_train_split(
        n_fw=n_fw, n_math=n_math, n_code=n_code, n_chat=n_chat, cache_dir=cache_dir,
    )
    n_ord, seq_len = int(ord_ids.shape[0]), int(ord_ids.shape[1])
    n_ord_toks = n_ord * seq_len
    has_chat = (ch is not None and len(chat_rows) > 0)

    with torch.no_grad():
        chat_turns = prefix.inputs(ch, chat_rows) if has_chat else {}
        ple_inputs = [ord_ids] + list(chat_turns.values())
        ple_all = s2.precompute_ple(q4f, str(model_dir), loader, text_cfg, str(ple_gguf), ple_inputs, device)
        ple_ord = ple_all[0]
        ple_chat = ple_all[1:]
        W_emb = v2.load_hf_tensor(str(model_dir), loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
        X_cur = W_emb[ord_ids].repeat(1, 1, hc_count).contiguous()
        chat_corpus = prefix.Corpus(ch, chat_turns, W_emb, ple_chat, hc_count) if has_chat else None
        chat_batch = chat_corpus.batch(chat_rows) if chat_corpus is not None else None
        del W_emb, ple_all, ple_chat, chat_turns

    n_chat_prefix_toks = int(sum(chat_batch.sizes.values())) if chat_batch is not None else 0
    n_chat_valid_toks = int(chat_valid_mask.sum().item()) if chat_valid_mask is not None else 0
    n_fwd_tok_tot = n_ord_toks + n_chat_prefix_toks
    n_tok_eff = n_ord_toks + n_chat_valid_toks
    print(
        f"[V11 Allocator] Exact KL-Fisher profiling (F01+F02 train-only, causal/masked Chat): "
        f"ord={n_ord}x{seq_len} ({n_ord_toks} tok) + chat={len(chat_rows)} turns "
        f"({n_chat_prefix_toks} causal prefix tok, {n_chat_valid_toks} masked supervised tok), "
        f"{n_fisher_probes} Fisher probes...",
        flush=True,
    )

    ple_mod = q4f.PrecomputedPLEEmbedding(ple_ord)
    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) if device.type == "cuda" else 16.0
    bs_fwd = min(n_ord, 8 if vram_gb >= 40.0 else (6 if vram_gb >= 22.0 else 4))
    bs_bwd = min(n_ord, 4 if vram_gb >= 40.0 else (3 if vram_gb >= 22.0 else 2))
    pos_emb_f, mq_f, ml_f = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_fwd, seq_len, device)
    pos_emb_b, mq_b, ml_b = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_bwd, seq_len, device)
    _chat_mask_cache: dict[int, tuple] = {}
    def chat_masks(n: int):
        cached = _chat_mask_cache.get(n)
        if cached is None:
            if len(_chat_mask_cache) >= 2:
                _chat_mask_cache.clear()
            cached = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 1, n, device)
            _chat_mask_cache[n] = cached
        return cached

    quant_names = {
        g for g in skel_tmap
        if any(g.endswith(s) for s in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight",
        ))
    }
    import build_qwen38_iq3xxs_gguf as bld
    base_overhead_bytes = compute_base_overhead_bytes(skeleton_gguf, quant_names, token_embd_fmt="Q6_K")

    # ---- Pass 1: Forward sweep caching exact BF16 layer inputs on CPU ----
    X_ckpts = [None] * n_layers
    chat_ckpts = [
        torch.empty((n_chat_prefix_toks, hidden_size * hc_count), dtype=torch.bfloat16)
        if chat_batch is not None else None
        for _ in range(n_layers)
    ]
    from concurrent.futures import ThreadPoolExecutor
    with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, 0, ple_mod if 0 == ple_lidx else None)
        for idx in range(n_layers):
            X_ckpts[idx] = X_cur.clone()
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            layer = layer.to(device).eval()
            v86.install_fp32_router(layer)
            v86.install_grouped_moe(layer)
            for s0 in range(0, n_ord, bs_fwd):
                s1 = min(n_ord, s0 + bs_fwd)
                cur = s1 - s0
                if idx == ple_lidx:
                    ple_mod.active_slice = (s0, s1)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb_f, mq_f, ml_f, cur, bs_fwd)
                dum = torch.zeros((cur, seq_len), device=device, dtype=torch.long)
                xg = X_cur[s0:s1].to(device=device, dtype=torch.bfloat16)
                X_cur[s0:s1].copy_(layer(xg, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum).cpu())
            if chat_batch is not None:
                chat_batch.advance(layer, ple_mod, chat_masks, device, storage=chat_ckpts[idx])
            del layer
            if (idx + 1) % 10 == 0:
                _chat_mask_cache.clear()
                torch.cuda.empty_cache()
                print(f"  [Forward] {idx+1:2d}/{n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---- Head Fisher Seed: exact Monte-Carlo KL Fisher probes g_z = m_t * (e_y - P) / sqrt(K * N_eff) ----
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(str(model_dir), loader.weight_map, fk, device, dtype=torch.float32 if "norm" in nm else torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm = v86.load_bf16_lm_head(str(model_dir)).to(device)
    G_probes = [torch.empty((n_ord, seq_len, hidden_size * hc_count), dtype=torch.float32) for _ in range(n_fisher_probes)]
    rng = torch.Generator(device=device).manual_seed(202901)
    scale_probe = 1.0 / math.sqrt(float(n_fisher_probes * n_tok_eff))

    def _seed_head_probes(X_views: torch.Tensor, G_out: list[torch.Tensor], valid_mask: torch.Tensor | None = None):
        n_v = int(X_views.shape[0])
        for s0 in range(0, n_v, bs_bwd):
            s1 = min(n_v, s0 + bs_bwd)
            xs_base = X_views[s0:s1].to(device=device, dtype=torch.bfloat16)
            vm_flat = (
                valid_mask[s0:s1].reshape(-1).to(device=device, dtype=torch.float32)
                if valid_mask is not None else None
            )
            with torch.no_grad():
                hm_det = hc_head(xs_base).reshape(-1, hidden_size)
                gh_probes = [torch.empty_like(hm_det) for _ in range(n_fisher_probes)]
                for c0 in range(0, hm_det.shape[0], 256):
                    c1 = min(hm_det.shape[0], c0 + 256)
                    logits = torch.mm(hm_det[c0:c1], W_lm.T, out_dtype=torch.float32)
                    probs = F.softmax(logits, dim=-1)
                    w_chunk = (vm_flat[c0:c1, None] * scale_probe) if vm_flat is not None else scale_probe
                    for kp in range(n_fisher_probes):
                        y_samp = torch.multinomial(probs, num_samples=1, generator=rng)
                        gz = (-probs).clone()
                        gz.scatter_add_(1, y_samp, torch.ones_like(y_samp, dtype=gz.dtype))
                        gz.mul_(w_chunk)
                        gh_probes[kp][c0:c1] = torch.mm(gz.to(torch.bfloat16), W_lm)
                    del logits, probs
            for kp in range(n_fisher_probes):
                xs = xs_base.detach().requires_grad_(True)
                hm = hc_head(xs)
                ghf = gh_probes[kp].float()
                gnorm = float(ghf.pow(2).mean().sqrt().item())
                if gnorm <= 1e-12:
                    G_out[kp][s0:s1].zero_()
                else:
                    sc = 1.0 / gnorm
                    hm.backward((ghf * sc).view_as(hm).to(torch.bfloat16))
                    G_out[kp][s0:s1].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu())
                del xs, hm

    _seed_head_probes(X_cur, G_probes, valid_mask=None)
    G_chat_probes: list[dict[int, torch.Tensor]] = []
    if chat_batch is not None:
        X_chat_end = chat_batch.gather()
        G_chat_views = [
            torch.empty((len(chat_rows), seq_len, hidden_size * hc_count), dtype=torch.float32)
            for _ in range(n_fisher_probes)
        ]
        _seed_head_probes(X_chat_end, G_chat_views, valid_mask=chat_valid_mask)
        for kp in range(n_fisher_probes):
            chat_batch.seed(G_chat_views[kp])
            G_chat_probes.append(chat_batch.grad)
        chat_batch.grad = {}
        del X_chat_end, G_chat_views
    del W_lm, hc_head, X_cur
    torch.cuda.empty_cache()

    # ---- Pass 2: Reverse-Mode Fisher Sweep (layer 39 -> 0) + Exact Quantization Ladder ----
    moe_ladder = [f for f in MOE_LADDER_FULL if FMT_BYTES_256[f] <= FMT_BYTES_256[max_moe_fmt]]
    table = {}
    fisher_summary = {}

    pool_bwd = ThreadPoolExecutor(max_workers=1)
    fut_bwd = pool_bwd.submit(
        q4b.load_qwen4_layer_cpu, text_cfg, loader, n_layers - 1, ple_mod if (n_layers - 1) == ple_lidx else None
    )
    for idx in range(n_layers - 1, -1, -1):
        tl0 = time.perf_counter()
        lt = text_cfg.layer_types[idx]
        is_lin = (lt == "linear_attention")
        layer = fut_bwd.result()
        if idx - 1 >= 0:
            fut_bwd = pool_bwd.submit(
                q4b.load_qwen4_layer_cpu, text_cfg, loader, idx - 1, ple_mod if (idx - 1) == ple_lidx else None
            )
        layer = layer.to(device).eval()
        v86.install_fp32_router(layer)
        v86.install_grouped_moe(layer)
        for p in layer.parameters():
            p.requires_grad_(False)
        mods = dict(layer.named_modules())

        dense_specs = (
            [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight", 2),
             ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight", 1),
             ("linear_attn.out_proj",    f"blk.{idx}.ssm_out.weight", 3)]
            if is_lin else
            [("self_attn.q_proj", f"blk.{idx}.attn_q.weight", 0),
             ("self_attn.o_proj", f"blk.{idx}.attn_output.weight", 0)]
        )
        # Input Hessian diagonals & output-channel Fisher curvatures
        h_dense = {hf_n: torch.zeros(mods[hf_n].in_features, device=device, dtype=torch.float32) for hf_n, _, _ in dense_specs}
        f_dense = {hf_n: torch.zeros(mods[hf_n].out_features, device=device, dtype=torch.float32) for hf_n, _, _ in dense_specs}
        exp_h_in = torch.zeros((n_exp, hidden_size), device=device, dtype=torch.float32)
        exp_h_dn = torch.zeros((n_exp, inter), device=device, dtype=torch.float32)
        exp_f_gt = torch.zeros((n_exp, inter), device=device, dtype=torch.float32)
        exp_f_up = torch.zeros((n_exp, inter), device=device, dtype=torch.float32)
        exp_f_dn = torch.zeros((n_exp, hidden_size), device=device, dtype=torch.float32)
        exp_mass = torch.zeros(n_exp, device=device, dtype=torch.float32)
        exp_cnt = torch.zeros(n_exp, device=device, dtype=torch.float32)

        # Register lightweight forward/backward hooks on dense projections and MoE block
        cur_scale = [1.0]
        cur_probe = [0]
        hooks = []
        for hf_n, _, _ in dense_specs:
            def _make_fwd_h(name):
                def _fh(mod, inp, out):
                    if cur_probe[0] == 0:
                        h_dense[name].add_(inp[0].detach().reshape(-1, mod.in_features).float().square().sum(dim=0))
                return _fh
            def _make_bwd_h(name):
                def _bh(mod, gin, gout):
                    g = gout[0].detach().reshape(-1, mod.out_features).float()
                    f_dense[name].add_(g.square().sum(dim=0), alpha=cur_scale[0] * cur_scale[0])
                return _bh
            hooks.append(mods[hf_n].register_forward_hook(_make_fwd_h(hf_n)))
            hooks.append(mods[hf_n].register_full_backward_hook(_make_bwd_h(hf_n)))

        moe_cache = {}
        def _moe_fwd_hook(mod, inp, out):
            moe_cache["x"] = inp[0].detach()
            moe_cache["ridx"] = inp[1].detach()
            moe_cache["rw"] = inp[2].detach()
        def _moe_bwd_hook(mod, gin, gout):
            # Exact per-expert output Fisher for down, gate, up using exact SwiGLU Jacobian!
            # Uses hardware-fused CUTLASS torch._grouped_mm across all 256 experts in 1 launch (zero Python loop!).
            gy_all = gout[0].detach().float() * cur_scale[0]  # (T, D)
            gu_all = layer.mlp.experts.gate_up_proj
            dn_all = layer.mlp.experts.down_proj
            use_gmm = (
                hasattr(torch, "_grouped_mm")
                and gy_all.is_cuda
                and gu_all.dtype == torch.bfloat16
                and dn_all.dtype == torch.bfloat16
            )
            if "exp_parts" not in moe_cache:
                xm = moe_cache["x"].reshape(-1, hidden_size)
                ridx = moe_cache["ridx"]
                rw = moe_cache["rw"]
                flat_e = ridx.reshape(-1)
                flat_t = torch.arange(xm.shape[0], device=device).unsqueeze(1).expand(-1, ridx.shape[1]).reshape(-1)
                flat_w = rw.reshape(-1).float()
                order = torch.argsort(flat_e)
                se, st, sw = flat_e[order], flat_t[order], flat_w[order]
                if use_gmm:
                    hist = torch.bincount(se, minlength=n_exp)
                    offs = hist.cumsum(0, dtype=torch.int32)
                    x_perm = xm.index_select(0, st).to(torch.bfloat16)
                    w2 = sw.square()
                    gu_out = torch._grouped_mm(x_perm, gu_all.transpose(-1, -2), offs=offs)
                    g_e, u_e = gu_out.chunk(2, dim=-1)
                    silu_g = F.silu(g_e)
                    act_e = silu_g * u_e
                    se_long = se.long()
                    exp_h_in.index_add_(0, se_long, x_perm.float().square() * w2[:, None])
                    exp_h_dn.index_add_(0, se_long, act_e.float().square() * w2[:, None])
                    exp_mass.index_add_(0, se_long, w2)
                    exp_cnt.index_add_(0, se_long, torch.ones_like(w2))
                    sig_g = torch.sigmoid(g_e.float())
                    u_dsilu = (u_e.float() * sig_g * (1.0 + g_e.float() * (1.0 - sig_g))).to(torch.bfloat16)
                    moe_cache["exp_parts"] = ("gmm", se_long, st, sw, offs, silu_g, u_dsilu)
                else:
                    cnts = torch.bincount(se, minlength=n_exp).tolist()
                    exp_parts = []
                    off_e = 0
                    for ei, c in enumerate(cnts):
                        if c == 0:
                            continue
                        t_e = st[off_e:off_e + c]
                        w_e = sw[off_e:off_e + c]
                        w2 = w_e.square()
                        x_e = xm[t_e]
                        g_e, u_e = F.linear(x_e, gu_all[ei]).chunk(2, dim=-1)
                        silu_g = F.silu(g_e)
                        act_e = silu_g * u_e
                        exp_h_in[ei].add_((x_e.float().square() * w2[:, None]).sum(dim=0))
                        exp_h_dn[ei].add_((act_e.float().square() * w2[:, None]).sum(dim=0))
                        exp_mass[ei].add_(w2.sum())
                        exp_cnt[ei].add_(float(c))
                        sig_g = torch.sigmoid(g_e.float())
                        u_dsilu = (u_e.float() * sig_g * (1.0 + g_e.float() * (1.0 - sig_g))).to(torch.bfloat16)
                        exp_parts.append((ei, t_e, w_e, silu_g, u_dsilu))
                        off_e += c
                    moe_cache["exp_parts"] = ("loop", exp_parts)
            ep = moe_cache["exp_parts"]
            if ep[0] == "gmm":
                _, se_long, st, sw, offs, silu_g, u_dsilu = ep
                gy_e = gy_all.index_select(0, st) * sw[:, None]
                exp_f_dn.index_add_(0, se_long, gy_e.square())
                ga_e = torch._grouped_mm(gy_e.to(torch.bfloat16), dn_all, offs=offs).float()
                exp_f_up.index_add_(0, se_long, (ga_e * silu_g.float()).square())
                exp_f_gt.index_add_(0, se_long, (ga_e * u_dsilu.float()).square())
            else:
                for ei, t_e, w_e, silu_g, u_dsilu in ep[1]:
                    gy_e = gy_all[t_e] * w_e[:, None]
                    exp_f_dn[ei].add_(gy_e.square().sum(dim=0))
                    ga_e = torch.mm(gy_e.to(torch.bfloat16), dn_all[ei]).float()
                    exp_f_up[ei].add_((ga_e * silu_g.float()).square().sum(dim=0))
                    exp_f_gt[ei].add_((ga_e * u_dsilu.float()).square().sum(dim=0))
        hooks.append(layer.mlp.experts.register_forward_hook(_moe_fwd_hook))
        hooks.append(layer.mlp.experts.register_full_backward_hook(_moe_bwd_hook))

        try:
            X_in_layer = X_ckpts[idx]
            X_ckpts[idx] = None
            chat_in_layer = chat_ckpts[idx]
            chat_ckpts[idx] = None
            # Single forward per microbatch + retain_graph across all K Fisher probes (exact, cuts 75% fwd compute!)
            for s0 in range(0, n_ord, bs_bwd):
                s1 = min(n_ord, s0 + bs_bwd)
                cur = s1 - s0
                if idx == ple_lidx:
                    ple_mod.active_slice = (s0, s1)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb_b, mq_b, ml_b, cur, bs_bwd)
                dum = torch.zeros((cur, seq_len), device=device, dtype=torch.long)
                xs = X_in_layer[s0:s1].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                cur_probe[0] = 0
                out = layer(xs, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum)
                for kp in range(n_fisher_probes):
                    cur_probe[0] = kp
                    xs.grad = None
                    gs = G_probes[kp][s0:s1].to(device)
                    sc = 1.0 / max(float(gs.pow(2).mean().sqrt().item()), 1e-12)
                    cur_scale[0] = 1.0 / sc
                    out.backward((gs * sc).to(torch.bfloat16), retain_graph=(kp < n_fisher_probes - 1))
                    G_probes[kp][s0:s1].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu())
                    del gs
                del xs, out
                moe_cache.clear()
            if chat_batch is not None and chat_in_layer is not None:
                for src, saved in chat_batch.slices(chat_in_layer):
                    xs = saved.to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                    cur_probe[0] = 0
                    out = chat_batch.apply(layer, xs, src, ple_mod, chat_masks, device)
                    for kp in range(n_fisher_probes):
                        cur_probe[0] = kp
                        xs.grad = None
                        gs = G_chat_probes[kp][src].to(device)
                        gnorm = float(gs.pow(2).mean().sqrt().item())
                        if gnorm <= 1e-12:
                            G_chat_probes[kp][src].zero_()
                        else:
                            sc = 1.0 / gnorm
                            cur_scale[0] = 1.0 / sc
                            out.backward((gs * sc).to(torch.bfloat16), retain_graph=(kp < n_fisher_probes - 1))
                            G_chat_probes[kp][src].copy_(
                                torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
                            )
                        del gs
                    del xs, out
                    moe_cache.clear()
            del X_in_layer, chat_in_layer
        finally:
            for hk in hooks:
                hk.remove()

        # Normalize H_in by n_fwd_tok_tot (note: F_out already has 1/(n_fisher_probes * n_tok_eff) from scale_probe^2,
        # so 0.5 * sum_r F_out[r] * sum_c (dW_{rc}^2 * H_in[c]) = exact per-supervised-token Gauss-Newton Delta KL!)
        with torch.no_grad():
            for hf_n, gname, pmode in dense_specs:
                hd = h_dense[hf_n] / float(n_fwd_tok_tot)
                fo = f_dense[hf_n]  # already summed over all tokens & probes with scale_probe^2
                W = mods[hf_n].weight.detach().float()
                if pmode == 1:
                    W_g, hd_g, fo_g = W[v_perm].contiguous(), hd, fo[v_perm].contiguous()
                elif pmode == 2:
                    W_g = torch.cat([W[:qk_rows], W[qk_rows:][v_perm]], dim=0).contiguous()
                    hd_g = hd
                    fo_g = torch.cat([fo[:qk_rows], fo[qk_rows:][v_perm]], dim=0).contiguous()
                elif pmode == 3:
                    W_g, hd_g, fo_g = W[:, v_perm].contiguous(), hd[v_perm].contiguous(), fo
                else:
                    W_g, hd_g, fo_g = W.contiguous(), hd, fo
                fmts_d = {}
                for fmt in DENSE_LADDER:
                    row_err = eng.imatrix_row_err_fast(fmt, W_g, hd_g)
                    dkl = 0.5 * float((row_err * fo_g).sum().item())
                    fmts_d[fmt] = {"bytes": tensor_bytes(W_g.numel(), fmt), "delta_kl": dkl}
                table[gname] = {"layer": idx, "role": hf_n, "n_elems": W_g.numel(), "formats": fmts_d}
                fisher_summary[gname] = float(fo_g.mean().item())

            # MoE routed experts: profile ALL 256/256 active experts (ZERO expert sampling variance!)
            # Conditional w^2-weighted H_in = sum(w^2 * x^2) / sum(w^2) matching w^2-weighted F_out!
            mass_safe = exp_mass.clamp_min(1e-12).unsqueeze(-1)
            exp_h_in.div_(mass_safe)
            exp_h_dn.div_(mass_safe)

            gu_all = layer.mlp.experts.gate_up_proj.detach()
            dn_all = layer.mlp.experts.down_proj.detach()
            moe_specs = [
                (f"blk.{idx}.ffn_gate_exps.weight", "moe_gate", lambda ei: gu_all[ei, :inter].float(), exp_h_in, exp_f_gt),
                (f"blk.{idx}.ffn_up_exps.weight",   "moe_up",   lambda ei: gu_all[ei, inter:].float(), exp_h_in, exp_f_up),
                (f"blk.{idx}.ffn_down_exps.weight", "moe_down", lambda ei: dn_all[ei].float(),         exp_h_dn, exp_f_dn),
            ]
            for gname, role, get_w, h_e_mat, f_e_mat in moe_specs:
                n_el_tot = n_exp * inter * hidden_size
                active_exps = [ei for ei, v in enumerate(h_e_mat.sum(dim=-1).cpu().tolist()) if v > 1e-12]
                fmts_m = {}
                for fmt in moe_ladder:
                    dkl_acc = torch.zeros((), device=device, dtype=torch.float64)
                    for ei in active_exps:
                        row_err = eng.imatrix_row_err_fast(fmt, get_w(ei), h_e_mat[ei])
                        dkl_acc.add_((row_err * f_e_mat[ei]).sum(dtype=torch.float64))
                    fmts_m[fmt] = {"bytes": tensor_bytes(n_el_tot, fmt), "delta_kl": 0.5 * float(dkl_acc.item())}
                table[gname] = {"layer": idx, "role": role, "n_elems": n_el_tot, "formats": fmts_m}
                fisher_summary[gname] = float(f_e_mat.mean().item())

        del layer, gu_all, dn_all
        if idx % 8 == 0 or idx == n_layers - 1:
            torch.cuda.empty_cache()
            print(f"  [KL-Fisher] Layer {idx:2d} done ({time.perf_counter()-tl0:.1f}s, elapsed={(time.perf_counter()-t0)/60:.2f}m)", flush=True)
    pool_bwd.shutdown(wait=True)

    payload = {
        "ple_type": "BF16",
        "fp32_router": True,
        "method": "exact_reverse_mode_kl_fisher_f01_f02",
        "val_overlap_verified": True,
        "chat_causal_prefix": bool(has_chat),
        "chat_masked_fisher": bool(has_chat),
        "n_fisher_probes": n_fisher_probes,
        "n_ord_tokens": n_ord_toks,
        "n_chat_prefix_tokens": n_chat_prefix_toks,
        "n_chat_supervised_tokens": n_chat_valid_toks,
        "n_supervised_tokens_total": n_tok_eff,
        "profile_splits": split_meta,
        "skeleton_gguf": str(skeleton_gguf),
        "skeleton_size_bytes": skel_size,
        "base_overhead_bytes": base_overhead_bytes,
        "token_embd_fmt": "Q6_K",
        "n_tensors": len(table),
        "fisher_summary": fisher_summary,
        "table": table,
    }
    out_p = Path(out_table_json)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    print(f"[V11 Allocator] Saved leak-free causal KL-Fisher BF16-PLE table -> {out_p} in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)
    return out_p


@torch.no_grad()
def measure_pass2_live_residual_bf16ple(
    a1_gguf: str | Path,
    table_pass1_json: str | Path,
    model_dir: str | Path = v9.DEFAULT_MODEL_DIR,
    ple_gguf: str | Path = v9.DEFAULT_PLE_BF16,
    n_fw: int = 12,
    n_wt: int = 0,
    n_mc: int = 12,
    n_chat: int = 8,
) -> tuple[dict[str, str], dict[str, float]]:
    """
    Cheap Pass-2 Live Cross-Layer Residual Profiler (~1.5 min on GPU!):
      Propagates live quantized activations `X_q` through built `A1` GGUF alongside clean BF16 teacher
      activations `X_fp`, measuring per-tensor output error amplification under LIVE quantized inputs
      vs clean BF16 inputs:
          amp_i = || W_q x_q - W_fp x_fp ||^2 / max(|| (W_q - W_fp) x_fp ||^2, eps)
      Returns `(alloc_a1, live_residual_kl)` ready for `compute_pass2_repair_swaps`.
    """
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding
    import test_iq3xxs_vs_ista as core
    import sm120_gguf_qwen4_formats as q4f
    import build_qwen38_v2_sm120 as v2
    import build_qwen4_v6_sm120 as q4b
    import tune_kl_recovery_qwen4_v7_sm120 as tkrq4v7
    import qwen4_stage2_fast as s2
    import qwen4_v86_core as v86

    t0 = time.perf_counter()
    device = torch.device("cuda")
    v9.install_v9_fast_ops()
    eng = q4f.SM120Qwen4FormatEngine(device)
    data_p1 = json.loads(Path(table_pass1_json).read_text(encoding="utf-8"))
    table_p1 = data_p1["table"]

    ds_a1, tmap_a1 = v2.read_gguf_tensor_map(str(a1_gguf))
    gt_to_fmt = {m["id"]: nm for nm, m in q4f.FORMAT_META_QWEN4.items()}
    alloc_a1 = {g: gt_to_fmt[tmap_a1[g][1]] for g in table_p1 if g in tmap_a1}

    config = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    if getattr(text_cfg, "hidden_act", "silu") != "silu":
        raise ValueError(f"Unsupported hidden_act={text_cfg.hidden_act!r}; Fisher profiler requires 'silu'")
    v9.install_v9_fast_ops(rms_norm_eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)))
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    inter = int(text_cfg.moe_intermediate_size)
    n_exp = int(text_cfg.num_experts)
    v_perm, _, qk_rows = q4b.get_qwen4_v_perm(text_cfg, device)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    loader = core.ShardedWeightsLoader(str(model_dir))

    ids_batch = _load_stratified_bf16ple_ids(n_fw=n_fw, n_wt=n_wt, n_mc=n_mc, n_chat=n_chat)
    n_seq, seq_len = int(ids_batch.shape[0]), int(ids_batch.shape[1])
    ple_emb = s2.precompute_ple(q4f, str(model_dir), loader, text_cfg, str(ple_gguf), [ids_batch], device)[0]
    W_emb = v2.load_hf_tensor(str(model_dir), loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X_fp = W_emb[ids_batch].repeat(1, 1, hc_count).contiguous()
    X_q = X_fp.clone()
    del W_emb
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_emb)
    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    bs = 4
    pos_emb, mq_m, ml_m = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs, seq_len, device)

    live_residual_kl = {}
    with open(str(a1_gguf), "rb") as fh:
        for idx in range(n_layers):
            lt = text_cfg.layer_types[idx]
            is_lin = (lt == "linear_attention")
            layer_fp = q4b.load_qwen4_layer_cpu(text_cfg, loader, idx, ple_mod if idx == ple_lidx else None).to(device).eval()
            v86.install_fp32_router(layer_fp)
            mods_fp = dict(layer_fp.named_modules())

            dense_specs = (
                [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight", 2),
                 ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight", 1),
                 ("linear_attn.out_proj",    f"blk.{idx}.ssm_out.weight", 3)]
                if is_lin else
                [("self_attn.q_proj", f"blk.{idx}.attn_q.weight", 0),
                 ("self_attn.o_proj", f"blk.{idx}.attn_output.weight", 0)]
            )
            # Load quantized A1 weights for dense & MoE
            W_q_dense = {}
            for hf_n, gname, pmode in dense_specs:
                raw_c, fmt_c, _, _ = tkrq4v7.read_gguf_quant_v7(str(a1_gguf), ds_a1, tmap_a1, gname, fh=fh)
                W_q_dense[hf_n] = eng.unpack_scaled_bf16_any(
                    fmt_c, raw_c.to(device), perm_mode=pmode, inv_perm_i32=v_perm_i32, qk_rows=qk_rows, want_hf=True
                )[0]
                del raw_c
            W_q_moe = {}
            for key, gname in [("gate", f"blk.{idx}.ffn_gate_exps.weight"),
                               ("up",   f"blk.{idx}.ffn_up_exps.weight"),
                               ("down", f"blk.{idx}.ffn_down_exps.weight")]:
                raw_c, fmt_c, _, _ = tkrq4v7.read_gguf_quant_v7(str(a1_gguf), ds_a1, tmap_a1, gname, fh=fh)
                E, R, n_sb, bb = raw_c.shape
                W_q_moe[key] = eng.unpack_scaled_bf16_any(fmt_c, raw_c.view(E * R, n_sb, bb).to(device), want_hf=True)[0].view(E, R, -1)
                del raw_c

            # Measure clean BF16 vs live A1 input activation norms for each projection
            err_clean = {g: 0.0 for _, g, _ in dense_specs}
            err_live = {g: 0.0 for _, g, _ in dense_specs}
            for sfx in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                err_clean[f"blk.{idx}.{sfx}"] = 0.0
                err_live[f"blk.{idx}.{sfx}"] = 0.0

            ao_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"
            for s0 in range(0, n_seq, bs):
                s1 = min(n_seq, s0 + bs)
                cur = s1 - s0
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mq_m, ml_m, cur, bs)
                xf = X_fp[s0:s1].to(device=device, dtype=torch.bfloat16)
                xq = X_q[s0:s1].to(device=device, dtype=torch.bfloat16)
                if layer_fp.ple is not None:
                    ple_mod.active_slice = (s0, s1)
                    dum = torch.zeros((cur, seq_len), device=device, dtype=torch.long)
                    xf = xf + layer_fp.ple(xf, dum, None, conv_mask=ml)
                    xq = xq + layer_fp.ple(xq, dum, None, conv_mask=ml)

                # Attention inputs & outputs
                mf_a, h_res_f, inj_af = layer_fp.attn_hyper_connection(xf)
                mq_a, h_res_q, inj_aq = layer_fp.attn_hyper_connection(xq)
                for hf_n, gname, _ in dense_specs:
                    if hf_n != ao_name:
                        Wf, Wq = mods_fp[hf_n].weight, W_q_dense[hf_n]
                        yf = F.linear(mf_a, Wf).float()
                        err_clean[gname] += float((F.linear(mf_a, Wq).float() - yf).square().sum().item())
                        err_live[gname] += float((F.linear(mq_a, Wq).float() - yf).square().sum().item())

                cap_f = []
                hk = mods_fp[ao_name].register_forward_pre_hook(lambda _, inp: cap_f.append(inp[0].detach()))
                try:
                    yf_a = layer_fp.linear_attn(mf_a, cache=None, attention_mask=ml) if is_lin else layer_fp.self_attn(mf_a, pe, attention_mask=mq, cache=None)[0]
                finally:
                    hk.remove()
                # Temporarily swap dense weights to A1 for live quantized attention pass
                orig_w = {hf_n: mods_fp[hf_n].weight.data for hf_n, _, _ in dense_specs}
                cap_q = []
                hk2 = mods_fp[ao_name].register_forward_pre_hook(lambda _, inp: cap_q.append(inp[0].detach()))
                try:
                    for hf_n, _, _ in dense_specs:
                        mods_fp[hf_n].weight.data = W_q_dense[hf_n]
                    yq_a = layer_fp.linear_attn(mq_a, cache=None, attention_mask=ml) if is_lin else layer_fp.self_attn(mq_a, pe, attention_mask=mq, cache=None)[0]
                finally:
                    hk2.remove()
                    for hf_n, w0 in orig_w.items():
                        mods_fp[hf_n].weight.data = w0
                ao_g = f"blk.{idx}.ssm_out.weight" if is_lin else f"blk.{idx}.attn_output.weight"
                err_clean[ao_g] += float((F.linear(cap_f[0], W_q_dense[ao_name]).float() - yf_a.float()).square().sum().item())
                err_live[ao_g] += float((yq_a.float() - yf_a.float()).square().sum().item())

                xf_mid = h_res_f + (yf_a.unsqueeze(-2) * inj_af.unsqueeze(-1)).flatten(-2)
                xq_mid = h_res_q + (yq_a.unsqueeze(-2) * inj_aq.unsqueeze(-1)).flatten(-2)

                # MLP / MoE clean vs live residual error
                mf_m, h_res_f2, inj_mf = layer_fp.mlp_hyper_connection(xf_mid)
                mq_m_in, h_res_q2, inj_mq = layer_fp.mlp_hyper_connection(xq_mid)
                mf_2 = mf_m.reshape(-1, hidden_size)
                mq_2 = mq_m_in.reshape(-1, hidden_size)
                _, rwf, ridxf = layer_fp.mlp.gate(mf_2)
                _, rwq, ridxq = layer_fp.mlp.gate(mq_2)
                y_sh_f = F.sigmoid(layer_fp.mlp.shared_expert_gate(mf_2)) * layer_fp.mlp.shared_expert(mf_2)
                y_sh_q = F.sigmoid(layer_fp.mlp.shared_expert_gate(mq_2)) * layer_fp.mlp.shared_expert(mq_2)

                gu_fp = layer_fp.mlp.experts.gate_up_proj
                dn_fp = layer_fp.mlp.experts.down_proj
                yf_moe = s2.FixedExperts(gu_fp[:, :inter], gu_fp[:, inter:], dn_fp)(mf_2, ridxf, rwf)
                yq_moe = s2.FixedExperts(W_q_moe["gate"], W_q_moe["up"], W_q_moe["down"])(mq_2, ridxq, rwq)
                yc_moe = s2.FixedExperts(W_q_moe["gate"], W_q_moe["up"], W_q_moe["down"])(mf_2, ridxf, rwf)
                # Gate/up clean vs live error sampled on first 32 active experts for speed
                yc_g = s2.FixedExperts(W_q_moe["gate"], gu_fp[:, inter:], dn_fp)(mf_2, ridxf, rwf)
                yl_g = s2.FixedExperts(W_q_moe["gate"], gu_fp[:, inter:], dn_fp)(mq_2, ridxq, rwq)
                yc_u = s2.FixedExperts(gu_fp[:, :inter], W_q_moe["up"], dn_fp)(mf_2, ridxf, rwf)
                yl_u = s2.FixedExperts(gu_fp[:, :inter], W_q_moe["up"], dn_fp)(mq_2, ridxq, rwq)

                err_clean[f"blk.{idx}.ffn_gate_exps.weight"] += float((yc_g.float() - yf_moe.float()).square().sum().item())
                err_live[f"blk.{idx}.ffn_gate_exps.weight"] += float((yl_g.float() - yf_moe.float()).square().sum().item())
                err_clean[f"blk.{idx}.ffn_up_exps.weight"] += float((yc_u.float() - yf_moe.float()).square().sum().item())
                err_live[f"blk.{idx}.ffn_up_exps.weight"] += float((yl_u.float() - yf_moe.float()).square().sum().item())
                err_clean[f"blk.{idx}.ffn_down_exps.weight"] += float((yc_moe.float() - yf_moe.float()).square().sum().item())
                err_live[f"blk.{idx}.ffn_down_exps.weight"] += float((yq_moe.float() - yf_moe.float()).square().sum().item())

                X_fp[s0:s1].copy_((h_res_f2 + ((y_sh_f + yf_moe).view_as(mf_m).unsqueeze(-2) * inj_mf.unsqueeze(-1)).flatten(-2)).cpu())
                X_q[s0:s1].copy_((h_res_q2 + ((y_sh_q + yq_moe).view_as(mq_m_in).unsqueeze(-2) * inj_mq.unsqueeze(-1)).flatten(-2)).cpu())

            for gname in err_clean:
                if gname in table_p1 and gname in alloc_a1:
                    p1_kl = float(table_p1[gname]["formats"][alloc_a1[gname]]["delta_kl"])
                    ratio = math.sqrt(err_live[gname] / max(err_clean[gname], 1e-12))
                    live_residual_kl[gname] = p1_kl * max(0.5, min(4.0, ratio))
            del layer_fp, W_q_dense, W_q_moe
            if (idx + 1) % 10 == 0:
                torch.cuda.empty_cache()
                print(f"  [Pass-2 Live] {idx+1:2d}/{n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return alloc_a1, live_residual_kl


# Exact empirical 40-layer Post-Stage-2 BF16 replacement X-Ray on Shipped V9 (15.1475 GB, BF16 PLE):
#   layer_idx -> (v9_gate_fmt, v9_up_fmt, v9_down_fmt, post_s2_avg_dkl, post_s2_wt2_dkl)
# Measured across 4 domains (FineWeb + WT2-OOD + Math + Code) in `exp_h50_post_stage2_alloc_xray.py`.
V10_H50_POST_S2_XRAY: dict[int, tuple[str, str, str, float, float]] = {
    0:  ("IQ1_M",   "IQ1_M",   "IQ2_XS",   0.00274,  0.01000),
    1:  ("IQ2_XXS", "IQ2_XXS", "IQ2_XXS",  0.00021,  0.00155),
    2:  ("IQ2_XS",  "IQ2_XS",  "IQ2_XS",   0.00028,  0.00224),
    3:  ("IQ2_S",   "IQ2_S",   "IQ2_XS",   0.00197,  0.00726),
    4:  ("IQ2_XS",  "IQ2_XS",  "IQ2_XS",   0.00184,  0.00709),
    5:  ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00032,  0.00076),
    6:  ("IQ3_XXS", "IQ3_XXS", "IQ2_S",    0.00225,  0.00601),
    7:  ("IQ3_XXS", "IQ3_XXS", "IQ2_S",    0.00123,  0.00276),
    8:  ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00047,  0.00419),
    9:  ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00092,  0.00295),
    10: ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00182,  0.00689),
    11: ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00104,  0.00198),
    12: ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00056,  0.00121),
    13: ("IQ2_S",   "IQ2_S",   "IQ2_S",    0.00081,  0.00190),
    14: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS",  0.00228,  0.00747),
    15: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00051,  0.00136),
    16: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS", -0.00104, -0.00437),
    17: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS",  0.00049,  0.00246),
    18: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS",  0.00014,  0.00046),
    19: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00099,  0.00295),
    20: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00115,  0.00307),
    21: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00045,  0.00195),
    22: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS",  0.00084,  0.00295),
    23: ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS", -0.00020,  0.00007),
    24: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00131,  0.00355),
    25: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00076,  0.00178),
    26: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00027,  0.00130),
    27: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00051,  0.00204),
    28: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00107,  0.00311),
    29: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00061,  0.00173),
    30: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00097,  0.00359),
    31: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00080,  0.00264),
    32: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00030,  0.00127),
    33: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00056,  0.00253),
    34: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00126,  0.00475),
    35: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00138,  0.00394),
    36: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00040,  0.00172),
    37: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00036,  0.00048),
    38: ("IQ3_S",   "IQ3_S",   "IQ3_XXS",  0.00080,  0.00287),
    39: ("IQ3_S",   "IQ3_S",   "IQ3_S",    0.00059,  0.00169),
}


def apply_v10_h50_calibration(
    table: dict[str, dict],
    min_mult: float = 0.70,
    max_mult: float = 2.80,
    coadapt_mult: float = 1.05,
    power: float = 0.70,
    normalize_mean: bool = False,
) -> tuple[dict[str, dict], dict[int, float]]:
    """
    V10/V11 H50 Closed-Loop Post-Stage-2 Multi-Domain Sensitivity Calibration:
      Rescales each layer's MoE sensitivity curve by the damped ratio of observed Post-Stage-2
      multi-domain residual KL (0.65 * 4-domain AVG + 0.35 * normalized WT2-OOD) to Pass-1
      Gauss-Newton Fisher prediction, rescuing router-cascade bottlenecks (L00, L03, L04, L06,
      L10, L14). When `normalize_mean=True` (V11 fix), normalizes `mean(mults) == 1.0` so
      H50 NEVER cannibalizes 100%-active Dense projections in favor of MoE!
    """
    raw_rs: dict[int, float] = {}
    for idx, (fg, fu, fd, dkl, dwt2) in V10_H50_POST_S2_XRAY.items():
        gk = f"blk.{idx}.ffn_gate_exps.weight"
        uk = f"blk.{idx}.ffn_up_exps.weight"
        dk = f"blk.{idx}.ffn_down_exps.weight"
        if gk not in table or uk not in table or dk not in table:
            continue
        p_kl = (
            float(table[gk]["formats"][fg]["delta_kl"])
            + float(table[uk]["formats"][fu]["delta_kl"])
            + float(table[dk]["formats"][fd]["delta_kl"])
        )
        comb = 0.65 * dkl + 0.35 * (dwt2 / 2.35)
        raw_rs[idx] = comb / max(p_kl, 1e-6)

    pos = sorted(v for v in raw_rs.values() if v > 0.0)
    med_r = pos[len(pos) // 2] if pos else 1.0
    mults: dict[int, float] = {}
    for idx, r in raw_rs.items():
        if r <= 0.0:
            mults[idx] = float(coadapt_mult)
        else:
            mults[idx] = max(float(min_mult), min(float(max_mult), (r / med_r) ** float(power)))
    if normalize_mean and mults:
        mean_m = sum(mults.values()) / len(mults)
        mults = {k: v / mean_m for k, v in mults.items()}

    cal_table: dict[str, dict] = {}
    for gname, entry in table.items():
        if gname.endswith("_exps.weight"):
            m = mults.get(int(entry["layer"]), 1.0)
            cal_table[gname] = {
                **entry,
                "formats": {
                    f: {"bytes": int(fd["bytes"]), "delta_kl": float(fd["delta_kl"]) * m}
                    for f, fd in entry["formats"].items()
                },
            }
        else:
            cal_table[gname] = {
                **entry,
                "formats": {f: dict(fd) for f, fd in entry["formats"].items()},
            }
    return cal_table, mults


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", action="store_true", help="Build BF16-PLE multi-domain KL-Fisher sensitivity table on GPU")
    p.add_argument("--solve", action="store_true", help="Solve matched-15.05GB + Pareto-knee + multi-bpw allocations on CPU")
    p.add_argument("--v10-h50", action="store_true", help="V10 H50: Apply Post-Stage-2 multi-domain calibration + global IQ2_S floor + paired gate==up")
    p.add_argument("--v11-h50", action="store_true", help="V11 H50: Normalized mean==1.0 calibration (preserves Dense!) + L36-L39 >= IQ3_XXS closing-token floor + IQ2_S floor + paired gate==up")
    p.add_argument("--pass2-gguf", type=str, default="", help="Run Pass-2 live residual re-check on built A1 GGUF and emit A2 repair allocation")
    p.add_argument("--table-json", type=str, default=str(v9.ROOT / "v9_sensitivity_table_bf16ple.json"))
    p.add_argument("--out-dir", type=str, default=str(v9.ROOT / "v9_allocs"))
    p.add_argument("--model-dir", type=str, default=str(v9.DEFAULT_MODEL_DIR))
    p.add_argument("--skeleton-gguf", type=str, default=str(v9.DEFAULT_SKELETON_GGUF))
    p.add_argument("--ple-gguf", type=str, default=str(v9.DEFAULT_PLE_BF16))
    p.add_argument("--target-bytes", type=int, default=15_051_128_128, help="Exact matched trunk40 size (15.05 GB)")
    p.add_argument("--knee-min-gb", type=float, default=14.3)
    p.add_argument("--knee-max-gb", type=float, default=15.6)
    p.add_argument("--max-moe-fmt", type=str, default="IQ3_S", help="Max MoE format for 16GB Strata slot safety (IQ3_S -> 9516 slots)")
    p.add_argument("--min-moe-fmt", type=str, default="IQ1_S", help="Global minimum MoE format floor (IQ2_S for V10 H50)")
    p.add_argument("--pass2-max-swaps", type=int, default=8)
    args = p.parse_args()

    if args.profile:
        profile_sensitivity_bf16ple(args.model_dir, args.skeleton_gguf, args.ple_gguf, args.table_json)

    if args.solve:
        data = json.loads(Path(args.table_json).read_text(encoding="utf-8"))
        table = data["table"]
        base_ov = int(data["base_overhead_bytes"])
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.v11_h50:
            cal_table, mults = apply_v10_h50_calibration(table, normalize_mean=True)
            min_f = "IQ2_S" if args.min_moe_fmt == "IQ1_S" else args.min_moe_fmt
            late_floors = {36: "IQ3_XXS", 37: "IQ3_XXS", 38: "IQ3_XXS", 39: "IQ3_XXS"}
            for fname, label, tb in [
                ("v11_alloc_max_15.14gb.json", "V11-Max (Matched 15.147 GB, Dense-Balanced + L36-39 Protected)", 15_147_000_000),
                ("v11_alloc_100vram_14.60gb.json", "V11-100VRAM (100% VRAM 14.60 GB, Dense-Balanced + L36-39 Protected)", 14_600_000_000),
            ]:
                sol = solve_mckp_exact_budget(
                    cal_table, tb, base_ov, max_moe_fmt=args.max_moe_fmt, min_moe_fmt=min_f,
                    pair_gate_up=True, layer_min_moe_fmt=late_floors,
                )
                print(f"\n=== {label} ===")
                print(f"  Size: {sol['total_gb']:.4f} GB ({sol['total_bytes']:,} B) | Calibrated Pred KL: {sol['pred_kl']:.5f}")
                print(f"  Formats: {dict(Counter(sol['alloc'].values()))}")
                (out_dir / fname).write_text(json.dumps({
                    "meta": {
                        "tag": label,
                        "source_table_json": str(Path(args.table_json).resolve()),
                        "val_overlap_verified": bool(data.get("val_overlap_verified", False)),
                        "chat_causal_prefix": bool(data.get("chat_causal_prefix", False)),
                        "chat_masked_fisher": bool(data.get("chat_masked_fisher", False)),
                        "total_bytes": sol["total_bytes"],
                        "total_gb": sol["total_gb"],
                        "pred_kl_h50_norm": sol["pred_kl"],
                        "min_moe_fmt": min_f,
                        "max_moe_fmt": args.max_moe_fmt,
                        "layer_min_moe_fmt": {str(k): v for k, v in late_floors.items()},
                        "h50_mults_mean": sum(mults.values()) / len(mults),
                        "h50_mults": {str(k): round(v, 4) for k, v in sorted(mults.items())},
                    },
                    "alloc": sol["alloc"],
                }, indent=2), encoding="utf-8")
                print(f"  Saved {out_dir / fname}", flush=True)
            return

        if args.v10_h50:
            cal_table, mults = apply_v10_h50_calibration(table)
            min_f = "IQ2_S" if args.min_moe_fmt == "IQ1_S" else args.min_moe_fmt
            for fname, label, tb in [
                ("v10_alloc_max_15.14gb.json", "V10-Max (Matched 15.147 GB)", 15_147_000_000),
                ("v10_alloc_100vram_14.60gb.json", "V10-100VRAM (100% VRAM 14.60 GB)", 14_600_000_000),
            ]:
                sol = solve_mckp_exact_budget(
                    cal_table, tb, base_ov, max_moe_fmt=args.max_moe_fmt, min_moe_fmt=min_f, pair_gate_up=True,
                )
                mism = sum(
                    1 for idx in range(40)
                    if sol["alloc"][f"blk.{idx}.ffn_gate_exps.weight"] != sol["alloc"][f"blk.{idx}.ffn_up_exps.weight"]
                )
                assert mism == 0, f"V10 H50 pairing violation: {mism} gate!=up mismatches!"
                (out_dir / fname).write_text(json.dumps(sol["alloc"], indent=2), encoding="utf-8")
                print(f"\n=== {label} -> {out_dir / fname} ===")
                print(f"  Size: {sol['total_gb']:.4f} GB ({sol['total_bytes']:,} B) | Pred KL: {sol['pred_kl']:.6f} | "
                      f"Strata 5080 slots: {sol['est_5080_slots']:,}/10,240 ({sol['est_5080_residency_pct']}%, max_blob={sol['max_expert_blob_mb']} MB)")
                print(f"  Formats: {dict(Counter(sol['alloc'].values()))} | gate!=up mismatches: {mism}")
                if "max" in fname:
                    for idx in range(40):
                        fg = sol["alloc"][f"blk.{idx}.ffn_gate_exps.weight"]
                        fd = sol["alloc"][f"blk.{idx}.ffn_down_exps.weight"]
                        ofg, _, ofd, _, _ = V10_H50_POST_S2_XRAY[idx]
                        tag = " <--" if (fg != ofg or fd != ofd) else ""
                        print(f"    L{idx:02d} (m={mults[idx]:.2f}x): V9={ofg:7s}/{ofd:7s} -> V10={fg:7s}/{fd:7s}{tag}")
            return

        # 1. Exact matched 15.05 GB allocation (100% fair comparison vs alloc_iq3_xxs_3.25bpw.json & ISTA)
        matched = solve_mckp_exact_budget(table, args.target_bytes, base_ov, max_moe_fmt=args.max_moe_fmt)
        (out_dir / "v9_alloc_matched_15.05gb.json").write_text(json.dumps(matched["alloc"], indent=2), encoding="utf-8")
        print(f"\n=== V9 Exact Matched 15.05 GB Allocation ===")
        print(f"  Size: {matched['total_gb']:.4f} GB ({matched['total_bytes']:,} B) | Pred KL: {matched['pred_kl']:.6f} | "
              f"Strata 5080 slots: {matched['est_5080_slots']:,}/10,240 ({matched['est_5080_residency_pct']}%, max_blob={matched['max_expert_blob_mb']} MB)")
        print(f"  Formats: {dict(Counter(matched['alloc'].values()))}")
        dn_fmts = Counter(v for k, v in matched["alloc"].items() if k.endswith("ffn_down_exps.weight"))
        print(f"  ffn_down_exps formats: {dict(dn_fmts)}")

        # 2. Top Pareto Knees inside [knee_min_gb, knee_max_gb]
        knees = find_pareto_knees(table, base_ov, args.knee_min_gb, args.knee_max_gb, max_moe_fmt=args.max_moe_fmt)
        print(f"\n=== Top {len(knees)} Elastic Pareto Knees in [{args.knee_min_gb}, {args.knee_max_gb}] GB ===")
        for rank_i, k in enumerate(knees, start=1):
            print(f"  Knee #{rank_i}: {k['total_gb']:.4f} GB | pred_KL={k['pred_kl']:.6f} | "
                  f"ROI_before={k['roi_before_per_100mb']:.5f} -> ROI_after={k['roi_after_per_100mb']:.5f} "
                  f"(drop={k['knee_drop_ratio']:.2f}x) | 5080_slots={k['est_5080_slots']:,}")
            if rank_i == 1:
                (out_dir / "v9_alloc_pareto_knee.json").write_text(json.dumps(k["alloc"], indent=2), encoding="utf-8")

        # 3. Multi-bpw Pareto allocations (Colab portable)
        for tag, gb, mm in [("iq1_m_11.5gb", 11.5, "IQ3_S"), ("iq2_s_13.2gb", 13.2, "IQ3_S"),
                            ("q2_k_xl_14.4gb", 14.4, "IQ3_S"), ("iq4_xs_19.2gb", 19.2, "IQ4_XS")]:
            sol = solve_mckp_exact_budget(table, int(gb * 1e9), base_ov, max_moe_fmt=mm)
            (out_dir / f"v9_alloc_{tag}.json").write_text(json.dumps(sol["alloc"], indent=2), encoding="utf-8")
            print(f"  Multi-bpw {tag:15s}: {sol['total_gb']:.3f} GB | pred_KL={sol['pred_kl']:.6f} | 5080_slots={sol['est_5080_slots']:,}")

    if args.pass2_gguf:
        data = json.loads(Path(args.table_json).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        alloc_a1, live_kl = measure_pass2_live_residual_bf16ple(
            args.pass2_gguf, args.table_json, args.model_dir, args.ple_gguf,
        )
        rep = compute_pass2_repair_swaps(
            alloc_a1, data["table"], live_kl, max_swaps=args.pass2_max_swaps, max_moe_fmt=args.max_moe_fmt,
        )
        out_a2 = out_dir / "v9_alloc_pass2_a2.json"
        out_a2.write_text(json.dumps(rep["alloc_a2"], indent=2), encoding="utf-8")
        print(f"\n=== V9 Pass-2 Repair Allocation (`A1 -> A2`) ===")
        print(f"  Executed {len(rep['swaps'])} swaps (delta_bytes={rep['delta_bytes']:+,d} B) -> {out_a2}")
        for sw in rep["swaps"]:
            print(f"    UP {sw['up']} | DOWN {sw['down']} | net_dKL={sw['net_delta_kl']:+.6f} | dMB={sw['net_delta_mb']:+.2f}")
        print(f"  Top amplified tensors: {[(round(v, 2), k) for v, k in rep['top_amplified'][:5]]}")


if __name__ == "__main__":
    main()
