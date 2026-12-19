"""
Official AIME25 Evaluator for openbmb/MiniCPM5-15B-A2.5B (stock llama-server, zero hidden caps).
- Dataset: math-ai/aime25 (30 official problems)
- Official MiniCPM5 Thinking sampling: temperature=1.0, top_p=0.95, min_p=0.0
- Supports concurrent slots (-np 4 on llama-server) and atomic resumable JSON checkpoints!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} expression (handling nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_aime_int(s: str | None) -> int | None:
    if not s:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("\\!", "").strip()
    m = re.search(r"-?\d+", s)
    if not m:
        return None
    try:
        val = int(m.group(0))
        if 0 <= val <= 999:
            return val
    except ValueError:
        pass
    return None


def extract_aime_answer(content: str, reasoning: str = "") -> int | None:
    # 1. Prefer \boxed{...} in final content
    b = extract_boxed(content)
    v = normalize_aime_int(b)
    if v is not None:
        return v
    # 2. Fallback: explicit "final answer is ..." in content
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\\?boxed\{?\s*(\d{1,3})\s*\}?\$?",
        r"\*\*(\d{1,3})\*\*\s*\.?\s*$",
    ):
        ms = re.findall(pat, content, flags=re.IGNORECASE)
        if ms:
            v = normalize_aime_int(ms[-1])
            if v is not None:
                return v
    # 3. Last integer in content if short
    if content.strip():
        nums = re.findall(r"\b(\d{1,3})\b", content.strip()[-200:])
        if nums:
            v = normalize_aime_int(nums[-1])
            if v is not None:
                return v
    # 4. Last \boxed{...} in reasoning if content was empty (rare truncation)
    if reasoning:
        b = extract_boxed(reasoning)
        v = normalize_aime_int(b)
        if v is not None:
            return v
    return None


def query_llama_server(
    url: str,
    prompt: str,
    max_tokens: int = 32768,
    temperature: float = 1.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    seed: int = 42,
    model: str = "MiniCPM5-15B-A2.5B",
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{prompt}\n\n"
                    "Please reason step by step, and put your final integer answer (0 to 999) inside \\boxed{}."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    content_parts: list[str] = []
    reason_parts: list[str] = []
    finish = ""
    usage: dict = {}
    timings: dict = {}

    with urllib.request.urlopen(req, timeout=1800.0) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            for ch in j.get("choices") or []:
                dl = ch.get("delta") or {}
                c = dl.get("content")
                rc = dl.get("reasoning_content") or dl.get("reasoning")
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
                fr = ch.get("finish_reason")
                if fr:
                    finish = fr
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]

    dt = time.perf_counter() - t0
    content = "".join(content_parts)
    reasoning = "".join(reason_parts)
    ntok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    tps = float(timings.get("predicted_per_second") or (ntok / max(dt, 1e-6)))
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish,
        "tokens": ntok,
        "tps": round(tps, 2),
        "elapsed_s": round(dt, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=1, help="Number of runs per problem (avg@N)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    args = ap.parse_args()

    ds = load_dataset("math-ai/aime25", split="test")
    problems = [(i, r["problem"], int(str(r["answer"]).strip())) for i, r in enumerate(ds)]
    print(f"[AIME25] Loaded {len(problems)} problems | runs={args.runs} | concurrency={args.concurrency} | max_tokens={args.max_tokens}", flush=True)

    state: dict[str, dict] = {}
    if args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for row in prev.get("results", []):
            state[f"{row['idx']}_{row['run']}"] = row
        print(f"[AIME25] Resuming {len(state)} completed attempts from {args.out}", flush=True)

    jobs = []
    for run_id in range(args.runs):
        for idx, prob, gold in problems:
            key = f"{idx}_{run_id}"
            if key not in state:
                jobs.append((idx, run_id, prob, gold))

    t0 = time.time()

    def save_state():
        rows = sorted(state.values(), key=lambda x: (x["run"], x["idx"]))
        correct = sum(1 for r in rows if r["correct"])
        total = len(rows)
        avg_tps = sum(r["tps"] for r in rows) / max(1, total)
        avg_tok = sum(r["tokens"] for r in rows) / max(1, total)
        summary = {
            "completed": total,
            "expected": len(problems) * args.runs,
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / max(1, total), 2),
            "avg_tps": round(avg_tps, 2),
            "avg_tokens": round(avg_tok, 1),
            "results": rows,
        }
        tmp = args.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(tmp, args.out)
        return summary

    def run_one(job):
        idx, run_id, prob, gold = job
        res = query_llama_server(
            args.url,
            prob,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            seed=42 + run_id * 1000 + idx,
        )
        pred = extract_aime_answer(res["content"], res["reasoning"])
        ok = (pred == gold)
        return {
            "idx": idx,
            "run": run_id,
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "finish_reason": res["finish_reason"],
            "tokens": res["tokens"],
            "tps": res["tps"],
            "elapsed_s": res["elapsed_s"],
            "tail": (res["content"] or res["reasoning"])[-300:],
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fut in as_completed(futs):
                row = fut.result()
                state[f"{row['idx']}_{row['run']}"] = row
                s = save_state()
                mark = "PASS" if row["correct"] else "FAIL"
                print(
                    f"  [AIME25] P{row['idx']+1:02d} r{row['run']} | {mark} (pred={row['pred']} gold={row['gold']}) "
                    f"| {row['tokens']} tok @ {row['tps']:.1f} tok/s ({row['finish_reason']}) "
                    f"| running: {s['correct']}/{s['completed']} ({s['accuracy_pct']:.2f}%)",
                    flush=True,
                )

    s = save_state()
    print(
        f"[AIME25] DONE in {(time.time()-t0)/60:.1f} min | {s['correct']}/{s['completed']} "
        f"({s['accuracy_pct']:.2f}%) | avg {s['avg_tps']:.1f} tok/s | avg {s['avg_tokens']:.0f} tok",
        flush=True,
    )


if __name__ == "__main__":
    main()
