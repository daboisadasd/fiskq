"""
16-Stream Parallel AIME25 + GPQA-Diamond Benchmark Runner for Muse-Glimmer-1.5-30B on Colab.
Designed for 80-96 GiB GPUs (e.g. G4 RTX PRO 6000 Blackwell sm_120, H100 sm_90, A100 sm_80).

- Builds stock CUDA llama-server once for the active GPU's exact sm_XY arch.
- Uses official Muse-Glimmer-1.5 sampling (T=1.0, top_p=0.95, top_k=64, min_p=0.0).
- Runs 16 concurrent slots (-np 16 -c 524288 -fa on -ngl 99 --jinja -> 32k/slot FP16 KV).
- Auto-fetches finished GGUFs from Drive if cleaned up locally, and uploads resumable JSON
  results straight back to MyDrive/Models/Muse-Glimmer-1.5-Colab/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent
for p in (str(BASE_DIR), str(BASE_DIR / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from colab_drive_uploader import GoogleDriveRestBackend


def ensure_llama_server(llama_dir: Path) -> Path:
    srv = llama_dir / "build" / "bin" / "llama-server"
    if srv.exists():
        print(f"[Bench] Reusing existing llama-server: {srv}", flush=True)
        return srv
    maj, mino = torch.cuda.get_device_capability(0)
    arch = f"{maj}{mino}"
    print(f"[Bench] Building CUDA sm_{arch} llama-server in {llama_dir}...", flush=True)
    subprocess.run(
        [
            "cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            "-DLLAMA_CURL=OFF",
        ],
        check=True,
    )
    nproc = max(2, (os.cpu_count() or 8))
    subprocess.run(
        ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-server", f"-j{nproc}"],
        check=True,
    )
    assert srv.exists(), f"Failed to build {srv}"
    return srv


def extract_boxed(text: str) -> str | None:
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


def parse_aime(content: str, reasoning: str = "") -> int | None:
    def norm(s: str | None) -> int | None:
        if not s:
            return None
        s = s.strip().replace(",", "").replace("$", "").replace("\\!", "")
        m = re.search(r"-?\d+", s)
        if not m:
            return None
        v = int(m.group(0))
        return v if 0 <= v <= 999 else None

    for txt in (content, reasoning):
        if not txt:
            continue
        v = norm(extract_boxed(txt))
        if v is not None:
            return v
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\\?boxed\{?\s*(\d{1,3})\s*\}?\$?",
        r"\*\*(\d{1,3})\*\*\s*\.?\s*$",
    ):
        ms = re.findall(pat, content, flags=re.IGNORECASE)
        if ms:
            v = norm(ms[-1])
            if v is not None:
                return v
    if content.strip():
        nums = re.findall(r"\b(\d{1,3})\b", content.strip()[-200:])
        if nums:
            return norm(nums[-1])
    return None


def parse_gpqa(content: str, reasoning: str = "") -> str | None:
    def norm_letter(s: str | None) -> str | None:
        if not s:
            return None
        m = re.search(r"\b([ABCD])\b", s.upper())
        if m:
            return m.group(1)
        m2 = re.search(r"([ABCD])", s.upper())
        return m2.group(1) if m2 else None

    b = extract_boxed(content)
    if b:
        v = norm_letter(b)
        if v:
            return v
    for pat in (
        r"(?:final\s+answer|answer|choice)\s*(?:is|:|=)\s*\(?([ABCD])\)?",
        r"\*\*([ABCD])\*\*",
        r"\(([ABCD])\)\s*\.?\s*$",
        r"\b([ABCD])\b\s*\.?\s*$",
    ):
        ms = re.findall(pat, content, flags=re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    if reasoning:
        b = extract_boxed(reasoning)
        if b:
            return norm_letter(b)
    return None


def query_stream(
    url: str,
    prompt: str,
    *,
    max_tokens: int = 32000,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    seed: int = 42,
) -> dict:
    payload = {
        "model": "Muse-Glimmer-1.5-30B",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    c_parts, r_parts = [], []
    finish = ""
    usage, timings = {}, {}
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
                if dl.get("content"):
                    c_parts.append(dl["content"])
                rc = dl.get("reasoning_content") or dl.get("reasoning")
                if rc:
                    r_parts.append(rc)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
    dt = time.perf_counter() - t0
    ntok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    tps = float(timings.get("predicted_per_second") or (ntok / max(dt, 1e-6)))
    return {
        "content": "".join(c_parts),
        "reasoning": "".join(r_parts),
        "finish": finish,
        "tokens": ntok,
        "tps": round(tps, 2),
        "sec": round(dt, 2),
    }


def download_from_drive(backend: GoogleDriveRestBackend, folder_id: str, remote_name: str, dst: Path) -> Path:
    from googleapiclient.http import MediaIoBaseDownload
    hit = backend.find_file(folder_id, remote_name)
    assert hit, f"{remote_name} not found in Drive folder!"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".gguf.dl")
    print(f"[Bench] Fetching {remote_name} ({int(hit['size'])/1e9:.2f} GB) from Drive...", flush=True)
    svc = backend._svc()
    req = svc.files().get_media(fileId=hit["id"])
    t0 = time.time()
    with open(tmp, "wb") as fh:
        dl = MediaIoBaseDownload(fh, req, chunksize=64 * 1024 * 1024)
        done = False
        while not done:
            _, done = dl.next_chunk()
    os.replace(tmp, dst)
    print(f"[Bench] Downloaded {remote_name} in {(time.time()-t0):.1f}s", flush=True)
    return dst


def run_suite_parallel(
    suite_name: str,
    url: str,
    jobs: list[tuple[int, int, str, object]],
    parser_fn,
    out_json: Path,
    concurrency: int,
    max_tokens: int,
) -> dict:
    state: dict[str, dict] = {}
    if out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for row in prev.get("results", []):
            state[f"{row['idx']}_{row['run']}"] = row
        print(f"[{suite_name}] Resuming {len(state)} completed samples", flush=True)

    todo = [j for j in jobs if f"{j[0]}_{j[1]}" not in state]
    t0 = time.time()

    def save():
        rows = sorted(state.values(), key=lambda r: (r["run"], r["idx"]))
        ok_n = sum(1 for r in rows if r["correct"])
        tot = len(rows)
        summary = {
            "suite": suite_name,
            "completed": tot,
            "expected": len(jobs),
            "correct": ok_n,
            "accuracy_pct": round(100.0 * ok_n / max(1, tot), 2),
            "avg_tps": round(sum(r["tps"] for r in rows) / max(1, tot), 2),
            "avg_tokens": round(sum(r["tokens"] for r in rows) / max(1, tot), 1),
            "results": rows,
        }
        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(tmp, out_json)
        return summary

    def worker(job):
        idx, run_id, prompt, gold = job
        res = query_stream(url, prompt, max_tokens=max_tokens, seed=42 + run_id * 1000 + idx)
        pred = parser_fn(res["content"], res["reasoning"])
        ok = (pred == gold)
        return {
            "idx": idx, "run": run_id, "gold": gold, "pred": pred, "correct": ok,
            "finish": res["finish"], "tokens": res["tokens"], "tps": res["tps"], "sec": res["sec"],
        }

    if todo:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(worker, j) for j in todo]
            for fut in as_completed(futs):
                row = fut.result()
                state[f"{row['idx']}_{row['run']}"] = row
                s = save()
                if s["completed"] % 5 == 0 or s["completed"] == s["expected"] or suite_name == "AIME25":
                    print(
                        f"  [{suite_name}] #{row['idx']+1:03d} r{row['run']} {'PASS' if row['correct'] else 'FAIL'} "
                        f"({row['pred']}/{row['gold']}) | {row['tokens']} tok @ {row['tps']:.1f} t/s ({row['finish']}) "
                        f"| run={s['correct']}/{s['completed']} ({s['accuracy_pct']:.2f}%)",
                        flush=True,
                    )

    s = save()
    print(
        f"[{suite_name}] DONE in {(time.time()-t0)/60:.1f} min | {s['correct']}/{s['completed']} "
        f"({s['accuracy_pct']:.2f}%) | avg {s['avg_tps']:.1f} tok/s | avg {s['avg_tokens']:.0f} tok",
        flush=True,
    )
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=Path("/content"))
    ap.add_argument("--llama-dir", type=Path, default=Path("/content/llama.cpp"))
    ap.add_argument("--drive-folder", type=str, default="MyDrive/Models/Muse-Glimmer-1.5-Colab")
    ap.add_argument("--tiers", nargs="+", default=["IQ4_XS"])
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--ctx-per-slot", type=int, default=32768)
    ap.add_argument("--aime-runs", type=int, default=1)
    ap.add_argument("--suites", nargs="+", default=["aime", "gpqa"])
    args = ap.parse_args()

    srv_bin = ensure_llama_server(args.llama_dir)
    backend = GoogleDriveRestBackend()
    folder_id = backend.ensure_folder_path(args.drive_folder)

    aime_ds = load_dataset("math-ai/aime25", split="test") if "aime" in args.suites else []
    gpqa_ds = load_dataset("fingertap/GPQA-Diamond", split="test") if "gpqa" in args.suites else []

    out_dir = args.work_root / "out_glimmer15"
    bench_dir = args.work_root / "bench_glimmer15"
    bench_dir.mkdir(parents=True, exist_ok=True)

    for tier in args.tiers:
        fname = f"Muse-Glimmer-1.5-30B-FiskQ-{tier}.gguf"
        gguf_path = out_dir / fname
        downloaded = False
        if not gguf_path.exists():
            download_from_drive(backend, folder_id, fname, gguf_path)
            downloaded = True

        total_ctx = args.slots * args.ctx_per_slot
        log_path = bench_dir / f"llama_srv_{tier}.log"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{srv_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        cmd = [
            str(srv_bin), "-m", str(gguf_path), "-a", "Muse-Glimmer-1.5-30B",
            "--host", "127.0.0.1", "--port", "8093",
            "-ngl", "99", "-fa", "on", "--min-p", "0",
            "-np", str(args.slots), "-c", str(total_ctx), "--jinja",
        ]
        print(f"\n[Bench:{tier}] Launching llama-server ({args.slots} slots x {args.ctx_per_slot} ctx = {total_ctx}) on port 8093...", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        url = "http://127.0.0.1:8093"
        ran_ok = False
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early! Tail:\n{log_path.read_text()[-2000:]}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                        if b"ok" in r.read():
                            print(f"[Bench:{tier}] llama-server READY!", flush=True)
                            break
                except Exception:
                    pass
                time.sleep(1)

            if "aime" in args.suites:
                jobs = [
                    (
                        i, r,
                        aime_ds[i]["problem"] + "\n\nPlease reason step by step, and put your final integer answer (0 to 999) inside \\boxed{}.",
                        int(str(aime_ds[i]["answer"]).strip()),
                    )
                    for r in range(args.aime_runs)
                    for i in range(len(aime_ds))
                ]
                out_j = bench_dir / f"bench_glimmer15_{tier}_aime25.json"
                run_suite_parallel("AIME25", url, jobs, parse_aime, out_j, args.slots, args.ctx_per_slot - 1024)
                ex = backend.find_file(folder_id, out_j.name)
                backend.upload_resumable(out_j, folder_id, out_j.name, mime_type="application/json", existing_file_id=ex["id"] if ex else None)

            if "gpqa" in args.suites:
                jobs = [
                    (
                        i, 0,
                        gpqa_ds[i]["question"] + "\n\nAnswer the multiple-choice question carefully and put only the final choice letter (A, B, C, or D) inside \\boxed{}.",
                        gpqa_ds[i]["answer"].strip().upper(),
                    )
                    for i in range(len(gpqa_ds))
                ]
                out_j = bench_dir / f"bench_glimmer15_{tier}_gpqa.json"
                run_suite_parallel("GPQA-Diamond", url, jobs, parse_gpqa, out_j, args.slots, args.ctx_per_slot - 1024)
                ex = backend.find_file(folder_id, out_j.name)
                backend.upload_resumable(out_j, folder_id, out_j.name, mime_type="application/json", existing_file_id=ex["id"] if ex else None)
            ran_ok = True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            if downloaded and ran_ok and gguf_path.exists():
                gguf_path.unlink()
                print(f"[Bench:{tier}] Cleaned up temporary local GGUF", flush=True)


if __name__ == "__main__":
    main()
