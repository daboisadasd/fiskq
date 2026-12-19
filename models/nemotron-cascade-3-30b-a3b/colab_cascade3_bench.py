"""
16-Stream Parallel AIME26 + GPQA-Diamond (+ optional AIME25) Benchmark Runner
for nvidia/Nemotron-Labs-Cascade-3-30B-A3B on Colab Blackwell (95 GiB).

Matches NVIDIA's official Cascade-3 evaluation sampling:
  temperature=1.0, top_p=0.95, top_k=-1 (disabled), thinking enabled (default).
Cascade-3 has only 6 attention layers x 2 KV heads, so 16 streams x 32K context (524K total)
uses only ~3.2 GB FP16 KV cache on the 95 GiB Blackwell!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

LLAMA_DIR = Path("/content/llama.cpp")
DRIVE_FOLDER_PATH = "Models/Nemotron-Cascade-3-30B-A3B-Colab"


def ensure_llama_server() -> Path:
    srv = LLAMA_DIR / "build" / "bin" / "llama-server"
    if srv.exists():
        print(f"[Bench] Reusing existing llama-server at {srv}", flush=True)
        return srv
    print("[Bench] Compiling stock llama.cpp llama-server with CUDA sm_120...", flush=True)
    subprocess.run(
        [
            "cmake", "-S", str(LLAMA_DIR), "-B", str(LLAMA_DIR / "build"),
            "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=120",
            "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(LLAMA_DIR / "build"), "--target", "llama-server", "-j", str(os.cpu_count() or 8)],
        check=True,
    )
    assert srv.exists()
    return srv


def download_from_drive(filename: str, dst: Path) -> Path:
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    if dst.exists() and dst.stat().st_size > 1e9:
        print(f"[Bench] Reusing local {dst} ({dst.stat().st_size/1e9:.2f} GB)", flush=True)
        return dst

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    svc = build("drive", "v3", credentials=creds, cache_discovery=False)
    parent = "root"
    for part in DRIVE_FOLDER_PATH.split("/"):
        res = svc.files().list(
            q=f"name='{part}' and '{parent}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false",
            fields="files(id)",
        ).execute().get("files", [])
        parent = res[0]["id"]

    res = svc.files().list(
        q=f"name='{filename}' and '{parent}' in parents and trashed=false",
        fields="files(id,size)",
    ).execute().get("files", [])
    if not res:
        raise FileNotFoundError(f"{filename} not found in MyDrive/{DRIVE_FOLDER_PATH}")

    fid = res[0]["id"]
    size_b = int(res[0].get("size", 0))
    print(f"[Bench] Downloading {filename} ({size_b/1e9:.2f} GB) from Drive...", flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = svc.files().get_media(fileId=fid)
    t0 = time.time()
    with open(dst, "wb") as f:
        dl = MediaIoBaseDownload(f, req, chunksize=64 * 1024 * 1024)
        done = False
        while not done:
            _, done = dl.next_chunk()
    dt = max(1e-3, time.time() - t0)
    print(f"[Bench] Downloaded {filename} in {dt:.1f}s ({size_b/dt/1e6:.1f} MB/s)", flush=True)
    return dst


def upload_json_to_drive(local_path: Path):
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    svc = build("drive", "v3", credentials=creds, cache_discovery=False)
    parent = "root"
    for part in DRIVE_FOLDER_PATH.split("/"):
        res = svc.files().list(
            q=f"name='{part}' and '{parent}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false",
            fields="files(id)",
        ).execute().get("files", [])
        parent = res[0]["id"]
    existing = svc.files().list(
        q=f"name='{local_path.name}' and '{parent}' in parents and trashed=false",
        fields="files(id)",
    ).execute().get("files", [])
    media = MediaFileUpload(str(local_path), mimetype="application/json")
    if existing:
        svc.files().update(fileId=existing[0]["id"], media_body=media).execute()
    else:
        svc.files().create(body={"name": local_path.name, "parents": [parent]}, media_body=media).execute()
    print(f"[Drive] Uploaded {local_path.name} -> MyDrive/{DRIVE_FOLDER_PATH}", flush=True)


def chat_complete(url: str, prompt: str, max_tokens: int = 32768) -> dict:
    payload = {
        "model": "Nemotron-Labs-Cascade-3-30B-A3B",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 0,
        "min_p": 0.0,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = max(1e-3, time.time() - t0)
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage", {})
    toks = int(usage.get("completion_tokens", 0))
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "finish_reason": choice.get("finish_reason"),
        "tokens": toks,
        "tps": toks / dt,
    }


def extract_aime_int(text: str) -> int | None:
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"\d+", boxed[-1])
        if nums:
            return int(nums[-1]) % 1000
    m = re.findall(r"(?:answer|result)\s*(?:is|=|:)\s*\*{0,2}(\d{1,4})\*{0,2}", text, flags=re.I)
    if m:
        return int(m[-1]) % 1000
    nums = re.findall(r"\b(\d{1,3})\b", text[-400:])
    return int(nums[-1]) if nums else None


def extract_mc_letter(text: str) -> str | None:
    for pat in (
        r"\\boxed\{\s*([ABCD])\s*\}",
        r"(?:final\s+)?answer\s*(?:is|:)\s*\*{0,2}\(?([ABCD])\)?\*{0,2}",
        r"\*\*([ABCD])\*\*",
    ):
        m = re.findall(pat, text, flags=re.I)
        if m:
            return m[-1].upper()
    m = re.findall(r"\b([ABCD])\b", text[-200:])
    return m[-1].upper() if m else None


def load_aime26() -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("math-ai/aime26", split="test")
    return [{"id": f"P{i+1:02d}", "question": r["problem"], "gold": int(str(r["answer"]).strip())} for i, r in enumerate(ds)]


def load_aime25() -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("math-ai/aime25", split="test")
    return [{"id": f"P{i+1:02d}", "question": r["problem"], "gold": int(str(r["answer"]).strip())} for i, r in enumerate(ds)]


def load_gpqa_diamond() -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    items = []
    for i, r in enumerate(ds):
        q = r["question"].strip() + "\n\nAnswer the multiple-choice question carefully and put only the final choice letter (A, B, C, or D) inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."
        items.append({"id": f"G{i+1:03d}", "question": q, "gold": str(r["answer"]).strip().upper()})
    return items


def run_suite_for_tier(srv_bin: Path, tier: str, tasks: list[str], concurrency: int, max_tokens: int, cleanup_after: bool):
    fname = f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{tier}.gguf"
    # Check local build output first -> ZERO Drive re-download!
    out_local = Path("/content/out_cascade3") / fname
    bench_local = Path("/content/bench_cascade3") / fname
    if out_local.exists() and out_local.stat().st_size > 1e9:
        local_gguf = out_local
        print(f"[Bench:{tier}] Reusing local build GGUF (zero Drive download!): {local_gguf} ({local_gguf.stat().st_size/1e9:.2f} GB)", flush=True)
    else:
        local_gguf = download_from_drive(fname, bench_local)

    ctx_total = concurrency * (max_tokens + 2048)
    port = 8092
    log_path = Path(f"/content/llama_srv_cascade3_{tier}.log")
    log_f = open(log_path, "w")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{srv_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(srv_bin), "-m", str(local_gguf), "-a", "Nemotron-Labs-Cascade-3-30B-A3B",
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-fa", "on", "--min-p", "0", "-np", str(concurrency), "-c", str(ctx_total), "--jinja",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
                raise RuntimeError(f"llama-server exited early! Tail:\n{tail}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if b'"ok"' in r.read():
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("llama-server did not become healthy")
        print(f"[Bench:{tier}] llama-server READY (-np {concurrency} -c {ctx_total})!", flush=True)

        results: dict = {"tier": tier, "file": fname}

        for aime_task, loader in (("aime26", load_aime26), ("aime25", load_aime25)):
            if aime_task not in tasks:
                continue
            probs = loader()
            t0 = time.time()
            passed = 0
            rows = []

            def solve_aime(p):
                prompt = p["question"] + "\n\nPlease reason step by step, and put your final integer answer inside \\boxed{}."
                out = chat_complete(url, prompt, max_tokens=max_tokens)
                pred = extract_aime_int(out["content"] or out["reasoning"])
                ok = (pred == p["gold"])
                return {**p, "pred": pred, "ok": ok, **out}

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for res in ex.map(solve_aime, probs):
                    rows.append(res)
                    passed += int(res["ok"])
                    print(f"  [{aime_task.upper()}:{tier}] {res['id']} | {'PASS' if res['ok'] else 'FAIL'} (pred={res['pred']} gold={res['gold']}) | {res['tokens']} tok @ {res['tps']:.1f} t/s ({res['finish_reason']}) | {passed}/{len(rows)} ({100*passed/len(rows):.1f}%)", flush=True)
            results[aime_task] = {"passed": passed, "total": len(probs), "pct": round(100.0 * passed / len(probs), 2), "min": round((time.time() - t0) / 60, 1), "rows": rows}
            print(f"[{aime_task.upper()}:{tier}] FINAL: {passed}/{len(probs)} ({results[aime_task]['pct']}%) in {results[aime_task]['min']}m", flush=True)

        if "gpqa" in tasks:
            probs = load_gpqa_diamond()
            t0 = time.time()
            passed = 0
            rows = []

            def solve_gpqa(p):
                out = chat_complete(url, p["question"], max_tokens=max_tokens)
                pred = extract_mc_letter(out["content"] or out["reasoning"])
                ok = (pred == p["gold"])
                return {**p, "pred": pred, "ok": ok, **out}

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = [ex.submit(solve_gpqa, p) for p in probs]
                truncs = 0
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    rows.append(res)
                    passed += int(res["ok"])
                    truncs += int(res.get("finish_reason") == "length")
                    if len(rows) % 10 == 0 or len(rows) == len(probs):
                        print(f"  [GPQA:{tier}] {len(rows)}/{len(probs)} | {passed}/{len(rows)} ({100*passed/len(rows):.1f}%) | trunc={truncs}", flush=True)
            results["gpqa_diamond"] = {"passed": passed, "total": len(probs), "pct": round(100.0 * passed / len(probs), 2), "min": round((time.time() - t0) / 60, 1), "rows": rows}
            print(f"[GPQA:{tier}] FINAL: {passed}/{len(probs)} ({results['gpqa_diamond']['pct']}%) in {results['gpqa_diamond']['min']}m", flush=True)

        out_json = Path(f"/content/bench_cascade3_{tier}.json")
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        upload_json_to_drive(out_json)
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()
        if cleanup_after and local_gguf.exists():
            local_gguf.unlink()
            print(f"[Bench:{tier}] Cleaned up local GGUF after benchmark: {local_gguf.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["Q4_NL"])
    ap.add_argument("--tasks", nargs="+", default=["aime26", "gpqa"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=98304)
    ap.add_argument("--cleanup-after", action="store_true", help="Delete local GGUF after benchmark finishes")
    args = ap.parse_args()

    srv_bin = ensure_llama_server()
    for t in args.tiers:
        run_suite_for_tier(srv_bin, t, args.tasks, args.concurrency, args.max_tokens, args.cleanup_after)


if __name__ == "__main__":
    main()
