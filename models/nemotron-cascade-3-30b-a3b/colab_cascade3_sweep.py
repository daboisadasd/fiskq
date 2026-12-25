"""
Turnkey Google Colab Blackwell (95 GiB) Sweep for nvidia/Nemotron-Labs-Cascade-3-30B-A3B (FiskQ).

Starts with Q4_NL (18.50 GB, IQ4_NL + Q5_0 hot MoE + Q8_0 Mamba/Attn/Embd) FIRST so we can
immediately benchmark & ship to Hugging Face ahead of the curve, then sweeps Q4_S (17.20 GB)
and Q5_0 (21.90 GB)!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parent.parent / "code"
LLAMA_DIR = Path("/content/llama.cpp")
for p in (str(BASE_DIR), str(CODE_DIR), str(LLAMA_DIR / "gguf-py")):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

# Build bottom-up (smallest/hardest compression tier first -> largest last per FiskQ policy)
DEFAULT_TIERS = ["MXFP4_M", "MXFP4", "IQ4_NL", "Q5_0", "Q5_0_XL"]
DRIVE_FOLDER_PATH = "Models/Nemotron-Cascade-3-30B-A3B-Colab"
HF_REPO = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class DriveUploader:
    SCOPES = ["https://www.googleapis.com/auth/drive"]

    def __init__(self, folder_path: str = DRIVE_FOLDER_PATH):
        import google.auth
        from googleapiclient.discovery import build

        creds, _ = google.auth.default(scopes=self.SCOPES)
        self.svc = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.folder_id = self._ensure_folder_path(folder_path)
        self.folder_path = folder_path

    def _ensure_folder_path(self, folder_path: str) -> str:
        parent = "root"
        for part in [p for p in folder_path.split("/") if p]:
            q = f"name='{part}' and '{parent}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false"
            res = self.svc.files().list(q=q, fields="files(id,name)").execute().get("files", [])
            if res:
                parent = res[0]["id"]
            else:
                meta = {"name": part, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]}
                parent = self.svc.files().create(body=meta, fields="id").execute()["id"]
        return parent

    def list_files(self) -> dict[str, dict]:
        out = {}
        page_token = None
        while True:
            res = self.svc.files().list(
                q=f"'{self.folder_id}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,size,sha256Checksum)",
                pageSize=200,
                pageToken=page_token,
            ).execute()
            for f in res.get("files", []):
                out[f["name"]] = f
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return out

    def upload_and_verify(self, local_path: Path, remote_name: str | None = None) -> dict:
        from googleapiclient.http import MediaFileUpload

        name = remote_name or local_path.name
        size_b = local_path.stat().st_size
        print(f"[Drive] Computing SHA-256 for {name} ({size_b/1e9:.3f} GB)...", flush=True)
        local_sha = sha256_file(local_path)

        existing = self.list_files()
        if name in existing and existing[name].get("sha256Checksum") == local_sha:
            print(f"[Drive] Already uploaded & SHA-256 verified: {name}", flush=True)
            return existing[name]

        media = MediaFileUpload(str(local_path), resumable=True, chunksize=64 * 1024 * 1024)
        if name in existing:
            req = self.svc.files().update(fileId=existing[name]["id"], media_body=media, fields="id,name,size,sha256Checksum")
        else:
            req = self.svc.files().create(
                body={"name": name, "parents": [self.folder_id]},
                media_body=media,
                fields="id,name,size,sha256Checksum",
            )

        t0 = time.time()
        last_pct = -10
        resp = None
        while resp is None:
            status, resp = req.next_chunk()
            if status is not None:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 10:
                    print(f"  [Drive Upload] {name}: {pct}%", flush=True)
                    last_pct = pct

        remote_sha = resp.get("sha256Checksum")
        if remote_sha and remote_sha != local_sha:
            raise RuntimeError(f"Drive SHA-256 mismatch for {name}: local={local_sha} remote={remote_sha}")
        dt = max(1e-3, time.time() - t0)
        print(f"[Drive] VERIFIED {name} ({size_b/1e9:.3f} GB) in {dt/60:.1f}m ({size_b/dt/1e6:.1f} MB/s) | sha256={local_sha[:16]}...", flush=True)
        return resp


def ensure_bf16_gguf(hf_dir: Path, prep_dir: Path, cleanup_prev: bool = False) -> Path:
    if cleanup_prev:
        for p in (
            Path("/content/prep_glimmer15"), Path("/content/out_glimmer15"), Path("/content/hf_glimmer15"),
            Path("/content/prep_nemochonk"), Path("/content/out_nemochonk"),
        ):
            if p.exists():
                print(f"[Cleanup] Removing old workspace {p} to free Colab disk...", flush=True)
                shutil.rmtree(p, ignore_errors=True)

    if not LLAMA_DIR.exists():
        print("[Prep] Cloning llama.cpp...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_DIR)], check=True)
    else:
        print(f"[Prep] Reusing existing llama.cpp at {LLAMA_DIR}", flush=True)

    prep_dir.mkdir(parents=True, exist_ok=True)
    bf16_gguf = prep_dir / "Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf"
    if bf16_gguf.exists() and bf16_gguf.stat().st_size > 50e9:
        print(f"[Prep] Reusing existing {bf16_gguf} ({bf16_gguf.stat().st_size/1e9:.2f} GB)", flush=True)
        return bf16_gguf

    from fiskq.hf_factory import aria2_download_hf
    print(f"[Prep] Downloading {HF_REPO} -> {hf_dir} (aria2c)...", flush=True)
    aria2_download_hf(HF_REPO, hf_dir)

    tmp_gguf = bf16_gguf.with_suffix(".gguf.tmp")
    if tmp_gguf.exists():
        tmp_gguf.unlink()
    cmd = [sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(tmp_gguf), "--outtype", "bf16"]
    print(f"[Prep] Converting BF16 GGUF -> {bf16_gguf}...", flush=True)
    subprocess.run(cmd, check=True)
    os.replace(tmp_gguf, bf16_gguf)

    # Reclaim ~63 GB raw safetensors shards while keeping tokenizer/config files!
    reclaimed = 0
    for sf in hf_dir.glob("*.safetensors"):
        reclaimed += sf.stat().st_size
        sf.unlink()
    print(f"[Prep] BF16 GGUF ready ({bf16_gguf.stat().st_size/1e9:.2f} GB) | reclaimed {reclaimed/1e9:.2f} GB raw shards!", flush=True)
    return bf16_gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=DEFAULT_TIERS)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--cleanup-muse", "--cleanup-prev", dest="cleanup_prev", action="store_true")
    ap.add_argument("--bench-after", action="store_true", help="Run 16-stream AIME26 + GPQA immediately while uploads run in background!")
    ap.add_argument("--hf-repo", type=str, default=None, help="Direct Hugging Face target repo (e.g. 0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF)")
    ap.add_argument("--public", action="store_true", help="Create HF repo as public (default: private)")
    ap.add_argument("--max-kl", type=float, default=0.12, help="Auto KL gate: skip HF upload if mean_kl exceeds this (0 to disable)")
    ap.add_argument("--stop-on-cliff", action="store_true", help="Stop walking down tiers once a tier exceeds --max-kl")
    ap.add_argument("--keep-local", action="store_true", help="Keep local finished GGUFs after HF upload")
    ap.add_argument("--rebuild-existing", action="store_true", help="Rebuild & re-upload tiers even if already present on HF/Drive or locally")
    ap.add_argument("--no-drive", action="store_true")
    args = ap.parse_args()

    hf_dir = Path("/content/hf_cascade3")
    prep_dir = Path("/content/prep_cascade3")
    cache_dir = Path("/content/caches_cascade3")
    alloc_dir = Path("/content/allocs_cascade3")
    out_dir = Path("/content/out_cascade3")
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    props = torch.cuda.get_device_properties(0)
    print(f"[Cascade3] GPU={props.name} (sm_{props.major}{props.minor}, {props.total_memory/1024**3:.1f} GiB)", flush=True)

    hf_uploader = None
    if args.hf_repo:
        from fiskq.hf_factory import DirectHFUploader
        hf_uploader = DirectHFUploader(args.hf_repo, private=(not args.public))

    # Default to HF-only when --hf-repo is passed unless user explicitly wants Drive too
    use_drive = (not args.no_drive) and (hf_uploader is None)
    uploader = DriveUploader(DRIVE_FOLDER_PATH) if use_drive else None

    done_tiers: set[str] = set()
    if not args.rebuild_existing:
        if hf_uploader is not None:
            hf_files = hf_uploader.list_files()
            for t in args.tiers:
                if f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}.gguf" in hf_files:
                    done_tiers.add(t)
            print(f"[HF] Already uploaded tiers: {sorted(done_tiers)}", flush=True)
        elif uploader is not None:
            files = uploader.list_files()
            for t in args.tiers:
                if f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}.gguf" in files:
                    done_tiers.add(t)
            print(f"[Drive] Connected to MyDrive/{DRIVE_FOLDER_PATH} (id={uploader.folder_id}) | done_tiers={sorted(done_tiers)}", flush=True)
    else:
        print("[Sweep] --rebuild-existing active: rebuilding requested tiers from scratch!", flush=True)

    pending = [t for t in args.tiers if t not in done_tiers]
    print(f"[Sweep] Pending tiers (bottom-up): {pending}", flush=True)
    if not pending:
        print("[Sweep] All requested Cascade-3 tiers already uploaded!", flush=True)
        return

    bf16_gguf = ensure_bf16_gguf(hf_dir, prep_dir, cleanup_prev=args.cleanup_prev)
    if str(LLAMA_DIR / "gguf-py") not in sys.path and (LLAMA_DIR / "gguf-py").exists():
        sys.path.insert(0, str(LLAMA_DIR / "gguf-py"))

    import cascade3_fiskq as c3

    # 1. Parity check (guarantees 100% Mamba-2 + NoPE Attn + ReLU^2 MoE bit-exactness!)
    c3.verify_parity(bf16_gguf, hf_dir)

    # 2. F07 FP32 Teacher Caches + Exact KL-Fisher Profiler & MCKP Allocator
    c3.build_teacher_caches(bf16_gguf, hf_dir, cache_dir)
    alloc_paths = c3.profile_and_solve(bf16_gguf, cache_dir, alloc_dir, pending)

    summary_path = out_dir / "cascade3_colab_summary.json"
    summary: list[dict] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []

    # Background Drive upload worker (legacy mode when --hf-repo is not used)
    upload_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    upload_futs: list[concurrent.futures.Future] = []

    def _bg_upload(file_path: Path, remote_name: str, sum_snap: Path, alloc_p: Path):
        if uploader is None:
            return
        uploader.upload_and_verify(file_path, remote_name=remote_name)
        uploader.upload_and_verify(sum_snap, remote_name="cascade3_colab_summary.json")
        uploader.upload_and_verify(alloc_p, remote_name=alloc_p.name)

    for t in pending:
        final_name = f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}.gguf"
        final_local = out_dir / final_name

        print("\n" + "=" * 78, flush=True)
        print(f"[Sweep:Cascade3] Tier={t} (Stage 1 -> Stage 2 -> 4-Domain KL -> {'Direct HF' if hf_uploader else 'Bg Drive'})", flush=True)
        print("=" * 78, flush=True)

        if final_local.exists() and not args.rebuild_existing:
            print(f"[Sweep:{t}] Reusing existing local build {final_local} ({final_local.stat().st_size/1e9:.3f} GB)!", flush=True)
            winner_ev = c3.evaluate_gguf_kl(final_local, cache_dir)
            ev_s1 = ev_s2 = winner_ev
            winner_stage = "REUSED"
        else:
            if args.rebuild_existing:
                for stale in (
                    out_dir / f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}-S1.gguf",
                    out_dir / f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}-S1.gguf.partial",
                    out_dir / f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{t}-S2.gguf",
                    final_local,
                ):
                    if stale.exists():
                        stale.unlink()
            s1_gguf = c3.run_stage1_tier(t, alloc_paths[t], bf16_gguf, cache_dir, out_dir)
            gc.collect(); torch.cuda.empty_cache()
            ev_s1 = c3.evaluate_gguf_kl(s1_gguf, cache_dir)

            if args.steps > 0:
                gc.collect(); torch.cuda.empty_cache()
                s2_gguf = c3.run_stage2(s1_gguf, cache_dir, steps=args.steps)
                gc.collect(); torch.cuda.empty_cache()
                ev_s2 = c3.evaluate_gguf_kl(s2_gguf, cache_dir)
            else:
                s2_gguf, ev_s2 = s1_gguf, ev_s1

            if ev_s2["mean_kl"] <= ev_s1["mean_kl"]:
                winner_ev, winner_stage = ev_s2, ("S2" if args.steps > 0 else "S1")
                if s1_gguf.exists() and s1_gguf != final_local:
                    s1_gguf.unlink()
                if s2_gguf != final_local:
                    os.replace(s2_gguf, final_local)
            else:
                print(f"[Sweep:{t}] Stage 1 KL ({ev_s1['mean_kl']:.5f}) beat Stage 2 ({ev_s2['mean_kl']:.5f}) -> keeping S1!", flush=True)
                winner_ev, winner_stage = ev_s1, "S1"
                if s2_gguf.exists() and s2_gguf != final_local:
                    s2_gguf.unlink()
                if s1_gguf != final_local:
                    os.replace(s1_gguf, final_local)

        rec = {
            "tier": t,
            "file": final_name,
            "selected_stage": winner_stage,
            "s1_eval": ev_s1,
            "s2_eval": ev_s2,
            "selected_eval": winner_ev,
        }
        summary.append(rec)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        mean_kl = float(winner_ev["mean_kl"])
        if args.max_kl > 0 and mean_kl > args.max_kl:
            print(f"[KL-Gate:{t}] mean_kl={mean_kl:.5f} > max_kl={args.max_kl:.5f} -> SKIPPING upload!", flush=True)
            if not args.keep_local and final_local.exists():
                final_local.unlink()
            if args.stop_on_cliff:
                print(f"[KL-Gate:{t}] --stop-on-cliff active -> stopping sweep!", flush=True)
                break
            continue

        free_gb = shutil.disk_usage("/content").free / 1e9
        if hf_uploader is not None:
            del_after = (not args.keep_local) and (not args.bench_after)
            print(f"[Sweep:{t}] Queuing direct HF upload -> {args.hf_repo} (mean_kl={mean_kl:.5f}, free_disk={free_gb:.1f} GB)", flush=True)
            hf_uploader.submit_tier(
                final_local,
                tier=t,
                eval_dict=winner_ev,
                alloc_path=alloc_paths[t],
                remote_name=final_name,
                delete_after=del_after,
                extra_meta={"selected_stage": winner_stage},
            )
        elif uploader is not None:
            print(f"[Sweep:{t}] Kept locally at {final_local} (Colab free disk: {free_gb:.1f} GB) | queued background Drive upload!", flush=True)
            sum_snap = out_dir / f"cascade3_colab_summary_{t}.json"
            shutil.copy2(summary_path, sum_snap)
            upload_futs.append(upload_exec.submit(_bg_upload, final_local, final_name, sum_snap, alloc_paths[t]))

        gc.collect(); torch.cuda.empty_cache()

    if args.bench_after and pending:
        print(f"\n[Cascade3] Launching 16-stream AIME26 + GPQA on {pending} IMMEDIATELY while uploads finish in background!", flush=True)
        import colab_cascade3_bench as c3b
        srv_bin = c3b.ensure_llama_server()
        for t in pending:
            c3b.run_suite_for_tier(srv_bin, t, ["aime26", "gpqa"], concurrency=8, max_tokens=98304, cleanup_after=False)

    if hf_uploader is not None:
        hf_uploader.wait_all()
    if upload_futs:
        print(f"\n[Drive] Waiting for {len(upload_futs)} background Drive upload(s) to finish verifying...", flush=True)
        for fut in upload_futs:
            fut.result()
    upload_exec.shutdown(wait=True)
    print("\n[Sweep:Cascade3] ALL TIERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
