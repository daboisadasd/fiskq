"""
Turnkey Google Colab Blackwell (95 GiB) Sweep for mistralai/NemoChonk-Nano-95B-A7B-Preview (FiskQ).

Reuses our pre-computed exact 40-block KL-Fisher sensitivity table (148 KB -> saves 67 min!),
downloads ggml-org/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (59.9 GB) + tekken.json, builds
leak-free F07 teacher caches (~2.5 min), and sweeps descending tiers:
    IQ3_S (43.0 GB) -> Q3_K (42.5 GB) -> IQ3_XXS (37.0 GB) -> IQ2_S (31.5 GB) -> IQ2_XXS (27.5 GB)

For each tier:
  1. Stage 1 Sequential Hessian CD-VP + GPTAQ + 5-domain held-out KL eval
  2. Delete Stage 1 per-block checkpoints immediately (reclaims ~40 GB Colab disk)
  3. Stage 2 End-to-End KL Recovery (GPU-resident raw_u8 in 95 GiB VRAM -> ~10-15 min!) + 5-domain KL eval
  4. Auto-select strictly lower Mean KL between Stage 1 and Stage 2 (never regresses!)
  5. Upload + SHA-256 verify to MyDrive/Models/NemoChonk-Nano-95B-A7B-Colab, delete local GGUFs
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
ENGINE_DIR = CODE_DIR / "fiskq" / "engine"
LLAMA_DIR = Path("/content/llama.cpp")
for p in (str(BASE_DIR), str(CODE_DIR), str(ENGINE_DIR), str(BASE_DIR / "engine"), str(LLAMA_DIR / "gguf-py")):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_TIERS = ["Q4_K_XL", "IQ4_XS", "IQ3_S", "Q3_K", "IQ3_XXS", "IQ2_S", "IQ2_XXS"]
DRIVE_FOLDER_PATH = "Models/NemoChonk-Nano-95B-A7B-Colab"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class DriveUploader:
    """Resumable Google Drive uploader with SHA-256 verification (ADC subprocess-safe)."""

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


def ensure_prereqs(prep_dir: Path, cleanup_prev: bool = False):
    if cleanup_prev:
        clean_targets = [
            Path("/content/prep_glimmer15"), Path("/content/out_glimmer15"), Path("/content/hf_glimmer15"),
            Path("/content/prep_cascade3"), Path("/content/out_cascade3"), Path("/content/hf_cascade3"),
            Path("/root/.cache/huggingface/hub"), Path("/root/.cache/huggingface/xet"),
        ]
        for pat in ("work_qwen4*", "out_qwen4*", "work_swift*", "out_swift*"):
            clean_targets.extend(Path("/content").glob(pat))
        for p in clean_targets:
            if p.exists():
                print(f"[Cleanup] Removing old workspace {p} to free Colab disk...", flush=True)
                shutil.rmtree(p, ignore_errors=True)
        print(f"[Cleanup] Free disk on /content: {shutil.disk_usage('/content').free/1e9:.1f} GB", flush=True)

    if not LLAMA_DIR.exists():
        print("[Prep] Cloning llama.cpp...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_DIR)], check=True)
    else:
        print(f"[Prep] Reusing existing llama.cpp at {LLAMA_DIR}", flush=True)

    try:
        import tiktoken  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"], check=True)

    prep_dir.mkdir(parents=True, exist_ok=True)
    from fiskq.hf_factory import aria2_download_hf

    mxfp4_path = prep_dir / "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    if not mxfp4_path.exists():
        print("[Prep] Downloading ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF -> MXFP4 (~59.9 GB) via aria2c...", flush=True)
        aria2_download_hf(
            "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
            prep_dir,
            filenames=["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
        )
        assert mxfp4_path.exists()
    else:
        print(f"[Prep] Reusing existing {mxfp4_path} ({mxfp4_path.stat().st_size/1e9:.2f} GB)", flush=True)

    tekken_path = prep_dir / "tekken.json"
    if not tekken_path.exists():
        print("[Prep] Downloading mistralai/NemoChonk-Nano-95B-A7B-Preview tekken.json...", flush=True)
        aria2_download_hf(
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            prep_dir,
            filenames=["tekken.json"],
        )

    return mxfp4_path, prep_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=DEFAULT_TIERS)
    ap.add_argument("--steps", type=int, default=30, help="Stage 2 steps (default 30)")
    ap.add_argument("--n-calib-seqs", type=int, default=512)
    ap.add_argument("--cleanup-muse", "--cleanup-prev", dest="cleanup_prev", action="store_true", help="Remove old Cascade/Muse workspaces to free Colab disk")
    ap.add_argument("--hf-repo", type=str, default=None, help="Direct Hugging Face target repo (e.g. 0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF)")
    ap.add_argument("--public", action="store_true", help="Create HF repo as public (default: private)")
    ap.add_argument("--max-kl", type=float, default=0.14, help="Auto KL gate: skip HF upload if mean_kl exceeds this (0 to disable)")
    ap.add_argument("--stop-on-cliff", action="store_true", help="Stop walking down tiers once a tier exceeds --max-kl")
    ap.add_argument("--keep-local", action="store_true", help="Keep local finished GGUF after upload")
    ap.add_argument("--rebuild-existing", action="store_true", help="Rebuild & re-upload tiers even if already present on HF/Drive or locally")
    ap.add_argument("--resume-ckpt", action="store_true", help="With --rebuild-existing, keep existing Stage 1 block checkpoints (ckpt_<tier>) to resume mid-tier")
    ap.add_argument("--stream-ckpt-every", type=int, default=10, help="Save 12.9 GB running_streams.pt only every N blocks (default 10; 0 disables stream dump to avoid GCE disk throttling)")
    ap.add_argument("--out-dir", type=str, default=None, help="Output/staging directory (default: auto /dev/shm/out_nemochonk if >=70 GiB free, else /content/out_nemochonk)")
    ap.add_argument("--multi-gpu", action="store_true", help="EXPERIMENTAL: shard Stage 1 MoE experts & attention projections across all visible local CUDA GPUs")
    ap.add_argument("--devices", type=int, nargs="+", default=None, help="EXPERIMENTAL: explicit local CUDA device indices, e.g. --devices 0 1")
    ap.add_argument("--no-drive", action="store_true")
    args = ap.parse_args()

    prep_dir = Path("/content/prep_nemochonk")
    cache_dir = Path("/content/caches_nemochonk")
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 70 * (1024 ** 3):
        out_dir = Path("/dev/shm/out_nemochonk")
        print(f"[FastIO] Using RAM disk {out_dir} ({shutil.disk_usage('/dev/shm').free/1e9:.1f} GB free, zero GCE disk throttling!)", flush=True)
    else:
        out_dir = Path("/content/out_nemochonk")
    use_shm = str(out_dir).startswith("/dev/shm")
    alloc_dir = BASE_DIR / "allocs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NEMOCHONK_MXFP4_GGUF"] = str(prep_dir / "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
    os.environ["NEMOCHONK_MODEL_DIR"] = str(prep_dir)
    os.environ["NEMOCHONK_CACHE_DIR"] = str(cache_dir)
    os.environ["NEMOCHONK_ALLOC_DIR"] = str(alloc_dir)
    os.environ["NEMOCHONK_OUT_DIR"] = str(out_dir)

    mxfp4_gguf, model_dir = ensure_prereqs(prep_dir, cleanup_prev=args.cleanup_prev)
    if str(LLAMA_DIR / "gguf-py") not in sys.path and (LLAMA_DIR / "gguf-py").exists():
        sys.path.insert(0, str(LLAMA_DIR / "gguf-py"))

    import torch
    props = torch.cuda.get_device_properties(0)
    print(f"[NemoChonk] GPU={props.name} (sm_{props.major}{props.minor}, {props.total_memory/1024**3:.1f} GiB)", flush=True)

    hf_uploader = None
    if args.hf_repo:
        from fiskq.hf_factory import DirectHFUploader
        hf_uploader = DirectHFUploader(args.hf_repo, private=(not args.public))

    use_drive = (not args.no_drive) and (hf_uploader is None)
    uploader = DriveUploader(DRIVE_FOLDER_PATH) if use_drive else None
    done_tiers: set[str] = set()
    if not args.rebuild_existing:
        if hf_uploader is not None:
            hf_files = hf_uploader.list_files()
            for t in args.tiers:
                if f"NemoChonk-Nano-95B-A7B-FiskQ-{t}.gguf" in hf_files:
                    done_tiers.add(t)
            print(f"[HF] Already uploaded tiers: {sorted(done_tiers)}", flush=True)
        elif uploader is not None:
            files = uploader.list_files()
            for t in args.tiers:
                if f"NemoChonk-Nano-95B-A7B-FiskQ-{t}.gguf" in files:
                    done_tiers.add(t)
            print(f"[Drive] Connected to MyDrive/{DRIVE_FOLDER_PATH} (id={uploader.folder_id}) | done_tiers={sorted(done_tiers)}", flush=True)
    else:
        print("[Sweep] --rebuild-existing active: rebuilding requested tiers from scratch!", flush=True)

    pending = [t for t in args.tiers if t not in done_tiers]
    print(f"[Sweep] Pending tiers (descending): {pending}", flush=True)
    if not pending:
        print("[Sweep] All requested NemoChonk tiers are already uploaded!", flush=True)
        return

    import nemochonk_teacher as nt
    import nemochonk_allocator as na
    import nemochonk_stage1 as ns1
    import nemochonk_stage2 as ns2
    import nemochonk_eval as ne
    from fiskq import multi_gpu as mgpu

    devices = mgpu.resolve_devices(args.devices, multi_gpu=args.multi_gpu)
    mgpu.announce_multi_gpu(devices)

    # 1. Build F07 FP32 teacher caches + 640x512 calib (~2.5 min on 95 GiB Blackwell!)
    nt.build_all_teacher_caches(gguf_path=mxfp4_gguf, model_dir=model_dir, cache_dir=cache_dir)

    # 2. Load pre-computed exact 40-block KL-Fisher sensitivity table (saves 67 min!) & solve exact MCKP
    sens_path = alloc_dir / "nemochonk_sensitivity_table.json"
    assert sens_path.exists(), f"Missing bundled sensitivity table: {sens_path}"
    tbl = json.loads(sens_path.read_text(encoding="utf-8"))
    print(f"[NemoChonk Alloc] Reusing bundled exact 40-block KL-Fisher table ({len(tbl['tensors'])} tensors)!", flush=True)

    alloc_paths: dict[str, Path] = {}
    for t in pending:
        cfg = na.NEMOCHONK_TIERS[t]
        alloc_paths[t] = na.solve_mckp_tier(
            sens_path, t, cfg["target_gb"], k_only=cfg["k_only"], out_dir=alloc_dir, gguf_path=mxfp4_gguf
        )

    summary_path = out_dir / "nemochonk_colab_summary.json"
    summary: list[dict] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []

    upload_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    upload_futs: list[tuple[Path, concurrent.futures.Future]] = []

    def _bg_upload(file_path: Path, remote_name: str, sum_snap: Path, alloc_p: Path):
        if uploader is None:
            return
        uploader.upload_and_verify(file_path, remote_name=remote_name)
        uploader.upload_and_verify(sum_snap, remote_name="nemochonk_colab_summary.json")
        uploader.upload_and_verify(alloc_p, remote_name=alloc_p.name)

    for t in pending:
        min_free = 55e9 if use_shm else 120e9
        if hf_uploader is not None and shutil.disk_usage(out_dir).free < min_free:
            print(f"[Disk] Free space on {out_dir} {shutil.disk_usage(out_dir).free/1e9:.1f} GB < {min_free/1e9:.0f} GB -> waiting for pending HF uploads to finish & reclaim space...", flush=True)
            hf_uploader.wait_all()
        while shutil.disk_usage(out_dir).free < (55e9 if use_shm else 75e9) and upload_futs:
            old_path, old_fut = upload_futs.pop(0)
            old_fut.result()
            if old_path.exists():
                old_path.unlink()
                print(f"[Cleanup] Freed disk before tier {t}: {old_path.name}", flush=True)

        print("\n" + "=" * 78, flush=True)
        print(f"[Sweep:NemoChonk] Building tier={t} (Stage 1 -> Stage 2 -> 5-Domain KL -> {'Direct HF' if hf_uploader else 'Bg Drive'})", flush=True)
        print("=" * 78, flush=True)

        if args.rebuild_existing:
            for stale in (
                out_dir / f"NemoChonk-Nano-95B-A7B-FiskQ-{t}-S1.gguf",
                out_dir / f"NemoChonk-Nano-95B-A7B-FiskQ-{t}-S2.gguf",
                out_dir / f"NemoChonk-Nano-95B-A7B-FiskQ-{t}.gguf",
            ):
                if stale.exists():
                    if args.resume_ckpt and stale.name.endswith("-S1.gguf"):
                        print(f"[Sweep:{t}] --resume-ckpt active: preserving finished {stale.name}!", flush=True)
                        continue
                    stale.unlink()
            stale_ckpt = out_dir / f"ckpt_{t}"
            if stale_ckpt.exists() and not args.resume_ckpt:
                shutil.rmtree(stale_ckpt, ignore_errors=True)
            elif stale_ckpt.exists() and args.resume_ckpt:
                print(f"[Sweep:{t}] --resume-ckpt active: preserving {stale_ckpt} to resume Stage 1!", flush=True)
        s1_gguf = ns1.run_nemochonk_stage1(
            tier_name=t,
            alloc_path=alloc_paths[t],
            gguf_path=mxfp4_gguf,
            cache_dir=cache_dir,
            out_dir=out_dir,
            n_calib_seqs=args.n_calib_seqs,
            stream_ckpt_every=args.stream_ckpt_every,
            devices=devices,
        )
        ckpt_dir = out_dir / f"ckpt_{t}"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[Cleanup] Deleted Stage 1 block checkpoints: {ckpt_dir}", flush=True)

        gc.collect()
        torch.cuda.empty_cache()

        if args.steps > 0:
            # Strict 3-way hygiene: Stage 2 gates its own LR & monotonic S1-vs-S2 acceptance
            # exclusively on internal dev_gate (NEVER reads reported eval before selecting!)
            s2_gguf = ns2.run_nemochonk_stage2(s1_gguf, steps=args.steps, cache_dir=cache_dir, in_place=use_shm)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            s2_gguf = s1_gguf

        final_name = f"NemoChonk-Nano-95B-A7B-FiskQ-{t}.gguf"
        final_local = out_dir / final_name
        if s2_gguf != s1_gguf:
            winner_stage = "S2"
            if s1_gguf.exists() and s1_gguf != final_local:
                s1_gguf.unlink()
            if s2_gguf != final_local:
                os.replace(s2_gguf, final_local)
        else:
            winner_stage = "S1"
            if s1_gguf != final_local:
                os.replace(s1_gguf, final_local)

        winner_ev = ne.evaluate_nemochonk_gguf(final_local, cache_dir=cache_dir)

        rec = {
            "tier": t,
            "file": final_name,
            "selected_stage": winner_stage,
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
                print(f"[KL-Gate:{t}] --stop-on-cliff active -> stopping descending sweep!", flush=True)
                break
            continue

        free_gb = shutil.disk_usage(out_dir).free / 1e9
        if hf_uploader is not None:
            print(f"[Sweep:{t}] Queuing direct HF upload -> {args.hf_repo} (mean_kl={mean_kl:.5f}, ppl={winner_ev.get('ppl')}, free_disk={free_gb:.1f} GB)", flush=True)
            hf_uploader.submit_tier(
                final_local,
                tier=t,
                eval_dict=winner_ev,
                alloc_path=alloc_paths[t],
                remote_name=final_name,
                delete_after=(not args.keep_local),
                extra_meta={"selected_stage": winner_stage, "gpu": props.name},
            )
        elif uploader is not None:
            print(f"[Sweep:{t}] Kept locally at {final_local} (Colab free disk: {free_gb:.1f} GB) | queued background Drive upload!", flush=True)
            sum_snap = out_dir / f"nemochonk_colab_summary_{t}.json"
            shutil.copy2(summary_path, sum_snap)
            upload_futs.append((final_local, upload_exec.submit(_bg_upload, final_local, final_name, sum_snap, alloc_paths[t])))

        gc.collect()
        torch.cuda.empty_cache()

    if hf_uploader is not None:
        hf_uploader.wait_all()
    if upload_futs:
        print(f"\n[Drive] Waiting for {len(upload_futs)} background Drive upload(s) to finish verifying...", flush=True)
        for _, fut in upload_futs:
            fut.result()
    upload_exec.shutdown(wait=True)
    print("\n[Sweep:NemoChonk] ALL TIERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
