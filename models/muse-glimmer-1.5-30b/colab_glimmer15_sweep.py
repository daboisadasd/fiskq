"""
Unattended, Resumable Google Colab Quantization & Direct-to-HF (or Drive) Upload Sweep
for meta-models/Muse-Glimmer-1.5-30B (FiskQ V11+).

Workflow:
  1. Shallow-clone ggml-org/llama.cpp for convert_hf_to_gguf.py + gguf-py (no C++ build needed).
  2. Download meta-models/Muse-Glimmer-1.5-30B via aria2c, convert to BF16 GGUF + BF16 mmproj,
     immediately delete raw .safetensors shards to keep >140 GB free Colab disk.
  3. Run 1-prompt BF16 parity check ("The capital of France is" -> "Paris").
  4. Upload mmproj to Hugging Face (`--hf-repo`) or Google Drive REST API with SHA-256 verify.
  5. Build leak-free F07 FP32 teacher caches (with V11+ tail16 + reasoning chat) & 52-layer
     exact measured KL-Fisher sensitivity table.
  6. For each tier (descending from Q5_K_XL): Stage 1 (EB shrinkage + channel smoothing) ->
     Stage 2 (tail16 + reasoning chat + val-gated discrete code flips) -> S1 vs S2 KL guard ->
     KL cliff gate -> non-blocking Direct-to-HF (or Drive) upload with SHA-256 verify.
"""
from __future__ import annotations

import argparse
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
for p in (str(BASE_DIR), str(CODE_DIR), str(ENGINE_DIR), str(BASE_DIR / "engine")):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"


def run_cmd(cmd: list[str], cwd: Path | None = None):
    print(f"[Cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_llama_cpp(llama_dir: Path):
    conv = llama_dir / "convert_hf_to_gguf.py"
    if conv.exists() and (llama_dir / "conversion" / "muse_glimmer.py").exists():
        print(f"[Prep] Reusing existing llama.cpp at {llama_dir}", flush=True)
        return
    if llama_dir.exists():
        shutil.rmtree(llama_dir)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    assert (llama_dir / "conversion" / "muse_glimmer.py").exists(), "llama.cpp missing muse_glimmer converter!"


def ensure_bf16_gguf_and_mmproj(work_root: Path, llama_dir: Path) -> tuple[Path, Path, Path]:
    model_dir = work_root / "hf_glimmer15"
    prep_dir = work_root / "prep_glimmer15"
    prep_dir.mkdir(parents=True, exist_ok=True)
    bf16_gguf = prep_dir / "Muse-Glimmer-1.5-30B-BF16.gguf"
    mmproj_gguf = prep_dir / "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"

    need_bf16 = not (bf16_gguf.exists() and bf16_gguf.stat().st_size > 40_000_000_000)
    need_mmproj = not (mmproj_gguf.exists() and mmproj_gguf.stat().st_size > 1_000_000_000)

    if need_bf16 or need_mmproj or not (model_dir / "tokenizer.json").exists():
        from fiskq.hf_factory import aria2_download_hf
        ignore = ("*.safetensors",) if (not need_bf16 and not need_mmproj) else ()
        print(f"[Prep] Downloading {REPO_ID} -> {model_dir} (aria2c, ignore={ignore})...", flush=True)
        aria2_download_hf(REPO_ID, model_dir, ignore_patterns=ignore)

    if need_bf16:
        print(f"[Prep] Converting text trunk -> {bf16_gguf} (BF16)...", flush=True)
        tmp = bf16_gguf.with_suffix(".gguf.tmp")
        run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(model_dir), "--outfile", str(tmp), "--outtype", "bf16"])
        os.replace(tmp, bf16_gguf)
        print(f"[Prep] BF16 GGUF ready: {bf16_gguf.stat().st_size / 1e9:.2f} GB", flush=True)

    if need_mmproj:
        print(f"[Prep] Converting vision mmproj -> {mmproj_gguf} (BF16)...", flush=True)
        tmp_mm = mmproj_gguf.with_suffix(".gguf.tmp")
        run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(model_dir), "--mmproj", "--outfile", str(tmp_mm), "--outtype", "bf16"])
        os.replace(tmp_mm, mmproj_gguf)
        print(f"[Prep] BF16 mmproj ready: {mmproj_gguf.stat().st_size / 1e9:.2f} GB", flush=True)

    # Free 59.5 GB of raw .safetensors shards immediately once BF16 GGUF + mmproj exist!
    freed = 0
    for sf in model_dir.glob("*.safetensors"):
        freed += sf.stat().st_size
        sf.unlink()
    if freed > 0:
        print(f"[Prep] Reclaimed {freed / 1e9:.2f} GB by removing raw HF .safetensors shards (keeping tokenizer/configs)", flush=True)

    return model_dir, bf16_gguf, mmproj_gguf


def load_drive_state(backend: GoogleDriveRestBackend, folder_id: str) -> dict:
    hit = backend.find_file(folder_id, "state.json")
    if not hit:
        return {"repo": REPO_ID, "completed_tiers": {}, "mmproj_uploaded": False}
    raw = backend.download_bytes(hit["id"])
    return json.loads(raw.decode("utf-8"))


def save_drive_state(backend: GoogleDriveRestBackend, folder_id: str, state: dict, work_root: Path):
    p = work_root / "state.json"
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")
    hit = backend.find_file(folder_id, "state.json")
    backend.upload_resumable(p, folder_id, "state.json", mime_type="application/json", existing_file_id=hit["id"] if hit else None)


def upload_and_verify(backend: GoogleDriveRestBackend, folder_id: str, local_path: Path) -> dict:
    from colab_drive_uploader import compute_file_sha256

    name = local_path.name
    print(f"[Drive] Computing SHA-256 for {name} ({local_path.stat().st_size / 1e9:.3f} GB)...", flush=True)
    local_sha, local_size = compute_file_sha256(local_path)

    existing = backend.find_file(folder_id, name)
    if existing and str(existing.get("sha256Checksum", "")).lower() == local_sha and int(existing.get("size", 0)) == local_size:
        print(f"[Drive] Already verified on Drive (SHA-256 match): {name}", flush=True)
        return {"id": existing["id"], "name": name, "size": local_size, "sha256": local_sha}

    t0 = time.time()
    meta = backend.upload_resumable(
        local_path, folder_id, name,
        existing_file_id=existing["id"] if existing else None,
    )
    remote_sha = str(meta.get("sha256Checksum", "")).lower()
    remote_size = int(meta.get("size", 0))
    if remote_sha != local_sha or remote_size != local_size:
        raise RuntimeError(f"Drive SHA-256/size mismatch for {name}: local=({local_size}, {local_sha}) vs remote=({remote_size}, {remote_sha})")
    mbps = (local_size / 1e6) / max(1.0, time.time() - t0)
    print(f"[Drive] VERIFIED {name} ({local_size / 1e9:.3f} GB) in {(time.time()-t0)/60:.1f}m ({mbps:.1f} MB/s) | sha256={local_sha[:16]}...", flush=True)
    return {"id": meta["id"], "name": name, "size": local_size, "sha256": local_sha}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=Path("/content"))
    ap.add_argument("--llama-dir", type=Path, default=Path("/content/llama.cpp"))
    ap.add_argument("--drive-folder", type=str, default="MyDrive/Models/Muse-Glimmer-1.5-Colab")
    ap.add_argument("--tiers", nargs="+", default=["IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"])
    ap.add_argument("--stage2-steps", "--steps", dest="stage2_steps", type=int, default=40)
    ap.add_argument("--hf-repo", type=str, default=None, help="Direct Hugging Face target repo (e.g. 0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF)")
    ap.add_argument("--public", action="store_true", help="Create HF repo as public (default: private)")
    ap.add_argument("--max-kl", type=float, default=0.30, help="Auto KL gate: skip HF upload if mean_kl exceeds this (0 to disable)")
    ap.add_argument("--stop-on-cliff", action="store_true", help="Stop walking down tiers once a tier exceeds --max-kl")
    ap.add_argument("--cleanup-prev", action="store_true", help="Clean previous Cascade/NemoChonk /content workspaces to free Colab disk")
    ap.add_argument("--rebuild-existing", action="store_true", help="Rebuild & re-upload tiers even if already present on HF/Drive or locally")
    ap.add_argument("--reuse-s1", action="store_true", help="With --rebuild-existing, reuse any already-finished local *-S1.gguf instead of deleting it")
    ap.add_argument("--keep-local", action="store_true", help="Do not delete local finished GGUF after upload")
    args = ap.parse_args()

    if args.cleanup_prev:
        for p in (
            Path("/content/prep_cascade3"), Path("/content/out_cascade3"), Path("/content/hf_cascade3"),
            Path("/content/prep_nemochonk"), Path("/content/out_nemochonk"),
        ):
            if p.exists():
                print(f"[Cleanup] Removing {p} to free Colab disk...", flush=True)
                shutil.rmtree(p, ignore_errors=True)

    t_sweep = time.time()
    ensure_llama_cpp(args.llama_dir)
    if str(args.llama_dir / "gguf-py") not in sys.path:
        sys.path.insert(0, str(args.llama_dir / "gguf-py"))

    import glimmer15_fiskq as g15

    hf_uploader = None
    backend = None
    folder_id = None
    state = {"repo": REPO_ID, "completed_tiers": {}, "mmproj_uploaded": False}

    if args.hf_repo:
        from fiskq.hf_factory import DirectHFUploader
        hf_uploader = DirectHFUploader(args.hf_repo, private=(not args.public))
        hf_files = hf_uploader.list_files()
        done = [] if args.rebuild_existing else [t for t in args.tiers if f"Muse-Glimmer-1.5-30B-FiskQ-{t}.gguf" in hf_files]
        print(f"[HF] Already uploaded tiers: {done}", flush=True)
        pending = [t for t in args.tiers if t not in done]
    else:
        from colab_drive_uploader import GoogleDriveRestBackend, compute_file_sha256  # noqa: F401
        backend = GoogleDriveRestBackend()
        folder_id = backend.ensure_folder_path(args.drive_folder)
        state = load_drive_state(backend, folder_id)
        print(f"[Drive] Connected to {args.drive_folder} (id={folder_id}) | done_tiers={list(state.get('completed_tiers', {}).keys())}", flush=True)
        pending = list(args.tiers) if args.rebuild_existing else [t for t in args.tiers if t not in state.get("completed_tiers", {})]

    if not pending:
        print("[Sweep] All requested Muse-Glimmer-1.5 tiers are already uploaded!", flush=True)
        return
    print(f"[Sweep] Pending tiers (descending): {pending}", flush=True)

    model_dir, bf16_gguf, mmproj_gguf = ensure_bf16_gguf_and_mmproj(args.work_root, args.llama_dir)

    if hf_uploader is not None and mmproj_gguf.exists():
        hf_uploader.upload_aux_file(mmproj_gguf, delete_after=False)
    elif backend is not None and not state.get("mmproj_uploaded") and mmproj_gguf.exists():
        mm_info = upload_and_verify(backend, folder_id, mmproj_gguf)
        state["mmproj_uploaded"] = True
        state["mmproj"] = mm_info
        save_drive_state(backend, folder_id, state, args.work_root)

    # 1-prompt BF16 forward parity gate before spending any compute
    g15.sanity_check_gguf(bf16_gguf, model_dir)

    cache_dir = args.work_root / "caches_glimmer15"
    alloc_dir = args.work_root / "allocs_glimmer15"
    # FastIO: use RAM-backed /dev/shm for GGUF staging/output when available (>60 GB free) to bypass Colab GCE disk throttling!
    shm_root = Path("/dev/shm")
    if shm_root.exists() and shutil.disk_usage(shm_root).free > 60_000_000_000:
        out_dir = shm_root / "out_glimmer15"
        print(f"[FastIO] Using RAM disk {out_dir} ({shutil.disk_usage(shm_root).free / 1e9:.1f} GB free, zero GCE disk throttling!)", flush=True)
    else:
        out_dir = args.work_root / "out_glimmer15"
    out_dir.mkdir(parents=True, exist_ok=True)

    g15.build_teacher_caches(bf16_gguf, model_dir, cache_dir)
    alloc_paths = g15.profile_and_allocate(bf16_gguf, cache_dir, alloc_dir)

    for tier in pending:
        if tier not in alloc_paths:
            raise ValueError(f"Unknown tier '{tier}'. Valid: {list(alloc_paths.keys())}")
        cfg = g15.GLIMMER15_TIERS[tier]
        print(f"\n==========================================================================", flush=True)
        print(f"[Sweep:Glimmer1.5] Building tier={tier} (V16 Stage 1 -> Stage 2 -> Boomerang={cfg.get('boomerang', False)} -> Blind KL -> {'Direct HF' if hf_uploader else 'Drive'})", flush=True)
        print(f"==========================================================================", flush=True)

        if args.rebuild_existing:
            stale_files = [
                out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}-S2.gguf",
                out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}.gguf",
            ]
            if not args.reuse_s1:
                stale_files.insert(0, out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}-S1.gguf")
            for stale in stale_files:
                if stale.exists():
                    stale.unlink()
        s1_gguf = g15.run_stage1_tier(tier, alloc_paths[tier], bf16_gguf, cache_dir, out_dir)
        final_gguf = out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}.gguf"
        # Strict 3-way hygiene: Stage 2 & Boomerang select strictly on internal_dev (blind eval NEVER touched!)
        _, dev_kl_base, dev_kl_s1 = g15.run_stage2_tier(s1_gguf, cache_dir, out_gguf=final_gguf, steps=args.stage2_steps)

        if cfg.get("boomerang", False) and dev_kl_base < dev_kl_s1 * 0.995:
            ratios_p = out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}-boom-ratios.pt"
            print(f"[Glimmer1.5 Boomerang:{tier}] Extracting d_s2/d_s1 ratios and re-running Stage 1 -> Stage 2...", flush=True)
            ratios = g15.extract_boomerang_scale_ratios(s1_gguf, final_gguf)
            g15.torch.save(ratios, ratios_p)
            if s1_gguf.exists():
                s1_gguf.unlink()
            s1_b = out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}-S1-boom.gguf"
            s2_b = out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}-S2-boom.gguf"
            g15.run_stage1_tier(tier, alloc_paths[tier], bf16_gguf, cache_dir, out_dir, scale_mul_map=ratios, out_gguf_override=s1_b)
            _, dev_kl_boom, _ = g15.run_stage2_tier(s1_b, cache_dir, out_gguf=s2_b, steps=args.stage2_steps)
            if dev_kl_boom < dev_kl_base:
                print(f"[Glimmer1.5 Boomerang:{tier}] ACCEPTED! internal dev_KL {dev_kl_base:.5f} -> {dev_kl_boom:.5f}", flush=True)
                os.replace(s2_b, final_gguf)
            else:
                print(f"[Glimmer1.5 Boomerang:{tier}] REJECTED (internal dev_KL {dev_kl_base:.5f} -> {dev_kl_boom:.5f}), keeping base S2.", flush=True)
                if s2_b.exists():
                    s2_b.unlink()
            if s1_b.exists():
                s1_b.unlink()
            if ratios_p.exists():
                ratios_p.unlink()

        if s1_gguf.exists():
            s1_gguf.unlink()

        eval_res = g15.evaluate_gguf_kl(final_gguf, cache_dir)
        mean_kl = float(eval_res["mean_kl"])
        if args.max_kl > 0 and mean_kl > args.max_kl:
            print(f"[KL-Gate:{tier}] mean_kl={mean_kl:.5f} > max_kl={args.max_kl:.5f} -> SKIPPING upload!", flush=True)
            if not args.keep_local and final_gguf.exists():
                final_gguf.unlink()
            if args.stop_on_cliff:
                print(f"[KL-Gate:{tier}] --stop-on-cliff active -> stopping descending sweep!", flush=True)
                break
            continue

        if hf_uploader is not None:
            hf_uploader.submit_tier(
                final_gguf,
                tier=tier,
                eval_dict=eval_res,
                alloc_path=alloc_paths[tier],
                delete_after=(not args.keep_local),
            )
        else:
            drive_info = upload_and_verify(backend, folder_id, final_gguf)
            state.setdefault("completed_tiers", {})[tier] = {
                "eval": eval_res,
                "drive": drive_info,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            save_drive_state(backend, folder_id, state, args.work_root)
            if not args.keep_local:
                final_gguf.unlink()
                print(f"[Cleanup] Deleted verified local GGUF: {final_gguf.name}", flush=True)

    if hf_uploader is not None:
        hf_uploader.wait_all()
    print(f"\n[Sweep:Glimmer1.5] ALL TIERS COMPLETE in {(time.time()-t_sweep)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
