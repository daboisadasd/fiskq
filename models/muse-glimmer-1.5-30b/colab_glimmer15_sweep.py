"""
Unattended, Resumable Google Colab Quantization & Drive Upload Sweep
for meta-models/Muse-Glimmer-1.5-30B (FiskQ).

Workflow:
  1. Shallow-clone ggml-org/llama.cpp for convert_hf_to_gguf.py + gguf-py (no C++ build needed).
  2. Download meta-models/Muse-Glimmer-1.5-30B via hf_xet, convert to BF16 GGUF + BF16 mmproj,
     immediately delete raw .safetensors shards to keep >140 GB free Colab disk.
  3. Run 1-prompt BF16 parity check ("The capital of France is" -> "Paris").
  4. Upload mmproj to Google Drive via pure REST API (zero /content/drive FUSE) with SHA-256 verify.
  5. Build leak-free F07 FP32 teacher caches & 52-layer exact KL-Fisher sensitivity table.
  6. For each tier (descending from IQ4): Stage 1 -> Stage 2 (40 steps) -> 4-domain KL eval ->
     resumable Drive REST API upload + SHA-256 verify -> update Drive state.json -> clean local GGUF.
  7. Zero slow LLM benchmark suites on Colab — test locally once downloaded from Drive!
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
for p in (str(BASE_DIR), str(BASE_DIR / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from colab_drive_uploader import GoogleDriveRestBackend, compute_file_sha256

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
        from huggingface_hub import snapshot_download
        os.environ["HF_HUB_ENABLE_HF_XET"] = "1"
        ignore = ["*.safetensors"] if (not need_bf16 and not need_mmproj) else None
        print(f"[Prep] Downloading {REPO_ID} -> {model_dir} (ignore={ignore})...", flush=True)
        snapshot_download(repo_id=REPO_ID, local_dir=str(model_dir), ignore_patterns=ignore)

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
    ap.add_argument("--tiers", nargs="+", default=["IQ4_XS", "Q4_K", "IQ3_S", "IQ3_XXS", "IQ2_S"])
    ap.add_argument("--stage2-steps", type=int, default=40)
    ap.add_argument("--keep-local", action="store_true", help="Do not delete local finished GGUF after Drive verification")
    args = ap.parse_args()

    t_sweep = time.time()
    ensure_llama_cpp(args.llama_dir)
    if str(args.llama_dir / "gguf-py") not in sys.path:
        sys.path.insert(0, str(args.llama_dir / "gguf-py"))

    import glimmer15_fiskq as g15

    backend = GoogleDriveRestBackend()
    folder_id = backend.ensure_folder_path(args.drive_folder)
    state = load_drive_state(backend, folder_id)
    print(f"[Drive] Connected to {args.drive_folder} (id={folder_id}) | done_tiers={list(state.get('completed_tiers', {}).keys())}", flush=True)

    pending = [t for t in args.tiers if t not in state.get("completed_tiers", {})]
    if not pending:
        print("[Sweep] All requested tiers are already built & verified on Drive!", flush=True)
        return
    print(f"[Sweep] Pending tiers (descending): {pending}", flush=True)

    model_dir, bf16_gguf, mmproj_gguf = ensure_bf16_gguf_and_mmproj(args.work_root, args.llama_dir)

    # Upload mmproj once & verify SHA-256
    if not state.get("mmproj_uploaded") and mmproj_gguf.exists():
        mm_info = upload_and_verify(backend, folder_id, mmproj_gguf)
        state["mmproj_uploaded"] = True
        state["mmproj"] = mm_info
        save_drive_state(backend, folder_id, state, args.work_root)

    # 1-prompt BF16 forward parity gate before spending any compute
    g15.sanity_check_gguf(bf16_gguf, model_dir)

    cache_dir = args.work_root / "caches_glimmer15"
    alloc_dir = args.work_root / "allocs_glimmer15"
    out_dir = args.work_root / "out_glimmer15"

    g15.build_teacher_caches(bf16_gguf, model_dir, cache_dir)
    alloc_paths = g15.profile_and_allocate(bf16_gguf, cache_dir, alloc_dir)

    for tier in pending:
        if tier not in alloc_paths:
            raise ValueError(f"Unknown tier '{tier}'. Valid: {list(alloc_paths.keys())}")
        print(f"\n==========================================================================", flush=True)
        print(f"[Sweep:Glimmer1.5] Building tier={tier} (Stage 1 -> Stage 2 -> KL -> Drive)", flush=True)
        print(f"==========================================================================", flush=True)

        s1_gguf = g15.run_stage1_tier(tier, alloc_paths[tier], bf16_gguf, cache_dir, out_dir)
        final_gguf = out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier}.gguf"
        g15.run_stage2_tier(s1_gguf, cache_dir, out_gguf=final_gguf, steps=args.stage2_steps)

        # Remove intermediate -S1.gguf immediately to save disk space
        if s1_gguf.exists() and s1_gguf != final_gguf:
            s1_gguf.unlink()

        eval_res = g15.evaluate_gguf_kl(final_gguf, cache_dir)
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

    print(f"\n[Sweep:Glimmer1.5] ALL TIERS COMPLETE & VERIFIED ON DRIVE in {(time.time()-t_sweep)/60:.1f} min!", flush=True)
    print(json.dumps(state.get("completed_tiers", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
