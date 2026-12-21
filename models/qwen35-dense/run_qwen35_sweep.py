"""
Cross-Platform (Local Consumer GPU & Google Colab) Direct-to-HuggingFace Sweep
for Qwen3.5 Dense + Vision (`qwen35`) models (default: Sandflow/dust-research-v1-9b).

Steps:
  1. Download base HF repo (via aria2c or huggingface_hub) & convert to stock BF16 text GGUF + BF16 mmproj GGUF.
  2. Upload lossless BF16 mmproj directly to Hugging Face (if vision tower present).
  3. Run exact parity check, build V11+ F07 FP32 caches + exact reverse-mode KL-Fisher table.
  4. Walk descending tiers (Q6_K_XL -> Q5_K_XL -> Q5_K_M -> Q4_K_XL -> IQ4_XS -> IQ3_S -> IQ3_XXS):
     Stage 1 -> Stage 2 -> 5-Domain Held-Out KL -> Auto KL Gate -> Direct HF Upload!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parents[1] / "code" if len(BASE_DIR.parents) >= 2 else BASE_DIR
for p in (str(BASE_DIR), str(CODE_DIR), str(CODE_DIR / "fiskq" / "engine")):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

DEFAULT_BASE_MODEL = "Sandflow/dust-research-v1-9b"
DEFAULT_TIERS = ["Q6_K_XL", "Q5_K_XL", "Q5_K_M", "Q4_K_XL", "NVFP4", "IQ4_XS", "IQ3_S", "IQ3_XXS"]


def find_or_clone_llama_cpp(llama_dir: Path | None) -> Path:
    sibling = BASE_DIR.parents[2] / "llama.cpp" if len(BASE_DIR.parents) >= 3 else None
    env_dir = Path(os.environ["LLAMA_CPP_DIR"]) if os.environ.get("LLAMA_CPP_DIR") else None
    candidates = [p for p in (llama_dir, env_dir, sibling, Path.cwd() / "llama.cpp", Path("/content/llama.cpp")) if p is not None]
    for c in candidates:
        if (c / "convert_hf_to_gguf.py").exists():
            print(f"[Prep] Reusing llama.cpp at {c}", flush=True)
            return c
    target = llama_dir or (Path("/content/llama.cpp") if os.name != "nt" else Path.cwd() / "llama.cpp")
    print(f"[Prep] Cloning llama.cpp -> {target}...", flush=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(target)], check=True)
    return target


def ensure_bf16_and_mmproj(
    base_model: str,
    model_prefix: str,
    prep_dir: Path,
    llama_dir: Path,
    keep_safetensors: bool = False,
) -> tuple[Path, Path, Path | None]:
    prep_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = prep_dir / "hf_src"
    bf16_gguf = prep_dir / f"{model_prefix}-BF16.gguf"
    mmproj_gguf = prep_dir / f"mmproj-{model_prefix}-BF16.gguf"

    need_text = not (bf16_gguf.exists() and bf16_gguf.stat().st_size > 1_000_000_000)
    has_vision = False
    if (hf_dir / "config.json").exists():
        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        has_vision = ("vision_config" in cfg)
    need_mmproj = (not mmproj_gguf.exists()) and (need_text or has_vision)

    if need_text or need_mmproj:
        hf_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Prep] Downloading {base_model} -> {hf_dir}...", flush=True)
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=base_model,
            local_dir=str(hf_dir),
            ignore_patterns=["assets/*", "*.png", "*.webp", "*.jpg", "*.gif"],
        )
        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        has_vision = ("vision_config" in cfg)

        conv_py = llama_dir / "convert_hf_to_gguf.py"
        if need_text:
            tmp = bf16_gguf.with_suffix(".gguf.tmp")
            print(f"[Prep] Converting text trunk -> {bf16_gguf.name} (BF16)...", flush=True)
            subprocess.run([sys.executable, str(conv_py), str(hf_dir), "--outfile", str(tmp), "--outtype", "bf16"], check=True)
            os.replace(tmp, bf16_gguf)
            print(f"[Prep] BF16 text GGUF ready: {bf16_gguf.stat().st_size/1e9:.2f} GB", flush=True)

        if has_vision and not mmproj_gguf.exists():
            tmp_m = mmproj_gguf.with_suffix(".gguf.tmp")
            print(f"[Prep] Converting vision tower -> {mmproj_gguf.name} (BF16 --mmproj)...", flush=True)
            subprocess.run([sys.executable, str(conv_py), str(hf_dir), "--mmproj", "--outfile", str(tmp_m), "--outtype", "bf16"], check=True)
            os.replace(tmp_m, mmproj_gguf)
            print(f"[Prep] BF16 mmproj ready: {mmproj_gguf.stat().st_size/1e9:.2f} GB", flush=True)

        if not keep_safetensors:
            reclaimed = 0
            for sf in hf_dir.glob("*.safetensors"):
                reclaimed += sf.stat().st_size
                sf.unlink()
            if reclaimed:
                print(f"[Prep] Reclaimed {reclaimed/1e9:.2f} GB raw safetensors (kept tokenizer/configs)", flush=True)
    else:
        print(f"[Prep] Reusing existing {bf16_gguf.name} ({bf16_gguf.stat().st_size/1e9:.2f} GB)", flush=True)

    return bf16_gguf, hf_dir, (mmproj_gguf if mmproj_gguf.exists() else None)


def main():
    ap = argparse.ArgumentParser(description="FiskQ Qwen3.5 Dense + Vision (e.g. Dust-9B) Sweep")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--model-prefix", type=str, default=None, help="Output filename prefix (default: <repo_name>-FiskQ)")
    ap.add_argument("--work-dir", type=str, default=None, help="Local workspace root (default: /content/work_qwen35 or ./work_qwen35)")
    ap.add_argument("--llama-dir", type=str, default=None, help="Path to llama.cpp checkout")
    ap.add_argument("--tiers", nargs="+", default=DEFAULT_TIERS)
    ap.add_argument("--steps", type=int, default=40, help="Stage 2 KL recovery steps (default 40; 0 to disable)")
    ap.add_argument("--hf-repo", type=str, default=None, help="Direct HF upload repo (e.g. 0xref/dust-research-v1-9b-FiskQ-GGUF)")
    ap.add_argument("--public", action="store_true", help="Create HF repo as public")
    ap.add_argument("--max-kl", type=float, default=0.12, help="Auto KL gate: skip upload if mean_kl > max_kl (0 to disable)")
    ap.add_argument("--stop-on-cliff", action="store_true", help="Stop descending sweep once a tier exceeds --max-kl")
    ap.add_argument("--keep-local", action="store_true", help="Keep finished local GGUFs after HF upload")
    ap.add_argument("--keep-safetensors", action="store_true", help="Keep raw HF safetensors after BF16 GGUF conversion")
    ap.add_argument("--rebuild-existing", action="store_true", help="Rebuild tiers even if already present on HF")
    ap.add_argument("--resume-ckpt", action="store_true", help="With --rebuild-existing, preserve finished local -S1.gguf checkpoints")
    ap.add_argument("--boomerang", action=argparse.BooleanOptionalAction, default=True, help="V12 FiskQ-Boomerang closed-loop (S1->S2->S1-ReQuant->S2) for sub-4-bit tiers (s1_kl >= 0.05; enabled by default)")
    ap.add_argument("--multi-gpu", action="store_true", help="EXPERIMENTAL: use all visible local CUDA GPUs (Stage 1 parallel projections + Stage 2 pipeline split)")
    ap.add_argument("--devices", type=int, nargs="+", default=None, help="EXPERIMENTAL: explicit local CUDA device indices, e.g. --devices 0 1")
    args = ap.parse_args()

    repo_short = args.base_model.rstrip("/").split("/")[-1]
    model_prefix = args.model_prefix or f"{repo_short}-FiskQ"
    if args.work_dir:
        work_root = Path(args.work_dir)
    else:
        work_root = Path(f"/content/work_{repo_short.lower()}") if os.name != "nt" else Path.cwd() / f"work_{repo_short.lower()}"

    prep_dir = work_root / "prep"
    cache_dir = work_root / "caches"
    alloc_dir = work_root / "allocs"
    out_dir = work_root / "out"
    for d in (prep_dir, cache_dir, alloc_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    llama_dir = find_or_clone_llama_cpp(Path(args.llama_dir) if args.llama_dir else None)
    gguf_py = llama_dir / "gguf-py"
    if gguf_py.exists() and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))

    hf_uploader = None
    done_tiers: set[str] = set()
    existing_files: set[str] = set()
    if args.hf_repo:
        from fiskq.hf_factory import DirectHFUploader
        hf_uploader = DirectHFUploader(args.hf_repo, private=(not args.public))
        existing_files = set(hf_uploader.list_files())
        if not args.rebuild_existing:
            for t in args.tiers:
                if f"{model_prefix}-{t}.gguf" in existing_files:
                    done_tiers.add(t)
        print(f"[HF] Already uploaded tiers: {sorted(done_tiers)}", flush=True)

    pending = [t for t in args.tiers if t not in done_tiers]
    print(f"[Sweep:Qwen3.5] Model={args.base_model} | Pending tiers: {pending}", flush=True)
    if not pending:
        print("[Sweep:Qwen3.5] All requested tiers are already uploaded!", flush=True)
        return

    bf16_gguf, hf_dir, mmproj_gguf = ensure_bf16_and_mmproj(
        args.base_model, model_prefix, prep_dir, llama_dir, keep_safetensors=args.keep_safetensors,
    )

    if hf_uploader is not None and mmproj_gguf is not None and mmproj_gguf.name not in existing_files:
        hf_uploader.upload_aux_file(mmproj_gguf, remote_name=mmproj_gguf.name)

    import torch
    from fiskq import multi_gpu as mgpu
    import qwen35_fiskq as q35

    devices = mgpu.resolve_devices(args.devices, multi_gpu=args.multi_gpu)
    mgpu.announce_multi_gpu(devices)

    # 1. Exact llama.cpp parity check
    q35.sanity_check_parity(bf16_gguf, hf_dir)

    # 2. Build V11+ F07 FP32 teacher caches + diverse calib
    q35.build_teacher_caches(bf16_gguf, hf_dir, cache_dir)

    # 3. Exact 32-layer reverse-mode KL-Fisher table + MCKP allocations
    sens_path = q35.build_sensitivity_table(bf16_gguf, cache_dir, alloc_dir / "qwen35_sensitivity_table.json")
    tier_cfgs = q35.resolve_tier_targets(bf16_gguf)
    alloc_paths: dict[str, Path] = {}
    for t in pending:
        assert t in tier_cfgs, f"Unknown tier {t}; expected one of {list(tier_cfgs)}"
        cfg = tier_cfgs[t]
        alloc_paths[t] = q35.solve_mckp_tier(sens_path, t, cfg["target_gb"], k_only=cfg["k_only"], out_dir=alloc_dir, nvfp4=cfg.get("nvfp4", False))

    summary_path = out_dir / "qwen35_summary.json"
    summary: list[dict] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []

    for t in pending:
        print("\n" + "=" * 78, flush=True)
        print(f"[Sweep:Qwen3.5] Building tier={t} (Stage 1 -> Stage 2 -> 5-Domain KL -> {'Direct HF' if hf_uploader else 'Local'})", flush=True)
        print("=" * 78, flush=True)

        if args.rebuild_existing:
            stale_list = [out_dir / f"{model_prefix}-{t}.gguf"]
            if not args.resume_ckpt:
                stale_list.insert(0, out_dir / f"{model_prefix}-{t}-S1.gguf")
            for stale in stale_list:
                if stale.exists():
                    stale.unlink()

        s1_gguf = q35.run_stage1_tier(t, alloc_paths[t], bf16_gguf, cache_dir, out_dir, model_prefix=model_prefix, devices=devices)
        ev_s1 = q35.evaluate_gguf_kl(s1_gguf, cache_dir)

        if args.steps > 0:
            s2_gguf = q35.run_stage2_tier(s1_gguf, cache_dir, steps=args.steps, devices=devices, s1_kl=float(ev_s1["mean_kl"]))
            ev_s2 = q35.evaluate_gguf_kl(s2_gguf, cache_dir)
            if args.boomerang and float(ev_s1["mean_kl"]) >= 0.05 and float(ev_s2["mean_kl"]) < float(ev_s1["mean_kl"]):
                print(f"[Boomerang:{t}] Sub-4-bit tier (s1_kl={ev_s1['mean_kl']:.5f}) -> running closed-loop S1-ReQuant -> V12-S2!", flush=True)
                scale_ratios = q35.extract_boomerang_scale_ratios(s1_gguf, s2_gguf)
                b_s1 = out_dir / f"{model_prefix}-{t}-boomS1.gguf"
                b_s2 = out_dir / f"{model_prefix}-{t}-boomS2.gguf"
                q35.run_stage1_tier(
                    t, alloc_paths[t], bf16_gguf, cache_dir, out_dir,
                    model_prefix=model_prefix, devices=devices,
                    scale_mul_map=scale_ratios, out_gguf_override=b_s1,
                )
                ev_bs1 = q35.evaluate_gguf_kl(b_s1, cache_dir)
                q35.run_stage2_tier(
                    b_s1, cache_dir, out_gguf=b_s2, steps=max(25, int(args.steps * 0.75)),
                    devices=devices, s1_kl=float(ev_bs1["mean_kl"]),
                )
                ev_bs2 = q35.evaluate_gguf_kl(b_s2, cache_dir)
                if b_s1.exists():
                    b_s1.unlink()
                if ev_bs2["mean_kl"] < ev_s2["mean_kl"]:
                    print(f"[Boomerang:{t}] WON! mean_kl {ev_s2['mean_kl']:.5f} -> {ev_bs2['mean_kl']:.5f}", flush=True)
                    if s2_gguf.exists():
                        s2_gguf.unlink()
                    os.replace(b_s2, s2_gguf)
                    ev_s2 = ev_bs2
                else:
                    print(f"[Boomerang:{t}] Kept standard S2 ({ev_s2['mean_kl']:.5f} <= {ev_bs2['mean_kl']:.5f})", flush=True)
                    if b_s2.exists():
                        b_s2.unlink()
        else:
            s2_gguf, ev_s2 = s1_gguf, ev_s1

        final_name = f"{model_prefix}-{t}.gguf"
        final_local = out_dir / final_name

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
                print(f"[KL-Gate:{t}] --stop-on-cliff active -> stopping descending sweep!", flush=True)
                break
            continue

        if hf_uploader is not None:
            hf_uploader.submit_tier(
                final_local,
                tier=t,
                eval_dict=winner_ev,
                alloc_path=alloc_paths[t],
                remote_name=final_name,
                delete_after=(not args.keep_local),
                extra_meta={"selected_stage": winner_stage},
            )

        gc.collect()
        torch.cuda.empty_cache()

    if hf_uploader is not None:
        hf_uploader.wait_all()
    print("\n[Sweep:Qwen3.5] ALL TIERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
