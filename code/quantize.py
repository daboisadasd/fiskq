#!/usr/bin/env python3
"""FiskQ — Single-GPU Stock-GGUF Quantization Pipeline for Qwen4-35B-A3B.

Author: Dylan (open-source community release under Apache-2.0)

USAGE (DEAD SIMPLE — ZERO HYPERPARAMETER GUESSING)
--------------------------------------------------
  python quantize.py                          # Builds the 15.15 GB IQ3_XXS sweet spot
  python quantize.py --tiers IQ4_XS IQ3_XXS   # Builds selected size tiers sequentially
  python quantize.py --tiers all              # Builds all 4 Pareto tiers (18.80G -> 13.40G)

Every recipe hyperparameter below is locked to the exact verified configuration that
produced our published Qwen4-35B-A3B GGUFs. Rather than burying users in 40 cryptic CLI
flags, all algorithm constants live in ONE documented `RECIPE` dictionary right below so
advanced users (or an AI coding assistant) can inspect and modify them directly in code.

PIPELINE OVERVIEW (5 STAGES)
----------------------------
  Stage 0 — Prep & Leak-Free Teacher Capture
      * Exports the exact BF16 Per-Layer Embedding (PLE) table once (`--ple-only --outtype bf16`)
        and a tiny ~1.25 GB compact 40-layer unmerged trunk skeleton.
      * Streams public corpora (FineWeb, WikiText-2, OpenMath, Code, Causal Chat, 4096-ctx)
        with ZERO cross-document concatenation (F03) and captures exact FP32 top-64 + pre-LM
        hidden states (F07) in one single 40-layer pass.

  Stage 1 — Train-Only KL-Fisher Sensitivity Profiling & Pareto Knapsack Allocation
      * Profiles all 230 quantizable trunk tensors (dense attention/GDN + MoE gate/up/down)
        using strictly disjoint training rows (0% validation overlap, F01) and full causal
        multi-turn chat prefixes with assistant-only loss masking (F02).
      * Solves an exact dynamic-programming knapsack to pick the globally optimal stock GGML
        format (`IQ2_XXS`..`Q6_K`) per tensor for any target file-size budget (`13.40 GB`,
        `15.15 GB`, `16.60 GB`, `18.80 GB`, or custom `--target-gb`).

  Stage 2 — Layer-by-Layer Hessian Coordinate Descent (Stage 1 Quantization)
      * Offline 100% BF16-invariant channel smoothing across `hc_attn_norm`, `ssm_norm`,
        `hc_ffn_norm`, and `output_hc_norm` (exact power-of-2 scales wherever unquantized
        BF16 partner tensors exist so BF16 partners incur 0.0 ULP rounding error!).
      * Exact per-expert SwiGLU up<->down equalization (`swiglu_beta = -0.25`).
      * Inverse-free GPTAQ + Qronos cosine-gated error diffusion + De-Wiener Coordinate
        Descent with Vector Projection (CD-VP) on exact GGML superblock codebooks.
      * H37 Gauss-Seidel coupled 8-expert MoE down_proj error diffusion (`gamma = 0.15`) +
        H11 closed-form 2x2 FP16 superblock scale refit (strictly monotonic on objective).
      * Full correlated 2048x2048 GPTAQ + Qronos quantization of `output.weight` in `Q6_K`.

  Stage 3 — End-to-End Full-Vocab Hybrid KL Recovery (Stage 2)
      * Tunes ONLY canonical GGUF parameters (FP16 superblock scales `d`/`dmin`, integer
        sub-block scales via STE, RMSNorm weights, and DeltaNet `A_log`/`dt_bias`/`conv1d`).
      * Exact tiled 248,320-token Full-Vocabulary Hybrid KL (`0.85 * FKL + 0.15 * RKL`)
        across FineWeb, Math, Code, 4096-token LongCtx, and intact causal Chat prefixes
        with explicit `</think>` and `<|im_end|>` closure protection (`closure_weight = 4.0`).
      * Scale Soup EMA + strict multi-domain development validation gating + gated 2-fold
        consensus discrete code polish (`output.weight` + trunk).

  Stage 4 — GGUF Metadata Sanitization & Bit-Exact Payload Verification
      * Writes clean canonical GGUF headers (`general.name`, `general.file_type`,
        `general.license`) with zero stale donor keys, verified via payload SHA-256.

========================================================================================
ENGINEERING NOTES: DEAD ENDS WE EMPIRICALLY TESTED SO YOU DON'T WASTE TIME
========================================================================================
1. DO NOT quantize the PLE table to Q8_0:
   Qwen4-35B-A3B's ~41 GB n-gram PLE table injects directly at layer 1. Quantizing it to
   Q8_0 adds a ~+0.05-0.08 KL floor BEFORE trunk quantization even begins, erasing most
   of the gain from high-precision trunk quants. Keep PLE in exact BF16 in system RAM.

2. DO NOT concatenate unrelated documents inside Stage 1 calibration rows:
   30 of Qwen4's 40 layers are Gated DeltaNet recurrent layers. Concatenating two random
   documents into one 1024-token sequence leaks recurrent state across the document seam
   and corrupts DeltaNet input Hessians. Every calibration row must be one contiguous doc
   (640 x 512 tokens, zero cross-doc joins).

3. DO NOT use Cholesky GPTQ on sub-4-bit GGML IQ superblocks:
   Standard GPTQ propagates huge quantization residuals across non-uniform LUT codebooks
   (`IQ2_S`, `IQ3_XXS`, `IQ3_S`), blowing up superblock scales. Inverse-free GPTAQ +
   De-Wiener Hessian coordinate descent (CD-VP) stays strictly bounded and beats Cholesky
   GPTQ by a wide margin across every IQ format.

4. DO NOT run MoE routing in BF16 during calibration or recovery:
   `llama.cpp` and Strata compute MoE router linear + softmax + top-k in FP32. Running
   calibration routing in BF16 flips ~4-6% of top-8 expert assignments on borderline
   tokens and silently trains the wrong experts. Always force FP32 routing.

5. DO NOT apply continuous (non-power-of-2) smoothing across `hc_attn_norm` or
   `output_hc_norm`:
   Both norms feed unquantized BF16 partner weights (`attn_k/v`, `indexer`, `output_hc_down`).
   Arbitrary FP32 scale factors introduce BF16 mantissa rounding drift on every partner
   weight. Restricting those two norms to exact powers of two (`power_of_2=True`) shifts
   only the BF16 exponent -> mathematically 0.0 ULP error!

6. DO NOT trust raw WikiText-2 PPL alone on RL-trained reasoning models:
   Qwen4-35B-A3B is heavily RL-trained with sharp peaky logits. Mild quantization slightly
   softens overconfident wrong tokens on OOD WikiText-2, which can actually LOWER raw WT2
   PPL below BF16 (e.g., ~7.35 at IQ2_S vs 8.26 in BF16!) while hurting real reasoning.
   Always track exact full-vocab KL divergence vs BF16 + Top-1 token agreement alongside
   downstream reasoning benchmarks.

7. DO NOT add post-hoc per-layer `ffn_down_shexp` projective least-squares (Hypothesis I):
   Fitting the shared-expert down-projection to absorb routed-expert quantization error
   drops single-layer L2 error on paper, but when evaluated through the real frozen
   40-layer suffix it slightly *regresses* end-to-end 248k-vocab KL because the shared
   expert basis is low-rank and shifts downstream DeltaNet norms. Tested and rejected.

8. DO NOT use naive per-token KL-weighted Hessians in Stage 1:
   Re-weighting Stage 1 Hessians by output KL gradients over-concentrates on a handful of
   outlier tokens and destabilizes superblock scale selection on rare experts. Uniform
   empirical-Bayes shrinkage (`moe_eb_tau = 512.0`) + TurboBoA (`gamma = 0.50`) + Stage 2
   end-to-end Hybrid KL recovery is strictly cleaner and faster.
========================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# Ensure package root and engine dir are importable when run directly
_CODE_ROOT = Path(__file__).resolve().parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from fiskq import gguf_sanitize as san
from fiskq import prep
from fiskq import runtime as rt
from fiskq import teacher_data as td


# ======================================================================================
# VERIFIED PRODUCTION RECIPE (edit here if you want to experiment; no CLI flag soup!)
# ======================================================================================
RECIPE = {
    # Base model
    "repo_id": "Qwen/Qwen4-35B-A3B",
    "tag": "Qwen4-35B-A3B",

    # Stage 1: Hessian CD-VP + Offline Invariant Smoothing + Qronos + Coupled SwiGLU
    "s1_n_train": 640,          # 640 unconcatenated 512-tok docs (327,680 tok, 0 cross-doc seams)
    "s1_seq_len": 512,
    "s1_sweeps": 5,             # Multi-sweep CD-VP coordinate descent passes per superblock
    "s1_correction_passes": 3,  # Multi-pass inverse-free residual correction
    "s1_router_gamma": 2,       # Router-weighted expert token emphasis
    "s1_gptaq_beta": 0.25,      # Inverse-free teacher-vs-student residual compensation
    "s1_swiglu_beta": -0.25,    # Exact per-expert SwiGLU up<->down equalization exponent
    "s1_smooth_clamp": 2.5,     # Max channel smoothing factor [1/c, c] (power-of-2 on BF16 partners)
    "s1_qronos_beta": 0.45,     # Cosine-gated Qronos error diffusion on dense Q5_K/Q6_K & lm_head
    "s1_qronos_moe_beta": 0.35, # Cosine-gated Qronos error diffusion on MoE experts
    "s1_boa_gamma": 0.50,       # TurboBoA attention/GDN output-sensitivity token weighting
    "s1_moe_gs_gamma": 0.15,    # H37 Gauss-Seidel coupled 8-expert MoE down_proj diffusion

    # Stage 2: Full 248,320-Vocab Hybrid KL + Causal Thinking Closure Recovery
    "s2_steps": 56,             # 56 AdamW steps (verified sweet spot across all 4 tiers)
    "s2_batch_seqs": 16,        # 10 FineWeb + 2 Math + 2 Code + 2 Causal Chat per 512-ctx step
    "s2_gkd_per_batch": 2,
    "s2_math_per_batch": 2,
    "s2_code_per_batch": 2,
    "s2_longctx_every": 5,      # Inject 4,096-token LongCtx step every 5 steps (protects DeltaNet!)
    "s2_eval_every": 4,
    "s2_mc_val_per_domain": 16, # Strictly disjoint Math/Code validation split (never trained on)
    "s2_lr_scale": 5.0e-4,      # FP16 superblock scale (d / dmin) learning rate
    "s2_lr_ls": 3.5e-2,         # Integer sub-block scale STE learning rate
    "s2_max_ls_shift": 1.25,    # Max sub-block integer shift cap
    "s2_lr_norm": 1.8e-3,       # RMSNorm / HC norm learning rate
    "s2_lr_ssm": 8.0e-4,        # DeltaNet A_log / dt_bias learning rate
    "s2_rkl_weight": 0.15,      # Hybrid KL: 0.85 * Forward KL + 0.15 * Reverse KL
    "s2_closure_weight": 4.0,   # Training-only 4x weight on </think> & <|im_end|> boundary tokens
    "s2_ema_decay": 0.82,       # Scale Soup EMA over final 45% of training trajectory
    "s2_ema_start_frac": 0.55,
    "s2_head_veto_tol": 0.015,  # Strict validation gating on Win 5 Q6_K lm_head polish
    "s2_head_chat_rows": 32,    # Causal chat windows included in Win 5 lm_head polish
}

IQ_TIERS = list(td.DEFAULT_IQ_TIERS.keys())
K_TIERS = list(td.DEFAULT_K_TIERS.keys())
ALL_TIERS = list(td.DEFAULT_ALL_TIERS.keys())


def _run_module(script_path: Path, args: list[str], label: str) -> float:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-u", str(script_path), *args]
    print(f"\n[{label}] Running: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    py_path = env.get("PYTHONPATH", "")
    parts = [str(_CODE_ROOT), str(_CODE_ROOT / "fiskq" / "engine")]
    if py_path:
        parts.append(py_path)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    subprocess.run(cmd, env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[{label}] Finished in {dt / 60:.2f} min.", flush=True)
    return dt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FiskQ: 1-Command Single-GPU Stock-GGUF Quantizer for Qwen4-35B-A3B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--tiers", nargs="+", default=["IQ3_XXS"],
        choices=ALL_TIERS + ["all", "all-iq", "all-k"],
        help=(
            "Target size tier(s): IQ tiers (IQ2_S=13.4G, IQ3_XXS=15.15G, IQ3_S=16.6G, IQ4_XS=18.8G), "
            "pure K-quant tiers (Q2_K_XL=14.2G, Q3_K_XXS=15.15G, Q3_K=16.6G, Q4_K_S=19.5G, Q4_K_M=20.8G), "
            "'all-iq' / 'all' (4 IQ tiers), or 'all-k' (5 K-quant tiers)"
        ),
    )
    p.add_argument("--repo-id", type=str, default=RECIPE["repo_id"],
                   help="Hugging Face source BF16 Qwen4-35B-A3B repo (e.g. Qwen/Qwen4-35B-A3B or ukisai/Swift-Qwen4-35B-A3B)")
    p.add_argument("--tag", type=str, default="",
                   help="Output filename/model tag (default: repo basename, e.g. Swift-Qwen4-35B-A3B)")
    p.add_argument("--out-dir", type=str, default="./out",
                   help="Output folder for final verified production GGUFs")
    p.add_argument("--work-dir", type=str, default="./work",
                   help="Workspace folder for BF16 weights, PLE, caches, and intermediate files")
    p.add_argument("--model-dir", type=str, default="",
                   help="Optional existing local BF16 HF model directory (default: <work-dir>/models/<tag>)")
    p.add_argument("--alloc-json", type=str, default="",
                   help="Optional pre-solved per-tensor allocation JSON (skips profiling for single-tier runs)")
    p.add_argument("--hf-repo", type=str, default="",
                   help="Optional direct Hugging Face target repo (e.g. 0xref/Swift-Qwen4-35B-A3B-FiskQ-GGUF)")
    p.add_argument("--public", action="store_true",
                   help="Create --hf-repo as public (default: private)")
    p.add_argument("--keep-local", action="store_true",
                   help="Keep local final GGUFs after direct HF upload")
    p.add_argument("--rebuild-existing", action="store_true",
                   help="Rebuild & re-upload tiers even if already present on --hf-repo")
    p.add_argument("--llama-dir", type=str, default="",
                   help="Optional existing llama.cpp checkout directory (default: <work-dir>/llama.cpp)")
    p.add_argument("--cleanup-dirs", nargs="*", default=[],
                   help="Optional old workspace directories to delete before downloading to free disk")
    p.add_argument("--upload-mmproj", action="store_true",
                   help="Export & upload lossless BF16 mmproj vision projector (~0.90 GB) to --hf-repo")
    p.add_argument("--skip-eval", action="store_true",
                   help="Skip post-build 6-domain 248k-vocab KL verification")
    return p


def main() -> None:
    args = build_parser().parse_args()
    t_all = time.perf_counter()

    repo_id = args.repo_id
    tag = args.tag or repo_id.rstrip("/").split("/")[-1]
    RECIPE["repo_id"] = repo_id
    RECIPE["tag"] = tag

    for old_str in args.cleanup_dirs:
        old_p = Path(old_str)
        if old_p.exists():
            print(f"[Cleanup] Removing old workspace {old_p}...", flush=True)
            shutil.rmtree(old_p, ignore_errors=True)

    # Ensure transformers includes qwen4_exp / qwen4_moe support (auto-upgrade on Colab if stale)
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp  # noqa: F401
    except Exception:
        print("[Prep] Upgrading transformers for Qwen4-35B-A3B support...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers"], check=True)

    expanded: list[str] = []
    for t in args.tiers:
        if t in ("all", "all-iq"):
            expanded.extend(IQ_TIERS)
        elif t == "all-k":
            expanded.extend(K_TIERS)
        else:
            expanded.append(t)
    tiers = list(dict.fromkeys(expanded))

    hf_uploader = None
    existing_hf_files: set[str] = set()
    if args.hf_repo:
        from fiskq.hf_factory import DirectHFUploader
        hf_uploader = DirectHFUploader(args.hf_repo, private=(not args.public))
        existing_hf_files = set(hf_uploader.list_files())
        if not args.rebuild_existing:
            done = [t for t in tiers if f"{tag}-{t}.gguf" in existing_hf_files]
            if done:
                print(f"[HF] Skipping already-uploaded tiers: {done}", flush=True)
            tiers = [t for t in tiers if t not in done]
            if not tiers:
                print("[FiskQ] All requested tiers are already uploaded!", flush=True)
                return

    profile = rt.detect_gpu()
    engine_dir = rt.add_engine_to_syspath()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    model_dir = Path(args.model_dir).resolve() if args.model_dir else (work_dir / "models" / tag)
    llama_dir = Path(args.llama_dir).resolve() if args.llama_dir else (work_dir / "llama.cpp")
    prep_dir = work_dir / "prep"
    cache_dir = work_dir / "caches"
    alloc_dir = work_dir / "allocs"
    stage_dir = work_dir / "stage"
    for d in (work_dir, out_dir, prep_dir, cache_dir, alloc_dir, stage_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"[FiskQ] Single-GPU mode | Model={repo_id} ({tag}) | GPU={profile.name} ({profile.sm_arch}, "
        f"{profile.vram_gib:.1f} GiB VRAM, fp8={profile.supports_fp8}, "
        f"vram_s2={profile.vram_resident_s2}, expert_batch={profile.expert_batch}) | tiers={tiers}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 0a: Prepare llama.cpp converter, HF BF16 weights, BF16 PLE,
    #           and compact ~2.15 GB unmerged 40-layer trunk skeleton.
    # ------------------------------------------------------------------
    llama_info = prep.build_llama_cpp(llama_dir, profile, compile_binaries=False)
    ple_expected = prep_dir / f"{tag}-ngram-BF16.gguf"
    prep.download_hf_model(repo_id, model_dir, ple_ready=ple_expected.exists())
    conv_paths = prep.convert_bf16_skeleton_and_ple(
        model_dir, prep_dir, llama_info["llama_dir"], tag
    )
    skeleton_gguf = conv_paths["skeleton_gguf"]
    ple_gguf = rt.assert_bf16_ple(conv_paths["ple_gguf"], check_header=True)

    if args.upload_mmproj and hf_uploader is not None:
        mmproj_name = f"mmproj-{tag}-BF16.gguf"
        if mmproj_name not in existing_hf_files:
            mmproj_local = prep_dir / mmproj_name
            if not mmproj_local.exists():
                prep.export_mmproj_bf16(model_dir, mmproj_local, llama_info["llama_dir"])
            hf_uploader.upload_aux_file(mmproj_local, remote_name=mmproj_name)

    # ------------------------------------------------------------------
    # Stage 0b: Leak-free public teacher caches (F07 FP32 + F03 640x512).
    # ------------------------------------------------------------------
    caches = td.capture_f07_teacher_caches(
        model_dir, ple_gguf, cache_dir, RECIPE["tag"], profile=profile
    )

    # ------------------------------------------------------------------
    # Stage 1: KL-Fisher sensitivity profiling & Pareto knapsack solver.
    # ------------------------------------------------------------------
    alloc_paths: dict[str, Path] = {}
    if args.alloc_json:
        if len(tiers) != 1:
            raise ValueError("--alloc-json can only be used with a single tier")
        alloc_paths[tiers[0]] = Path(args.alloc_json).resolve()
        print(f"[Alloc] Using user-supplied allocation JSON: {alloc_paths[tiers[0]]}", flush=True)
    else:
        alloc_info = td.run_profile_and_solve_tiers(
            model_dir, skeleton_gguf, ple_gguf, cache_dir, alloc_dir, RECIPE["tag"], tiers
        )
        alloc_paths = {t: Path(p) for t, p in alloc_info["alloc_paths"].items()}

    # ------------------------------------------------------------------
    # Stages 2, 3, 4: Run each requested tier cleanly end-to-end.
    # ------------------------------------------------------------------
    s1_script = engine_dir / "build_qwen4_v7_sm120.py"
    s2_script = engine_dir / "tune_kl_recovery_qwen4_v8_sm120.py"
    produced: list[tuple[str, Path]] = []
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(_CODE_ROOT.parent), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = "unknown"

    for tier in tiers:
        alloc_p = alloc_paths[tier]
        s1_gguf = stage_dir / f"{RECIPE['tag']}-{tier}-stage1.gguf"
        s2_gguf = stage_dir / f"{RECIPE['tag']}-{tier}-stage2.gguf"
        if not s2_gguf.exists() and Path("/dev/shm").is_dir():
            try:
                if shutil.disk_usage("/dev/shm").free >= 40 * (1024 ** 3):
                    shm_stage = Path("/dev/shm/fiskq_stage")
                    shm_stage.mkdir(parents=True, exist_ok=True)
                    s2_gguf = shm_stage / f"{RECIPE['tag']}-{tier}-stage2.gguf"
            except OSError:
                pass
        final_gguf = out_dir / f"{RECIPE['tag']}-{tier}.gguf"
        t_s1_start = time.perf_counter()

        # Stage 2 (Stage 1 Quantization): Hessian CD-VP + Smoothing + Qronos + H37 + H11
        if not s1_gguf.exists():
            s1_args = [
                "--model-dir", str(model_dir),
                "--skeleton-gguf", str(skeleton_gguf),
                "--ple-gguf", str(ple_gguf),
                "--calib-cache", str(caches["calib_s1"]),
                "--closing-cache", str(caches["chat"]),
                "--alloc-json", str(alloc_p),
                "--out-gguf", str(s1_gguf),
                "--n-train", str(RECIPE["s1_n_train"]),
                "--seq-len", str(RECIPE["s1_seq_len"]),
                "--batch-seqs", str(profile.s1_batch_seqs),
                "--fast-stage1",
                "--expert-batch", str(profile.expert_batch),
                "--router-gamma", str(RECIPE["s1_router_gamma"]),
                "--down-method", "reference",
                "--correction-passes", str(RECIPE["s1_correction_passes"]),
                "--sweeps", str(RECIPE["s1_sweeps"]),
                "--gptaq-beta", str(RECIPE["s1_gptaq_beta"]),
                "--swiglu-beta", str(RECIPE["s1_swiglu_beta"]),
                "--fp32-router",
                "--gptaq-lmhead",
                "--v9-smooth",
                "--v9-smooth-clamp", str(RECIPE["s1_smooth_clamp"]),
                "--v9-qronos",
                "--v9-qronos-beta", str(RECIPE["s1_qronos_beta"]),
                "--v9-qronos-moe-beta", str(RECIPE["s1_qronos_moe_beta"]),
                "--v9-boa-gamma", str(RECIPE["s1_boa_gamma"]),
                "--v10-qronos-iq",
                "--v10-moe-gs-gamma", str(RECIPE["s1_moe_gs_gamma"]),
                "--v10-h11-refit",
            ]
            _run_module(s1_script, s1_args, f"Stage1:{tier}")
        else:
            print(f"[Stage1:{tier}] Reusing existing {s1_gguf}", flush=True)
        s1_min = round((time.perf_counter() - t_s1_start) / 60.0, 2)
        t_s2_start = time.perf_counter()

        # Stage 3 (Stage 2 KL Recovery): 248k Full-Vocab Hybrid KL + Causal Closures + Polish
        if not s2_gguf.exists():
            s2_args = [
                "--model-dir", str(model_dir),
                "--ple-gguf", str(ple_gguf),
                "--in-gguf", str(s1_gguf),
                "--out-gguf", str(s2_gguf),
                "--teacher-cache", str(caches["fineweb"]),
                "--wikitext-cache", str(caches["wikitext"]),
                "--mathcode-cache", str(caches["mathcode"]),
                "--gkd-cache", str(caches["chat"]),
                "--longctx-cache", str(caches["longctx"]),
                "--steps", str(RECIPE["s2_steps"]),
                "--batch-seqs", str(RECIPE["s2_batch_seqs"]),
                "--fwd-mb", str(profile.s2_fwd_mb),
                "--bwd-mb", str(profile.s2_bwd_mb),
                "--vocab-chunk", str(profile.s2_vocab_chunk),
                "--gkd-per-batch", str(RECIPE["s2_gkd_per_batch"]),
                "--math-per-batch", str(RECIPE["s2_math_per_batch"]),
                "--code-per-batch", str(RECIPE["s2_code_per_batch"]),
                "--longctx-every", str(RECIPE["s2_longctx_every"]),
                "--eval-every", str(RECIPE["s2_eval_every"]),
                "--mc-val-per-domain", str(RECIPE["s2_mc_val_per_domain"]),
                "--lr-scale", str(RECIPE["s2_lr_scale"]),
                "--lr-ls", str(RECIPE["s2_lr_ls"]),
                "--max-ls-shift", str(RECIPE["s2_max_ls_shift"]),
                "--lr-norm", str(RECIPE["s2_lr_norm"]),
                "--lr-ssm", str(RECIPE["s2_lr_ssm"]),
                "--fp32-router",
                "--full-vocab-kl",
                "--rkl-weight", str(RECIPE["s2_rkl_weight"]),
                "--closure-weight", str(RECIPE["s2_closure_weight"]),
                "--ema-decay", str(RECIPE["s2_ema_decay"]),
                "--ema-start-frac", str(RECIPE["s2_ema_start_frac"]),
                "--head-veto-tol", str(RECIPE["s2_head_veto_tol"]),
                "--head-chat-rows", str(RECIPE["s2_head_chat_rows"]),
                "--require-closures",
            ]
            if profile.vram_resident_s2:
                s2_args.append("--vram-resident")
            _run_module(s2_script, s2_args, f"Stage2:{tier}")
        else:
            print(f"[Stage2:{tier}] Reusing existing {s2_gguf}", flush=True)
        s2_min = round((time.perf_counter() - t_s2_start) / 60.0, 2)

        # Stage 4: Metadata Sanitization & Bit-Exact Payload SHA-256 Verification
        info = san.sanitize_gguf(
            s2_gguf,
            final_gguf,
            tier_name=tier,
            model_name=tag,
        )
        print(
            f"[Release:{tier}] Verified {final_gguf.name} ({info['size_bytes']/1e9:.2f} GB, "
            f"file_type={info['file_type']}, sha256={info['file_sha256'][:16]}...)",
            flush=True,
        )
        produced.append((tier, final_gguf))

        if hf_uploader is not None:
            # Free intermediate Stage 1/2 files immediately to protect Colab disk!
            for tmp_p in (s1_gguf, s2_gguf):
                if tmp_p.exists():
                    tmp_p.unlink()
            ev_dict = {"file": final_gguf.name, "size_gb": round(info["size_bytes"] / 1e9, 3)}
            t_ev_start = time.perf_counter()
            if not args.skip_eval:
                eval_script = _CODE_ROOT / "evaluate.py"
                ev_json = out_dir / f"eval_{tier}.json"
                _run_module(
                    eval_script,
                    [
                        "--model-dir", str(model_dir),
                        "--ple-gguf", str(ple_gguf),
                        "--cache-dir", str(cache_dir),
                        "--out-json", str(ev_json),
                        "--models", f"{tier}={final_gguf}",
                    ],
                    f"Eval:{tier}",
                )
                if ev_json.exists():
                    ev_data = json.loads(ev_json.read_text(encoding="utf-8"))
                    if isinstance(ev_data, dict):
                        ev_dict = ev_data.get(tier, ev_data.get("results", {}).get(tier, ev_dict))
            eval_min = round((time.perf_counter() - t_ev_start) / 60.0, 2)
            hf_uploader.submit_tier(
                final_gguf,
                tier=tier,
                eval_dict=ev_dict,
                alloc_path=alloc_p,
                remote_name=final_gguf.name,
                delete_after=(not args.keep_local),
                extra_meta={
                    "gpu": profile.name,
                    "git_sha": git_sha,
                    "s1_min": s1_min,
                    "s2_min": s2_min,
                    "eval_min": eval_min,
                },
            )

    if hf_uploader is not None:
        hf_uploader.wait_all()
    elif not args.skip_eval and produced:
        eval_script = _CODE_ROOT / "evaluate.py"
        ev_args = [
            "--model-dir", str(model_dir),
            "--ple-gguf", str(ple_gguf),
            "--cache-dir", str(cache_dir),
            "--out-json", str(out_dir / "eval_summary.json"),
            "--models", *[f"{t}={p}" for t, p in produced],
        ]
        _run_module(eval_script, ev_args, "Eval")

    print(
        f"\n[FiskQ] ALL DONE in {(time.perf_counter() - t_all) / 60:.1f} min! "
        f"Production GGUFs in {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
