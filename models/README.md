# FiskQ Model Adapters

**FiskQ** separates its shared quantization engine (`code/fiskq/`) from per-model architecture adapters (`models/<model-name>/`) so adding a new MoE or dense model only requires wiring up its layer forward pass and GGUF tensor map — without duplicating kernels or breaking existing releases.

> **Qwen4-35B-A3B** remains at the repository root (`code/`) to preserve all original links from the initial release. All newer models live cleanly under `models/`:

| Model | Architecture | Quant Engine | Adapter Directory | Hugging Face Release |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | Hybrid DeltaNet + MoE + PLE | `QK_K=256` (`IQ2_S..Q4_K`) | [`models/qwen4-35b-a3b/`](./qwen4-35b-a3b/README.md) & [`code/`](../code/) | [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Hybrid Mamba-2 + ReLU² MoE + NoPE Attn | `QK=32` (`IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`) + `grouped_moe` | [`models/nemotron-cascade-3-30b-a3b/`](./nemotron-cascade-3-30b-a3b/) | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) |
| **MiniCPM5-15B-A2.5B** | Sparse SwiGLU MoE (160E, top-16) | `QK_K=256` (`Q4_K` / `IQ4_XS`) | [`models/minicpm5-15b-a2.5b/`](./minicpm5-15b-a2.5b/) | [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF) |
| **Muse-Glimmer-1.5-30B** | 52-Layer Dense SWA + Global Attn (+ ViT-G) | `QK_K=256` (`Q5_K_XL..IQ3_XXS`) | [`models/muse-glimmer-1.5-30b/`](./muse-glimmer-1.5-30b/) | [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF) |
| **NemoChonk-Nano-95B-A7B-Preview** | 95B Hybrid DeltaNet + DSA + 512E Latent MoE | `QK_K=256` (`Q4_K_XL..IQ2_S`) | [`models/nemochonk-nano-95b-a7b/`](./nemochonk-nano-95b-a7b/) | [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF) |
| **Qwen3.5 Dense + Vision (`dust-research-v1-9b`, `Qwen3.5-9B/4B/27B`)** | Generic 3:1 Gated DeltaNet + Gated Full Attn + SwiGLU (+ ViT) | `QK_K=256` (`Q6_K_XL..IQ3_XXS`) | [`models/qwen35-dense/`](./qwen35-dense/) | *Ready for local 12–24 GB GPU or Colab* |

## Shared Core Engine (`code/fiskq/`)
Every adapter imports directly from `../../code`:
- **`code/fiskq/v11_upgrades.py`** — Model-agnostic V11+ upgrades shared across every adapter: offline lossless RMSNorm channel smoothing, Empirical-Bayes split-half off-diagonal Hessian shrinkage, 16-bucket conditional tail KL + reasoning chat protection (3× think-close/EOS weighting), universal Stage 2 val-gated discrete integer code flips (`QK=32` & `QK_K=256`), and exact measured GPU per-format Fisher distortion.
- **`code/fiskq/hf_factory.py`** — Multi-connection `aria2c` Hugging Face downloader + non-blocking background Direct-to-HF uploader with SHA-256 verification and automatic `kl_summary.json` / `SHA256SUMS.txt` updates.
- **`code/fiskq/engine/grouped_moe.py`** — Fused `torch._grouped_mm` MoE forward/backward (`3.6×–5.4×` faster than Python expert loops for SwiGLU and ReLU² MoEs).
- **`code/fiskq/engine/nvrtc_qk32.py`** — Headerless runtime-compiled CUDA `QK=32` engine (`IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`) with exact shared-memory Gauss-Seidel Hessian Coordinate Descent (`22.6×` faster than Python CD-VP, bit-exact with `ggml-quants.c`).
- **`code/fiskq/engine/`** — Full 10-format `QK_K=256` NVRTC kernels (`IQ1_M` through `Q8_0`), reverse-mode KL-Fisher profiler, exact MCKP dynamic-programming bit allocator, and end-to-end KL recovery.

## Adding a New Model — Mandatory FiskQ V11+ Production Standard
Every new model adapter MUST wire the full shared V11+ stack from `code/fiskq/v11_upgrades.py` (never leave proven levers on the table!):
1. **Adapter Layout:** Create `models/<your-model>/`, add `../../code`, `../../code/fiskq/engine`, and `<llama_dir>/gguf-py` (both before and after `llama.cpp` clone) to `sys.path`.
2. **Exact Forward Parity Gate:** Verify the exact layer forward pass via a single-prompt BF16 top-5 token check before spending any quantization compute.
3. **Exact Measured Allocator:** Profile reverse-mode KL-Fisher sensitivity using `v11.measure_format_dkl_exact` (real GPU GGML kernels, zero analytical heuristics) and solve exact DP MCKP.
4. **Full Stage 1 Stack:**
   - Interleaved-batch `v11.SplitHessianAccumulator` (correlation-space EB shrinkage + De-Wiener cosine normalization + matched `Delta` shrinkage, `min_damp=0.01`).
   - Offline lossless RMSNorm channel smoothing (`v11.select_rmsnorm_smooth_scale` + `apply_smooth_to_weights_and_norm`, power-of-2 if feeding unquantized BF16 partners).
   - Lossless FFN `up <-> down` equalization (`equalize_swiglu_up_down` for SwiGLU, `equalize_relu2_up_down` for unclamped ReLU²).
   - For MoE: router-weighted `prob²` moments (`v11.affinity_weights(..., gamma=2)`) + MoE EB blend (`v11.moe_eb_blend(..., tau=256.0)`) + FP32 routing + `grouped_moe`.
   - `eng.correction_passes = 3`, `sweeps = 5..6` on low-bit formats, and full correlated `D×D` EB Hessian CD-VP on `output.weight` (`lm_head`).
5. **Full Stage 2 Stack:**
   - `v11.partitioned_kl_loss` with 16-bucket `tail16` + Hybrid KL (`rkl_weight=0.15` on training, `0.0` on validation).
   - Reasoning chat protection (`v11.build_reasoning_chat_splits`, 3× think-close & EOS boundary weight) + 4K LongCtx microbatch every 5 steps.
   - Scale Soup EMA + val-gated 2-fold consensus discrete code flips (`v11.proximal_code_flips_any`, compressed `≤ 5-bit` formats only, `max_flips_per_block=1, mu_scale=3.0`).
   - Automatic S1-vs-S2 KL winner selection + `--max-kl` / `--stop-on-cliff` release gate + `--rebuild-existing` support.
6. **100% Stock GGUF & Repo Hygiene:** Standard GGML formats only (no custom engine forks), zero hardcoded personal paths/tokens, and passing `code/tests/verify_parity.py` + `code/tests/test_v11_upgrades.py`.
