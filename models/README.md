# FiskQ Model Adapters

**FiskQ** separates its shared quantization engine (`code/fiskq/`) from per-model architecture adapters (`models/<model-name>/`) so adding a new MoE or dense model only requires wiring up its layer forward pass and GGUF tensor map — without duplicating kernels or breaking existing releases.

> **Qwen4-35B-A3B** remains at the repository root (`code/`) to preserve all original links from the initial release. All newer models live cleanly under `models/`:

| Model | Architecture | Quant Engine | Adapter Directory | Hugging Face Release |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | Hybrid DeltaNet + MoE + PLE | `QK_K=256` (`IQ2_S..Q4_K`) | [`code/`](../code/) | [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Hybrid Mamba-2 + ReLU² MoE + NoPE Attn | `QK=32` (`IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`) + `grouped_moe` | [`models/nemotron-cascade-3-30b-a3b/`](./nemotron-cascade-3-30b-a3b/) | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) |
| **MiniCPM5-15B-A2.5B** | Sparse SwiGLU MoE (160E, top-16) | `QK_K=256` (`Q4_K` / `IQ4_XS`) | [`models/minicpm5-15b-a2.5b/`](./minicpm5-15b-a2.5b/) | [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF) |
| **Muse-Glimmer-1.5-30B** | 52-Layer Dense SWA + Global Attn (+ ViT-G) | `QK_K=256` (`Q5_K_XL..IQ3_XXS`) | [`models/muse-glimmer-1.5-30b/`](./muse-glimmer-1.5-30b/) | [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF) |
| **NemoChonk-Nano-95B-A7B-Preview** | 95B Hybrid DeltaNet + DSA + 512E Latent MoE | `QK_K=256` (`Q4_K_XL..IQ2_S`) | [`models/nemochonk-nano-95b-a7b/`](./nemochonk-nano-95b-a7b/) | [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF) |

## Shared Core Engine (`code/fiskq/`)
Every adapter imports directly from `../../code`:
- **`code/fiskq/v11_upgrades.py`** — Model-agnostic V11+ upgrades shared across every adapter: offline lossless RMSNorm channel smoothing, Empirical-Bayes split-half off-diagonal Hessian shrinkage, 16-bucket conditional tail KL + reasoning chat protection (3× think-close/EOS weighting), universal Stage 2 val-gated discrete integer code flips (`QK=32` & `QK_K=256`), and exact measured GPU per-format Fisher distortion.
- **`code/fiskq/hf_factory.py`** — Multi-connection `aria2c` Hugging Face downloader + non-blocking background Direct-to-HF uploader with SHA-256 verification and automatic `kl_summary.json` / `SHA256SUMS.txt` updates.
- **`code/fiskq/engine/grouped_moe.py`** — Fused `torch._grouped_mm` MoE forward/backward (`3.6×–5.4×` faster than Python expert loops for SwiGLU and ReLU² MoEs).
- **`code/fiskq/engine/nvrtc_qk32.py`** — Headerless runtime-compiled CUDA `QK=32` engine (`IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`) with exact shared-memory Gauss-Seidel Hessian Coordinate Descent (`22.6×` faster than Python CD-VP, bit-exact with `ggml-quants.c`).
- **`code/fiskq/engine/`** — Full 10-format `QK_K=256` NVRTC kernels (`IQ1_M` through `Q8_0`), reverse-mode KL-Fisher profiler, exact MCKP dynamic-programming bit allocator, and end-to-end KL recovery.

## Adding a New Model
1. Create `models/<your-model>/` and add `../../code` and `../../code/fiskq/engine` to `sys.path`.
2. Implement the model's exact layer forward pass (verified via a single-prompt parity check against BF16).
3. Wire into the shared `v11_upgrades` + KL-Fisher profiler, MCKP allocator, Stage 1 CD-VP packer, and Stage 2 KL recovery.
4. Keep all output tensors 100% stock GGML / GGUF compatible (no custom engine forks).
