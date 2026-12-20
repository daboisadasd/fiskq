# FiskQ — Open-Source Single-GPU Stock-GGUF Quantization

**FiskQ** *(Fisher-Knapsack Quantization)* is an open-source, single-GPU quantization engine and stock-GGUF model factory built as an at-home extension of the work pioneered by [**ISTA-DASLab (`GSQ+RCO`)**](https://huggingface.co/ISTA-DASLab) — it genuinely could not have been built without their research and open-source releases.

Every quant produced by FiskQ uses **100% standard GGML block formats** (`Q8_0` through `IQ1_M`, `MXFP4`, and native Blackwell `NVFP4`) and runs out of the box in stock **`llama.cpp`** (and standard GGUF frontends like Ollama / LM Studio), as well as **`Strata`**, **`vLLM`** (`vllm-gguf-plugin`), and **`SGLang`** (`--load-format gguf`) wherever the backend supports the model architecture — with **zero custom quantization formats or runtime forks**.

---

## Supported Models & Pre-Built Releases

Click any model for its full **Pareto curves, KL/reasoning benchmarks, tier breakdown, and quick-start commands**:

| Model | Architecture | Model README & Benchmarks | Pre-Built GGUFs (HF) | Headline Verified Results |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | MoE + Gated DeltaNet + PLE + Vision | [`models/qwen4-35b-a3b`](./models/qwen4-35b-a3b/README.md) | [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) | `15.15 GB IQ3_XXS`: **`0.0766` 6-dom KL** (`-16.6%` vs ISTA, `-35.3%` LongCtx vs Unsloth), **`94.44%` AIME25**, **`87.88%` GPQA**, **`74.29%` LCB v6** |
| **Muse-Glimmer-1.5-30B** | 30B Dense SWA/GQA + Vision (`202k` vocab) | [`models/muse-glimmer-1.5-30b`](./models/muse-glimmer-1.5-30b/README.md) | [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF) | `20.79 GB Q5_K_XL`: **`0.00720` KL** (`97.29%` Code+Math); `15.70 GB Q4_K` (16 GB VRAM): **`96.67%` AIME26 (`29/30`)** |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Mamba-2 + MoE + NoPE (`QK=32`) | [`models/nemotron-cascade-3-30b-a3b`](./models/nemotron-cascade-3-30b-a3b/README.md) | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) | `24.41 GB Q5_0_XL`: **`0.01994` KL** (`97.86%` Chat Top-1); `18.53 GB IQ4_NL`: **`0.04024` KL** (`96.60%` Chat Top-1) |
| **NemoChonk-Nano-95B-A7B-Preview** | Wide-Res + Householder Delta-Product + DSA + 512-Exp Latent MoE | [`models/nemochonk-nano-95b-a7b`](./models/nemochonk-nano-95b-a7b/README.md) | [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF) | `48.12 GB Q4_K_XL` (`96.07%` Chat Top-1) down to **`29.63 GB IQ2_S`** (single 32 GB RTX 5090 fit, `91.72%` Chat Top-1) |
| **MiniCPM5-15B-A2.5B** | Compact Sparse MoE | [`models/minicpm5-15b-a2.5b`](./models/minicpm5-15b-a2.5b/README.md) | [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF) | `9.12 GB Q4_K` (12 GB VRAM): **`0.02218` KL**, **`96.67%` AIME25 (`29/30`)** at **`177.3 tok/s`** on RTX 3080 Ti |

---

## How FiskQ Works (3-Stage V11+ Engine)

FiskQ runs on a single consumer GPU (16+ GB VRAM) or single Colab GPU using leak-free public corpora, custom headerless NVRTC CUDA kernels (`sm_80`–`sm_120`), and exact GGML lookup tables:

1. **Exact Reverse-Mode KL-Fisher Knapsack Allocation:** Measures each tensor's exact KL sensitivity across leak-free multi-domain + reasoning chat data, then solves a global dynamic-programming multiple-choice knapsack across standard GGML formats (`QK_K=256` K/IQ formats and native `QK=32` `Q8_0`/`Q5_0`/`IQ4_NL`/`MXFP4` + lossless native `MXFP4` passthrough) to hit any target VRAM budget.
2. **Stage 1 — Channel Smoothing + Empirical-Bayes Hessian CD-VP:** Applies lossless offline RMSNorm channel smoothing + SwiGLU/ReLU² up↔down equalization, builds Split-Half Empirical-Bayes Hessians with De-Wiener cosine normalization and router-affinity (`γ=2`) MoE shrinkage on unconcatenated single-document sequences (zero cross-doc state leaks in DeltaNet / Mamba-2), and runs custom CUDA Gauss-Seidel coordinate descent + GPTAQ directly over GGML's actual codebooks.
3. **Stage 2 — Full-Vocabulary End-to-End KL Recovery:** Fine-tunes *only* canonical GGUF block scales (including per-row MoE expert scales) and safe norm/recurrence parameters — folding back 1-to-1 with **zero extra bytes** — against the teacher's full-vocabulary distribution (`top-64 + 16-bucket conditional tail16` + Hybrid FKL/RKL + 4K LongCtx + `3×` reasoning `</think>`/`</s>` boundary weighting + Scale Soup EMA + val-gated discrete code flips).

> Full implementation details, NVRTC kernels, and the list of **8 tempting optimizations we tested and threw away** live in [`code/README.md`](./code/README.md) and [`models/README.md`](./models/README.md).

---

## Hardware Requirements & Practical Limitations

FiskQ is built to stream layers one at a time in Stage 1 and pin/offload weights to host RAM in Stage 2, so VRAM is rarely a hard physical ceiling — **the real trade-off is wall-clock time (plus host RAM and disk space to hold the base checkpoint and calibration state).** The bigger the model relative to your GPU, the more weight transfers spill over PCIe and the longer each tier takes. Quantizing a 400B–670B+ frontier model like DeepSeek-V3/V4 on a single 16 GB machine isn't impossible in theory, it's just impractically slow (and still needs enough host RAM/NVMe to stage the weights).

Realistic guidelines for running the quantizer itself *(inference of the finished stock GGUFs is much smaller and runs on CPU / Metal / CUDA / Vulkan)*:

| Model Scale | Comfortable VRAM *(runs slower on less via RAM offload)* | Host RAM / Disk | Typical Time / Tier |
|---|---:|---:|---|
| **7B–15B** *(e.g. Qwen3.5-9B, Dust-9B, MiniCPM5-15B)* | **12–16 GB** | 32–64 GB / ~60 GB | ~20–45 min *(RTX 3080 Ti / 4090 / 5070 Ti)* |
| **30B–35B** *(e.g. Qwen4-35B, Muse-30B, Cascade-3-30B)* | **24–80 GB** *(S1: <8 GB; S2 fastest at 48–80 GB)* | 64–128 GB / ~150 GB | ~20–40 min *(A100-80GB / PRO 6000; hours on 16–24 GB)* |
| **90B–120B MoE** *(e.g. NemoChonk-95B)* | **80–96 GB** *(A100 / H100 / PRO 6000)* | 128+ GB / ~200 GB | ~35–60 min *(A100-80GB / PRO 6000; much slower on smaller GPUs)* |
| **400B–670B+ Frontier** *(e.g. DeepSeek-V3/R1/V4)* | **Multi-GPU recommended** *(single GPU = impractically slow)* | 512+ GB / 1+ TB | Multi-day on a single GPU; needs multi-GPU/node sharding to be practical |

**Key practical limitations to keep in mind:**
- **NVIDIA CUDA only for quantization (`sm_80`–`sm_120`, Ampere through Blackwell):** The quantizer compiles custom NVRTC CUDA kernels. *Running* the resulting stock GGUFs has no vendor lock-in — they run anywhere `llama.cpp` runs (CPU, Apple Metal, ROCm, Vulkan, CUDA).
- **Per-architecture adapters required:** Because FiskQ runs exact forward/backward passes matched 1-to-1 against `llama.cpp` (Gated DeltaNet, Mamba-2, PLE, Wide-Residual, etc.), adding a new model family requires writing a small adapter under `models/` rather than a blind generic converter.
- **Slower than `llama-quantize`:** Running full-Hessian CD-VP + GPTAQ + end-to-end KL recovery takes minutes to an hour per tier rather than 30 seconds — trading one-time offline compute for permanent inference quality.
- **No magic below the bit-width cliff:** Every architecture has a physical entropy floor (compact dense / small MoE models typically degrade sharply below ~3.5 bpw, while large sparse MoEs hold up down to ~2.5–3.0 bpw). FiskQ's `--max-kl` / `--stop-on-cliff` gate automatically stops sweeps rather than shipping degraded quants.
- **Extreme-low-bit (`< 3 bpw`) domain sensitivity & lossless vision:** At `< 3 bpw`, highly specialized outputs (e.g. exact coordinates or niche syntax) can degrade faster than general text if absent from calibration. Multimodal vision towers (`mmproj`) are intentionally kept lossless BF16/F16 rather than quantized.

---

## Repository Layout & Quick Start

```text
├── code/                  # Shared FiskQ V11+ core engine, NVRTC CUDA kernels, tests & CLI
│   ├── fiskq/             # v11_upgrades.py, hf_factory.py, engine/ (SM120/SM80 NVRTC + NVFP4 + grouped_moe)
│   ├── tests/             # verify_parity.py (8-check CI gate) & test_v11_upgrades.py (11 bit-exact tests)
│   └── quantize.py        # Reference single-GPU Qwen4 pipeline
├── models/                # Per-architecture adapters, turnkey Colab sweeps & model READMEs
│   ├── qwen4-35b-a3b/
│   ├── qwen35-dense/      # Qwen3.5 dense + vision (incl. Dust-9B & native Blackwell NVFP4)
│   ├── muse-glimmer-1.5-30b/
│   ├── nemotron-cascade-3-30b-a3b/
│   ├── nemochonk-nano-95b-a7b/
│   └── minicpm5-15b-a2.5b/
├── assets/                # Pareto curves, domain breakdowns & layer allocation heatmaps
└── allocations/           # Exact per-tensor Fisher-Knapsack JSON recipes
```

```bash
pip install -r code/requirements.txt

# Run the 8-check repository & CUDA kernel verification suite:
python code/tests/verify_parity.py

# Quantize Qwen4-35B-A3B IQ3_XXS (15.15 GB) from official BF16 on 1 GPU:
cd code && python quantize.py --tiers IQ3_XXS --out-dir ./out
```

---

## Contributing, License & Credits

- **Contributions & New Model Adapters:** PRs, kernel speedups, and adapters for new MoE/dense architectures are warmly welcomed as long as they stay **100% stock-GGUF compatible** (no custom engine forks) and enforce the V11+ standard in [`models/README.md`](./models/README.md).
- **Provided As-Is:** Released under the **Apache 2.0 License** ([`LICENSE`](./LICENSE) & [`NOTICE`](./NOTICE)) with no obligation to maintain or update. Individual quantized model weights follow their respective upstream base-model licenses.
- **Simple Credit Request:** If you use FiskQ to produce your own quants or build on this code, a simple link back to [`github.com/daboisadasd/fiskq`](https://github.com/daboisadasd/fiskq) is greatly appreciated.
- **Credits:** Special thanks first and foremost to [**ISTA-DASLab**](https://huggingface.co/ISTA-DASLab) (`GSQ+RCO`), whose research and open-source releases made this at-home single-GPU extension possible — and to `llama.cpp`, `Strata`, Qwen, Meta Superintelligence Labs, NVIDIA Nemotron Labs, Mistral AI, OpenBMB, **Unsloth**, and **bartowski**.

### Contact
I'm currently open to roles in the AI field — feel free to reach out on Discord (**`x_ref`**) for more info, or to share quant ideas and feedback.
