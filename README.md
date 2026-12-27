# FiskQ — Open-Source Single-GPU Stock-GGUF Quantization

**FiskQ** *(Fisher-Knapsack Quantization)* is an open-source, single-GPU quantization engine and stock-GGUF model factory built from the ground up and inspired by the 2-stage quantization research pioneered by [**ISTA-DASLab (`GSQ+RCO`, `GPTAQ`, `Qronos`)**](https://huggingface.co/ISTA-DASLab) — huge credit to their work and open-source releases.

Every quant produced by FiskQ uses **100% standard GGML block formats** (`Q8_0` through `IQ1_M`, `MXFP4`, and native Blackwell `NVFP4`) and runs out of the box in stock **`llama.cpp`** (and standard GGUF frontends like Ollama / LM Studio), as well as **`Strata`**, **`vLLM`** (`vllm-gguf-plugin`), and **`SGLang`** (`--load-format gguf`) wherever the backend supports the model architecture — with **zero custom quantization formats or runtime forks**.

---

## Supported Models & Pre-Built Releases

Click any model for its full **Pareto curves, KL/reasoning benchmarks, tier breakdown, and quick-start commands**:

| Model | Architecture | Model README & Benchmarks | Pre-Built GGUFs (HF) | Headline Verified Results |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | MoE + Gated DeltaNet + PLE + Vision | [`models/qwen4-35b-a3b`](./models/qwen4-35b-a3b/README.md) | [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) | **V13 (100% blind):** `15.15 GB IQ3_XXS` **`0.0681`** KL (`-25.9%` vs ISTA, beats Unsloth curve); `16.60 GB IQ3_S` **`0.0533`** (beats Unsloth `16.72 GB`); `18.80 GB IQ4_XS` **`0.0394`** |
| **Swift-Qwen4-35B-A3B** | MoE + Gated DeltaNet + PLE + Vision | [`models/qwen4-35b-a3b`](./models/qwen4-35b-a3b/README.md) | [`0xref/Swift-Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Swift-Qwen4-35B-A3B-FiskQ-GGUF) | `18.80 GB IQ4_XS`: **`0.04196`** 6-dom KL (`96.18%` Code Top-1, `95.18%` Chat Top-1) |
| **NemoChonk-Nano-95B-A7B-Preview** | Wide-Res + Householder Delta-Product + DSA + 512-Exp Latent MoE | [`models/nemochonk-nano-95b-a7b`](./models/nemochonk-nano-95b-a7b/README.md) | [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF) | **5 live tiers strictly below Unsloth Dynamic 3.1:** `48.11 GB Q4_K_XL` **`0.01333`**, `39.05 GB Q3_K` **`0.05002`** (`9.97` PPL), down to `29.63 GB IQ2_S` **`0.12081`** (fits 1× 32 GB GPU) |
| **dust-research-v1-9b** | Qwen3.5-9B Dense + Vision + Native NVFP4 | [`models/qwen35-dense`](./models/qwen35-dense/README.md) | [`0xref/dust-research-v1-9b-FiskQ-GGUF`](https://huggingface.co/0xref/dust-research-v1-9b-FiskQ-GGUF) | **8 live tiers:** `5.65 GB Q4_K_XL` **`0.00616`** KL (near-lossless!), `5.80 GB NVFP4` **`0.01314`** (Blackwell FP4), `4.00 GB IQ3_XXS` **`0.03839`** |
| **Muse-Glimmer-1.5-30B** | 30B Dense SWA/GQA + Vision (`202k` vocab) | [`models/muse-glimmer-1.5-30b`](./models/muse-glimmer-1.5-30b/README.md) | [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF) | `20.79 GB Q5_K_XL`: **`0.00720`** KL (`97.29%` Code+Math); `15.70 GB Q4_K` (16 GB VRAM): **`96.67%` AIME25 (`29/30`)** |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Mamba-2 + MoE + NoPE (`QK=32`) | [`models/nemotron-cascade-3-30b-a3b`](./models/nemotron-cascade-3-30b-a3b/README.md) | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) | `24.41 GB Q5_0_XL`: **`0.01675`** 5-dom KL (`97.86%` Chat Top-1); `18.53 GB IQ4_NL`: **`93.33%` AIME26 `maj@4`** (`88.33% avg@4`, `115.9 tok/s` on 16 GB GPU) |
| **MiniCPM5-15B-A2.5B** | Compact Sparse MoE | [`models/minicpm5-15b-a2.5b`](./models/minicpm5-15b-a2.5b/README.md) | [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF) | `9.12 GB Q4_K` (12 GB VRAM): **`0.02218`** KL, **`96.67%` AIME25 (`29/30`)** at **`177.3 tok/s`** on RTX 3080 Ti |
| **Nanbeige4.3-3B** *(Looped)* | 22-Layer × 2-Loop Transformer (`num_loops=2`) | [`models/nanbeige-loop`](./models/nanbeige-loop/nanbeige_fiskq.py) | [`0xref/Nanbeige4.3-3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nanbeige4.3-3B-FiskQ-GGUF) | **5 live tiers:** `2.85 GB NVFP4` **`0.04397`** (`-61.8%` vs official QAD+RL-QAT `Q4_K_M`), `2.75 GB Q4_K_XL` **`0.05134`** (`-55.4%`), `2.45 GB IQ4_XS` **`0.08181`** |

---

## How FiskQ Works (3-Stage V11+ Engine)

FiskQ runs on a single consumer GPU (16+ GB VRAM) or single Colab GPU using leak-free public corpora, custom headerless NVRTC CUDA kernels (`sm_80`–`sm_120`), and exact GGML lookup tables:

1. **V20.1 Closed-Loop Live-Gradient (`CLG-MCKP`) Allocation:** Measures each tensor's exact per-token KL-Fisher (`F_out × H_diag`) on pre-smoothed weights across leak-free multi-domain + reasoning chat + LongCtx train data, runs deterministic live quantized Integrated-Gradient attribution (`0.5 * <dKL/dW, W_q - W_fp>`) to capture cross-layer compounding automatically on any unseen model, and solves exact-byte multiple-choice knapsack across all standard GGML formats (`Q8_0` through `IQ1_M`, `MXFP4`, and native Blackwell `NVFP4`).
2. **Stage 1 — Channel Smoothing + Empirical-Bayes Hessian CD-VP + V19 BRECQ-S1:** Applies lossless offline RMSNorm channel smoothing + SwiGLU/ReLU² up↔down equalization, builds Split-Half Empirical-Bayes Hessians with De-Wiener cosine normalization, Sigma-Delta residual noise shaping (`β=0.25`), and router-affinity (`γ=2`) MoE shrinkage on unconcatenated single-document sequences (zero cross-doc state leaks in DeltaNet / Mamba-2), runs custom CUDA Gauss-Seidel coordinate descent + GPTAQ directly over GGML's actual codebooks, and finishes with **V19 2-layer anti-sink `BRECQ-S1`** nonlinear block reconstruction.
3. **Stage 2 — Full-Vocabulary End-to-End KL Recovery (V20.1 All-12-Format STE Sub-Block Scales):** Fine-tunes *only* canonical GGUF super-block scales (`d`/`dmin`), **all 12 `QK_K=256` integer sub-block scales (including `IQ1_M` packed FP16 `d` + 16×3-bit scales) via memory-lean Straight-Through Estimation (STE)** (per-row MoE scales on MoEs), and safe norm/recurrence parameters — folding back 1-to-1 with **zero extra bytes** — against the teacher's full-vocabulary distribution (`top-64 + 16-bucket conditional tail16` + Hybrid FKL/RKL + 4K LongCtx + `3×` reasoning `</think>`/`</s>` boundary weighting + Scale Soup EMA + dev-gated discrete code flips). Verified on 30B `Muse-Glimmer-1.5 IQ2_XS` (`10.994 GB`): **`0.15104`** blind 4-domain KL (`-4.37%` vs V19, `-11.79%` vs V17, `-7.01%` blind OOD WikiText-2).

> Full implementation details, NVRTC kernels, and the list of **8 tempting optimizations we tested and threw away** live in [`code/README.md`](./code/README.md) and [`models/README.md`](./models/README.md).

---

## Hardware Requirements & Practical Limitations

FiskQ streams layers one at a time in Stage 1 (`< 8 GB` VRAM even on 95B models) and automatically offloads overflow weights to host RAM in Stage 2, so GPU VRAM is rarely a hard physical ceiling — **the real trade-off is wall-clock time as model size outgrows your GPU.**

How runtime scales with your hardware *(consumer GPUs like RTX 3080 Ti / 3090 / 4090 / 5070 Ti / 5090; inference of the finished stock GGUFs is much smaller and runs on CPU / Metal / CUDA / Vulkan)*:

- **Sweet Spot *(Quant ≤ ~60% of GPU VRAM — e.g. 7B–15B on 16 GB, 30B on 32 GB)*:** Full speed. Stage 2 stays GPU-resident and finishes in **~15–45 min per tier**.
- **Partial RAM Offload *(Quant ≈ 60%–150% of GPU VRAM — e.g. 30B on 16–24 GB)*:** Stage 1 stays fast (1 layer at a time), while Stage 2 streams overflow blocks over PCIe from host RAM. Expect **~1–3 hours per tier** — slower, but completely doable overnight at home.
- **Steep Offload Falloff *(Quant >> GPU VRAM — e.g. 95B–600B+ on a single 16–24 GB card)*:** Technically runnable if you have the host RAM, but PCIe bandwidth becomes the bottleneck and runtime stretches from **many hours to multi-day** per tier. For 95B+ models, renting a single high-VRAM cloud GPU for an hour or two is far more practical; 400B+ frontier MoEs (e.g. DeepSeek-V4.1-scale checkpoints) really want multi-GPU sharding to finish in reasonable time.
- **Disk Space:** Roughly **base checkpoint + 1 output quant** (~25 GB for a 9B, ~85 GB for a 30B, ~105 GB for a 95B MXFP4). Raw `.safetensors` shards are automatically deleted right after BF16 GGUF conversion, and finished tiers can be removed immediately after upload.

**Key practical limitations to keep in mind:**
- **Experimental Same-Machine Multi-GPU (`--multi-gpu` / `--devices 0 1`):** Supported in [`code/fiskq/multi_gpu.py`](./code/fiskq/multi_gpu.py) and wired into Qwen3.5 (`run_qwen35_sweep.py`: Stage 1 parallel projections + Stage 2 VRAM-weighted layer-split pipeline) and NemoChonk (`colab_nemochonk_sweep.py`: Stage 1 parallel 512-expert sharding), with per-device NVRTC CUDA context isolation across all kernels. **Important disclaimer:** I do not currently have access to a physical multi-GPU machine to verify this end-to-end — it has only been tested via single-GPU multi-shard emulation (`PASS 12` in `test_v11_upgrades.py`), so it requires community testing and feedback before being considered production-verified.
- **NVIDIA CUDA is currently the only supported build backend (`sm_80`–`sm_120`, Ampere through Blackwell):** The quantizer currently compiles custom NVRTC CUDA kernels, so building quants requires an NVIDIA GPU today. That said, none of the underlying math or GGML packing is hardware-locked — implementing the exact same build backend on ROCm/HIP, Apple Metal, Vulkan, or SYCL is completely possible in theory (with enough engineering effort, or enough tokens), and community ports are welcome. *Running* the resulting stock GGUFs already has zero vendor lock-in: they run anywhere `llama.cpp` runs (CPU, Apple Metal, ROCm, Vulkan, CUDA).
- **Per-architecture adapters required:** Because FiskQ runs exact forward/backward passes matched 1-to-1 against `llama.cpp` (Gated DeltaNet, Mamba-2, PLE, Wide-Residual, etc.), adding a new model family requires writing a small adapter under `models/` rather than a blind generic converter.
- **Slower than `llama-quantize`:** Running full-Hessian CD-VP + GPTAQ + end-to-end KL recovery takes minutes to an hour per tier rather than 30 seconds — trading one-time offline compute for permanent inference quality.
- **No magic below the bit-width cliff:** Every architecture has a physical entropy floor (compact dense / small MoE models typically degrade sharply below ~3.5 bpw, while large sparse MoEs hold up down to ~2.5–3.0 bpw). FiskQ's `--max-kl` / `--stop-on-cliff` gate automatically stops sweeps rather than shipping degraded quants.
- **Extreme-low-bit (`< 3 bpw`) domain sensitivity & lossless vision:** At `< 3 bpw`, highly specialized outputs (e.g. exact coordinates or niche syntax) can degrade faster than general text if absent from calibration. Multimodal vision towers (`mmproj`) are intentionally kept lossless BF16/F16 rather than quantized.

---

## Repository Layout & Quick Start

```text
├── code/                  # Shared FiskQ V11+ core engine, NVRTC CUDA kernels, tests & CLI
│   ├── fiskq/             # v11_upgrades.py, hf_factory.py, multi_gpu.py, engine/ (SM120/SM80 NVRTC + NVFP4 + grouped_moe)
│   ├── tests/             # verify_parity.py (9-check CI + zero-eval-leak gate) & test_v11_upgrades.py
│   └── quantize.py        # Reference single-GPU Qwen4 pipeline
├── models/                # Per-architecture adapters, turnkey Colab sweeps & model READMEs
│   ├── qwen4-35b-a3b/
│   ├── qwen35-dense/      # Qwen3.5 dense + vision (incl. Dust-9B & native Blackwell NVFP4)
│   ├── nanbeige-loop/     # Looped & standard Llama-style transformers (Nanbeige4.3-3B, num_loops=2)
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
- **Credits:** Special thanks first and foremost to [**ISTA-DASLab**](https://huggingface.co/ISTA-DASLab) (`GSQ+RCO`, `GPTAQ`, `Qronos`), whose research and open-source releases inspired FiskQ's 2-stage stock-GGUF architecture — and to `llama.cpp`, `Strata`, Qwen, Meta Superintelligence Labs, NVIDIA Nemotron Labs, Mistral AI, OpenBMB, **Unsloth**, and **bartowski**.

### Contact
I'm currently open to roles in the AI field — feel free to reach out on Discord (**`x_ref`**) for more info, or to share quant ideas and feedback.
