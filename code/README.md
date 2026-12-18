# FiskQ — Open-Source Single-GPU Quantization Engine

`FiskQ` *(Fisher-Knapsack Quantization)* is a standalone, single-PC quantization pipeline that produces **100% stock GGUF models** compatible out of the box with `llama.cpp`, Strata, vLLM, and SGLang.

While this repository ships with a turnkey adapter for **Qwen4-35B-A3B**, the core quantization engine (KL-Fisher DP allocation, NVRTC GGML superblock coordinate descent, and full-vocab KL recovery) is **general-purpose across both MoE and dense architectures** and designed to be straightforward to adapt to other models.

It is designed so anyone with **one consumer GPU (16+ GiB VRAM)** and **64+ GiB system RAM** can reproduce a full high-fidelity quant in a few hours from public, leak-free datasets — with zero multi-node clusters, zero proprietary inference formats, and zero hidden calibration tricks.

---

## Quick Start (Single PC, 1 GPU)

```bash
pip install -r requirements.txt

# Quantize Qwen/Qwen4-35B-A3B to the 15.15 GB IQ3_XXS sweet spot (zero flags needed!):
python quantize.py

# Or build all 4 IQ tiers sequentially (18.80 GB down to 13.40 GB):
python quantize.py --tiers all-iq

# Or build pure K-quant tiers (Q2_K / Q3_K / Q4_K / Q5_K / Q6_K only — zero IQ LUTs for faster dequant):
python quantize.py --tiers Q3_K_XXS          # ~15.15 GB pure K-quant
python quantize.py --tiers Q3_K Q4_K_S       # ~16.60 GB & ~19.50 GB pure K-quant
python quantize.py --tiers all-k             # All 5 pure K-quant tiers (Q2_K_XL -> Q4_K_M)

# Or reuse our pre-solved allocation JSON (skips sensitivity profiling):
python quantize.py --tiers IQ3_XXS --alloc-json ../allocations/alloc_IQ3_XXS.json
```

> **Design note:** Every verified recipe constant (`sweeps`, `gptaq_beta`, `swiglu_beta`, `rkl_weight`, `closure_weight`, `steps`, etc.) is hardcoded in a single heavily commented `RECIPE` dictionary at the top of `quantize.py` instead of exposing dozens of cryptic CLI flags. To experiment, just edit `RECIPE` directly.

### Evaluate Any Stock Qwen4 GGUF (Apples-to-Apples)

```bash
python evaluate.py \
  --model-dir ./work/models/Qwen4-35B-A3B \
  --ple-gguf ./work/prep/Qwen4-35B-A3B-ngram-BF16.gguf \
  --cache-dir ./work/caches \
  --models FiskQ_IQ3_XXS=./out/Qwen4-35B-A3B-IQ3_XXS.gguf \
  --out-json ./out/eval_summary.json
```

`evaluate.py` automatically handles both unmerged trunk40 layouts and merged-tensor layouts (`attn_qkv_gate`, `hc_*_down_inject`, `ssm_beta_alpha`) from mainline `llama.cpp`, Unsloth, and bartowski, always scoring with the exact same `BF16` PLE table and FP32 MoE routing.

---

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| `quantize.py` | 1-command single-GPU CLI orchestrating prep → teacher capture → profiling → Stage 1 → Stage 2 → GGUF sanitization → eval. Contains extensive inline engineering notes and empirical dead-ends we tested & rejected. |
| `evaluate.py` | Universal 6-domain 248,320-vocab BF16-PLE KL + Top-1 + `</think>` closure + optional `llama-perplexity` evaluator. |
| `fiskq/runtime.py` | Dynamic CUDA capability detection (`sm_80`..`sm_120`), NVRTC CUBIN compiler, automatic Ampere FP8→BF16 fallback, and strict `BF16` PLE guard. |
| `fiskq/prep.py` | `hf_xet` downloader, `BF16` PLE exporter, and compact ~1.25 GB unmerged 40-layer trunk skeleton exporter. |
| `fiskq/teacher_data.py` | Leak-free public teacher capture (F07 FP32 log-probs, F03 zero-concat 640×512 calibration, F01+F02 train-only causal chat sensitivity profiling). |
| `fiskq/gguf_sanitize.py` | Canonical GGUF header metadata writer with bit-exact tensor payload SHA-256 verification. |
| `fiskq/engine/` | Core CUDA NVRTC superblock kernels (`Q4_K`..`Q6_K`, `IQ2_XXS`..`IQ4_XS`), KL-Fisher DP allocator, De-Wiener CD-VP + Qronos + H37/H11 Stage 1 solver, and 248k-vocab Hybrid KL Stage 2 optimizer. |
| `tests/verify_parity.py` | Standalone zero-leak, import, NVRTC compile, GGML pack/unpack parity, and sanitizer verification suite. |

---

## Hardware Requirements

- **GPU:** Any NVIDIA CUDA GPU with Compute Capability 8.0+ (`sm_80` A100, `sm_86` RTX 3090, `sm_89` RTX 4080/4090, `sm_90` H100, `sm_120` RTX 5070 Ti / 5080 / 5090 / PRO 6000) and **16+ GiB VRAM**.
  - On 16–24 GiB consumer GPUs, Stage 2 automatically streams layer checkpoints from host RAM.
  - On 80–96 GiB GPUs, Stage 2 automatically enables `--vram-resident` for maximum throughput.
- **System RAM:** 64 GiB recommended (128 GiB comfortable; needed for holding the ~41 GB `BF16` PLE lookup table and Stage 2 checkpoints).
- **Disk:** ~130 GB free workspace during build (pure-PLE safetensors shards are automatically pruned once the `BF16` PLE GGUF is exported).

---

## Verification

```bash
python tests/verify_parity.py
```

---

## Contributing, Attribution & Support

Optimizations, bug fixes, new MoE/dense model adapters, and algorithmic improvements are warmly welcomed and greatly appreciated. Any proven improvement (verified against the 6-domain KL / parity checks) will be merged right in, **provided it stays within two hard constraints:**
1. **Stock inference engines only** — outputs must remain standard GGUF files that run in stock `llama.cpp` / `Strata` / standard GGUF engines with no custom engine forks.
2. **Keep size and build time practical** — improvements must not massively expand model size or quantization time on consumer GPUs.

- **Roadmap & Suggestions:** Currently working on **NemoChonk** next; suggestions for new quants and models are encouraged!
- **Provided As-Is:** Everything in this repository is provided **as-is** under Apache-2.0 with no obligation to update or add support for future models or quants.
- **Simple Credit Request:** If you use FiskQ to build quants or adapt this code in your own repo or model card, please drop a simple link back to [`github.com/daboisadasd/fiskq`](https://github.com/daboisadasd/fiskq) or [`huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF).

## Credits & License

FiskQ is an at-home, single-GPU extension of the work done by **ISTA-DASLab (`GSQ+RCO`)** and couldn't have been done without them, alongside `llama.cpp`, **Unsloth**, and **bartowski**. Released under the **Apache-2.0 License** (see [`../LICENSE`](../LICENSE) and [`../NOTICE`](../NOTICE)).

### Contact
Currently open to roles in the AI field — reach out on Discord (**`x_ref`**) for more info.
