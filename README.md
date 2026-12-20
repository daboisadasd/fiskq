# FiskQ — Open-Source Single-GPU Stock-GGUF Quantization

**FiskQ** *(Fisher-Knapsack Quantization)* is an open-source, single-GPU quantization engine and stock-GGUF model factory built as an at-home extension of the work pioneered by [**ISTA-DASLab (`GSQ+RCO`)**](https://huggingface.co/ISTA-DASLab) — it genuinely could not have been built without their research and open-source releases.

### Why This Project Exists
Make **high-fidelity, 100% stock-GGUF quantization reproducible on a single GPU** (16 GB consumer RTX or single Colab GPU) using public, leak-free datasets, custom headerless NVRTC CUDA GGML kernels (`sm_80`–`sm_120`), and fully open-source Apache-2.0 code — with **zero custom runtime forks**.

- **Proven Across 5 Diverse Frontier Architectures:** Dense 30B transformers, hybrid Mamba-2 + MoE (`QK=32`), 3-stream Wide-Residual + Householder Delta-Product + DeepSeek Sparse Attention + 512-expert Latent MoE (95B), DeltaNet + PLE MoE, and compact vision MoE.
- **12-Lever V11+ Production Standard:** Exact reverse-mode KL-Fisher DP knapsack allocation, offline lossless RMSNorm channel smoothing + SwiGLU/ReLU² equalization, Split-Half Empirical-Bayes Hessian shrinkage + De-Wiener normalization, CUDA Gauss-Seidel Hessian CD-VP + GPTAQ, and full-vocabulary Stage 2 KL recovery (`16-bucket tail16` + Hybrid FKL/RKL + 4K LongCtx + `3×` reasoning `</think>` / EOS boundary weighting + Scale Soup EMA + val-gated discrete code flips).
- **100% Stock GGUF Formats:** Standard GGML block formats only (`Q8_0`, `Q6_K`, `Q5_K`, `Q5_0`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `Q3_K`, `IQ3_S`, `IQ3_XXS`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`) — works out of the box in stock **`llama.cpp`**, **`Strata`**, and any compatible GGUF engine.
- **Full Open-Source Code & Contributions Welcome:** Core engine in [`code/`](./code/), per-architecture adapters in [`models/`](./models/), plus verification suite (`code/tests/verify_parity.py`). Optimizations and new model adapters are warmly welcomed as long as they stay **100% stock-GGUF compatible** and practical on a single GPU.

---

## Live Published Releases (Hugging Face)

| Model Family | Architecture | Published Repo | Headline Verified Fidelity |
|---|---|---|---|
| **Qwen4-35B-A3B** | MoE + DeltaNet + PLE + Vision | [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) | `15.15 GB IQ3_XXS`: `0.0766` 6-dom KL (`-16.6%` vs ISTA, `-35.3%` LongCtx vs Unsloth), `94.44%` AIME25, `87.88%` GPQA, `74.29%` LCB v6 |
| **Muse-Glimmer-1.5-30B** | 30B Dense + Vision (`202k` vocab) | [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF) | `20.79 GB Q5_K_XL`: **`0.00720` KL** (`97.29%` Code+Math); `15.70 GB Q4_K` (16 GB VRAM): **`96.67%` AIME26 (`29/30`)** |
| **Nemotron-Labs-Cascade-3-30B-A3B** | Mamba-2 + MoE + NoPE (`QK=32`) | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) | `24.41 GB Q5_0_XL`: **`0.01994` KL** (`97.86%` Chat Top-1); `18.53 GB Q4_NL`: `0.04024` KL (`96.60%` Chat Top-1) |
| **NemoChonk-Nano-95B-A7B-Preview** | Wide-Res + Delta-Product + DSA + 512-Exp Latent MoE | [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF) | `48.12 GB Q4_K_XL` (`96.07%` Chat Top-1) down to **`29.63 GB IQ2_S`** (single 32 GB RTX 5090 fit, `91.72%` Chat Top-1) |
| **MiniCPM5-15B-A2.5B** | Compact MoE + Vision | [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF) | `10.11 GB Q5_K_M` (`0.0306` KL) down to `7.78 GB IQ4_XS` (`0.0886` KL) + `BF16` vision `mmproj` |

---

## Reference Deep-Dive: Qwen4-35B-A3B

Download the pre-built GGUF weights from Hugging Face: **[`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF)**

| File | Tier | File Size (On-GPU\*) | On-GPU bpw\* | Recommended Hardware | SHA-256 (prefix) |
|---|---|---:|---:|---|---|
| **`Qwen4-35B-A3B-IQ4_XS.gguf`** | `IQ4_XS` | `18.80 GB` (`17.78 GB`) | `4.12` | 24 GB VRAM (RTX 3090 / 4090 / 5090 / Mac 32+ GB) | `4c08a5fa82c3` |
| **`Qwen4-35B-A3B-IQ3_S.gguf`** | `IQ3_S` | `16.60 GB` (`15.58 GB`) | `3.61` | 20–24 GB VRAM (or 16 GB VRAM w/ light offload) | `00c47043d885` |
| **`Qwen4-35B-A3B-IQ3_XXS.gguf`** *(Sweet Spot)* | `IQ3_XXS` | `15.15 GB` (`14.13 GB`) | `3.27` | **16 GB VRAM** (RTX 5070 Ti / 5080 / 4080 / 4070 Ti Super) | `66a7e570b6e7` |
| **`Qwen4-35B-A3B-IQ2_S.gguf`** | `IQ2_S` | `13.40 GB` (`12.38 GB`) | `2.87` | **16 GB VRAM w/ huge KV room** or 12 GB + light offload | `d5332f99aabd` |
| **`mmproj-Qwen4-35B-A3B-BF16.gguf`** *(Optional Vision)* | `BF16` | `0.90 GB` | — | Standalone vision projector (add `--mmproj` for image input) | `bce9e4c9afdb` |

*\*On-GPU size and bpw exclude the `1.02 GB` BF16 `token_embd` table (kept in system RAM by `llama.cpp`) over the `34.53B` trunk weights, matching ISTA-DASLab's bpw convention. Full SHA-256 checksums are in [`SHA256SUMS.txt`](./SHA256SUMS.txt), and exact per-tensor format recipes are in [`allocations/`](./allocations/).*

---

## Visual Overview: Size vs. Quality Across Public Stock GGUFs

![Pareto Curve — Quality vs Size](./assets/pareto_curve.png)

Every point above was evaluated on the exact same hardware and exact same held-out/blind splits using:
- **Identical `BF16` PLE table** (`Qwen4-35B-A3B-ngram-BF16.gguf`) — including for Unsloth and bartowski so their trunks are judged strictly on trunk quality with zero PLE penalty.
- **Identical FP32 MoE routing** (matching `llama.cpp` and `Strata`).
- **Exact full-vocabulary (`248,320` tokens) KL divergence** `D_KL(P_BF16 || Q_quant)` and **Top-1 token agreement** against the BF16 base model across 6 domains: FineWeb, Blind WikiText-2, Disjoint Math, Disjoint Code, Causal Reasoning Chat, and 4,096-token Long Context.
- **Transparent size accounting:** Because Unsloth and bartowski include the optional 41st MTP layer (`blk.40`, ~0.5–0.7 GB) and bartowski embeds an 11.5 GB `IQ4_NL` PLE table in the same file, we plot and report the exact **40-layer trunk size** alongside full file size.

---

## Full 6-Domain Benchmark Table (All 4 Tiers + Public Baselines)

| Model | 40-Layer Trunk (File Size) | FineWeb KL↓ | WT2 OOD KL↓ | Math KL↓ | Code KL↓ | Chat KL↓ | LongCtx 4K KL↓ | **6-Dom Mean KL↓** | **Mean Top-1↑** | `llama.cpp` WT2 PPL (100c)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FiskQ `IQ4_XS`** | `18.80 GB` (`18.80 GB`) | `0.04005` | `0.08973` | `0.03128` | `0.02748` | `0.02526` | `0.03157` | **`0.04089`** | **`92.64%`** | `7.3815 ± 0.122` |
| **FiskQ `IQ3_S`** | `16.60 GB` (`16.60 GB`) | `0.05512` | `0.12186` | `0.04125` | `0.04126` | `0.03381` | **`0.04172`** | `0.05583` | **`91.49%`** | `7.3563 ± 0.122` |
| *Unsloth `UD-IQ3_XXS`* | `16.72 GB` (`17.21 GB`) | `0.05293` | `0.10909` | `0.03976` | `0.03628` | `0.03076` | `0.06091` | **`0.05496`** | `91.26%` | `7.2170 ± 0.117` |
| **FiskQ `IQ3_XXS`** | `15.15 GB` (`15.15 GB`) | **`0.07235`** | `0.16416` | `0.05758` | `0.05513` | `0.05350` | **`0.05700`** | **`0.07662`** | **`90.17%`** | `7.3434 ± 0.121` |
| *Unsloth `UD-IQ2_M`* | `14.59 GB` (`15.09 GB`) | `0.07554` | **`0.15177`** | **`0.05524`** | **`0.05436`** | **`0.04029`** | `0.08803` | `0.07754` | `89.68%` | `7.1647 ± 0.115` |
| *ISTA `GSQ-RCO IQ3_XXS`* | `15.05 GB` (`15.05 GB`) | `0.08693` | `0.17753` | `0.07089` | `0.07527` | `0.04146` | `0.09913` | `0.09187` | `89.37%` | `7.7380 ± 0.131` |
| *bartowski `IQ3_XXS`* | `15.90 GB` (`27.92 GB`†) | `0.09340` | `0.19144` | `0.06540` | `0.07073` | `0.05113` | `0.11080` | `0.09715` | `89.18%` | `7.9282 ± 0.135` |
| **FiskQ `IQ2_S`** | `13.40 GB` (`13.40 GB`) | `0.10528` | `0.23658` | `0.07938` | `0.08431` | `0.07443` | `0.08240` | `0.11040` | `88.23%` | `7.3476 ± 0.120` |

*† bartowski's single-file GGUF embeds an 11.52 GB `IQ4_NL` PLE table; for an apples-to-apples trunk test we evaluated its 40-layer trunk (`15.90 GB`) with the exact same `BF16` PLE table.*

### Honest Takeaways From the ~15 GB Comparison

![~15 GB 6-Domain Breakdown](./assets/domain_breakdown_15gb.png)

- **Where `FiskQ IQ3_XXS` (15.15 GB) stands out:**
  - **Best 6-Domain Mean KL (`0.07662`) and highest Mean Top-1 agreement (`90.17%`)** among all ~15 GB stock GGUFs (**-16.6% lower mean KL** than `ISTA GSQ-RCO IQ3_XXS`, **-21.1% lower** than `bartowski IQ3_XXS` despite being 0.75 GB smaller).
  - **Dramatically stronger Long-Context retention (4,096 tokens):** `0.05700` KL vs. `0.08803` for Unsloth `UD-IQ2_M` (**-35.3%**), `0.09913` for ISTA (**-42.5%**), and `0.11080` for bartowski (**-48.6%**). Protecting DeltaNet recurrent parameters across full 4K sequences during recovery pays off massively on long reasoning traces.
- **Where other baselines shine (credit where due):**
  - **ISTA-DASLab (`GSQ-RCO IQ3_XXS`)** paved the way for high-fidelity mixed-precision stock GGUFs — their `IQ3_XXS` hits outstanding short-context Chat KL (`0.04146`), the sharpest `</think>` closure fidelity (`0.0104`), and near-BF16 reasoning scores across AIME25, GPQA-Diamond, and LiveCodeBench.
  - **Unsloth Dynamic (`UD-IQ2_M` / `UD-IQ3_XXS`)** is impressively strong on short-context WT2, Math, Code, and Chat thanks to Unsloth's aggressive protection of attention and shared-expert layers. At ~16.7 GB, `Unsloth UD-IQ3_XXS` and `FiskQ IQ3_S` are neck-and-neck (`0.0550` vs. `0.0558` mean KL, with FiskQ edging Top-1 at `91.49%` vs. `91.26%` and winning LongCtx by `-31.5%`).
- **\*A transparent note on raw WikiText-2 PPL:**
  - Notice something surprising in the last column: the **unquantized BF16** model scores **`8.26`** on the first 12 chunks of WikiText-2, while *both* `FiskQ` (`7.35–7.38`) and `Unsloth` (`7.16–7.22`) show *lower* raw WT2 PPL as bitwidth goes *down*! This is a known quirk of heavily RL-trained reasoning models: their BF16 logits are sharp and overconfident on plain Wikipedia text, so mild quantization softens sharp mispredictions and lowers raw cross-entropy even as true divergence from BF16 grows. That is why we report WT2 PPL as a stock `llama.cpp` sanity check, while relying on **exact 248k-vocab KL divergence, Top-1 agreement, and real reasoning benchmarks** to measure fidelity.

### Top-1 Token Agreement Across All 4 `FiskQ` Tiers (Drop-Off Guide)

| Tier | Size | FineWeb | WT2 OOD | Math | Code | Chat | LongCtx 4K | **Mean Top-1** | `</think>` Close KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`IQ4_XS`** | `18.80 GB` | `90.95%` | `87.22%` | `93.33%` | `95.69%` | `96.19%` | `92.48%` | **`92.64%`** | `0.0065` |
| **`IQ3_S`** | `16.60 GB` | `88.93%` | `86.10%` | `92.26%` | `94.65%` | `95.50%` | `91.52%` | **`91.49%`** | `0.0089` |
| **`IQ3_XXS`** | `15.15 GB` | `87.71%` | `83.61%` | `90.59%` | `94.32%` | `94.71%` | `90.08%` | **`90.17%`** | `0.0177` |
| **`IQ2_S`** | `13.40 GB` | `85.10%` | `80.31%` | `89.20%` | `93.03%` | `93.49%` | `88.27%` | **`88.23%`** | `0.0537` |

Raw machine-readable numbers for all 8 models are in [`benchmarks.json`](./benchmarks.json).

---

## ~15 GB Reasoning & Coding Benchmarks (AIME 2025, GPQA-Diamond & LiveCodeBench v6)

> **Transparency on testing compute:** Because this was built and evaluated on personal consumer hardware without a datacenter cluster, **`IQ3_XXS` (`15.15 GB`) is the most heavily tested tier** (full AIME 2025 `avg@3`, GPQA-Diamond, and LiveCodeBench v6). The other tiers (`IQ4_XS`, `IQ3_S`, and `IQ2_S`) are verified via exact 6-domain 248k-vocab KL, Top-1 token agreement, `</think>` closure KL, and `llama.cpp` perplexity above, rather than full multi-hour agentic/reasoning sweeps.

![~15 GB Reasoning & Coding Benchmarks](./assets/reasoning_benchmarks_15gb.png)

| Model | File Size | AIME 2025 | GPQA-Diamond | LiveCodeBench v6 (175 probs) |
|---|---:|---:|---:|---:|
| **Base `BF16`** *(official ref\*)* | `69.06 GB` *(GPU)* | `95.33%` | `88.72%` | `70.86%` |
| *ISTA `GSQ-RCO Q4_K_S`* *(reported\*)* | `20.44 GB` | `95.67%` | `87.54%` | `71.81%` |
| *ISTA `GSQ-RCO Q3_K`* *(reported\*)* | `16.61 GB` | `94.33%` | `87.37%` | `71.62%` |
| *ISTA `GSQ-RCO IQ3_S`* *(reported\*)* | `16.61 GB` | `94.33%` | `86.20%` | `72.19%` |
| *ISTA `GSQ-RCO IQ3_XXS`* *(reported\*)* | `15.05 GB` | `95.00%` | `87.54%` | `71.24%` |
| **FiskQ `IQ3_XXS`** *(ours)* | `15.15 GB` | **`94.44%`** *(85/90; 30/30 pass@3)* | **`87.88%`** *(174/198)* | **`74.29%`** *(130/175)* |
| *ISTA `GSQ-RCO IQ2_S`* *(reported\*)* | `13.39 GB` | `92.33%` | `86.03%` | `68.38%` |

*\*Base `BF16` and all `ISTA GSQ-RCO` scores are cited directly from [ISTA-DASLab's official model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`xhigh`, `128K` max tokens, `top_p=1.0 / top_k=0`, `n=10` AIME25, `n=3` GPQA & LCB v6). Our `FiskQ IQ3_XXS` run evaluated the exact same 175-problem LiveCodeBench `v6` subset (`test6.jsonl`, both public + private tests), `xhigh`, `0` passing samples over `128K` tokens (max passing was `117,486` tok), using Qwen4's official header defaults (`T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`) at `n=3` AIME25 and `n=1` GPQA/LCB v6 (raw summary in [`reasoning_benchmarks_15gb.json`](./reasoning_benchmarks_15gb.json): `AtCoder 75/112 = 66.96%`, `LeetCode 55/63 = 87.30%`). Because single-sample `pass@1` on `n=175` has ~±3% sampling noise and `top_p=0.95/top_k=20` is slightly tighter than `top_p=1.0/top_k=0`, the `74.29%` LiveCodeBench v6 score should be read as full BF16-level coding retention rather than beating unquantized BF16.*

---

## How It Works (Plain-English Summary)

Inspired directly by **ISTA-DASLab's** mixed-precision GGUF work (`GSQ+RCO`), `FiskQ` adapts budget-constrained allocation and direct GGML codebook optimization into three focused stages that run on a single consumer GPU:

1. **Smart Bit Budgeting (KL-Fisher Pareto Allocation):**
   Before quantizing anything, we measure how sensitive the model's final predictions are to each of the 230 trunk tensors (using strictly held-out training data with 0% benchmark overlap). A dynamic-programming solver then allocates exact stock GGML formats (`IQ2_S` through `Q6_K`) across all 40 layers to hit your target VRAM size with minimum predicted KL loss.

   ![40-Layer Precision Allocation Heatmap](./assets/allocation_heatmap.png)

   *Look at what the solver discovers automatically: dense attention/DeltaNet output projections stay in `Q5_K`/`Q6_K`, while routed MoE experts compress down to `IQ2_S` in forgiving early layers and step up to `IQ3_S` in critical deep reasoning layers (19–35).*

2. **Hessian Coordinate Descent (Stage 1):**
   We smooth outlier channels without altering the BF16 math, equalize SwiGLU gate/up/down scales per expert, and quantize layer-by-layer on unconcatenated 512-token public documents (zero cross-document state leaks in DeltaNet layers) using inverse-free error compensation and coordinate descent directly over GGML's actual lookup tables.

3. **Full-Vocab Scale & Norm Recovery (Stage 2):**
   Finally, we fine-tune *only* the existing GGUF block scales, RMSNorm weights, and DeltaNet recurrence parameters against the BF16 teacher's full 248,320-token probability distribution — mixing general web text, math, code, 4,096-token long context, and intact multi-turn reasoning chats so `</think>` closing behavior stays sharp.

> Want the exact equations, CUDA kernels, and the list of **8 tempting optimizations we tested and threw away** (like `Q8_0` PLE, Cholesky GPTQ on IQ grids, and post-hoc shared-expert fitting)? Everything is documented directly in [`code/quantize.py`](./code/quantize.py) and [`code/README.md`](./code/README.md).

---

## Quick Start: Running These Quants

> **Requirements:** Use a recent `llama.cpp` build with `qwen4exp` + `--ple` support ([`ggml-org/llama.cpp#33626`](https://github.com/ggml-org/llama.cpp/pull/33626)+). You will also need the companion PLE n-gram table, which can be exported directly from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via `convert_hf_to_gguf.py --ple-only --outtype bf16` (MTP `blk.40` is intentionally omitted from these trunk GGUFs to keep VRAM tight; if you want speculative decoding, use a standalone drafter or export MTP from `Qwen/Qwen4-35B-A3B`).

### `llama.cpp` (`llama-server`)

```bash
llama-server \
  -m Qwen4-35B-A3B-IQ3_XXS.gguf \
  --ple Qwen4-35B-A3B-ngram-BF16.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \  # optional: for vision input
  -ngl 99 -fa on -c 131072 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8080
```

For faster local inference speeds, serving with [**Strata**](https://github.com/Niko1221/Strata) is recommended.

### Optional: Refusal Removal Without Hurting Quality (GLP Control Vector)

If you want reduced refusals / uncensored behavior, we recommend **keeping these stock base quants intact** and applying a lightweight runtime **GLP control vector** — such as [`msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39`](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39) (`qwen4-perlayer-glp.gguf`) — at inference time instead of using heavily abliterated fine-tunes. In our testing, hard refusal-abliteration fine-tunes noticeably degraded reasoning and coding quality, whereas a runtime GLP control vector preserves far more of the base model's intelligence and can be toggled or scaled at any time without re-quantizing.

### Official Qwen4 Sampling Defaults
- **Thinking mode (`xhigh` / `high` / `low`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`
- **Non-thinking mode (`off`):** `temperature = 0.7`, `top_p = 0.80`, `top_k = 20`, `presence_penalty = 1.5`

---

## Reproducing, Adapting to Other Models & Contributing

```bash
cd code
pip install -r requirements.txt

# Quantize the 15.15 GB IQ3_XXS sweet spot from official BF16 weights on 1 GPU:
python quantize.py --tiers IQ3_XXS --out-dir ./out
```

FiskQ's core stages — KL-Fisher dynamic-programming allocation, CUDA GGML codebook coordinate descent, and end-to-end KL recovery — work across **both MoE and dense architectures**, not just Qwen4. Adapting to another model only requires wiring up that architecture's layer forward pass and GGUF tensor name mapping (see [`code/README.md`](./code/README.md)).

**Contributions & optimizations are very welcome!** If you find a cleaner kernel, a faster calibration pass, a better recovery trick, or add an adapter for another MoE/dense model, PRs and benchmarks are greatly appreciated — any proven improvement will be merged right in, provided it **works with stock inference engines** (standard GGUF, no special engine forks) and **does not massively expand file size or quantization time**.

### Roadmap, Suggestions & Support

- **Multi-Model Adapters:** All 5 production adapters (Qwen4, Muse-Glimmer-1.5, Cascade-3, NemoChonk-95B, MiniCPM5) live in [`models/`](./models/) and enforce the mandatory 12-lever V11+ standard via `code/tests/verify_parity.py`. Suggestions for new models/quants are always welcome — feel free to open an issue or discussion!
- **Provided As-Is:** This code and these quants are released **as-is** under Apache-2.0 with no obligation to maintain, update, or guarantee support for future models or engine changes.
- **Simple Credit Request:** If you use FiskQ to produce your own quants or build on this code in your own repo/model card, please include a simple link back to [`github.com/daboisadasd/fiskq`](https://github.com/daboisadasd/fiskq) or [`huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF) — nothing complicated!

---

## License & Credits

Quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and released alongside full open-source quantization code under the **Apache 2.0 License** ([`LICENSE`](./LICENSE) & [`NOTICE`](./NOTICE)).

Special thanks first and foremost to [**ISTA-DASLab**](https://huggingface.co/ISTA-DASLab) (`GSQ+RCO`), whose research and open-source work made this at-home single-GPU extension possible — and to the Qwen team, `llama.cpp`, `Strata`, **Unsloth**, and **bartowski** for advancing open-weight local LLM quantization.

### Contact
I'm currently open to roles in the AI field — feel free to reach out on Discord (**`x_ref`**) for more info, or to share quant ideas and feedback.
