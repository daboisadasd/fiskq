# Qwen4-35B-A3B — FiskQ Stock GGUF Quants & Benchmarks

> **Pre-Built GGUFs (Hugging Face):** [`0xref/Qwen4-35B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Qwen4-35B-A3B-FiskQ-GGUF)  
> **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

4-tier stock-GGUF release for **Qwen4-35B-A3B** (40-layer hybrid Gated DeltaNet + MoE + PLE n-gram table + vision encoder), quantized on a single consumer GPU with 100% public, leak-free data.

---

## Available Tiers

| File | Tier | File Size (On-GPU\*) | On-GPU bpw\* | Recommended Hardware | SHA-256 (prefix) |
|---|---|---:|---:|---|---|
| **`Qwen4-35B-A3B-IQ4_XS.gguf`** | `IQ4_XS` | `18.80 GB` (`17.78 GB`) | `4.12` | 24 GB VRAM (RTX 3090 / 4090 / 5090 / Mac 32+ GB) | `4c08a5fa82c3` |
| **`Qwen4-35B-A3B-IQ3_S.gguf`** | `IQ3_S` | `16.60 GB` (`15.58 GB`) | `3.61` | 20–24 GB VRAM (or 16 GB VRAM w/ light offload) | `00c47043d885` |
| **`Qwen4-35B-A3B-IQ3_XXS.gguf`** *(Sweet Spot)* | `IQ3_XXS` | `15.15 GB` (`14.13 GB`) | `3.27` | **16 GB VRAM** (RTX 5070 Ti / 5080 / 4080 / 4070 Ti Super) | `66a7e570b6e7` |
| **`Qwen4-35B-A3B-IQ2_S.gguf`** | `IQ2_S` | `13.40 GB` (`12.38 GB`) | `2.87` | **16 GB VRAM w/ huge KV room** or 12 GB + light offload | `d5332f99aabd` |
| **`mmproj-Qwen4-35B-A3B-BF16.gguf`** *(Optional Vision)* | `BF16` | `0.90 GB` | — | Standalone vision projector (add `--mmproj`) | `bce9e4c9afdb` |

*\*On-GPU size and bpw exclude the `1.02 GB` BF16 `token_embd` table (kept in system RAM by `llama.cpp`) over the `34.53B` trunk weights, matching ISTA-DASLab's convention. Full checksums are in [`SHA256SUMS.txt`](../../SHA256SUMS.txt) and recipes in [`allocations/`](../../allocations/).*

---

## Visual Overview: Size vs. Quality Across Public Stock GGUFs

![Pareto Curve — Quality vs Size](../../assets/pareto_curve.png)

Every point above was evaluated on identical hardware and held-out splits with an identical `BF16` PLE table, identical FP32 MoE routing, and exact full-vocabulary (`248,320` tokens) KL divergence `D_KL(P_BF16 || Q_quant)`.

---

## Full 6-Domain Benchmark Table (All 4 Tiers + Public Baselines)

| Model | 40-Layer Trunk (File Size) | FineWeb KL↓ | WT2 OOD KL↓ | Math KL↓ | Code KL↓ | Chat KL↓ | LongCtx 4K KL↓ | **6-Dom Mean KL↓** | **Mean Top-1↑** | `llama.cpp` WT2 PPL (100c)\* |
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

![~15 GB 6-Domain Breakdown](../../assets/domain_breakdown_15gb.png)

### Top-1 Token Agreement Across All 4 `FiskQ` Tiers

| Tier | Size | FineWeb | WT2 OOD | Math | Code | Chat | LongCtx 4K | **Mean Top-1** | `</think>` Close KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`IQ4_XS`** | `18.80 GB` | `90.95%` | `87.22%` | `93.33%` | `95.69%` | `96.19%` | `92.48%` | **`92.64%`** | `0.0065` |
| **`IQ3_S`** | `16.60 GB` | `88.93%` | `86.10%` | `92.26%` | `94.65%` | `95.50%` | `91.52%` | **`91.49%`** | `0.0089` |
| **`IQ3_XXS`** | `15.15 GB` | `87.71%` | `83.61%` | `90.59%` | `94.32%` | `94.71%` | `90.08%` | **`90.17%`** | `0.0177` |
| **`IQ2_S`** | `13.40 GB` | `85.10%` | `80.31%` | `89.20%` | `93.03%` | `93.49%` | `88.27%` | **`88.23%`** | `0.0537` |

Raw machine-readable numbers for all 8 models are in [`benchmarks.json`](../../benchmarks.json).

---

## ~15 GB Reasoning & Coding Benchmarks

![~15 GB Reasoning & Coding Benchmarks](../../assets/reasoning_benchmarks_15gb.png)

| Model | File Size | AIME 2025 | GPQA-Diamond | LiveCodeBench v6 (175 probs) |
|---|---:|---:|---:|---:|
| **Base `BF16`** *(official ref\*)* | `69.06 GB` *(GPU)* | `95.33%` | `88.72%` | `70.86%` |
| *ISTA `GSQ-RCO Q4_K_S`* *(reported\*)* | `20.44 GB` | `95.67%` | `87.54%` | `71.81%` |
| *ISTA `GSQ-RCO Q3_K`* *(reported\*)* | `16.61 GB` | `94.33%` | `87.37%` | `71.62%` |
| *ISTA `GSQ-RCO IQ3_S`* *(reported\*)* | `16.61 GB` | `94.33%` | `86.20%` | `72.19%` |
| *ISTA `GSQ-RCO IQ3_XXS`* *(reported\*)* | `15.05 GB` | `95.00%` | `87.54%` | `71.24%` |
| **FiskQ `IQ3_XXS`** *(ours)* | `15.15 GB` | **`94.44%`** *(85/90; 30/30 pass@3)* | **`87.88%`** *(174/198)* | **`74.29%`** *(130/175)* |
| *ISTA `GSQ-RCO IQ2_S`* *(reported\*)* | `13.39 GB` | `92.33%` | `86.03%` | `68.38%` |

*\*Full protocol and per-platform breakdowns (`AtCoder 75/112`, `LeetCode 55/63`) are in [`reasoning_benchmarks_15gb.json`](../../reasoning_benchmarks_15gb.json).*

![40-Layer Precision Allocation Heatmap](../../assets/allocation_heatmap.png)

---

## Quick Start & Reproduction

```bash
# Serve with llama.cpp (requires qwen4exp + --ple support; Strata also recommended!)
llama-server \
  -m Qwen4-35B-A3B-IQ3_XXS.gguf \
  --ple Qwen4-35B-A3B-ngram-BF16.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  -ngl 99 -fa on -c 131072 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8080

# Reproduce from official BF16 weights on 1 GPU:
cd ../../code && python quantize.py --tiers IQ3_XXS --out-dir ./out
```
