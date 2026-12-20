# Muse-Glimmer-1.5-30B — FiskQ Stock GGUF Quants & Adapter

> **Pre-Built GGUFs (Hugging Face):** [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF)  
> **Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

4-tier V11+ stock-GGUF release + unquantized `BF16` vision encoder for **Muse-Glimmer-1.5-30B** (52-layer ~29.6B dense hybrid SWA-2048 + Global GQA Transformer with `202k` vocab + ~1.8B ViT-G/14 perception encoder).

![Muse-Glimmer-1.5 FiskQ Pareto Curve](../../assets/glimmer15_pareto_curve.png)

---

## Available Files

| File | Tier | File Size | Family | Recommended Hardware | SHA-256 (prefix) |
|---|---|---:|---|---|---|
| **`Muse-Glimmer-1.5-30B-FiskQ-Q5_K_XL.gguf`** | `Q5_K_XL` | **`20.79 GB`** (`19.37 GiB`) | Pure K-Quant | **Recommended (24 GB+ VRAM / 32+ GB Mac)** — True near-lossless (`0.00720` KL) | `9af506da56ee8140` |
| **`Muse-Glimmer-1.5-30B-FiskQ-Q5_K_M.gguf`** | `Q5_K_M` | **`18.63 GB`** (`17.35 GiB`) | Pure K-Quant | 24 GB VRAM w/ long context & vision (`0.01588` KL) | `037f9b16b7d94085` |
| **`Muse-Glimmer-1.5-30B-FiskQ-Q4_K.gguf`** | `Q4_K` | **`15.70 GB`** (`14.62 GiB`) | Pure K-Quant | **Recommended (16 GB VRAM)** — Verified `96.67%` AIME 2026 | `d74fe832b1e818e2` |
| **`Muse-Glimmer-1.5-30B-FiskQ-IQ4_XS.gguf`** | `IQ4_XS` | **`14.93 GB`** (`13.91 GiB`) | Mixed IQ/K | 16 GB VRAM w/ extra context headroom (`0.06311` KL) | `19bef699e8b7a19d` |
| **`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`** | `BF16` Vision | **`3.85 GB`** (`3.59 GiB`) | Unquantized | Optional multimodal perception encoder | `ffe87b0b7b98b4d6` |

*Sub-4-bit tiers (`IQ3_S` and below) tripped our strict `0.10` KL cliff gate on this dense 30B model and were intentionally withheld.*

---

## Fidelity & Reasoning Benchmarks (vs. Official BF16)

### 1. Exact 4-Domain Full-Vocabulary (202k) KL Divergence & Top-1 Agreement

| Tier | File Size | FineWeb KL↓ (Top-1↑) | WT2 OOD KL↓ (Top-1↑) | Code+Math KL↓ (Top-1↑) | LongCtx KL↓ (Top-1↑) | **4-Dom Mean KL↓** |
|---|---:|---:|---:|---:|---:|---:|
| **`FiskQ-Q5_K_XL`** | **`20.79 GB`** | **`0.00510` (`97.05%`)** | **`0.00728` (`96.33%`)** | **`0.00887` (`97.29%`)** | **`0.00755` (`96.29%`)** | **`0.00720`** |
| **`FiskQ-Q5_K_M`** | **`18.63 GB`** | **`0.01098` (`95.85%`)** | **`0.01536` (`94.47%`)** | **`0.01985` (`96.34%`)** | **`0.01732` (`94.67%`)** | **`0.01588`** |
| **`FiskQ-Q4_K`** | **`15.70 GB`** | `0.04272` (`91.55%`) | `0.05798` (`89.94%`) | `0.06818` (`92.35%`) | `0.06127` (`90.06%`) | **`0.05754`** |
| **`FiskQ-IQ4_XS`** | **`14.93 GB`** | `0.04402` (`90.81%`) | `0.06232` (`89.23%`) | `0.08308` (`92.30%`) | `0.06301` (`89.88%`) | **`0.06311`** |

### 2. AIME 2026 & Stock `llama.cpp` Perplexity (`16 GB VRAM` Tier)

| Model | File Size | AIME 2026 | Stock `llama.cpp` WT2 PPL↓ |
|---|---:|---:|---:|
| **Meta Base `BF16`** *(official reported)* | `~59.2 GB` | `94.7%` | — |
| **FiskQ `Q4_K`** *(ours)* | **`15.70 GB`** | **`96.67%` (`29/30`)** | **`7.2099 ± 0.1170`** |

---

## Adapter Files & Quick Start

- `glimmer15_fiskq.py` — 52-layer dense forward pass, V11+ `tail16` + reasoning-chat teacher caches, exact measured GPU KL-Fisher profiler, MCKP allocator, Stage 1 (offline RMSNorm smoothing + SwiGLU equalization + EB Hessian CD-VP), Stage 2 KL recovery + val-gated discrete flips.
- `colab_glimmer15_sweep.py` / `colab_glimmer15_bench.py` — Direct-to-HF descending sweep (incl. BF16 `mmproj`) and parallel `llama-server` benchmark harness.

```bash
# High quality (24 GB VRAM)
llama-server \
  -m Muse-Glimmer-1.5-30B-FiskQ-Q5_K_XL.gguf \
  -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 --jinja --host 0.0.0.0 --port 8080

# Reproduce via single-GPU sweep:
python colab_glimmer15_sweep.py --hf-repo <your/repo> --tiers Q5_K_XL Q5_K_M Q4_K IQ4_XS --stage2-steps 40 --max-kl 0.10 --stop-on-cliff
```
