# MiniCPM5-15B-A2.5B — FiskQ Stock GGUF Quants & Adapter

> **Pre-Built GGUFs (Hugging Face):** [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF)  
> **Base Model:** [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

High-fidelity `Q4_K` stock-GGUF release for **MiniCPM5-15B-A2.5B** (15B total / 2.5B active sparse MoE). Sub-4-bit tiers showed noticeable math drop-off on this ultra-dense 2.5B-active reasoning model and were intentionally omitted in favor of the near-lossless `9.12 GB` `Q4_K` tier.

---

## Available Tier & Verified Benchmarks (vs. Official BF16)

| Model | File Size | Avg bpw | Compression | 4-Dom Mean KL↓ | Code+Math KL↓ (Top-1↑) | **AIME 2025** | Speed (RTX 3080 Ti 12 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **OpenBMB Base `BF16`** *(official reported)* | `30.03 GB` | `16.0` | `1.00×` | `0.00000` | `0.00000` (`100%`) | `97.3%` | — |
| **`FiskQ-Q4_K`** *(ours, SHA `94c913b20279`)* | **`9.12 GB`** | `~4.86` | **`3.29×`** | **`0.02218`** | **`0.02809` (`94.67%`)** | **`96.67%` (`29/30`)** | **`177.3 tok/s`** |

### Exact 4-Domain Full-Vocabulary KL Divergence

| Model | FineWeb KL↓ (Top-1↑) | WT2 OOD KL↓ (Top-1↑) | Code+Math KL↓ (Top-1↑) | LongCtx KL↓ (Top-1↑) | **4-Dom Mean KL↓** |
|---|---:|---:|---:|---:|---:|
| **FiskQ `Q4_K`** (`9.12 GB`) | `0.02103` (`92.93%`) | `0.02350` (`92.31%`) | **`0.02809` (`94.67%`)** | **`0.01609` (`93.30%`)** | **`0.02218`** |

---

## Adapter Files & Quick Start

- `minicpm5_fiskq.py` / `minicpm5_stage2.py` — Exact MiniCPM5 MoE forward pass, F07 teacher caches, KL-Fisher profiler & MCKP allocator, Stage 1 Hessian CD-VP + GPTAQ, and Stage 2 KL recovery.
- `bench_minicpm5_aime25.py` — Stock `llama-server` AIME 2025 evaluator (`0` truncations at `131K` context).

```bash
llama-server \
  -m MiniCPM5-15B-A2.5B-FiskQ-Q4_K.gguf \
  -ngl 99 -fa on -c 131072 -ctk q8_0 -ctv q8_0 \
  --temp 1.0 --top-p 0.95 --min-p 0.0 \
  --jinja --host 0.0.0.0 --port 8080
```
