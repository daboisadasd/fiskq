# NemoChonk-Nano-95B-A7B-Preview — FiskQ Stock GGUF Quants & Adapter

> **Pre-Built GGUFs (Hugging Face):** [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF)  
> **Base Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Ecosystem Open-Weight License)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

5-tier stock-GGUF release for **NemoChonk-Nano-95B-A7B-Preview** (95.2B total / 6.7B active hybrid 3-stream Wide Residual + Householder Gated Delta-Product + DeepSeek Sparse Attention + 512-expert Latent MoE), sitting strictly below Unsloth Dynamic 3.1 across all 5 sizes — from near-lossless 48 GB fits down to a **29.63 GB single-32 GB RTX 5090 fit (`IQ2_S`)**.

![NemoChonk FiskQ Pareto Curve](../../assets/nemochonk_pareto_curve.png)

---

## Available Tiers

| File | Tier | File Size | Avg bpw | Recommended Hardware |
|---|---|---:|---:|---|
| **`NemoChonk-Nano-95B-A7B-FiskQ-Q4_K_XL.gguf`** | `Q4_K_XL` | **`48.11 GB`** (`44.80 GiB`) | `4.04` | **Recommended** — Near-lossless (`0.01333` KL, 48–64 GB GPU / Mac) |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ4_XS.gguf`** | `IQ4_XS` | **`45.63 GB`** (`42.50 GiB`) | `3.83` | High quality with extra KV cache headroom on 48 GB GPUs (`0.02759` KL) |
| **`NemoChonk-Nano-95B-A7B-FiskQ-Q3_K.gguf`** | `Q3_K` | **`39.05 GB`** (`36.37 GiB`) | `3.28` | Fast pure K-quant sweet spot (`0.05002` KL, `9.97` WT2 PPL; Apple Silicon / 48 GB) |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ3_XXS.gguf`** | `IQ3_XXS` | **`34.61 GB`** (`32.23 GiB`) | `2.91` | Compact 3-bit MoE (`0.07456` KL, `10.38` WT2 PPL) |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ2_S.gguf`** | `IQ2_S` | **`29.63 GB`** (`27.59 GiB`) | `2.49` | **Fits single 32 GB RTX 5090 / 36 GB Mac** (`0.12081` KL, `10.97` WT2 PPL) |

---

## Exact 5-Domain Blind KL Divergence vs. Native MXFP4

| Tier | File Size | FineWeb KL↓ (Top-1↑) | WT2 OOD KL↓ (Top-1↑) | WT2 PPL↓ | Code+Math KL↓ (Top-1↑) | LongCtx 4K KL↓ (Top-1↑) | **Reasoning Chat KL↓ (Top-1↑)** | `[/THINK]` / `</s>` KL↓ | **5-Dom Mean KL↓** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FiskQ-Q4_K_XL`** | **`48.11 GB`** | **`0.01635` (`95.13%`)** | **`0.01638` (`93.93%`)** | — | **`0.01048` (`97.02%`)** | **`0.01170` (`95.09%`)** | **`0.01176` (`96.60%`)** | `0.03223` / `0.00660` | **`0.01333`** |
| **`FiskQ-IQ4_XS`** | **`45.63 GB`** | `0.03473` (`92.14%`) | `0.03585` (`91.28%`) | — | `0.02606` (`95.15%`) | `0.02514` (`92.92%`) | `0.01619` (`95.80%`) | `0.06376` / `0.00299` | **`0.02759`** |
| **`FiskQ-Q3_K`** | **`39.05 GB`** | `0.06339` (`90.00%`) | `0.06494` (`88.33%`) | **`9.97`** | `0.05257` (`93.74%`) | `0.04735` (`90.74%`) | `0.02186` (`95.10%`) | `0.05214` / `0.00125` | **`0.05002`** |
| **`FiskQ-IQ3_XXS`** | **`34.61 GB`** | `0.08978` (`87.82%`) | `0.10052` (`86.58%`) | `10.38` | `0.07689` (`91.93%`) | `0.07037` (`88.66%`) | `0.03524` (`93.75%`) | `0.06873` / `0.00376` | **`0.07456`** |
| **`FiskQ-IQ2_S`** | **`29.63 GB`** | `0.14644` (`84.46%`) | `0.15850` (`82.84%`) | `10.97` | `0.13116` (`89.84%`) | `0.11023` (`85.84%`) | `0.05772` (`91.90%`) | `0.09074` / `0.00538` | **`0.12081`** |

---

## Adapter Files & Quick Start

- `nemochonk_model.py` / `nemochonk_tokenizer.py` — Exact 3-stream Wide-Residual + Householder Delta-Product + DSA + 512-expert Latent MoE forward pass and Tekken tokenizer wrapper.
- `nemochonk_teacher.py` / `nemochonk_allocator.py` — 5-domain F07 + `tail16` teacher caches and 40-block reverse-mode KL-Fisher MCKP allocator (with native lossless `MXFP4` passthrough + bundled precomputed sensitivity table in `allocs/`).
- `nemochonk_stage1.py` / `nemochonk_stage2.py` / `nemochonk_eval.py` — Resumable Stage 1 (EB shrinkage + offline channel smoothing + CD-VP + V15 Diophantine `d`-refit), strict 3-way hygiene Stage 2 KL recovery, and 5-domain evaluator.
- `colab_nemochonk_sweep.py` — Single-GPU Direct-to-HF bottom-up sweep with auto `/dev/shm` RAM-disk acceleration.

```bash
# Single 32 GB RTX 5090 / 36 GB Mac fit
llama-server \
  -m NemoChonk-Nano-95B-A7B-FiskQ-IQ2_S.gguf \
  -ngl 99 -fa on -c 32768 --jinja --host 0.0.0.0 --port 8080

# Reproduce via single-GPU sweep:
python colab_nemochonk_sweep.py --hf-repo <your/repo> --tiers IQ2_S IQ3_XXS Q3_K IQ4_XS Q4_K_XL --steps 30 --max-kl 0.14 --stop-on-cliff
```
