# NemoChonk-Nano-95B-A7B-Preview — FiskQ Stock GGUF Quants & Adapter

> **Pre-Built GGUFs (Hugging Face):** [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF)  
> **Base Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Ecosystem Open-Weight License)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

6-tier stock-GGUF release for **NemoChonk-Nano-95B-A7B-Preview** (95.2B total / 6.7B active hybrid 3-stream Wide Residual + Householder Gated Delta-Product + DeepSeek Sparse Attention + 512-expert Latent MoE), spanning near-lossless 48 GB fits all the way down to a **29.63 GB single-32 GB RTX 5090 fit (`IQ2_S`)** with zero think-looping (`91.72%` Reasoning Chat Top-1, `0.00565` `</s>` KL).

![NemoChonk FiskQ Pareto Curve](../../assets/nemochonk_pareto_curve.png)

---

## Available Tiers

| File | Tier | File Size | Avg bpw | Family | Recommended Hardware |
|---|---|---:|---:|---|---|
| **`NemoChonk-Nano-95B-A7B-FiskQ-Q4_K_XL.gguf`** | `Q4_K_XL` | **`48.12 GB`** (`44.81 GiB`) | `4.04` | Pure K / Native MXFP4\* | **Recommended** — Near-lossless (48–64 GB GPU / Mac) |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ4_XS.gguf`** | `IQ4_XS` | **`45.63 GB`** (`42.50 GiB`) | `3.83` | Mixed IQ/K/MXFP4\* | Near-lossless quality, 2.5 GB smaller than `Q4_K_XL` |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ3_S.gguf`** | `IQ3_S` | **`39.61 GB`** (`36.89 GiB`) | `3.33` | Mixed IQ/K | Sweet-spot 48 GB VRAM w/ huge KV cache / 64 GB Mac |
| **`NemoChonk-Nano-95B-A7B-FiskQ-Q3_K.gguf`** | `Q3_K` | **`39.05 GB`** (`36.37 GiB`) | `3.28` | Pure K-Quant | Fast CPU / Metal pure K-quant at ~39 GB |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ3_XXS.gguf`** | `IQ3_XXS` | **`34.61 GB`** (`32.23 GiB`) | `2.91` | Mixed IQ/K | Compact 36–48 GB fit |
| **`NemoChonk-Nano-95B-A7B-FiskQ-IQ2_S.gguf`** | `IQ2_S` | **`29.63 GB`** (`27.59 GiB`) | `2.49` | Mixed IQ/K | **Fits single 32 GB RTX 5090 / 36 GB Mac** |

*\*Note: Always compare quants by **file size (GB / bpw)** rather than label — e.g. `FiskQ-IQ3_S` (`39.61 GB`, `3.33 bpw`) sits in the same 38–41 GB footprint as dynamic `2-bit XL` / `IQ3` quants. The latest allocator in this repo also supports lossless native **`MXFP4` passthrough** (`dKL = 0.0`) for hot experts on `>= 35 GB` tiers.*

---

## Exact 5-Domain Full-Vocabulary (262k) KL Divergence vs. Native MXFP4

| Tier | File Size | FineWeb KL↓ (Top-1↑) | WT2 OOD KL↓ (Top-1↑) | Code+Math KL↓ (Top-1↑) | LongCtx 4K KL↓ (Top-1↑) | **Reasoning Chat KL↓ (Top-1↑)** | `[/THINK]` / `</s>` KL↓ | **5-Dom Mean KL↓** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FiskQ-Q4_K_XL`** *(S2)* | **`48.12 GB`** | `0.03293` (`92.60%`) | `0.03096` (`91.58%`) | `0.02529` (`95.13%`) | `0.02272` (`93.09%`) | **`0.01545` (`96.07%`)** | `0.04729` / `0.00487` | **`0.02547`** |
| **`FiskQ-IQ4_XS`** *(S2)* | **`45.63 GB`** | `0.03473` (`92.14%`) | `0.03585` (`91.28%`) | `0.02606` (`95.15%`) | `0.02514` (`92.92%`) | **`0.01619` (`95.80%`)** | `0.06376` / `0.00299` | **`0.02759`** |
| **`FiskQ-IQ3_S`** *(S2)* | **`39.61 GB`** | `0.05599` (`90.55%`) | `0.06188` (`89.37%`) | `0.04030` (`94.12%`) | `0.04413` (`90.80%`) | **`0.02219` (`94.91%`)** | `0.05702` / `0.00646` | **`0.04490`** |
| `FiskQ-Q3_K` *(S2)* | `39.05 GB` | `0.06719` (`89.67%`) | `0.07232` (`88.26%`) | `0.05351` (`93.53%`) | `0.05144` (`89.99%`) | `0.02502` (`94.90%`) | `0.04718` / `0.00414` | `0.05389` |
| `FiskQ-IQ3_XXS` *(S2)* | `34.61 GB` | `0.08781` (`87.88%`) | `0.09570` (`86.19%`) | `0.06943` (`92.91%`) | `0.06951` (`88.53%`) | `0.03490` (`93.79%`) | `0.07137` / `0.00847` | `0.07147` |
| `FiskQ-IQ2_S` *(S2)* | `29.63 GB` | `0.14656` (`84.25%`) | `0.15942` (`82.69%`) | `0.11910` (`90.22%`) | `0.11477` (`85.60%`) | `0.06109` (`91.72%`) | `0.13360` / `0.00565` | `0.12019` |

---

## Adapter Files & Quick Start

- `nemochonk_model.py` / `nemochonk_tokenizer.py` — Exact 3-stream Wide-Residual + Householder Delta-Product + DSA + 512-expert Latent MoE forward pass and Tekken tokenizer wrapper.
- `nemochonk_teacher.py` / `nemochonk_allocator.py` — 5-domain F07 + V11+ `tail16` teacher caches and 40-block reverse-mode KL-Fisher MCKP allocator (with native lossless `MXFP4` passthrough + bundled precomputed sensitivity table in `allocs/`).
- `nemochonk_stage1.py` / `nemochonk_stage2.py` / `nemochonk_eval.py` — Resumable Stage 1 (EB shrinkage + offline channel smoothing + CD-VP), Stage 2 KL recovery (`3×` `[/THINK]` & `</s>` weighting, Scale Soup EMA, val-gated discrete flips), and 5-domain evaluator.
- `colab_nemochonk_sweep.py` / `colab_nemochonk_bench.py` — Single-GPU Direct-to-HF descending sweep with KL cliff gating.

```bash
# Single 32 GB RTX 5090 / 36 GB Mac fit
llama-server \
  -m NemoChonk-Nano-95B-A7B-FiskQ-IQ2_S.gguf \
  -ngl 99 -fa on -c 32768 --jinja --host 0.0.0.0 --port 8080

# Reproduce via single-GPU sweep:
python colab_nemochonk_sweep.py --hf-repo <your/repo> --tiers Q4_K_XL IQ4_XS IQ3_S Q3_K IQ3_XXS IQ2_S --steps 30 --max-kl 0.14 --stop-on-cliff
```
