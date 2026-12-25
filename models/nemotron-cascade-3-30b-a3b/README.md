# Nemotron-Labs-Cascade-3-30B-A3B — FiskQ Stock GGUF Quants & Adapter

> **Pre-Built GGUFs (Hugging Face):** [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF)  
> **Base Model:** [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (OpenMDW-1.1)  
> **Back to Repo Home:** [`../../README.md`](../../README.md)

3-tier V11+ native **`QK=32`** stock-GGUF release for **Nemotron-Labs-Cascade-3-30B-A3B** (31.6B total / ~3B active hybrid 23 Mamba-2 + 23 MoE + 6 NoPE Attention). Because Cascade-3's hidden dimensions (`2688`, `1856`, `3712`) are divisible by `32` (`QK=32`) rather than `256` (`QK_K=256`), naive `llama-quantize Q4_K_M` falls back to uniform `Q5_0` — FiskQ instead solves a global KL-Fisher knapsack across `Q8_0`, `Q5_0`, and `IQ4_NL` with custom NVRTC Gauss-Seidel `QK=32` Hessian CD-VP (`nvrtc_qk32.py`) and `13.38M` per-row MoE expert Stage 2 recovery.

![Cascade-3 FiskQ Pareto Curve](../../assets/cascade3_pareto_curve.png)

---

## Available Tiers (All 3 V11+ Tiers Live & Verified)

| File | Tier | File Size | Avg bpw | Recommendation | SHA-256 (prefix) |
|---|---|---:|---:|---|---|
| **`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0_XL.gguf`** | `Q5_0_XL` *(S2)* | **`24.41 GB`** (`22.73 GiB`) | `6.18` | **Recommended (Max Fidelity)** — 32 GB+ VRAM / Mac 36+ GB (`0.01994` KL!) | `895ed12e92edf150` |
| **`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0.gguf`** | `Q5_0` | **`21.82 GB`** (`20.32 GiB`) | `5.53` | **Recommended (Best 24 GB GPU)** — RTX 3090 / 4090 / 5090 (`0.02401` KL) | `e488e44ebb722acd` |
| **`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-IQ4_NL.gguf`** | `IQ4_NL` | **`18.53 GB`** (`17.25 GiB`) | `4.69` | **Fast 16–24 GB Option** — 24 GB full-GPU or 16 GB w/ 4-layer MoE `-ot` (`0.04024` KL) | `f0281a3684dcbb74` |

---

## Exact 5-Domain Full-Vocabulary (131k) KL Divergence vs. BF16

| Tier | File Size | Comp. | FineWeb KL↓ (Top-1↑) | WT2 OOD KL↓ (Top-1↑) | **Code+Math KL↓ (Top-1↑)** | **LongCtx 4K KL↓ (Top-1↑)** | **Reasoning Chat KL↓ (Top-1↑)** | **4-Dom KL↓** *(5-Dom)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FiskQ-Q5_0_XL`** *(S2)* | **`24.41 GB`** | `2.59×` | `0.02306` (`93.21%`) | `0.02776` (`91.96%`) | **`0.01400` (`96.40%`)** | **`0.01494` (`93.85%`)** | **`0.00396` (`97.86%`)** | **`0.01994`** *(`0.01675`)* |
| **`FiskQ-Q5_0`** *(S1)* | **`21.82 GB`** | `2.90×` | `0.02785` (`92.69%`) | `0.03519` (`90.94%`) | **`0.01439` (`96.33%`)** | **`0.01861` (`93.50%`)** | **`0.00541` (`97.43%`)** | **`0.02401`** *(`0.02029`)* |
| **`FiskQ-IQ4_NL`** *(S1)* | **`18.53 GB`** | `3.41×` | `0.05026` (`90.52%`) | `0.05832` (`88.06%`) | **`0.02188` (`95.58%`)** | **`0.03049` (`91.90%`)** | **`0.00931` (`96.60%`)** | **`0.04024`** *(`0.03405`)* |

---

## Verified Official AIME 2026 & 16 GB VRAM Throughput (`IQ4_NL`)

Evaluated in stock CUDA 13 `llama-server` with exact NVIDIA official sampling settings (`temperature=1.0`, `top_p=0.95`, `top_k=0`, `min_p=0.0`, `--jinja`, `enable_thinking=true`, **131,072 context/slot**, `max_tokens=126,976`):

- **AIME 2026 `avg@4`:** **`106 / 120 = 88.33%`** (`s0=25/30`, `s1=27/30`, `s2=28/30 [93.33%]`, `s3=26/30`) vs. NVIDIA Official BF16 **`93.8%`**
- **AIME 2026 `maj@4`:** **`28 / 30 = 93.33%`** (within 0.5 pts of BF16 `93.8%`!)
- **Mean completion length:** `22,426.6` tokens | **Truncations:** **`0 / 120`**
- **RTX 5070 Ti 16 GB speed (`-ot` 4-layer selective MoE CPU offload):** **`115.93 tok/s`** decode / **`1,664.9 tok/s`** prefill (**6.74× faster** than naive `-ngl 99` WDDM spill at `17.19 tok/s`).

---

## Adapter Files & Quick Start

- `cascade3_fiskq.py` — Exact 52-layer Mamba-2 + NoPE Attention + ReLU² MoE forward pass, V11+ `tail16` + reasoning-chat + tool/multilingual teacher caches, reverse-mode KL-Fisher profiler, MCKP allocator, Stage 1 (channel smoothing + ReLU² equalization + EB Hessian CD-VP), and Stage 2 recovery (`13.38M` per-row MoE expert scales + frozen Mamba-2 `ssm_norm`/`dt_bias`/`ssm_d` + top-6 hot MoE discrete flips).
- `qk32_engine.py` — Native `QK=32` quantizer wrapper (`MXFP4`, `IQ4_NL`, `Q5_0`, `Q8_0`) backed by [`code/fiskq/engine/nvrtc_qk32.py`](../../code/fiskq/engine/nvrtc_qk32.py).
- `colab_cascade3_sweep.py` / `colab_cascade3_bench.py` — Single-GPU Direct-to-HF sweep and parallel `llama-server` AIME 2026 / GPQA harness.

```bash
# 24 GB+ GPU (full VRAM):
llama-server \
  -m Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0.gguf \
  -ngl 99 -fa on -c 131072 \
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 \
  --jinja --host 0.0.0.0 --port 8080

# 16 GB GPU (115.9 tok/s decode — keeps 100% Mamba-2 + Attention + 19/23 MoE on GPU):
llama-server \
  -m Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-IQ4_NL.gguf \
  -ngl 99 -ot "blk\.(45|47|49|51)\.ffn_(up|down)_exps\.weight=CPU" \
  -fa on -c 131072 --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 \
  --jinja --host 0.0.0.0 --port 8080

# Reproduce via single-GPU sweep (bottom-up hardest tier first):
python colab_cascade3_sweep.py --hf-repo <your/repo> --tiers IQ4_NL Q5_0 Q5_0_XL --steps 45 --max-kl 0.12
```
