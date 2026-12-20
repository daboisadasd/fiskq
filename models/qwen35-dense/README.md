# FiskQ for Qwen3.5 Dense + Vision (`qwen35`) — Dust-9B & Qwen3.5 Family

Generic, consumer-GPU-friendly FiskQ pipeline for **any `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` (`qwen35`) dense model** — including:
- [`Sandflow/dust-research-v1-9b`](https://huggingface.co/Sandflow/dust-research-v1-9b) (9B + BF16 vision `mmproj`)
- [`Sandflow/dust-research-v1-4b`](https://huggingface.co/Sandflow/dust-research-v1-4b)
- `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-27B`, and fine-tunes

## Hardware Requirements
- **9B models (`dust-research-v1-9b`, `Qwen3.5-9B`):** Runs cleanly on a **single 12–24 GB consumer GPU** (e.g. RTX 3080 Ti / 3090 / 4090 / 5090) or any Colab GPU.
  - Teacher caches & reverse-mode KL-Fisher: `< 4 GB` VRAM (streams 1 layer at a time).
  - Stage 1 Hessian CD-VP + GPTAQ + Channel Smoothing + SwiGLU Equalization: `< 4 GB` VRAM.
  - Stage 2 End-to-End KL Recovery: auto-adapts GPU-resident byte budget & micro-batch size to available VRAM (`12 GB` -> `micro_bs=1 x 16`, `16–24 GB` -> `2 x 8`, `32+ GB` -> `4 x 4`).

## Quick Start (Local GPU or Colab)

```bash
python -u -B models/qwen35-dense/run_qwen35_sweep.py \
    --base-model Sandflow/dust-research-v1-9b \
    --hf-repo 0xref/dust-research-v1-9b-FiskQ-GGUF \
    --tiers Q6_K_XL Q5_K_XL Q5_K_M Q4_K_XL NVFP4 IQ4_XS IQ3_S IQ3_XXS \
    --steps 40 --max-kl 0.12 --stop-on-cliff
```

> **Native Blackwell `NVFP4` Tier:** `NVFP4` stores every heavy transformer GEMM (`ffn_gate/up/down`, `attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`) in stock `llama.cpp` `GGML_TYPE_NVFP4` (`4.50 bpw`, `block_nvfp4`) with companion FP32 `.scale` tensors (preventing `UE4M3` subnormal underflow), optimized with full-Hessian FiskQ CD-VP + GPTAQ + Channel Smoothing + SwiGLU Equalization + Stage 2 `UE4M3` scale recovery & discrete `E2M1` nibble flips — while keeping tiny `attn_k/v` in `Q8_0` and `token_embd`/`output` in `Q6_K`. Executes natively on Blackwell FP4 Tensor Cores (`sm_120` `mmq.cu` / `mmvq.cu`) in stock `llama.cpp`!

What this does end-to-end:
1. Downloads `Sandflow/dust-research-v1-9b` and converts both the BF16 text trunk (`17.92 GB`) and lossless BF16 vision projector (`mmproj`, `0.92 GB`) via stock `llama.cpp/convert_hf_to_gguf.py`.
2. Uploads `mmproj-dust-research-v1-9b-FiskQ-BF16.gguf` directly to HF.
3. Runs an exact `llama.cpp` parity check (including Gated DeltaNet tiled V-head layout and partial NeoX MRoPE).
4. Builds leak-free V11+ F07 FP32 teacher caches (16-bucket tail KL, 5 held-out domains incl. 4K LongCtx + Chat boundary tracking, diverse Tool-Calling/Multilingual calibration).
5. Profiles exact 32-layer reverse-mode KL-Fisher + measured GGML format `dKL`, solves MCKP, and sweeps all tiers with Stage 1 + Stage 2 (frozen `ssm_norm` for 4K stability + Scale Soup EMA + sub-block `(sc, m)` refinement + val-gated discrete flips) -> Direct HF upload.
