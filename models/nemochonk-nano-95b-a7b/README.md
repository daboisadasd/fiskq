# NemoChonk-Nano-95B-A7B-Preview FiskQ Adapter

Adapter for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B total / 7B active hybrid 3-stream Wide Residual + Householder Gated Delta-Product + DeepSeek Sparse Attention + 512-expert Latent MoE).

- **Published Release:** [`0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF`](https://huggingface.co/0xref/NemoChonk-Nano-95B-A7B-Preview-FiskQ-GGUF)
- `nemochonk_model.py` / `nemochonk_tokenizer.py` — Exact hybrid Delta-Product + DSA + latent-MoE forward pass and Tekken tokenizer wrapper.
- `nemochonk_teacher.py` / `nemochonk_allocator.py` — 5-domain F07 + V11+ `tail16` teacher caches and 40-block reverse-mode KL-Fisher MCKP allocator (`Q4_K_XL` 48.12 GB down to `IQ2_S` 29.63 GB single-32 GB GPU fit).
- `nemochonk_stage1.py` / `nemochonk_stage2.py` / `nemochonk_eval.py` — Resumable Stage 1 (EB shrinkage + offline channel smoothing + CD-VP), Stage 2 KL recovery (3× `[/THINK]` & `</s>` weighting, Scale Soup EMA, val-gated discrete code flips), and 5-domain + boundary KL evaluation.
- `colab_nemochonk_sweep.py` / `colab_nemochonk_bench.py` — Single-GPU Direct-to-HF (or Drive) descending sweep with KL cliff gating and parallel `llama-server` benchmark harness.
