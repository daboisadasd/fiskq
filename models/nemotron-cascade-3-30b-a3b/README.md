# Nemotron-Labs-Cascade-3-30B-A3B FiskQ Adapter

Adapter for [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (52-layer hybrid Mamba-2 + ReLU² MoE + NoPE Attention, `hidden_size = 2688`).

Uses FiskQ's shared `code/fiskq/engine/grouped_moe.py` (`torch._grouped_mm`), `code/fiskq/engine/nvrtc_qk32.py` (exact shared-memory Gauss-Seidel CD-VP for `IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`), and `code/fiskq/v11_upgrades.py` to produce stock GGUFs without `Q4_K_M` falling back to `Q5_0`.

- **Published Release:** [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF)
- `cascade3_fiskq.py` — Exact Mamba-2 + ReLU² MoE + NoPE Attention forward pass, reverse-mode KL-Fisher profiler, MCKP allocator (`Q5_0_XL`..`MXFP4_M`), Stage 1 packer (EB shrinkage + offline channel smoothing), Mamba-2-safe Stage 2 KL recovery (with `tail16`, reasoning chat protection, and val-gated `QK=32` code flips), and held-out KL evaluator.
- `colab_cascade3_sweep.py` — Descending Direct-to-HF (or Drive) sweep with auto S1/S2 selection and KL cliff gating.
- `colab_cascade3_bench.py` — 16-stream `llama-server` AIME 2026 + GPQA-Diamond benchmark runner.
