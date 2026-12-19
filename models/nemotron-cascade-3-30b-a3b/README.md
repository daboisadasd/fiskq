# Nemotron-Labs-Cascade-3-30B-A3B FiskQ Adapter

Adapter for [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (52-layer hybrid Mamba-2 + ReLU² MoE + NoPE Attention, `hidden_size = 2688`).

Uses FiskQ's shared `code/fiskq/engine/grouped_moe.py` (`torch._grouped_mm`) and `code/fiskq/engine/nvrtc_qk32.py` (exact shared-memory Gauss-Seidel CD-VP for `IQ4_NL`, `MXFP4`, `Q5_0`, `Q8_0`) to produce stock GGUFs without `Q4_K_M` falling back to `Q5_0`.

- `cascade3_fiskq.py` — Exact Mamba-2 + ReLU² MoE + NoPE Attention forward pass, reverse-mode KL-Fisher profiler, MCKP allocator, Stage 1 packer, Stage 2 KL recovery, and 4-domain KL evaluator.
- `colab_cascade3_sweep.py` — End-to-end single-GPU sweep with auto S1/S2 selection and non-blocking Drive uploads.
- `colab_cascade3_bench.py` — 16-stream `llama-server` AIME26 + GPQA-Diamond benchmark runner.
