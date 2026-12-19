# MiniCPM5-15B-A2.5B FiskQ Adapter

Adapter for [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (15B total / 2.5B active sparse SwiGLU MoE, 160 experts, top-16).

- **Published Release:** [`0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF`](https://huggingface.co/0xref/MiniCPM5-15B-A2.5B-FiskQ-GGUF)
- `minicpm5_fiskq.py` — Teacher cache builder, reverse-mode KL-Fisher profiler, MCKP allocator (`Q4_K`, `IQ4_XS`), Stage 1 Hessian CD-VP quantizer, and 4-domain KL evaluator.
- `minicpm5_stage2.py` — End-to-end KL scale recovery.
- `bench_minicpm5_aime25.py` — `llama-server` AIME 2025 benchmark harness (`FiskQ-Q4_K` at `9.12 GB` achieves `0.02218` Mean KL and `29/30 = 96.67%` AIME25 vs `97.3%` BF16).
