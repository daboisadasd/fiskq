# Muse-Glimmer-1.5-30B FiskQ Adapter

Adapter for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (52-layer dense hybrid SWA-2048 + Global GQA Transformer + ViT-G/14 vision encoder).

- **Published Release:** [`0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF`](https://huggingface.co/0xref/Muse-Glimmer-1.5-30B-FiskQ-GGUF)
- `glimmer15_fiskq.py` — Exact 52-layer dense forward pass, F07 FP32 + V11+ `tail16`/reasoning-chat teacher caches, exact measured GPU KL-Fisher profiler, MCKP allocator, Stage 1 (EB shrinkage + offline channel smoothing + CD-VP), Stage 2 KL recovery (with val-gated discrete code flips), and held-out KL evaluation.
- `colab_glimmer15_sweep.py` — Descending Direct-to-HF (or Drive) sweep (`Q5_K_XL` 20.8 GB, `Q5_K_M` 18.6 GB, `Q4_K` 15.70 GB, `IQ4_XS` 14.9 GB, `IQ3_S` 12.6 GB, `IQ3_XXS` 11.2 GB) + BF16 vision `mmproj` (`3.85 GB`) with auto S1/S2 guard and KL cliff gating.
- `colab_glimmer15_bench.py` — Parallel `llama-server` AIME 2026 + GPQA-Diamond benchmark runner.
