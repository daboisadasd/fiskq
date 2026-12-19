# Muse-Glimmer-1.5-30B FiskQ Adapter

Adapter for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (52-layer dense hybrid SWA-2048 + Global GQA Transformer).

- `glimmer15_fiskq.py` — Exact 52-layer dense forward pass, F07 FP32 teacher caches, reverse-mode KL-Fisher profiler, MCKP allocator, Stage 1 Hessian CD-VP, Stage 2 KL recovery, and 4-domain KL evaluation.
- `colab_glimmer15_sweep.py` — Descending multi-tier sweep (`Q4_K` 15.70 GB, `IQ4_XS` 14.93 GB, `IQ3_S` 12.60 GB, `IQ3_XXS` 11.20 GB).
- `colab_glimmer15_bench.py` — Parallel `llama-server` AIME + GPQA-Diamond benchmark runner.
