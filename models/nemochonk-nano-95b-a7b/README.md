# NemoChonk-Nano-95B-A7B-Preview FiskQ Adapter

Adapter for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B total / 7B active hybrid DeltaNet + 512-expert MoE).

- `nemochonk_model.py` / `nemochonk_tokenizer.py` — Exact hybrid DeltaNet + latent-MoE forward pass and Tekken tokenizer wrapper.
- `nemochonk_teacher.py` / `nemochonk_allocator.py` — 5-domain F07 teacher caches and 40-block reverse-mode KL-Fisher MCKP allocator.
- `nemochonk_stage1.py` / `nemochonk_stage2.py` / `nemochonk_eval.py` — Resumable Stage 1 Hessian CD-VP packer, Stage 2 KL recovery with Scale Soup EMA, and 5-domain + `</think>` closure KL evaluation.
- `colab_nemochonk_sweep.py` / `colab_nemochonk_bench.py` — Single-GPU multi-tier Colab sweep and parallel `llama-server` benchmark harness.
