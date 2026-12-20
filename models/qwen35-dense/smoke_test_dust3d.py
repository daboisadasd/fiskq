"""
Real-world Dust-9B (`Sandflow/dust-research-v1-9b`) Text-to-3D (`sand3d`) Smoke Test.

Generates actual `sand3d` Python programs using Sandflow's exact official prompt format,
verifies `ast.parse()` Python syntax validity, and compares quantized GGUFs (including
stock `GGML_TYPE_NVFP4`) directly against the BF16 teacher on-distribution!
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parents[1] / "code" if len(BASE_DIR.parents) >= 2 else BASE_DIR
for p in (str(BASE_DIR), str(CODE_DIR), str(CODE_DIR / "fiskq" / "engine")):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

HEADER = json.dumps(
    {"task": "generate", "lang": "sand3d", "version": "1.x.x", "form": "parts", "joints": False},
    separators=(",", ":"),
)

DEFAULT_PROMPTS = [
    "A wooden dining chair.\n\nFour straight tapered legs support a flat rectangular seat and a slatted backrest.",
    "A modern desk lamp.\n\nA round weighted base connects via an angled slender arm to a conical metal lampshade.",
]


def format_dust_prompt(text: str) -> str:
    user = HEADER + "\n\n" + text.strip()
    return (
        "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@torch.no_grad()
def greedy_generate(gguf_path: Path, hf_dir: Path, prompt_text: str, max_new_tokens: int = 384) -> tuple[str, list[int]]:
    import qwen35_fiskq as q35
    import sm120_gguf_qwen4_formats as q4f

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = q35.Qwen35GGUF(gguf_path, eng=eng)

    ids = tok.encode(format_dust_prompt(prompt_text), add_special_tokens=False)
    eos_ids = {tok.eos_token_id, 248046, 248044}

    # Preload layer weights onto CPU/GPU cleanly (stream per layer for low VRAM)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    layers = [q35.load_layer_weights(gg, il, device="cpu", dtype=torch.bfloat16) for il in range(gg.n_layers)]
    gg.close()

    gen_ids: list[int] = []
    t0 = time.time()
    for step in range(max_new_tokens):
        x = emb[torch.tensor([ids + gen_ids], dtype=torch.long)].to(dev, dtype=torch.bfloat16)
        for il in range(gg.n_layers):
            w_g = {k: v.to(dev, non_blocking=True) for k, v in layers[il].items()}
            x = q35.forward_layer(x, w_g, gg, il)
        h = q35.rms_norm(x[0, -1:], out_norm, gg.rms_eps)
        nxt = int(F.linear(h, lm_w).float()[0].argmax().item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
    txt = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"  [{gguf_path.name}] generated {len(gen_ids)} tok in {time.time()-t0:.1f}s", flush=True)
    return txt, gen_ids


@torch.no_grad()
def eval_sand3d_kl(bf16_gguf: Path, quant_ggufs: list[Path], hf_dir: Path, n_tokens: int = 384) -> None:
    """Generate reference `sand3d` programs from BF16, then measure exact on-policy KL & Top-1
    of every quantized GGUF on Dust's actual 3D code output tokens!"""
    import qwen35_fiskq as q35
    import sm120_gguf_qwen4_formats as q4f

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    ref_seqs: list[tuple[torch.Tensor, int]] = []

    print(f"[Dust-3D] Generating BF16 reference sand3d programs ({len(DEFAULT_PROMPTS)} prompts, max {n_tokens} tok)...", flush=True)
    for idx, p in enumerate(DEFAULT_PROMPTS):
        code_txt, gen_ids = greedy_generate(bf16_gguf, hf_dir, p, max_new_tokens=n_tokens)
        try:
            ast.parse(code_txt)
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        print(f"  [BF16 Prompt {idx}] len={len(gen_ids)} tok | ast.parse={syntax_ok} | head={code_txt[:140]!r}", flush=True)
        p_ids = tok.encode(format_dust_prompt(p), add_special_tokens=False)
        ref_seqs.append((torch.tensor([p_ids + gen_ids], dtype=torch.long), len(p_ids)))

    def _run_logits(gguf_path: Path) -> list[torch.Tensor]:
        eng = q4f.SM120Qwen4FormatEngine(dev)
        gg = q35.Qwen35GGUF(gguf_path, eng=eng)
        emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
        hs = [emb[s].to(torch.bfloat16) for s, _ in ref_seqs]
        for il in range(gg.n_layers):
            w = q35.load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for i in range(len(hs)):
                hs[i] = q35.forward_layer(hs[i].to(dev), w, gg, il).cpu()
            del w
        out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
        lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
        outs = []
        for h_cpu, (_, p_len) in zip(hs, ref_seqs):
            h = q35.rms_norm(h_cpu[0, p_len - 1 : -1].to(dev), out_norm, gg.rms_eps)
            outs.append(F.log_softmax(F.linear(h, lm_w).float(), dim=-1).cpu())
        gg.close()
        del emb, lm_w, out_norm
        torch.cuda.empty_cache()
        return outs

    ref_lps = _run_logits(bf16_gguf)
    for qp in quant_ggufs:
        q_lps = _run_logits(qp)
        tot_kl, tot_top1, tot_n = 0.0, 0, 0
        for lp_p, lp_q in zip(ref_lps, q_lps):
            p = lp_p.exp()
            kl = (p * (lp_p - lp_q)).sum(dim=-1)
            tot_kl += float(kl.sum().item())
            tot_top1 += int((lp_q.argmax(dim=-1) == lp_p.argmax(dim=-1)).sum().item())
            tot_n += lp_p.shape[0]
        print(f"[Dust-3D On-Policy Eval] {qp.name:44s} | sand3d_KL={tot_kl/tot_n:.5f} | sand3d_top1={100.0*tot_top1/tot_n:.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Dust-9B On-Policy sand3d Smoke Test")
    ap.add_argument("--bf16", type=Path, required=True)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--quants", type=Path, nargs="+", required=True)
    ap.add_argument("--tokens", type=int, default=384)
    args = ap.parse_args()
    eval_sand3d_kl(args.bf16, args.quants, args.hf_dir, n_tokens=args.tokens)


if __name__ == "__main__":
    main()
