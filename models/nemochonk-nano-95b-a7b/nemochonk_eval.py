"""
Held-Out 5-Domain Exact FP32 KL Evaluator for NemoChonk-Nano-95B-A7B GGUFs.
Measures FineWeb-Edu, WikiText-2, Code+Math, Long-Context 4096 (DSA top-2048),
and Causal Reasoning Chat (+ [/THINK] close KL & </s> end KL!) vs native MXFP4 teacher.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


import sm120_gguf_qwen4_formats as q4f
from nemochonk_model import (
    NemoChonkGGUF,
    forward_block,
    load_block_weights,
    wide_read,
)

DEFAULT_CACHE_DIR = Path(os.environ.get("NEMOCHONK_CACHE_DIR", "/content/caches_nemochonk"))


@torch.no_grad()
def evaluate_nemochonk_gguf(gguf_path: Path, cache_dir: Path = DEFAULT_CACHE_DIR) -> dict:
    t0 = time.time()
    val = torch.load(cache_dir / "teacher_nemochonk_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = NemoChonkGGUF(gguf_path, format_engine=eng)

    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    def init_streams(ids: torch.Tensor) -> torch.Tensor:
        return emb[ids].unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()

    domains = ("fineweb", "wikitext2", "code_math", "longctx", "chat")
    states = {dom: init_streams(val[dom]["ids"]) for dom in domains}
    del emb

    for il in range(gg.n_trunk):
        w = load_block_weights(gg, il, device=dev, dtype=torch.bfloat16)
        for dom, st in states.items():
            bs = 2 if dom == "longctx" else (8 if dom == "chat" else 16)
            for s0 in range(0, st.shape[0], bs):
                s1 = min(s0 + bs, st.shape[0])
                st[s0:s1].copy_(forward_block(st[s0:s1].to(dev), w, gg, il).cpu())
        del w

    hc_head = gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16).float()

    res = {
        "file": gguf_path.name,
        "size_gb": round(gguf_path.stat().st_size / 1e9, 3),
    }
    kls = []
    for dom in domains:
        st = states[dom]
        ti = val[dom]["top_idx"]
        tlp = val[dom]["top_lp"]
        ids_dom = val[dom]["ids"]
        mask = val[dom].get("mask")
        B, T, _, _ = st.shape
        kl_sum = 0.0
        t1_hit = 0
        tot = 0
        close_kl = 0.0
        end_kl = 0.0
        close_pos = val[dom].get("close_pos")
        end_pos = val[dom].get("end_pos")
        nll_chunks: list[float] = []

        for b in range(B):
            hg = wide_read(st[b : b + 1].to(dev), hc_head, out_norm, gg.rms_eps)[0]  # [T, D]
            seq_nll = 0.0
            seq_nll_cnt = 0
            ids_b = ids_dom[b].to(dev, dtype=torch.long) if dom == "wikitext2" else None
            for t0_i in range(0, T, 512):
                t1_i = min(t0_i + 512, T)
                lp_q = F.log_softmax(F.linear(hg[t0_i:t1_i].float(), out_w), dim=-1)
                if ids_b is not None:
                    # Exact next-token NLL on positions t0_i..min(t1_i, T-1)-1 (zero extra forward pass!)
                    n_end = min(t1_i, T - 1) - t0_i
                    if n_end > 0:
                        tgt = ids_b[t0_i + 1 : t0_i + 1 + n_end]
                        seq_nll += float((-lp_q[:n_end].gather(1, tgt.unsqueeze(-1)).squeeze(-1)).sum().item())
                        seq_nll_cnt += n_end
                idx = ti[b, t0_i:t1_i].to(dev, dtype=torch.long)
                lp_p = tlp[b, t0_i:t1_i].to(dev, dtype=torch.float32)
                p = lp_p.exp()
                lq_sel = lp_q.gather(1, idx)
                p_tail = (1.0 - p.sum(dim=-1)).clamp(min=1e-12)
                q_tail = (1.0 - lq_sel.exp().sum(dim=-1)).clamp(min=1e-12)
                kl = ((p * (lp_p - lq_sel)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())).clamp(min=0.0)
                if mask is not None:
                    m = mask[b, t0_i:t1_i].to(dev)
                    kl_sum += float(kl[m].sum().item())
                    t1_hit += int((lp_q.argmax(dim=-1)[m] == idx[:, 0][m]).sum().item())
                    tot += int(m.sum().item())
                else:
                    kl_sum += float(kl.sum().item())
                    t1_hit += int((lp_q.argmax(dim=-1) == idx[:, 0]).sum().item())
                    tot += (t1_i - t0_i)

                if close_pos is not None and t0_i <= close_pos[b] < t1_i:
                    close_kl += float(kl[close_pos[b] - t0_i].item())
                if end_pos is not None and t0_i <= end_pos[b] < t1_i:
                    end_kl += float(kl[end_pos[b] - t0_i].item())
            if ids_b is not None and seq_nll_cnt > 0:
                nll_chunks.append(seq_nll / seq_nll_cnt)

        res[f"{dom}_kl"] = round(kl_sum / max(1, tot), 5)
        res[f"{dom}_top1"] = round(100.0 * t1_hit / max(1, tot), 2)
        kls.append(kl_sum / max(1, tot))
        if nll_chunks:
            import math as _m
            mean_nll = sum(nll_chunks) / len(nll_chunks)
            var_nll = sum((v - mean_nll) ** 2 for v in nll_chunks) / max(1, len(nll_chunks) - 1)
            se_nll = _m.sqrt(var_nll / len(nll_chunks)) if len(nll_chunks) > 1 else 0.0
            ppl_v = _m.exp(min(mean_nll, 20.0))
            res["ppl"] = round(ppl_v, 4)
            res["ppl_se"] = round(ppl_v * se_nll, 5)
        if close_pos is not None:
            res["chat_close_kl"] = round(close_kl / len(close_pos), 5)
            res["chat_end_kl"] = round(end_kl / len(end_pos), 5)

    res["mean_kl"] = round(sum(kls) / len(kls), 5)
    res["eval_sec"] = round(time.time() - t0, 1)
    gg.close()
    print(f"[NemoChonk Eval] {res}", flush=True)
    return res


if __name__ == "__main__":
    p = Path(sys.argv[1])
    evaluate_nemochonk_gguf(p)
