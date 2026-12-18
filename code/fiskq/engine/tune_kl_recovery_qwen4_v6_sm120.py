"""
Qwen4-35B-A3B (`qwen4_exp`) Stage 2 End-to-End KL Recovery Tuner (`tune_kl_recovery_qwen4_v6_sm120.py`):
  - 100% Stock Mainline GGUF drop-in replacement for `trunk40.gguf` (Strata / llama.cpp --ple ready!)
  - Leaves the `ngram-BF16.gguf` PLE Engram sidecar completely untouched!
  - Streams 1 layer at a time from pinned CPU RAM (~13.6 GB host, <6 GB peak VRAM!) using our
    31.2x faster sm_120 CUDA BF16 unpacker across all 256 MoE experts + dense attention/DeltaNet!
  - Tunes all MoE routed expert FP16 scales (d + decoupled dmin across 120 3D expert tensors) +
    dense attention/DeltaNet scales + FP32 Hyper-Connection norms + DeltaNet decay params,
    with Continuous-Scale EMA ("Scale Soup") strictly gated on held-out FineWeb val_KL!
  - Includes `--build-teacher-cache` and `--eval-only <gguf>` for exact apples-to-apples
    BF16-teacher KLD evaluation against ISTA `trunk40.gguf`!
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
import shutil
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import build_qwen38_v2_sm120 as v2
import build_qwen4_v6_sm120 as q4b
import tune_kl_recovery_sm120 as tkr
import tune_kl_recovery_v5_sm120 as tkr5

torch.set_float32_matmul_precision("high")
QK_K = 256

GTYPE_SPEC_Q4 = dict(tkr5.GTYPE_SCALE_SPEC_V5)
GTYPE_SPEC_Q4[8]  = ("Q8_0", 34, 0, None)
GTYPE_SPEC_Q4[11] = ("Q3_K", 110, 108, None)
GTYPE_SPEC_Q4[13] = ("Q5_K", 176, 0, 2)
GTYPE_SPEC_Q4[14] = ("Q6_K", 210, 208, None)


def get_qwen4_hperm(text_cfg):
    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    hperm = torch.arange(n_vh, dtype=torch.long).view(n_kh, n_vh // n_kh).permute(1, 0).reshape(-1)
    inv_hperm = torch.argsort(hperm)
    return hperm, inv_hperm


@torch.no_grad()
def read_gguf_quant_any(path: str, data_start: int, tmap: dict, name: str, fh=None):
    """Reads 2D or 3D quantized GGUF tensor into pinned uint8 tensor of shape (..., n_blocks, blk_bytes)."""
    dims, gt, off = tmap[name]
    fmt, blk_bytes, d_off, dm_off = GTYPE_SPEC_Q4[gt]
    qk = q4f.FORMAT_META_QWEN4[fmt]["qk"]
    d_in = int(dims[0])
    n_blk = d_in // qk
    outer = [int(d) for d in reversed(dims[1:])]  # e.g. [256, 512] for 3D (2048, 512, 256), or [d_out] for 2D
    nbytes = math.prod(outer) * n_blk * blk_bytes
    if fh is not None:
        fh.seek(data_start + off)
        buf = bytearray(fh.read(nbytes))
    else:
        with open(path, "rb") as f:
            f.seek(data_start + off)
            buf = bytearray(f.read(nbytes))
    raw = torch.frombuffer(buf, dtype=torch.uint8).reshape(*outer, n_blk, blk_bytes).clone().pin_memory()
    return raw, fmt, d_off, dm_off


@torch.no_grad()
def extract_fp16_scales_q4(raw_u8: torch.Tensor, fmt: str, d_off: int, dm_off):
    if fmt == "IQ1_M":
        return q4f.f5.extract_iq1m_fp16_d(raw_u8), None
    d = raw_u8[..., d_off:d_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
    dm = raw_u8[..., dm_off:dm_off + 2].contiguous().view(torch.float16).squeeze(-1).float() if dm_off is not None else None
    return d, dm


@torch.no_grad()
def apply_scales_to_raw_q4(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm,
                           d_orig: torch.Tensor, dm_orig, d_off: int, dm_off):
    if fmt == "IQ1_M":
        return q4f.f5.write_iq1m_fp16_d(raw_u8, d_orig * s_d, inplace=False)
    out = raw_u8.clone()
    d_new = (d_orig * s_d).clamp(-65504.0, 65504.0).to(torch.float16)
    out[..., d_off:d_off + 2] = d_new.contiguous().view(torch.uint8).view(*d_orig.shape, 2)
    if dm_off is not None and s_dm is not None and dm_orig is not None:
        dm_new = (dm_orig * s_dm).clamp(-65504.0, 65504.0).to(torch.float16)
        out[..., dm_off:dm_off + 2] = dm_new.contiguous().view(torch.uint8).view(*dm_orig.shape, 2)
    return out


# ---------------------------------------------------------------------------
# Fast CSR Sparse MoE Scaled-Experts Autograd Module (Zero Python-grad bloat!)
# ---------------------------------------------------------------------------
class _ScaledMoEExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, top_k_index, top_k_weights,
        Wg, Wu, Wd,
        Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
        sd_g, sdm_g, sd_u, sdm_u, sd_d, sdm_d,
        inv_g, inv_u, inv_d,
    ):
        T_tot, D = x.shape
        K = top_k_index.shape[1]
        n_exp, inter, _ = Wg.shape
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            flat_tok = torch.arange(T_tot, device=x.device).unsqueeze(1).expand(-1, K).reshape(-1)
            flat_w = top_k_weights.reshape(-1).to(x.dtype)
            order = torch.argsort(flat_e)
            se = flat_e[order]
            stok = flat_tok[order]
            sw = flat_w[order]
            counts = torch.bincount(se, minlength=n_exp).cpu().tolist()
            offsets = [0]
            for c in counts:
                offsets.append(offsets[-1] + c)

        out = torch.zeros_like(x)
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids = stok[c0:c1]
            xe = x[t_ids]
            ge = F.linear(xe, Wg[ei])
            ue = F.linear(xe, Wu[ei])
            ae = F.silu(ge) * ue
            ye = F.linear(ae, Wd[ei]) * sw[c0:c1].unsqueeze(-1)
            out.index_add_(0, t_ids, ye.to(out.dtype))

        ctx.save_for_backward(
            x, stok, sw, Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n, inv_g, inv_u, inv_d
        )
        ctx.offsets = offsets
        ctx.has_g = (Wg_n is not None and sdm_g is not None)
        ctx.has_u = (Wu_n is not None and sdm_u is not None)
        ctx.has_d = (Wd_n is not None and sdm_d is not None)
        ctx.top_k_index = top_k_index
        ctx.order = order
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, stok, sw, Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n, inv_g, inv_u, inv_d = ctx.saved_tensors
        offsets = ctx.offsets
        n_exp, inter, D = Wg.shape
        n_sb_in = D // QK_K
        n_sb_dn = inter // QK_K

        grad_x = torch.zeros_like(x)
        g_sd_g = torch.zeros((n_exp, inter, n_sb_in), device=x.device, dtype=torch.float32)
        g_sdm_g = torch.zeros_like(g_sd_g) if ctx.has_g else None
        g_sd_u = torch.zeros((n_exp, inter, n_sb_in), device=x.device, dtype=torch.float32)
        g_sdm_u = torch.zeros_like(g_sd_u) if ctx.has_u else None
        g_sd_d = torch.zeros((n_exp, D, n_sb_dn), device=x.device, dtype=torch.float32)
        g_sdm_d = torch.zeros_like(g_sd_d) if ctx.has_d else None

        go_bf = grad_out.to(torch.bfloat16)
        x_bf = x.to(torch.bfloat16)
        # Recompute per-expert activations on the fly (zero activation storage!) and accumulate exact scale grads
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids = stok[c0:c1]
            we = sw[c0:c1].to(torch.float32).unsqueeze(-1)
            xe = x_bf[t_ids]
            ge_f = F.linear(xe, Wg[ei]).float()
            ue_f = F.linear(xe, Wu[ei]).float()
            sig_g = torch.sigmoid(ge_f)
            silu_g = ge_f * sig_g
            ae_bf = (silu_g * ue_f).to(torch.bfloat16)

            gy_raw = go_bf[t_ids].float()
            gy_e = (gy_raw * we).to(torch.bfloat16)  # (n_e, D)

            # Down proj backward
            gWd = torch.mm(gy_e.T, ae_bf, out_dtype=torch.float32).view(D, n_sb_dn, QK_K)
            if ctx.has_d:
                g_sd_d[ei] = (gWd * Wd_p[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1)
                g_sdm_d[ei] = (gWd * Wd_n[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1)
            else:
                g_sd_d[ei] = (gWd * Wd[ei].view(D, n_sb_dn, QK_K)).sum(dim=-1) * inv_d[ei]
            del gWd

            ga = torch.mm(gy_e, Wd[ei]).float()  # (n_e, inter)
            gu_e = (ga * silu_g).to(torch.bfloat16)
            dsilu = sig_g * (1.0 + ge_f * (1.0 - sig_g))
            gg_e = (ga * ue_f * dsilu).to(torch.bfloat16)

            # Gate & Up proj backward
            gWg = torch.mm(gg_e.T, xe, out_dtype=torch.float32).view(inter, n_sb_in, QK_K)
            if ctx.has_g:
                g_sd_g[ei] = (gWg * Wg_p[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1)
                g_sdm_g[ei] = (gWg * Wg_n[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1)
            else:
                g_sd_g[ei] = (gWg * Wg[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1) * inv_g[ei]
            del gWg

            gWu = torch.mm(gu_e.T, xe, out_dtype=torch.float32).view(inter, n_sb_in, QK_K)
            if ctx.has_u:
                g_sd_u[ei] = (gWu * Wu_p[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1)
                g_sdm_u[ei] = (gWu * Wu_n[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1)
            else:
                g_sd_u[ei] = (gWu * Wu[ei].view(inter, n_sb_in, QK_K)).sum(dim=-1) * inv_u[ei]
            del gWu

            gx_e = torch.mm(gg_e, Wg[ei]) + torch.mm(gu_e, Wu[ei])
            grad_x.index_add_(0, t_ids, gx_e.to(grad_x.dtype))

        return (
            grad_x, None, None,
            None, None, None,
            None, None, None, None, None, None,
            g_sd_g, g_sdm_g, g_sd_u, g_sdm_u, g_sd_d, g_sdm_d,
            None, None, None,
        )


class QuantScaledMoEExpertsV6(nn.Module):
    def __init__(self, Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
                 sd_g, sdm_g, sd_u, sdm_u, sd_d, sdm_d, inv_g, inv_u, inv_d):
        super().__init__()
        self.args = (Wg, Wu, Wd, Wg_p, Wg_n, Wu_p, Wu_n, Wd_p, Wd_n,
                     sd_g, sdm_g, sd_u, sdm_u, sd_d, sdm_d, inv_g, inv_u, inv_d)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _ScaledMoEExpertsFn.apply(hidden_states, top_k_index, top_k_weights, *self.args)


class _FixedMoEExperts(nn.Module):
    def __init__(self, Wg, Wu, Wd):
        super().__init__()
        self.Wg, self.Wu, self.Wd = Wg, Wu, Wd

    def forward(self, x, top_k_index, top_k_weights):
        T_tot, _ = x.shape
        K = top_k_index.shape[1]
        n_exp = self.Wg.shape[0]
        flat_e = top_k_index.reshape(-1)
        flat_tok = torch.arange(T_tot, device=x.device).unsqueeze(1).expand(-1, K).reshape(-1)
        flat_w = top_k_weights.reshape(-1).to(x.dtype)
        order = torch.argsort(flat_e)
        se, stok, sw = flat_e[order], flat_tok[order], flat_w[order]
        counts = torch.bincount(se, minlength=n_exp).cpu().tolist()
        out = torch.zeros_like(x)
        off = 0
        for ei, c in enumerate(counts):
            if c > 0:
                t_ids = stok[off:off + c]
                xe = x[t_ids]
                ae = F.silu(F.linear(xe, self.Wg[ei])) * F.linear(xe, self.Wu[ei])
                ye = F.linear(ae, self.Wd[ei]) * sw[off:off + c].unsqueeze(-1)
                out.index_add_(0, t_ids, ye.to(out.dtype))
                off += c
        return out


# ---------------------------------------------------------------------------
# Fast BF16 Teacher Top-64 Cache Builder for Qwen4-35B-A3B (FineWeb + WikiText Eval)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_qwen4_teacher_caches(model_dir: str, ple_gguf: str, fw_cache_out: str, wt_cache_out: str, device: torch.device):
    t0 = time.perf_counter()
    q4f.install_sm120_deltanet_qwen4()
    config = AutoConfig.from_pretrained(model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    loader = core.ShardedWeightsLoader(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # 1. Collect 256x512 FineWeb-Edu tokens (240 train + 16 val = 131k tok, fits effortlessly in Windows commit!)
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_rows, seen = [], 0
    for it in ds:
        seen += 1
        if seen <= 800:
            continue
        ids = tokenizer.encode(it.get("text", ""), add_special_tokens=False)
        for s0 in range(0, len(ids) - 512, 512):
            fw_rows.append(ids[s0:s0 + 512])
            if len(fw_rows) >= 256:
                break
        if len(fw_rows) >= 256:
            break
    fw_ids = torch.tensor(fw_rows, dtype=torch.int32).contiguous()

    # 2. Exact 12x512 WikiText-2 eval chunks (never trained on, eval-only!)
    wt_txt = open("", "r", encoding="utf-8").read()
    wt_all = tokenizer.encode(wt_txt, add_special_tokens=False)
    wt_ids = torch.tensor([wt_all[i * 512:(i + 1) * 512] for i in range(12)], dtype=torch.int32).contiguous()

    all_ids = torch.cat([fw_ids, wt_ids], dim=0)  # (268, 512)
    ple_emb = q4b.precompute_ple_embeddings(model_dir, loader, text_cfg, ple_gguf, all_ids, device)
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_emb)

    W_emb = v2.load_hf_tensor(model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X_cur = W_emb[all_ids.long()].repeat(1, 1, hc_count).contiguous()
    del W_emb

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    bs_f = 16
    pos_emb, mask_qsa, mask_lin = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_f, 512, device)
    print(f"[Qwen4 Teacher] Running 40-layer BF16 forward over {all_ids.shape[0]}x512 seqs (fast CSR MoE)...")
    inter = int(text_cfg.moe_intermediate_size)
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            layer.to(device).eval()
            gu = layer.mlp.experts.gate_up_proj
            layer.mlp.experts = _FixedMoEExperts(gu[:, :inter, :].contiguous(), gu[:, inter:, :].contiguous(), layer.mlp.experts.down_proj)
            X_cur = q4b.forward_qwen4_layer_hoisted(
                layer, X_cur, (ple_mod if idx == ple_lidx else None), bs_f, pos_emb, mask_qsa, mask_lin, device, inplace=True
            )
            del layer, gu
            if (idx + 1) % 10 == 0:
                print(f"  BF16 teacher layer {idx+1:2d}/{n_layers} ({time.perf_counter()-t0:.1f}s)")

    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(model_dir, loader.weight_map, fk, device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]: par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm = v2.load_hf_tensor(model_dir, loader.weight_map, "lm_head.weight", device, dtype=torch.bfloat16).contiguous()

    n_tot = all_ids.shape[0]
    topk_idx = torch.empty((n_tot, 512, 64), dtype=torch.int32)
    topk_logp = torch.empty((n_tot, 512, 64), dtype=torch.float16)
    for s0 in range(0, n_tot, 4):
        s1 = min(n_tot, s0 + 4)
        hn = hc_head(X_cur[s0:s1].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
        vals_b = torch.empty((hn.shape[0], 64), device=device, dtype=torch.float16)
        inds_b = torch.empty((hn.shape[0], 64), device=device, dtype=torch.int32)
        for c0 in range(0, hn.shape[0], 1024):
            c1 = min(hn.shape[0], c0 + 1024)
            lp = F.log_softmax(torch.mm(hn[c0:c1], W_lm.T).float(), dim=-1)
            v, i = torch.topk(lp, k=64, dim=-1)
            vals_b[c0:c1] = v.to(torch.float16)
            inds_b[c0:c1] = i.to(torch.int32)
        topk_idx[s0:s1].copy_(inds_b.view(s1 - s0, 512, 64).cpu())
        topk_logp[s0:s1].copy_(vals_b.view(s1 - s0, 512, 64).cpu())

    n_fw = fw_ids.shape[0]
    torch.save({"input_ids": fw_ids, "topk_idx": topk_idx[:n_fw], "topk_logp": topk_logp[:n_fw]}, fw_cache_out)
    torch.save({"input_ids": wt_ids, "topk_idx": topk_idx[n_fw:], "topk_logp": topk_logp[n_fw:]}, wt_cache_out)
    print(f"[Qwen4 Teacher] Saved {fw_cache_out} & {wt_cache_out} in {time.perf_counter()-t0:.1f}s!")


# ---------------------------------------------------------------------------
# Main Qwen4 Stage 2 KL Recovery + Exact KLD Eval
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--ple-gguf", type=str, default="")
    p.add_argument("--in-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--wikitext-cache", type=str, default="")
    p.add_argument("--build-teacher-cache", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch-seqs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--lr-scale", type=float, default=6.0e-4)
    p.add_argument("--lr-norm", type=float, default=2.0e-3)
    p.add_argument("--lr-ssm", type=float, default=2.5e-3)
    p.add_argument("--ema-decay", type=float, default=0.85)
    args = p.parse_args()

    device = torch.device("cuda")
    if args.build_teacher_cache or not (os.path.exists(args.teacher_cache) and os.path.exists(args.wikitext_cache)):
        build_qwen4_teacher_caches(args.model_dir, args.ple_gguf, args.teacher_cache, args.wikitext_cache, device)
        if args.build_teacher_cache:
            return

    t_all0 = time.perf_counter()
    q4f.install_sm120_deltanet_qwen4()
    eng = q4f.SM120Qwen4FormatEngine(device)
    data_start, tmap = v2.read_gguf_tensor_map(args.in_gguf)
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    v_perm, inv_v_perm, qk_rows = q4b.get_qwen4_v_perm(text_cfg, device)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    hperm_cpu, inv_hperm_cpu = get_qwen4_hperm(text_cfg)
    loader = core.ShardedWeightsLoader(args.model_dir)

    fw = torch.load(args.teacher_cache, map_location="cpu", weights_only=True)
    wt = torch.load(args.wikitext_cache, map_location="cpu", weights_only=True)
    n_val = 16
    val_ids, val_idx, val_lp = fw["input_ids"][:n_val].long(), fw["topk_idx"][:n_val].long(), fw["topk_logp"][:n_val].float()
    tr_ids, tr_idx, tr_lp = fw["input_ids"][n_val:].long(), fw["topk_idx"][n_val:].long(), fw["topk_logp"][n_val:].float()
    wt_ids, wt_idx, wt_lp = wt["input_ids"].long(), wt["topk_idx"].long(), wt["topk_logp"].float()

    all_ids = torch.cat([val_ids, wt_ids, tr_ids], dim=0)
    ple_all = q4b.precompute_ple_embeddings(args.model_dir, loader, text_cfg, args.ple_gguf, all_ids, device)
    ple_val = ple_all[:n_val]
    ple_wt = ple_all[n_val:n_val + 12]
    ple_tr = ple_all[n_val + 12:]
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_val)

    # Load token_embd (BF16) and output.weight (Q6_K) from in_gguf
    W_emb_gguf = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "token_embd.weight").to(torch.bfloat16)
    val_emb = W_emb_gguf[val_ids].repeat(1, 1, hc_count).contiguous()
    wt_emb = W_emb_gguf[wt_ids].repeat(1, 1, hc_count).contiguous()
    tr_emb = W_emb_gguf[tr_ids].repeat(1, 1, hc_count).contiguous()
    del W_emb_gguf

    raw_lm, fmt_lm, _, _ = read_gguf_quant_any(args.in_gguf, data_start, tmap, "output.weight")
    W_lm_cpu = torch.empty((raw_lm.shape[0], hidden_size), dtype=torch.bfloat16).pin_memory()
    for r0 in range(0, raw_lm.shape[0], 32768):
        r1 = min(raw_lm.shape[0], r0 + 32768)
        wc, _, _ = eng.unpack_scaled_bf16_any(fmt_lm, raw_lm[r0:r1].to(device), want_hf=True)
        W_lm_cpu[r0:r1].copy_(wc.cpu())
    del raw_lm

    # Output hyper_connection_mixer (F32 norm w/ +1 offset in GGUF, BF16 down/up)
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    out_hc_norm = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_norm.weight").float() - 1.0).contiguous()
    out_hc_norm_init = out_hc_norm.clone()
    out_hc_m, out_hc_v = torch.zeros_like(out_hc_norm), torch.zeros_like(out_hc_norm)
    out_hc_down = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_down.weight").to(device=device, dtype=torch.bfloat16)
    out_hc_up = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, "output_hc_up.weight").to(device=device, dtype=torch.bfloat16)
    hc_head.input_mix_weight_down = nn.Linear(hidden_size * hc_count, int(text_cfg.hc_lowrank), bias=False)
    hc_head.input_mix_weight_up = nn.Linear(int(text_cfg.hc_lowrank), hidden_size * hc_count, bias=False)
    hc_head.input_mix_weight_down.weight = nn.Parameter(out_hc_down, requires_grad=False)
    hc_head.input_mix_weight_up.weight = nn.Parameter(out_hc_up, requires_grad=False)

    # Load all 40 layers into pinned CPU RAM (~13.6 GB total)
    print(f"[Load] Loading 40 Qwen4 layers from {os.path.basename(args.in_gguf)} into pinned host RAM...")
    t0 = time.perf_counter()
    layers_data = []
    with open(args.in_gguf, "rb") as fh:
        for idx in range(n_layers):
            lt = text_cfg.layer_types[idx]
            is_lin = (lt == "linear_attention")
            fixed, unq, unq_init, wspecs = {}, {}, {}, {}

            # HC norms (F32, +1 offset in GGUF)
            for pname, gname in [
                ("attn_hyper_connection.hc_norm.weight", f"blk.{idx}.hc_attn_norm.weight"),
                ("mlp_hyper_connection.hc_norm.weight",  f"blk.{idx}.hc_ffn_norm.weight"),
            ]:
                v = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                unq[pname] = v; unq_init[pname] = v.clone(); wspecs[pname] = (gname, 0, 1.0, False)

            # Fixed Q8_0 HC projections + shared expert + F32 routers (unpacked on the fly or kept small in BF16 CPU)
            for pname, gname in [
                ("attn_hyper_connection.input_mix_weight_down.weight", f"blk.{idx}.hc_attn_down.weight"),
                ("attn_hyper_connection.input_mix_weight_up.weight",   f"blk.{idx}.hc_attn_up.weight"),
                ("attn_hyper_connection.block_inject_weight.weight",   f"blk.{idx}.hc_attn_inject.weight"),
                ("mlp_hyper_connection.input_mix_weight_down.weight",  f"blk.{idx}.hc_ffn_down.weight"),
                ("mlp_hyper_connection.input_mix_weight_up.weight",    f"blk.{idx}.hc_ffn_up.weight"),
                ("mlp_hyper_connection.block_inject_weight.weight",    f"blk.{idx}.hc_ffn_inject.weight"),
                ("mlp.shared_expert.gate_proj.weight", f"blk.{idx}.ffn_gate_shexp.weight"),
                ("mlp.shared_expert.up_proj.weight",   f"blk.{idx}.ffn_up_shexp.weight"),
                ("mlp.shared_expert.down_proj.weight", f"blk.{idx}.ffn_down_shexp.weight"),
            ]:
                r8, f8, _, _ = read_gguf_quant_any(args.in_gguf, data_start, tmap, gname, fh=fh)
                fixed[pname] = q4f.unpack_q8_0(r8.to(device)).to("cpu", dtype=torch.bfloat16)
            fixed["mlp.gate.weight"] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ffn_gate_inp.weight").to(torch.bfloat16)
            fixed["mlp.shared_expert_gate.weight"] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ffn_gate_inp_shexp.weight").view(1, -1).to(torch.bfloat16)

            if idx == ple_lidx:
                for pname, gname, off_n in [
                    ("ple.key_proj.weight",   f"blk.{idx}.ple_key.weight", 0.0),
                    ("ple.value_proj.weight", f"blk.{idx}.ple_value.weight", 0.0),
                    ("ple.norm_key.weight",   f"blk.{idx}.ple_norm_key.weight", 1.0),
                    ("ple.norm_query.weight", f"blk.{idx}.ple_norm_query.weight", 1.0),
                    ("ple.norm_conv.weight",  f"blk.{idx}.ple_norm_conv.weight", 1.0),
                ]:
                    tv = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - off_n
                    fixed[pname] = tv.to(torch.bfloat16 if off_n == 0.0 else torch.float32)
                c1 = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ple_conv1d.weight").to(torch.bfloat16).unsqueeze(1).contiguous()
                fixed["ple.conv1d.weight"] = c1

            if is_lin:
                for pname, gname in [
                    ("linear_attn.in_proj_a.weight", f"blk.{idx}.ssm_alpha.weight"),
                    ("linear_attn.in_proj_b.weight", f"blk.{idx}.ssm_beta.weight"),
                ]:
                    gv = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float()[inv_hperm_cpu].to(torch.bfloat16).contiguous()
                    fixed[pname] = gv
                dt_v = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_dt.bias").float()[inv_hperm_cpu].contiguous()
                unq["linear_attn.dt_bias"] = dt_v; unq_init["linear_attn.dt_bias"] = dt_v.clone()
                wspecs["linear_attn.dt_bias"] = (f"blk.{idx}.ssm_dt.bias", 0, 0.0, True)
                a_v = (-v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_a").float()[inv_hperm_cpu]).clamp(min=1e-12).log().contiguous()
                unq["linear_attn.A_log"] = a_v; unq_init["linear_attn.A_log"] = a_v.clone()
                wspecs["linear_attn.A_log"] = (f"blk.{idx}.ssm_a", 0, "neg_exp", True)
                sn_v = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_norm.weight").float().contiguous()
                unq["linear_attn.norm.weight"] = sn_v; unq_init["linear_attn.norm.weight"] = sn_v.clone()
                wspecs["linear_attn.norm.weight"] = (f"blk.{idx}.ssm_norm.weight", 0, 0.0, False)
                sc_g = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.ssm_conv1d.weight").float()
                vp_c = v_perm.cpu(); ivp_c = inv_v_perm.cpu()
                sc_v = torch.cat([sc_g[:qk_rows], sc_g[qk_rows:][ivp_c]], dim=0).unsqueeze(1).contiguous()
                unq["linear_attn.conv1d.weight"] = sc_v; unq_init["linear_attn.conv1d.weight"] = sc_v.clone()
                wspecs["linear_attn.conv1d.weight"] = (f"blk.{idx}.ssm_conv1d.weight", 0, "conv1d_vperm", False)
            else:
                for pname, gname in [
                    ("self_attn.k_proj.weight", f"blk.{idx}.attn_k.weight"),
                    ("self_attn.v_proj.weight", f"blk.{idx}.attn_v.weight"),
                ]:
                    fixed[pname] = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).to(torch.bfloat16)
                iq = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.indexer.q_proj.weight").to(torch.bfloat16)
                ik = v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, f"blk.{idx}.indexer.k_proj.weight").to(torch.bfloat16)
                fixed["self_attn.indexer.index_qk_proj.weight"] = torch.cat([iq, ik], dim=0).contiguous()
                for pname, gname in [
                    ("self_attn.indexer.q_layernorm.weight", f"blk.{idx}.indexer.q_norm.weight"),
                    ("self_attn.indexer.k_layernorm.weight", f"blk.{idx}.indexer.k_norm.weight"),
                ]:
                    fixed[pname] = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                for pname, gname in [
                    ("self_attn.q_norm.weight", f"blk.{idx}.attn_q_norm.weight"),
                    ("self_attn.k_norm.weight", f"blk.{idx}.attn_k_norm.weight"),
                ]:
                    nv = (v2.load_gguf_unquantized_tensor(args.in_gguf, data_start, tmap, gname).float() - 1.0).contiguous()
                    unq[pname] = nv; unq_init[pname] = nv.clone(); wspecs[pname] = (gname, 0, 1.0, False)

            # Quantized dense attention/DeltaNet tensors
            dense_q = {}
            d_specs = (
                [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight", 2),
                 ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight", 1),
                 ("linear_attn.out_proj",    f"blk.{idx}.ssm_out.weight", 3)]
                if is_lin else
                [("self_attn.q_proj", f"blk.{idx}.attn_q.weight", 0),
                 ("self_attn.o_proj", f"blk.{idx}.attn_output.weight", 0)]
            )
            for hf_n, gname, pmode in d_specs:
                raw, fmt, d_off, dm_off = read_gguf_quant_any(args.in_gguf, data_start, tmap, gname, fh=fh)
                d_o, dm_o = extract_fp16_scales_q4(raw, fmt, d_off, dm_off)
                sd = torch.ones_like(d_o)
                sdm = torch.ones_like(dm_o) if dm_o is not None else None
                dense_q[hf_n] = {
                    "gname": gname, "fmt": fmt, "raw": raw, "d_off": d_off, "dm_off": dm_off,
                    "d_orig": d_o, "dm_orig": dm_o, "s_d": sd, "s_dm": sdm,
                    "m_d": torch.zeros_like(sd, dtype=torch.bfloat16), "v_d": torch.zeros_like(sd, dtype=torch.bfloat16),
                    "m_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if sdm is not None else None,
                    "v_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if sdm is not None else None,
                    "perm_mode": pmode,
                }

            # Quantized 3D MoE Expert tensors (gate_exps, up_exps, down_exps)
            moe_q = {}
            for key, gname in [
                ("gate", f"blk.{idx}.ffn_gate_exps.weight"),
                ("up",   f"blk.{idx}.ffn_up_exps.weight"),
                ("down", f"blk.{idx}.ffn_down_exps.weight"),
            ]:
                raw, fmt, d_off, dm_off = read_gguf_quant_any(args.in_gguf, data_start, tmap, gname, fh=fh)
                d_o, dm_o = extract_fp16_scales_q4(raw, fmt, d_off, dm_off)
                sd = torch.ones_like(d_o)
                sdm = torch.ones_like(dm_o) if dm_o is not None else None
                moe_q[key] = {
                    "gname": gname, "fmt": fmt, "raw": raw, "d_off": d_off, "dm_off": dm_off,
                    "d_orig": d_o, "dm_orig": dm_o, "s_d": sd, "s_dm": sdm,
                    "m_d": torch.zeros_like(sd, dtype=torch.bfloat16), "v_d": torch.zeros_like(sd, dtype=torch.bfloat16),
                    "m_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if sdm is not None else None,
                    "v_dm": torch.zeros_like(sdm, dtype=torch.bfloat16) if sdm is not None else None,
                }

            layers_data.append({
                "idx": idx, "lt": lt, "is_lin": is_lin,
                "fixed": fixed, "unq": unq, "unq_init": unq_init,
                "unq_opt": {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in unq.items()},
                "write_specs": wspecs, "dense_q": dense_q, "moe_q": moe_q,
            })
    print(f"[Load] 40 Qwen4 layers ready in {time.perf_counter()-t0:.1f}s!")

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    fwd_mb, bwd_mb = 8, 4
    max_bs = max(fwd_mb, bwd_mb)
    pos_emb, mask_qsa, mask_lin = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, max_bs, 512, device)

    def _unpack_3d_moe(qm, requires_grad: bool):
        raw_g = qm["raw"].to(device, non_blocking=True)
        E, R, n_sb, bb = raw_g.shape
        sd_g = qm["s_d"].to(device, non_blocking=True)
        sdm_g = qm["s_dm"].to(device, non_blocking=True) if qm["s_dm"] is not None else None
        is_two = (sdm_g is not None)
        W_flat, Wp, Wn = eng.unpack_scaled_bf16_any(
            qm["fmt"], raw_g.view(E * R, n_sb, bb),
            s_d=sd_g.view(E * R, n_sb), s_dm=(sdm_g.view(E * R, n_sb) if is_two else None),
            want_hf=True, want_components=(requires_grad and is_two),
        )
        del raw_g
        W3 = W_flat.view(E, R, n_sb * QK_K)
        if not requires_grad:
            return W3, None, None, None, None, None
        Wp3 = Wp.view(E, R, n_sb * QK_K) if (is_two and Wp is not None) else None
        Wn3 = Wn.view(E, R, n_sb * QK_K) if (is_two and Wn is not None) else None
        sd_inv = None
        if not is_two:
            d_o = qm["d_orig"].to(device, non_blocking=True)
            nz = d_o.abs() > 0.0
            ds = torch.where(nz, d_o, torch.ones_like(d_o))
            sdq = torch.where(nz, (d_o * sd_g).clamp(-65504.0, 65504.0).to(torch.float16).float() / ds, torch.ones_like(sd_g))
            sd_inv = torch.where(sdq.abs() > 1e-12, 1.0 / sdq, torch.zeros_like(sdq))
        sd_p = sd_g.detach().requires_grad_(True)
        sdm_p = sdm_g.detach().requires_grad_(True) if is_two else None
        return W3, Wp3, Wn3, sd_p, sdm_p, sd_inv

    def mount_qwen4_layer(ld, requires_grad: bool):
        with torch.device("meta"):
            blk = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=ld["idx"])
        if blk.ple is not None:
            blk.ple.ple_embedding = ple_mod
        for pname, val in ld["fixed"].items():
            tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device, non_blocking=True), requires_grad=False))
        act_unq = {}
        for pname, val in ld["unq"].items():
            p_new = nn.Parameter(val.to(device=device, dtype=torch.float32, non_blocking=True).detach(), requires_grad=requires_grad)
            tkr.set_param_attr(blk, pname, p_new)
            act_unq[pname] = p_new

        act_sd, act_sdm = {}, {}
        for hf_n, qm in ld["dense_q"].items():
            raw_g = qm["raw"].to(device, non_blocking=True)
            sd_g = qm["s_d"].to(device, non_blocking=True)
            sdm_g = qm["s_dm"].to(device, non_blocking=True) if qm["s_dm"] is not None else None
            is_two = (sdm_g is not None)
            with torch.no_grad():
                W_hf, Wp, Wn = eng.unpack_scaled_bf16_any(
                    qm["fmt"], raw_g, s_d=sd_g, s_dm=sdm_g,
                    perm_mode=qm["perm_mode"], inv_perm_i32=v_perm_i32, qk_rows=qk_rows,
                    want_hf=True, want_components=(requires_grad and is_two),
                )
            del raw_g
            if not requires_grad:
                tkr.set_submodule_attr(blk, hf_n, tkr._FixedLinear(W_hf))
            else:
                sd_inv = None
                if not is_two:
                    d_o = qm["d_orig"].to(device, non_blocking=True)
                    nz = d_o.abs() > 0.0
                    ds = torch.where(nz, d_o, torch.ones_like(d_o))
                    sdq = torch.where(nz, (d_o * sd_g).clamp(-65504.0, 65504.0).to(torch.float16).float() / ds, torch.ones_like(sd_g))
                    sd_inv = torch.where(sdq.abs() > 1e-12, 1.0 / sdq, torch.zeros_like(sdq))
                sd_p = sd_g.detach().requires_grad_(True)
                sdm_p = sdm_g.detach().requires_grad_(True) if is_two else None
                tkr.set_submodule_attr(
                    blk, hf_n,
                    tkr5.QuantScaledLinearV5(W_hf, Wp if is_two else None, Wn, sd_p, sdm_p, sd_inv, qm["perm_mode"], v_perm, qk_rows),
                )
                act_sd[("dense", hf_n)] = sd_p
                if is_two: act_sdm[("dense", hf_n)] = sdm_p

        # Mount 256 MoE experts
        with torch.no_grad():
            Wg, Wgp, Wgn, sd_g, sdm_g, inv_g = _unpack_3d_moe(ld["moe_q"]["gate"], requires_grad)
            Wu, Wup, Wun, sd_u, sdm_u, inv_u = _unpack_3d_moe(ld["moe_q"]["up"], requires_grad)
            Wd, Wdp, Wdn, sd_d, sdm_d, inv_d = _unpack_3d_moe(ld["moe_q"]["down"], requires_grad)
        if not requires_grad:
            blk.mlp.experts = _FixedMoEExperts(Wg, Wu, Wd)
        else:
            blk.mlp.experts = QuantScaledMoEExpertsV6(
                Wg, Wu, Wd, Wgp, Wgn, Wup, Wun, Wdp, Wdn,
                sd_g, sdm_g, sd_u, sdm_u, sd_d, sdm_d, inv_g, inv_u, inv_d,
            )
            act_sd[("moe", "gate")] = sd_g; act_sd[("moe", "up")] = sd_u; act_sd[("moe", "down")] = sd_d
            if sdm_g is not None: act_sdm[("moe", "gate")] = sdm_g
            if sdm_u is not None: act_sdm[("moe", "up")] = sdm_u
            if sdm_d is not None: act_sdm[("moe", "down")] = sdm_d
        return blk, act_unq, act_sd, act_sdm

    def compute_head_kl(X_last_gpu, idx_cpu, lp_cpu, backward: bool):
        n_s, sl, _ = X_last_gpu.shape
        W_lm_g = W_lm_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
        hc_head.hc_norm = Qwen4ExpTextRMSNorm(hidden_size * hc_count, group_size=hidden_size, eps=text_cfg.rms_norm_eps).to(device)
        hc_head.hc_norm.weight = nn.Parameter(out_hc_norm.to(device=device, dtype=torch.float32).detach(), requires_grad=backward)
        G_out = torch.empty((n_s, sl, hidden_size * hc_count), device=device, dtype=torch.float32) if backward else None
        g_norm = torch.zeros_like(out_hc_norm, device=device) if backward else None
        tot_kl, tot_t = 0.0, 0
        inv_tot = 1.0 / float(n_s * sl)
        for s0 in range(0, n_s, 4):
            s1 = min(n_s, s0 + 4)
            xs = X_last_gpu[s0:s1].detach().requires_grad_(backward)
            h_m = hc_head(xs)
            hf = h_m.detach().reshape(-1, hidden_size)
            idx_f = idx_cpu[s0:s1].reshape(-1, 64)
            lp_f = lp_cpu[s0:s1].reshape(-1, 64)
            gh = torch.empty_like(hf) if backward else None
            with torch.no_grad():
                for c0 in range(0, hf.shape[0], 1024):
                    c1 = min(hf.shape[0], c0 + 1024)
                    logits = torch.mm(hf[c0:c1], W_lm_g.T).float()
                    km, aux = tkr._eval_partition65_kl_and_grad_inplace(
                        logits, idx_f[c0:c1].to(device), lp_f[c0:c1].to(device), inv_total_tokens=inv_tot, backward=backward,
                    )
                    tot_kl += km * (c1 - c0); tot_t += (c1 - c0)
                    if backward:
                        gh[c0:c1] = torch.mm(aux.to(torch.bfloat16), W_lm_g)
            if backward:
                ghf = gh.float()
                sc = 1.0 / max(float(ghf.pow(2).mean().sqrt().item()), 1e-12)
                h_m.backward((ghf * sc).view_as(h_m).to(torch.bfloat16))
                G_out[s0:s1].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
                if hc_head.hc_norm.weight.grad is not None:
                    g_norm.add_(hc_head.hc_norm.weight.grad.detach().float(), alpha=1.0 / sc)
        del W_lm_g
        return tot_kl / max(1, tot_t), G_out, g_norm

    @torch.no_grad()
    def eval_split(emb_cpu, ple_cpu, idx_cpu, lp_cpu):
        ple_mod.ple_emb_cpu = ple_cpu
        X_g = emb_cpu.to(device=device, dtype=torch.bfloat16).clone()
        n_s = X_g.shape[0]
        for ld in layers_data:
            blk, _, _, _ = mount_qwen4_layer(ld, requires_grad=False)
            for s in range(0, n_s, fwd_mb):
                e = min(n_s, s + fwd_mb)
                if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                X_g[s:e].copy_(blk(X_g[s:e], position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum))
            del blk
        kl, _, _ = compute_head_kl(X_g, idx_cpu, lp_cpu, backward=False)
        del X_g
        return kl

    base_fw = eval_split(val_emb, ple_val, val_idx, val_lp)
    base_wt = eval_split(wt_emb, ple_wt, wt_idx, wt_lp)
    print(f"\n[Eval {os.path.basename(args.in_gguf)}] FineWeb Val KL = {base_fw:.6f} | WikiText-2 12c KL = {base_wt:.6f}")
    if args.eval_only:
        return

    def take_snap():
        return {
            "out_hc_norm": out_hc_norm.clone(),
            "layers": [
                (
                    {k: v.clone() for k, v in ld["unq"].items()},
                    {k: (q["s_d"].clone(), q["s_dm"].clone() if q["s_dm"] is not None else None) for k, q in ld["dense_q"].items()},
                    {k: (q["s_d"].clone(), q["s_dm"].clone() if q["s_dm"] is not None else None) for k, q in ld["moe_q"].items()},
                )
                for ld in layers_data
            ],
        }

    def restore_snap(sn):
        out_hc_norm.copy_(sn["out_hc_norm"])
        for ld, (us, ds, ms) in zip(layers_data, sn["layers"]):
            for k, v in us.items(): ld["unq"][k].copy_(v)
            for k, (a, b) in ds.items():
                ld["dense_q"][k]["s_d"].copy_(a)
                if b is not None: ld["dense_q"][k]["s_dm"].copy_(b)
            for k, (a, b) in ms.items():
                ld["moe_q"][k]["s_d"].copy_(a)
                if b is not None: ld["moe_q"][k]["s_dm"].copy_(b)

    best_val = base_fw
    best_snap = take_snap()
    ema_snap = None
    X_ckpts = [torch.empty((args.batch_seqs, 512, hidden_size * hc_count), dtype=torch.bfloat16, pin_memory=True) for _ in range(n_layers)]
    rng = torch.Generator().manual_seed(2026)
    perm = torch.randperm(tr_emb.shape[0], generator=rng); cur = 0

    for step in range(1, args.steps + 1):
        ts0 = time.perf_counter()
        if cur + args.batch_seqs > tr_emb.shape[0]:
            perm = torch.randperm(tr_emb.shape[0], generator=rng); cur = 0
        bi = perm[cur:cur + args.batch_seqs]; cur += args.batch_seqs
        ple_batch = ple_tr[bi]
        ple_mod.ple_emb_cpu = ple_batch
        X_g = tr_emb[bi].to(device=device, dtype=torch.bfloat16).clone()

        lr_m = tkr.get_lr_mult(step, args.steps, warmup=2, min_ratio=0.20)
        lr_sc, lr_nm, lr_sm = args.lr_scale * lr_m, args.lr_norm * lr_m, args.lr_ssm * lr_m

        with torch.no_grad():
            for ld in layers_data:
                X_ckpts[ld["idx"]].copy_(X_g.cpu())
                blk, _, _, _ = mount_qwen4_layer(ld, requires_grad=False)
                for s in range(0, args.batch_seqs, fwd_mb):
                    e = min(args.batch_seqs, s + fwd_mb)
                    if ld["idx"] == ple_lidx: ple_mod.active_slice = (s, e)
                    pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                    dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                    X_g[s:e].copy_(blk(X_g[s:e], position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum))
                del blk

        tr_kl, G_g, g_on = compute_head_kl(X_g, tr_idx[bi], tr_lp[bi], backward=True)
        del X_g
        tkr.adamw_anchored_step_gpu(out_hc_norm, g_on, out_hc_m, out_hc_v, step, lr_nm, anchor_wd=0.02, anchor_target_cpu=out_hc_norm_init, rms_eps_ratio=0.25)

        for idx in range(n_layers - 1, -1, -1):
            ld = layers_data[idx]
            blk, act_unq, act_sd, act_sdm = mount_qwen4_layer(ld, requires_grad=True)
            for s in range(0, args.batch_seqs, bwd_mb):
                e = min(args.batch_seqs, s + bwd_mb)
                if idx == ple_lidx: ple_mod.active_slice = (s, e)
                pe, mq, ml = q4b.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, max_bs)
                xs = X_ckpts[idx][s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                dum = torch.zeros((e - s, 512), device=device, dtype=torch.long)
                out = blk(xs, position_embeddings=pe, attention_mask=mq, conv_mask=ml, cache=None, ple_input_ids=dum)
                gs = G_g[s:e]
                sc = 1.0 / max(float(gs.pow(2).mean().sqrt().item()), 1e-12)
                out.backward((gs * sc).to(torch.bfloat16))
                G_g[s:e].copy_(torch.nan_to_num(xs.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0))
                inv_sc = 1.0 / sc
                if s == 0:
                    acc_u = {k: p.grad.detach().float() * inv_sc for k, p in act_unq.items() if p.grad is not None}
                    acc_sd = {k: t.grad.detach().float() * inv_sc for k, t in act_sd.items() if t.grad is not None}
                    acc_sdm = {k: t.grad.detach().float() * inv_sc for k, t in act_sdm.items() if t.grad is not None}
                else:
                    for k, p in act_unq.items():
                        if p.grad is not None: acc_u[k].add_(p.grad.detach().float(), alpha=inv_sc)
                    for k, t in act_sd.items():
                        if t.grad is not None: acc_sd[k].add_(t.grad.detach().float(), alpha=inv_sc)
                    for k, t in act_sdm.items():
                        if t.grad is not None: acc_sdm[k].add_(t.grad.detach().float(), alpha=inv_sc)
                for d_a in (act_unq, act_sd, act_sdm):
                    for t in d_a.values(): t.grad = None
                del xs, out

            sq = sum(float(g.pow(2).sum().item()) for g in list(acc_u.values()) + list(acc_sd.values()) + list(acc_sdm.values()))
            clip = min(1.0, 1.0 / (math.sqrt(max(sq, 1e-24)) + 1e-12))
            for k, g in acc_u.items():
                mc, vc = ld["unq_opt"][k]
                lr_u = lr_sm if ("dt_bias" in k or "A_log" in k) else (8e-5 * lr_m if "conv1d" in k else lr_nm)
                tkr.adamw_anchored_step_gpu(ld["unq"][k], g.mul_(clip), mc, vc, step, lr_u, anchor_wd=0.02, anchor_target_cpu=ld["unq_init"][k], rms_eps_ratio=0.25)
            for (kind, k), g in acc_sd.items():
                qm = ld["dense_q"][k] if kind == "dense" else ld["moe_q"][k]
                tkr.adamw_anchored_step_gpu(qm["s_d"], g.mul_(clip), qm["m_d"], qm["v_d"], step, lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.30, clamp_range=(0.50, 1.50))
            for (kind, k), g in acc_sdm.items():
                qm = ld["dense_q"][k] if kind == "dense" else ld["moe_q"][k]
                tkr.adamw_anchored_step_gpu(qm["s_dm"], g.mul_(clip), qm["m_dm"], qm["v_dm"], step, lr_sc, anchor_wd=0.02, anchor_scalar=1.0, rms_eps_ratio=0.30, clamp_range=(0.50, 1.50))
            del blk, act_unq, act_sd, act_sdm, acc_u, acc_sd, acc_sdm
        del G_g

        if args.ema_decay > 0.0:
            if step <= args.steps // 2 or ema_snap is None:
                ema_snap = take_snap()
            else:
                de, ae = args.ema_decay, 1.0 - args.ema_decay
                ema_snap["out_hc_norm"].mul_(de).add_(out_hc_norm, alpha=ae)
                for ld, (ue, dse, mse) in zip(layers_data, ema_snap["layers"]):
                    for k, v in ld["unq"].items(): ue[k].mul_(de).add_(v, alpha=ae)
                    for k, q in ld["dense_q"].items():
                        dse[k][0].mul_(de).add_(q["s_d"], alpha=ae)
                        if dse[k][1] is not None: dse[k][1].mul_(de).add_(q["s_dm"], alpha=ae)
                    for k, q in ld["moe_q"].items():
                        mse[k][0].mul_(de).add_(q["s_d"], alpha=ae)
                        if mse[k][1] is not None: mse[k][1].mul_(de).add_(q["s_dm"], alpha=ae)

        val_msg = ""
        if step % args.eval_every == 0 or step == args.steps:
            vf = eval_split(val_emb, ple_val, val_idx, val_lp)
            tag = ""
            if vf < best_val:
                best_val = vf; best_snap = take_snap(); tag = " *BEST*"
            val_msg = f" | val_KL={vf:.6f}{tag}"
        print(f"Step {step:2d}/{args.steps} | tr_KL={tr_kl:.6f}{val_msg} | {time.perf_counter()-ts0:.1f}s")

    if ema_snap is not None:
        restore_snap(ema_snap)
        ev = eval_split(val_emb, ple_val, val_idx, val_lp)
        print(f"[Scale Soup EMA] val_KL={ev:.6f} vs best_single={best_val:.6f}")
        if ev < best_val:
            best_val = ev; best_snap = ema_snap

    restore_snap(best_snap)
    fin_wt = eval_split(wt_emb, ple_wt, wt_idx, wt_lp)
    print(f"[Final Qwen4 v6] FineWeb Val KL: {base_fw:.6f} -> {best_val:.6f} | WikiText-2 12c KL: {base_wt:.6f} -> {fin_wt:.6f}")

    shutil.copy2(args.in_gguf, args.out_gguf)
    with open(args.out_gguf, "r+b") as fp:
        _, _, off_on = tmap["output_hc_norm.weight"]
        fp.seek(data_start + off_on)
        fp.write((out_hc_norm + 1.0).float().contiguous().numpy().tobytes())
        vp_c = v_perm.cpu()
        for ld in layers_data:
            for pname, (gname, gt, om, uhp) in ld["write_specs"].items():
                val = ld["unq"][pname].float()
                if om == "neg_exp": g_out = -val[hperm_cpu].exp()
                elif om == "conv1d_vperm":
                    vc = val.squeeze(1)
                    g_out = torch.cat([vc[:qk_rows], vc[qk_rows:][vp_c]], dim=0)
                else:
                    g_out = val + float(om)
                    if uhp: g_out = g_out[hperm_cpu]
                _, _, og = tmap[gname]
                fp.seek(data_start + og)
                fp.write(g_out.float().contiguous().numpy().tobytes())
            for dct in (ld["dense_q"], ld["moe_q"]):
                for qm in dct.values():
                    raw_out = apply_scales_to_raw_q4(
                        qm["raw"], qm["fmt"], qm["s_d"], qm["s_dm"],
                        qm["d_orig"], qm["dm_orig"], qm["d_off"], qm["dm_off"],
                    )
                    _, _, oq = tmap[qm["gname"]]
                    fp.seek(data_start + oq)
                    fp.write(raw_out.contiguous().numpy().tobytes())
    print(f"DONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter()-t_all0)/60:.2f} min!")


if __name__ == "__main__":
    main()
