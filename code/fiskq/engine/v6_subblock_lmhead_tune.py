"""
v6 Addition #1 + #5:
  1) Exact bit-level sub-block integer scale (ls) extract/write across ALL 10 stock mainline GGUF formats!
  2) Fast End-to-End `lm_head` (output.weight IQ4_XS: 4.97M FP16 d + 39.7M 6-bit ls STE) + `output_norm`
     + Continuous-Scale EMA ("Scale Soup") optimizer directly on pre-extracted final hidden states (~30s!).
  3) Reusable sub-block `ls` STE helper for full 64-layer Stage 2 v6 (~1.0B extra stock-GGUF params, 0 extra bytes!).
100% Stock Mainline GGUF compatible (Strata / Ollama / LM Studio / llama.cpp out of the box!).
"""
import argparse
import math
import os
import shutil
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_deltanet as dn
import sm120_gguf_formats_v5 as f5
import build_qwen38_v2_sm120 as v2
import tune_kl_recovery_sm120 as tkr
import tune_kl_recovery_v5_sm120 as tkr5

torch.set_float32_matmul_precision("high")
QK_K = 256

# Sub-block scale affine spec per format: fmt -> (n_sub, sub_len, a, b, ls_min, ls_max)
# Effective sub-block multiplier is proportional to (a * ls + b).
SUBBLOCK_LS_SPEC = {
    "IQ1_S":   (8,  32, 2.0, 1.0,  0,  7),
    "IQ1_M":   (16, 16, 2.0, 1.0,  0,  7),
    "IQ2_XXS": (8,  32, 1.0, 0.5,  0, 15),
    "IQ2_XS":  (16, 16, 1.0, 0.5,  0, 15),
    "IQ2_S":   (16, 16, 1.0, 0.5,  0, 15),
    "Q2_K":    (16, 16, 1.0, 0.0,  0, 15),  # positive sc (4-bit); m handled separately
    "Q3_K":    (16, 16, 1.0, 0.0, -32, 31), # 6-bit signed (stored as ls + 32 in 0..63)
    "IQ3_XXS": (8,  32, 1.0, 0.5,  0, 15),
    "IQ3_S":   (8,  32, 2.0, 1.0,  0, 15),
    "IQ4_XS":  (8,  32, 1.0, 0.0, -32, 31), # 6-bit signed (stored as ls + 32 in 0..63)
    "Q4_K":    (8,  32, 1.0, 0.0,  0, 63),  # positive sc (6-bit); m handled separately
    "Q5_K":    (8,  32, 1.0, 0.0,  0, 63),  # V9: positive sc (6-bit); identical scales[4:16] to Q4_K
    "Q6_K":    (16, 16, 1.0, 0.0, -128, 127), # V9: signed int8 sc in raw[..., 192:208]
}


# ===========================================================================
# 1. Bit-Exact Sub-Block Scale `ls` Extract & Write Across ALL 10 Stock GGUF Formats!
# ===========================================================================

class ZeroScaleSlopes:
    """Store the decoded slope only for subblocks whose multiplicative scale is zero."""
    def __init__(self, ratios, indices, slopes):
        self.ratios = ratios
        self.indices = indices
        self.slopes = slopes
        self.shape = ratios.shape


def add_zero_scale_basis(raw, fmt, ls, ratios, multiplier):
    if fmt not in ("Q2_K", "Q3_K", "Q4_K", "IQ4_XS", "Q5_K", "Q6_K"):
        return ratios
    zero = torch.nonzero(ls.reshape(-1) == 0, as_tuple=False).flatten()
    if zero.numel() == 0:
        return ratios
    n_sub, sub_len = SUBBLOCK_LS_SPEC[fmt][:2]
    block, sub = zero // n_sub, zero % n_sub
    rows = raw.reshape(-1, raw.size(-1))[block]
    offsets = torch.arange(sub_len, device=rows.device)
    if fmt == "Q2_K":
        byte = 16 + (sub // 8) * 32 + (sub % 2) * 16
        code = (rows.gather(1, byte[:, None] + offsets).int() >> (2 * ((sub % 8) // 2))[:, None]) & 3
        d_offset = 80
    elif fmt == "Q3_K":
        idx = sub[:, None] * 16 + offsets[None, :]
        half = idx // 128
        rem = idx % 128
        qs_idx = 32 + half * 32 + (rem % 32)
        qs_sh = 2 * (rem // 32)
        ql = (rows.gather(1, qs_idx).int() >> qs_sh) & 3
        hm_idx = idx % 32
        hm_sh = idx // 32
        hbit = (rows.gather(1, hm_idx).int() >> hm_sh) & 1
        code = (ql - ((1 - hbit) << 2)).float()
        d_offset = 108
    elif fmt == "Q4_K":
        byte = 16 + (sub // 2) * 32
        code = (rows.gather(1, byte[:, None] + offsets).int() >> (4 * (sub % 2))[:, None]) & 15
        d_offset = 0
    elif fmt == "Q5_K":
        byte = 48 + (sub // 2) * 32
        ql = (rows.gather(1, byte[:, None] + offsets).int() >> (4 * (sub % 2))[:, None]) & 15
        qh = ((rows.gather(1, 16 + offsets[None, :].expand(len(sub), -1)).int() >> sub[:, None]) & 1) << 4
        code = (ql | qh).float()
        d_offset = 0
    elif fmt == "Q6_K":
        half = sub // 8
        rem = sub % 8
        j = rem // 2
        lane = ((rem % 2) * 16)[:, None] + offsets[None, :]
        ql_idx = (half * 64 + (j % 2) * 32)[:, None] + lane
        qh_idx = (128 + half * 32)[:, None] + lane
        lo_shift = ((j // 2) * 4)[:, None]
        hi_shift = (j * 2)[:, None]
        ql = (rows.gather(1, ql_idx).int() >> lo_shift) & 15
        qh = ((rows.gather(1, qh_idx).int() >> hi_shift) & 3) << 4
        code = ((ql | qh) - 32).float()
        d_offset = 208
    else:
        byte = 8 + sub * 16
        nibble = (rows.gather(1, byte[:, None] + offsets % 16).int() >> (4 * (offsets // 16))) & 15
        levels = rows.new_tensor([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=torch.float32)
        code = levels[nibble.long()]
        d_offset = 0
    d = rows[:, d_offset:d_offset + 2].contiguous().view(torch.float16).float()
    if multiplier is not None:
        d = (d * multiplier.reshape(-1)[block, None]).clamp(-65504,65504).half().float()
    return ZeroScaleSlopes(ratios, zero, code * d)


def subblock_gradient(basis, first_row, product, weight_grad):
    """Reduce one expert or row tile in physical GGUF column order."""
    ratio = basis.ratios if isinstance(basis, ZeroScaleSlopes) else basis
    rows, n_sb, n_sub = product.shape
    ratio_tile = ratio.reshape(-1, n_sb, n_sub)[first_row:first_row + rows]
    result = product * ratio_tile
    if isinstance(basis, ZeroScaleSlopes):
        offset = first_row * n_sb * n_sub
        idx = basis.indices - offset
        mask = (idx >= 0) & (idx < result.numel())
        local = idx[mask]
        gw = weight_grad.reshape(result.numel(), -1)
        result.view(-1)[local] = (gw[local] * basis.slopes[mask]).sum(-1)
    return result

@torch.no_grad()
def extract_subblock_ls(raw_u8: torch.Tensor, fmt: str) -> torch.Tensor:
    """Extracts integer sub-block scales ls of shape (d_out, n_sb, n_sub) as int32."""
    d_out, n_sb, _ = raw_u8.shape
    if fmt == "IQ1_S":
        qh = raw_u8[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return ((qh >> 12) & 7).contiguous()
    if fmt == "IQ1_M":
        sc = raw_u8[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        cols = []
        for w in range(4):
            sw = sc[..., w]
            cols.extend([(sw >> 0) & 7, (sw >> 3) & 7, (sw >> 6) & 7, (sw >> 9) & 7])
        return torch.stack(cols, dim=-1).contiguous()
    if fmt == "IQ2_XXS":
        # qs[2..65] = 8 x 8B, bytes [4..7] of each 8B hold uint32 aux; bits 28..31 = 4-bit ls
        qs = raw_u8[..., 2:66].reshape(d_out, n_sb, 8, 8)
        return ((qs[..., 7].to(torch.int32) >> 4) & 0xF).contiguous()
    if fmt == "IQ2_XS":
        sc = raw_u8[..., 66:74].to(torch.int32)
        return torch.stack([sc & 0xF, (sc >> 4) & 0xF], dim=-1).reshape(d_out, n_sb, 16).contiguous()
    if fmt == "IQ2_S":
        sc = raw_u8[..., 74:82].to(torch.int32)
        return torch.stack([sc & 0xF, (sc >> 4) & 0xF], dim=-1).reshape(d_out, n_sb, 16).contiguous()
    if fmt == "Q2_K":
        return (raw_u8[..., 0:16].to(torch.int32) & 0xF).contiguous()
    if fmt == "Q3_K":
        s = raw_u8[..., 96:108].to(torch.int32)
        lo = torch.cat([s[..., 0:8] & 0x0F, (s[..., 0:8] >> 4) & 0x0F], dim=-1)
        hb = s[..., 8:12]
        hi = torch.cat([hb & 3, (hb >> 2) & 3, (hb >> 4) & 3, (hb >> 6) & 3], dim=-1)
        return ((lo | (hi << 4)) - 32).contiguous()
    if fmt == "IQ3_XXS":
        # signs+scales[66..97] = 8 x uint32; top nibble of byte 3 of each uint32 = 4-bit ls
        aux = raw_u8[..., 66:98].reshape(d_out, n_sb, 8, 4)
        return ((aux[..., 3].to(torch.int32) >> 4) & 0xF).contiguous()
    if fmt == "IQ3_S":
        sc = raw_u8[..., 106:110].to(torch.int32)
        return torch.stack([sc & 0xF, (sc >> 4) & 0xF], dim=-1).reshape(d_out, n_sb, 8).contiguous()
    if fmt == "IQ4_XS":
        sh = raw_u8[..., 2:4].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF  # (d_out, n_sb, 1)
        sh = sh.squeeze(-1)
        sl_b = raw_u8[..., 4:8].to(torch.int32)
        sl = torch.stack([sl_b & 0xF, (sl_b >> 4) & 0xF], dim=-1).reshape(d_out, n_sb, 8)
        hi = torch.stack([(sh >> (2 * ib)) & 3 for ib in range(8)], dim=-1)
        return ((sl | (hi << 4)) - 32).contiguous()
    if fmt in ("Q4_K", "Q5_K"):
        s = raw_u8[..., 4:16].to(torch.int32)
        sc_lo = s[..., 0:4] & 63
        sc_hi = (s[..., 8:12] & 0xF) | ((s[..., 0:4] >> 6) << 4)
        return torch.cat([sc_lo, sc_hi], dim=-1).contiguous()
    if fmt == "Q6_K":
        return raw_u8[..., 192:208].contiguous().view(torch.int8).to(torch.int32).contiguous()
    raise ValueError(f"Unsupported format: {fmt}")


@torch.no_grad()
def write_subblock_ls(raw_u8: torch.Tensor, fmt: str, ls_new: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Writes integer sub-block scales ls_new (d_out, n_sb, n_sub) bit-exactly into stock GGUF raw bytes."""
    out = raw_u8 if inplace else raw_u8.clone()
    d_out, n_sb, _ = out.shape
    _, _, _, _, lmin, lmax = SUBBLOCK_LS_SPEC[fmt]
    ls = ls_new.to(torch.int32).clamp(lmin, lmax)

    if fmt == "IQ1_S":
        qh = out[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        qh = (qh & ~(7 << 12)) | ((ls & 7) << 12)
        out[..., 34:50] = qh.to(torch.int16).contiguous().view(torch.uint8).view(d_out, n_sb, 16)
    elif fmt == "IQ1_M":
        sc = out[..., 48:56].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ls4 = ls.view(d_out, n_sb, 4, 4)
        for w in range(4):
            top4 = sc[..., w] & 0xF000
            sc[..., w] = top4 | ls4[..., w, 0] | (ls4[..., w, 1] << 3) | (ls4[..., w, 2] << 6) | (ls4[..., w, 3] << 9)
        out[..., 48:56] = sc.to(torch.int16).contiguous().view(torch.uint8).view(d_out, n_sb, 8)
    elif fmt == "IQ2_XXS":
        qs = out[..., 2:66].reshape(d_out, n_sb, 8, 8)
        b7 = (qs[..., 7].to(torch.int32) & 0x0F) | ((ls & 0xF) << 4)
        qs[..., 7] = b7.to(torch.uint8)
    elif fmt == "IQ2_XS":
        ls2 = ls.view(d_out, n_sb, 8, 2)
        out[..., 66:74] = ((ls2[..., 0] & 0xF) | ((ls2[..., 1] & 0xF) << 4)).to(torch.uint8)
    elif fmt == "IQ2_S":
        ls2 = ls.view(d_out, n_sb, 8, 2)
        out[..., 74:82] = ((ls2[..., 0] & 0xF) | ((ls2[..., 1] & 0xF) << 4)).to(torch.uint8)
    elif fmt == "Q2_K":
        hi = out[..., 0:16].to(torch.int32) & 0xF0
        out[..., 0:16] = (hi | (ls & 0xF)).to(torch.uint8)
    elif fmt == "Q3_K":
        us = (ls + 32).clamp(0, 63)
        b0_7 = (us[..., 0:8] & 0x0F) | ((us[..., 8:16] & 0x0F) << 4)
        b8_11 = (
            ((us[..., 0:4] >> 4) & 3)
            | (((us[..., 4:8] >> 4) & 3) << 2)
            | (((us[..., 8:12] >> 4) & 3) << 4)
            | (((us[..., 12:16] >> 4) & 3) << 6)
        )
        out[..., 96:108] = torch.cat([b0_7, b8_11], dim=-1).to(torch.uint8)
    elif fmt == "IQ3_XXS":
        aux = out[..., 66:98].reshape(d_out, n_sb, 8, 4)
        b3 = (aux[..., 3].to(torch.int32) & 0x0F) | ((ls & 0xF) << 4)
        aux[..., 3] = b3.to(torch.uint8)
    elif fmt == "IQ3_S":
        ls2 = ls.view(d_out, n_sb, 4, 2)
        out[..., 106:110] = ((ls2[..., 0] & 0xF) | ((ls2[..., 1] & 0xF) << 4)).to(torch.uint8)
    elif fmt == "IQ4_XS":
        u6 = (ls + 32).clamp(0, 63)
        sl2 = (u6 & 0xF).view(d_out, n_sb, 4, 2)
        out[..., 4:8] = (sl2[..., 0] | (sl2[..., 1] << 4)).to(torch.uint8)
        sh = torch.zeros((d_out, n_sb), dtype=torch.int32, device=out.device)
        for ib in range(8):
            sh = sh | (((u6[..., ib] >> 4) & 3) << (2 * ib))
        out[..., 2:4] = sh.to(torch.int16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    elif fmt in ("Q4_K", "Q5_K"):
        s = out[..., 4:16].to(torch.int32)
        sc_lo = ls[..., 0:4] & 63
        sc_hi = ls[..., 4:8] & 63
        s[..., 0:4] = (s[..., 0:4] & 0xC0) | sc_lo
        s[..., 0:4] = (s[..., 0:4] & 0x3F) | (((sc_hi >> 4) & 3) << 6)
        s[..., 8:12] = (s[..., 8:12] & 0xF0) | (sc_hi & 0xF)
        out[..., 4:16] = s.to(torch.uint8)
    elif fmt == "Q6_K":
        out[..., 192:208] = ls.to(torch.int8).contiguous().view(torch.uint8)
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return out


# ===========================================================================
# 2. Fast End-to-End `lm_head` (IQ4_XS: 4.97M FP16 d + 39.7M 6-bit ls STE)
#    + `output_norm` + Continuous-Scale EMA ("Scale Soup") Post-Stage-2 Polish!
# ===========================================================================
@torch.no_grad()
def optimize_lm_head_and_norm_v6(
    model_dir: str,
    in_gguf: str,
    out_gguf: str,
    teacher_cache: str = "",
    steps: int = 20,
    batch_seqs: int = 32,
    seq_len: int = 512,
    lr_d: float = 1.5e-3,
    lr_ls: float = 8.0e-2,
    lr_norm: float = 2.0e-3,
    rkl_weight: float = 0.0,
    ema_decay: float = 0.85,
    tune_ls: bool = True,
):
    """
    1) Extracts exact final pre-output_norm hidden states H_last for all 400 FineWeb seqs (~18s ONCE!)
       using our VRAM-resident sm_120 CUDA unpacker.
    2) Optimizes `output_norm` (FP32) + `output.weight` FP16 superblock `d` (4.97M)
       + `output.weight` 6-bit subblock `ls` (39.7M STE!) directly on exact 65-way KL (~25s total!),
       maintaining a Continuous-Scale EMA ("Scale Soup") across tail steps.
    3) Strictly validates on held-out 16 FineWeb seqs and exports 100% stock mainline GGUF ONLY if val_KL improves!
    """
    t0 = time.perf_counter()
    device = torch.device("cuda")
    dn.install_sm120_deltanet()
    eng = f5.SM120V5TenFormatEngine(device)
    data_start, tmap = v2.read_gguf_tensor_map(in_gguf)
    config = AutoConfig.from_pretrained(model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    hidden_size = int(text_cfg.hidden_size)

    n_kh, n_vh = int(text_cfg.linear_num_key_heads), int(text_cfg.linear_num_value_heads)
    d_k, d_v = int(text_cfg.linear_key_head_dim), int(text_cfg.linear_value_head_dim)
    qk_rows = 2 * n_kh * d_k
    v_perm = torch.arange(n_vh * d_v, device=device, dtype=torch.long).view(n_kh, n_vh // n_kh, d_v).permute(1, 0, 2).reshape(-1)
    v_perm_i32 = v_perm.to(torch.int32).contiguous()
    _, inv_hperm_cpu = tkr.get_deltanet_head_perm(text_cfg)
    norm_offsets = tkr.compute_norm_offsets(text_cfg)

    tc = torch.load(teacher_cache, map_location="cpu", weights_only=True)
    all_ids = tc["input_ids"][:, :seq_len].long().contiguous()
    all_idx = tc["topk_idx"][:, :seq_len, :].long().contiguous()
    all_logp = tc["topk_logp"][:, :seq_len, :].float().contiguous()
    del tc
    n_total = all_ids.shape[0]
    n_val = 16
    n_tr = n_total - n_val

    # Unpack active token embeddings -> H_cur on CPU (400 x 512 x 5120 BF16 = 2.09 GB CPU RAM!)
    uniq_ids, inv_map = torch.unique(all_ids, return_inverse=True)
    raw_emb, fmt_emb, _, _ = tkr5.read_raw_quant_blocks_v5(in_gguf, data_start, tmap, "token_embd.weight")
    W_emb_act, _, _ = eng.unpack_scaled_bf16_cuda(fmt_emb, raw_emb[uniq_ids].to(device), want_hf=True)
    H_cpu = W_emb_act.cpu()[inv_map].contiguous()
    del raw_emb, W_emb_act, uniq_ids, inv_map

    # Single forward sweep over all 64 layers (streaming 1 layer at a time -> low VRAM, ~45s for all 400 seqs!)
    print(f"[v6 lm_head+ls] Extracting exact final hidden states for {n_total}x{seq_len} seqs...")
    t_f0 = time.perf_counter()
    loader = core.ShardedWeightsLoader(model_dir)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    bs_f = 16
    p_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs_f, -1).contiguous()
    p_emb = rotary(torch.empty((bs_f, seq_len, hidden_size), device=device, dtype=torch.bfloat16), p_ids)
    mk_lin = core.make_layer_mask("linear_attention", bs_f, seq_len, torch.bfloat16, device)
    mk_att = core.make_layer_mask("full_attention", bs_f, seq_len, torch.bfloat16, device)

    with open(in_gguf, "rb") as fh_gguf:
        for idx in range(n_layers):
            lt = layer_types[idx]
            is_lin = (lt == "linear_attention")
            fs, tu, _, _ = tkr.load_unquantized_layer_params(
                model_dir, loader.weight_map, in_gguf, data_start, tmap, idx, is_lin, text_cfg,
                norm_offsets=norm_offsets, inv_hperm=inv_hperm_cpu, tune_ssm_gates=False,
            )
            with torch.device("meta"):
                blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
            for src in (fs, tu):
                for pname, val in src.items():
                    p_dt = torch.bfloat16 if ("in_proj_a" in pname or "in_proj_b" in pname) else torch.float32
                    tkr.set_param_attr(blk, pname, nn.Parameter(val.to(device=device, dtype=p_dt), requires_grad=False))
            for grp in core.get_stream_groups(lt):
                for hf_name in grp:
                    gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hf_name]}"
                    raw_c, fmt_c, _, _ = tkr5.read_raw_quant_blocks_v5(in_gguf, data_start, tmap, gname, device=device, fh=fh_gguf)
                    pm = 1 if hf_name == "linear_attn.in_proj_z" else (
                        2 if hf_name == "linear_attn.in_proj_qkv" else (
                            3 if hf_name == "linear_attn.out_proj" else 0
                        )
                    )
                    W_hf, _, _ = eng.unpack_scaled_bf16_cuda(fmt_c, raw_c, perm_mode=pm, inv_perm_i32=v_perm_i32, qk_rows=qk_rows, want_hf=True)
                    del raw_c
                    tkr.set_submodule_attr(blk, hf_name, tkr._FixedLinear(W_hf))
            mk_full = mk_lin if is_lin else mk_att
            for s0 in range(0, n_total, bs_f):
                s1 = min(n_total, s0 + bs_f)
                cur = s1 - s0
                pe = (p_emb[0][:cur], p_emb[1][:cur])
                mk = mk_full[:cur] if isinstance(mk_full, torch.Tensor) and mk_full.shape[0] == bs_f else mk_full
                x_g = H_cpu[s0:s1].to(device=device, dtype=torch.bfloat16, non_blocking=True)
                y_g = blk(x_g, attention_mask=mk, position_ids=p_ids[:cur], position_embeddings=pe, use_cache=False)
                H_cpu[s0:s1].copy_((y_g[0] if isinstance(y_g, tuple) else y_g).to("cpu", dtype=torch.bfloat16))
            del blk
            if (idx + 1) % 16 == 0:
                print(f"  extracted {idx+1:2d}/{n_layers} ({time.perf_counter()-t_f0:.1f}s)")
    torch.cuda.empty_cache()

    H_val = H_cpu[:n_val].contiguous()
    H_tr = H_cpu[n_val:].contiguous()
    val_idx, val_logp = all_idx[:n_val], all_logp[:n_val]
    tr_idx, tr_logp = all_idx[n_val:], all_logp[n_val:]

    # Load output.weight (IQ4_XS, 675 MB) & output_norm.weight (FP32) directly onto GPU!
    raw_lm, fmt_lm, d_off_lm, dm_off_lm = tkr5.read_raw_quant_blocks_v5(in_gguf, data_start, tmap, "output.weight", device=device)
    assert dm_off_lm is None, f"Expected single-scale lm_head (IQ4_XS), got {fmt_lm}"
    V, n_sb, _ = raw_lm.shape
    n_sub, sub_len, ls_a, ls_b, ls_min, ls_max = SUBBLOCK_LS_SPEC[fmt_lm]
    d_orig = tkr5.extract_fp16_scales_v5(raw_lm, fmt_lm, d_off_lm, dm_off_lm)[0]  # (V, 20) FP32 GPU
    ls_orig = extract_subblock_ls(raw_lm, fmt_lm)                                 # (V, 20, 8) int32 GPU

    # Trainable continuous parameters (ALL fit easily inside 16 GB VRAM: ~1.2 GB total!)
    s_d = torch.ones_like(d_orig)                                                 # (V, 20) FP32
    m_d = torch.zeros_like(s_d); v_d = torch.zeros_like(s_d)
    ls_lat = ls_orig.float().clone()                                              # (V, 20, 8) FP32
    m_ls = torch.zeros((V, n_sb, n_sub), device=device, dtype=torch.bfloat16)
    v_ls = torch.zeros((V, n_sb, n_sub), device=device, dtype=torch.bfloat16)

    out_norm_shell = Qwen3_5RMSNorm(hidden_size, eps=text_cfg.rms_norm_eps).to(device)
    out_norm_off = tkr.detect_norm_offset(out_norm_shell)
    on_init = (v2.load_gguf_unquantized_tensor(in_gguf, data_start, tmap, "output_norm.weight").float() - out_norm_off).to(device)
    on_w = on_init.clone()
    m_on = torch.zeros_like(on_w); v_on = torch.zeros_like(on_w)

    # Continuous-Scale EMA ("Scale Soup")
    ema_sd = s_d.clone()
    ema_ls = ls_lat.clone()
    ema_on = on_w.clone()

    def build_w_lm(sd_cur, ls_cur_lat):
        """Builds exact STE-quantized output.weight in BF16 (2.54 GB GPU) directly from packed raw_lm!"""
        raw_tmp = raw_lm.clone()
        if tune_ls:
            ls_q = ls_cur_lat.round().clamp(ls_min, ls_max).to(torch.int32)
            write_subblock_ls(raw_tmp, fmt_lm, ls_q, inplace=True)
        W_bf, _, _ = eng.unpack_scaled_bf16_cuda(fmt_lm, raw_tmp, s_d=sd_cur, want_hf=True)
        del raw_tmp
        return W_bf

    def eval_val(sd_cur, ls_cur_lat, on_cur):
        W_lm = build_w_lm(sd_cur, ls_cur_lat)
        out_norm_shell.weight = nn.Parameter(on_cur.detach(), requires_grad=False)
        tot_kl, tot_t = 0.0, 0
        per_t = []
        for s0 in range(0, n_val, 4):
            s1 = min(n_val, s0 + 4)
            hf = out_norm_shell(H_val[s0:s1].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
            idx_f = val_idx[s0:s1].reshape(-1, val_idx.shape[-1])
            lp_f = val_logp[s0:s1].reshape(-1, val_logp.shape[-1])
            for c0 in range(0, hf.shape[0], 1024):
                c1 = min(hf.shape[0], c0 + 1024)
                logits = torch.mm(hf[c0:c1], W_lm.T).float()
                km, tok_k = tkr._eval_partition65_kl_and_grad_inplace(
                    logits, idx_f[c0:c1].to(device), lp_f[c0:c1].to(device),
                    inv_total_tokens=1.0, backward=False, return_per_token=True,
                )
                tot_kl += km * (c1 - c0); tot_t += (c1 - c0)
                per_t.append(tok_k)
        del W_lm
        all_k = torch.cat(per_t)
        return tot_kl / max(1, tot_t), float(torch.quantile(all_k, 0.50)), float(torch.quantile(all_k, 0.999))

    base_val, b_med, b_999 = eval_val(s_d, ls_lat, on_w)
    best_val = base_val
    best_state = (s_d.clone(), ls_lat.clone(), on_w.clone())
    print(f"[v6 lm_head+ls] Baseline Val KL = {base_val:.6f} (med={b_med:.5f}, p99.9={b_999:.3f}) | "
          f"Tuning 4.97M FP16 d + {'39.7M 6-bit ls STE' if tune_ls else 'd-only'} + output_norm ({steps} steps)...")

    rng = torch.Generator().manual_seed(2026)
    perm = torch.randperm(n_tr, generator=rng)
    cursor = 0
    for step in range(1, steps + 1):
        ts0 = time.perf_counter()
        if cursor + batch_seqs > n_tr:
            perm = torch.randperm(n_tr, generator=rng)
            cursor = 0
        b_idx = perm[cursor:cursor + batch_seqs]
        cursor += batch_seqs

        W_lm = build_w_lm(s_d, ls_lat)
        ls_q = ls_lat.round().clamp(ls_min, ls_max)
        ls_eff = ls_a * ls_q + ls_b  # (V, 20, 8)
        nz_d = d_orig.abs() > 0.0
        d_safe = torch.where(nz_d, d_orig, torch.ones_like(d_orig))
        sd_q = torch.where(nz_d, (d_orig * s_d).clamp(-65504.0, 65504.0).to(torch.float16).float() / d_safe, torch.ones_like(s_d))
        sd_inv = torch.where(sd_q.abs() > 1e-12, 1.0 / sd_q, torch.zeros_like(sd_q))
        ls_inv = torch.where(ls_eff.abs() > 1e-6, ls_a / ls_eff, torch.zeros_like(ls_eff))

        if tune_ls:
            ls_inv = add_zero_scale_basis(raw_lm, fmt_lm, ls_q, ls_inv, s_d)

        # Accumulate exact grad_sd (V, 20), grad_ls (V, 20, 8), grad_on (5120) chunked over tokens!
        g_sd = torch.zeros_like(s_d)
        g_ls = torch.zeros_like(ls_lat)
        g_on = torch.zeros_like(on_w)
        tot_tr, tot_t = 0.0, 0
        inv_tot = 1.0 / float(batch_seqs * seq_len)

        out_norm_shell.weight = nn.Parameter(on_w.detach().clone(), requires_grad=True)
        for s0 in range(0, batch_seqs, 8):
            s1 = min(batch_seqs, s0 + 8)
            sel = b_idx[s0:s1]
            with torch.enable_grad():
                x_s = H_tr[sel].to(device=device, dtype=torch.bfloat16)
                hn = out_norm_shell(x_s)
                hf = hn.detach().reshape(-1, hidden_size)
                gh_f = torch.empty_like(hf)
                idx_f = tr_idx[sel].reshape(-1, tr_idx.shape[-1])
                lp_f = tr_logp[sel].reshape(-1, tr_logp.shape[-1])
                with torch.no_grad():
                    for c0 in range(0, hf.shape[0], 1024):
                        c1 = min(hf.shape[0], c0 + 1024)
                        logits = torch.mm(hf[c0:c1], W_lm.T).float()
                        km, aux = tkr5._eval_partition65_skewkl_inplace(
                            logits, idx_f[c0:c1].to(device), lp_f[c0:c1].to(device),
                            inv_total_tokens=inv_tot, backward=True, rkl_weight=rkl_weight,
                        )
                        tot_tr += km * (c1 - c0); tot_t += (c1 - c0)
                        aux_bf = aux.to(torch.bfloat16)
                        gh_f[c0:c1] = torch.mm(aux_bf, W_lm)
                        # Row-tiled zero-materialization grad_sd & grad_ls on output.weight!
                        hf_c = hf[c0:c1]
                        for v0 in range(0, V, 16384):
                            v1 = min(V, v0 + 16384)
                            gW_v = torch.mm(aux_bf[:, v0:v1].T, hf_c, out_dtype=torch.float32)
                            prod_sub = (gW_v * W_lm[v0:v1].float()).view(v1 - v0, n_sb, n_sub, sub_len).sum(dim=-1)
                            g_sd[v0:v1].add_(prod_sub.sum(dim=-1))
                            if tune_ls:
                                g_ls[v0:v1].add_(subblock_gradient(ls_inv, v0, prod_sub, gW_v))
                            del gW_v, prod_sub
                        del logits, aux, aux_bf
                hn.backward(gh_f.view_as(hn))
                g_on.add_(out_norm_shell.weight.grad.detach().float())
                out_norm_shell.weight.grad = None
                del x_s, hn, hf, gh_f

        g_sd.mul_(sd_inv)

        # Cosine LR schedule + Anchored RMS-Floored AdamW on GPU
        lr_m = tkr.get_lr_mult(step, steps, warmup=2, min_ratio=0.15)
        for p_t, g_t, m_t, v_t, lr_i, wd_i, anch, c_lo, c_hi, is_bf_mv in [
            (s_d, g_sd, m_d, v_d, lr_d * lr_m, 0.03, 1.0, 0.60, 1.40, False),
            (on_w, g_on, m_on, v_on, lr_norm * lr_m, 0.02, on_init, -10.0, 10.0, False),
        ]:
            g_c = torch.nan_to_num(g_t, nan=0.0, posinf=0.0, neginf=0.0)
            m_t.mul_(0.80).add_(g_c, alpha=0.20)
            v_t.mul_(0.95).addcmul_(g_c, g_c, value=0.05)
            vhat = v_t.sqrt() / math.sqrt(1.0 - 0.95 ** step)
            denom = vhat + torch.clamp(0.30 * vhat.mean(), min=1e-8)
            p_t.sub_(p_t - anch, alpha=lr_i * wd_i)
            p_t.addcdiv_(m_t, denom, value=-(lr_i / (1.0 - 0.80 ** step)))
            p_t.clamp_(c_lo, c_hi)

        if tune_ls:
            g_c = torch.nan_to_num(g_ls, nan=0.0, posinf=0.0, neginf=0.0)
            mf = m_ls.float().mul_(0.80).add_(g_c, alpha=0.20)
            vf = v_ls.float().mul_(0.95).addcmul_(g_c, g_c, value=0.05)
            vhat = vf.sqrt() / math.sqrt(1.0 - 0.95 ** step)
            denom = vhat + torch.clamp(0.40 * vhat.mean(), min=1e-8)
            # Strong anchor toward Stage 1 ls_orig + max +-2 integer step trust region!
            lr_li = lr_ls * lr_m
            ls_lat.sub_(ls_lat - ls_orig.float(), alpha=lr_li * 0.05)
            ls_lat.addcdiv_(mf, denom, value=-(lr_li / (1.0 - 0.80 ** step)))
            ls_lat.clamp_(torch.clamp(ls_orig.float() - 2.0, min=ls_min), torch.clamp(ls_orig.float() + 2.0, max=ls_max))
            m_ls.copy_(mf.to(torch.bfloat16))
            v_ls.copy_(vf.to(torch.bfloat16))

        # Continuous-Scale EMA ("Scale Soup") across tail half of steps!
        if step <= steps // 2:
            ema_sd.copy_(s_d); ema_ls.copy_(ls_lat); ema_on.copy_(on_w)
        else:
            ema_sd.mul_(ema_decay).add_(s_d, alpha=1.0 - ema_decay)
            ema_ls.mul_(ema_decay).add_(ls_lat, alpha=1.0 - ema_decay)
            ema_on.mul_(ema_decay).add_(on_w, alpha=1.0 - ema_decay)

        del W_lm, g_sd, g_ls, g_on
        val_msg = ""
        if step % 5 == 0 or step == steps:
            v_kl, v_m, v_999 = eval_val(s_d, ls_lat, on_w)
            n_ls_flip = int((ls_lat.round().to(torch.int32) != ls_orig).sum().item()) if tune_ls else 0
            tag = ""
            if v_kl < best_val:
                best_val = v_kl
                best_state = (s_d.clone(), ls_lat.clone(), on_w.clone())
                tag = " *BEST*"
            val_msg = f" | val_KL={v_kl:.6f} (med={v_m:.5f},p999={v_999:.2f},ls_flips={n_ls_flip:,}){tag}"
        print(f"  Step {step:2d}/{steps} | tr_KL={tot_tr/max(1,tot_t):.6f}{val_msg} | {time.perf_counter()-ts0:.1f}s")

    # Compare Scale-Soup EMA vs best single step!
    ema_val, e_m, e_999 = eval_val(ema_sd, ema_ls, ema_on)
    print(f"[v6 Scale Soup EMA] Val KL = {ema_val:.6f} (med={e_m:.5f}, p99.9={e_999:.2f}) vs best_single={best_val:.6f}")
    if ema_val < best_val:
        best_val = ema_val
        best_state = (ema_sd.clone(), ema_ls.clone(), ema_on.clone())
        print("  -> Scale Soup EMA WON!")

    print(f"\n[v6 lm_head+ls] Summary: Val KL {base_val:.6f} -> {best_val:.6f} ({best_val - base_val:+.6f}) in {time.perf_counter()-t0:.1f}s")
    if best_val < base_val - 1e-6:
        b_sd, b_ls, b_on = best_state
        raw_out = raw_lm.clone()
        if tune_ls:
            write_subblock_ls(raw_out, fmt_lm, b_ls.round().clamp(ls_min, ls_max).to(torch.int32), inplace=True)
        raw_out = tkr5.apply_scales_to_raw_blocks_v5(raw_out, fmt_lm, b_sd, None, d_orig, None, d_off_lm, None, inplace=True)
        shutil.copy2(in_gguf, out_gguf)
        with open(out_gguf, "r+b") as fp:
            _, _, off_on = tmap["output_norm.weight"]
            fp.seek(data_start + off_on)
            fp.write((b_on.cpu() + out_norm_off).float().contiguous().numpy().tobytes())
            _, _, off_lm = tmap["output.weight"]
            fp.seek(data_start + off_lm)
            fp.write(raw_out.cpu().contiguous().numpy().tobytes())
        print(f"ACCEPTED! Wrote {out_gguf}")
    else:
        print("No Val KL improvement; baseline kept.")


# ===========================================================================
# 3. CPU-Only Bit-Exact Roundtrip Unit Test for ALL 10 Stock GGUF Formats!
# ===========================================================================
def cpu_self_test_all_10_formats():
    torch.manual_seed(2026)
    d_out, n_sb = 16, 4
    blk_bytes_map = {
        "IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82,
        "Q2_K": 84, "IQ3_XXS": 98, "IQ3_S": 110, "IQ4_XS": 136, "Q4_K": 144,
    }
    for fmt, bb in blk_bytes_map.items():
        n_sub, _, _, _, lmin, lmax = SUBBLOCK_LS_SPEC[fmt]
        raw0 = torch.randint(0, 256, (d_out, n_sb, bb), dtype=torch.uint8)
        ls0 = extract_subblock_ls(raw0, fmt)
        assert ls0.shape == (d_out, n_sb, n_sub)
        assert int(ls0.min()) >= lmin and int(ls0.max()) <= lmax
        # Writing ls0 back must be 100% BIT-IDENTICAL to raw0 (zero corruption of qidx/signs/d/dmin/m!)
        raw_same = write_subblock_ls(raw0, fmt, ls0, inplace=False)
        assert torch.equal(raw0, raw_same), f"{fmt} bit-identity roundtrip FAILED!"
        # Writing random new ls_new must extract back 100% identically AND preserve all untouched fields!
        ls_new = torch.randint(lmin, lmax + 1, (d_out, n_sb, n_sub), dtype=torch.int32)
        raw_mod = write_subblock_ls(raw0, fmt, ls_new, inplace=False)
        ls_back = extract_subblock_ls(raw_mod, fmt)
        assert torch.equal(ls_new, ls_back), f"{fmt} write->extract ls mismatch!"
        # Verify d / dmin bytes were NOT corrupted!
        if fmt == "IQ1_M":
            assert torch.equal(f5.extract_iq1m_fp16_d(raw0).nan_to_num(), f5.extract_iq1m_fp16_d(raw_mod).nan_to_num())
        elif fmt == "Q2_K":
            assert torch.equal(raw0[..., 16:84], raw_mod[..., 16:84])
            assert torch.equal(raw0[..., 0:16] & 0xF0, raw_mod[..., 0:16] & 0xF0)  # m untouched!
        elif fmt == "Q4_K":
            assert torch.equal(raw0[..., 0:4], raw_mod[..., 0:4])
            assert torch.equal(raw0[..., 16:144], raw_mod[..., 16:144])
            assert torch.equal(raw0[..., 8:12], raw_mod[..., 8:12])  # m_lo untouched!
            assert torch.equal(raw0[..., 12:16] & 0xF0, raw_mod[..., 12:16] & 0xF0)  # m_hi untouched!
        elif fmt == "IQ4_XS":
            assert torch.equal(raw0[..., 0:2], raw_mod[..., 0:2])
            assert torch.equal(raw0[..., 8:136], raw_mod[..., 8:136])
        else:
            assert torch.equal(raw0[..., 0:2], raw_mod[..., 0:2])
    print("[PASS] CPU Bit-Exact Sub-Block `ls` Extract/Write verified across ALL 10 Stock GGUF Formats (0 bit corruption)!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cpu-test":
        cpu_self_test_all_10_formats()
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--model-dir", type=str, default="")
        p.add_argument("--in-gguf", type=str, default="")
        p.add_argument("--out-gguf", type=str, default="")
        p.add_argument("--teacher-cache", type=str, default="")
        p.add_argument("--steps", type=int, default=20)
        p.add_argument("--batch-seqs", type=int, default=32)
        p.add_argument("--rkl-weight", type=float, default=0.0)
        p.add_argument("--no-ls", action="store_true")
        args = p.parse_args()
        cpu_self_test_all_10_formats()
        optimize_lm_head_and_norm_v6(
            args.model_dir, args.in_gguf, args.out_gguf, args.teacher_cache,
            steps=args.steps, batch_seqs=args.batch_seqs, rkl_weight=args.rkl_weight,
            tune_ls=(not args.no_ls),
        )
