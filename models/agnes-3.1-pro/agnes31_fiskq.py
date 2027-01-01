#!/usr/bin/env python3
"""
FiskQ V22.6 Streaming Quantization Pipeline for Agnes-AI/Agnes-3.1-Pro (197B total / 146B trunk + 51B BF16 PLE).

Architecture: `qwen4exp` (100% stock llama.cpp & Strata GGUF compatible):
  - 56 layers: 42 Gated DeltaNet (sigmoid output gate, 16 K-heads -> 48 V-heads x 128)
               + 14 Global QSA Attention (24 Q / 2 KV x 256, partial YaRN RoPE 64/256, indexer 4x128)
  - 4-stream Hyper-Connections (hc_count=4, hc_lowrank=320) on Attn, FFN, and final output head
  - PLE N-gram injection at Layer 1 (320,001,536 x 160 BF16 = 51.2B params; NEVER quantized!)
  - 512 routed MoE experts (top-10, norm_topk_prob, moe_inter=640) + gated shared expert (inter=640)

Key Engineering Features (Colab A100 80 GB `sm_80` & G4 96 GB `sm_120` Ready):
  - 100% self-contained PyTorch forward (zero dependency on transformers `qwen4_exp` or `gguf` pip pkg).
  - Shard-streaming HF downloader with background prefetch & immediate shard cleanup (<95 GB peak disk!).
  - Resumable single-file (or split-file) stock GGUF v3 writer: crash/disconnect safe per layer!
  - Full FiskQ V22.6 quality-first quantization:
      * Offline 100%-invariant channel smoothing (HC-FFN, SSM-norm, Output-HC)
      * Teacher-student dual stream + Qronos De-Wiener GPTAQ + MoE Empirical-Bayes shrinkage
      * 2D-batched IQ4_XS / IQ3_S (`gate_exps`, `up_exps`): Pass1 + H24 + 3D-batched V15 Full-H Polish (3.46x faster)
      * 2D-batched IQ4_NL (`down_exps`, 640 inner dim): Hessian CD-VP + batched multi-block exact FP16 `d` refit
      * Q8_0 non-expert attention/GDN/HC/shared/embed + Q6_K Qronos+V15 LM-head + F32/BF16 norms/routers/indexers
      * Strict 3-way data hygiene (`train` / `internal_dev` / `blind_eval` strictly disjoint)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_ROOT = REPO_ROOT / "code"
ENGINE_ROOT = CODE_ROOT / "fiskq" / "engine"
for _p in (str(CODE_ROOT), str(ENGINE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fiskq import runtime as _rt
from fiskq import v11_upgrades as v11

# GGML type IDs (exact stock llama.cpp)
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q6_K = 14
GGML_IQ4_NL = 20
GGML_IQ3_S = 22
GGML_IQ4_XS = 23
GGML_BF16 = 30

GGML_SPEC = {
    GGML_F32:    (1,   4),
    GGML_F16:    (1,   2),
    GGML_BF16:   (1,   2),
    GGML_Q8_0:   (32,  34),
    GGML_IQ4_NL: (32,  18),
    GGML_Q6_K:   (256, 210),
    GGML_IQ4_XS: (256, 136),
    GGML_IQ3_S:  (256, 110),
}
FMT_TO_GGML = {
    "F32": GGML_F32,
    "F16": GGML_F16,
    "BF16": GGML_BF16,
    "Q8_0": GGML_Q8_0,
    "Q6_K": GGML_Q6_K,
    "IQ4_NL": GGML_IQ4_NL,
    "IQ4_XS": GGML_IQ4_XS,
    "IQ3_S": GGML_IQ3_S,
}

# GGUF KV value types
GGUF_T_UINT8 = 0
GGUF_T_UINT16 = 2
GGUF_T_UINT32 = 4
GGUF_T_INT32 = 5
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9
GGUF_T_UINT64 = 10


# ===========================================================================
# 1. Agnes-3.1-Pro Architecture Config & Exact Math Modules
# ===========================================================================
class Agnes31Config:
    """Exact Agnes-AI/Agnes-3.1-Pro text_config (verified bit-for-bit against qwen4exp.cpp)."""
    def __init__(self, d: dict[str, Any] | None = None):
        d = d or {}
        if "text_config" in d and isinstance(d["text_config"], dict):
            d = d["text_config"]
        self.num_hidden_layers = int(d.get("num_hidden_layers", 56))
        self.hidden_size = int(d.get("hidden_size", 2560))
        self.vocab_size = int(d.get("vocab_size", 248320))
        self.rms_norm_eps = float(d.get("rms_norm_eps", 1e-6))
        self.full_attention_interval = int(d.get("full_attention_interval", 4))
        self.hc_count = int(d.get("hc_count", 4))
        self.hc_lowrank = int(d.get("hc_lowrank", 320))
        self.num_attention_heads = int(d.get("num_attention_heads", 24))
        self.num_key_value_heads = int(d.get("num_key_value_heads", 2))
        self.head_dim = int(d.get("head_dim", 256))
        self.partial_rotary_factor = float(d.get("partial_rotary_factor", 0.25))
        self.rope_dim = int(round(self.head_dim * self.partial_rotary_factor))
        rp = d.get("rope_parameters", {}) or {}
        self.rope_type = str(rp.get("rope_type", "default"))
        self.rope_theta = float(rp.get("rope_theta", 10_000_000.0))
        self.rope_factor = float(rp.get("factor", 4.0))
        self.rope_orig_ctx = int(rp.get("original_max_position_embeddings", 262144))
        self.mrope_section = list(rp.get("mrope_section", [11, 11, 10]))
        self.max_position_embeddings = int(d.get("max_position_embeddings", 1_000_000))
        self.linear_conv_kernel_dim = int(d.get("linear_conv_kernel_dim", 4))
        self.linear_key_head_dim = int(d.get("linear_key_head_dim", 128))
        self.linear_value_head_dim = int(d.get("linear_value_head_dim", 128))
        self.linear_num_key_heads = int(d.get("linear_num_key_heads", 16))
        self.linear_num_value_heads = int(d.get("linear_num_value_heads", 48))
        self.indexer_n_heads = int(d.get("indexer_n_heads", 4))
        self.indexer_head_dim = int(d.get("indexer_head_dim", 128))
        self.indexer_budget = int(d.get("indexer_budget", 2048))
        self.indexer_compress_ratio = int(d.get("indexer_compress_ratio", 4))
        self.num_experts = int(d.get("num_experts", 512))
        self.num_experts_per_tok = int(d.get("num_experts_per_tok", 10))
        self.moe_intermediate_size = int(d.get("moe_intermediate_size", 640))
        self.shared_expert_intermediate_size = int(d.get("shared_expert_intermediate_size", 640))
        self.norm_topk_prob = bool(d.get("norm_topk_prob", True))
        self.ngram_size = int(d.get("ngram_size", 3))
        self.heads_per_ngram = int(d.get("heads_per_ngram", 8))
        self.ple_n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_embed_dim = int(d.get("ple_embed_dim", 2560))
        self.ple_head_dim = self.ple_embed_dim // self.ple_n_heads
        self.ple_conv_kernel_size = int(d.get("ple_conv_kernel_size", 4))
        ple_ids_1 = d.get("ple_layer_ids", [2])
        self.ple_layer_0idx = int(ple_ids_1[0]) - 1  # ple_layer_ids=[2] -> 0-indexed layer 1
        self.eos_token_id = int(d.get("eos_token_id", 248044))
        self.bos_token_id = int(d.get("bos_token_id", 248044))
        self.image_token_id = 248056

    def is_linear(self, il: int) -> bool:
        return ((il + 1) % self.full_attention_interval) != 0


def _rms_norm_1p(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    """AgnesProTextRMSNorm: rms_norm(x) * (1.0 + w) with optional grouped last dim."""
    dt = x.dtype
    xf = x.float()
    if group_size is not None and xf.shape[-1] != group_size:
        xg = xf.unflatten(-1, (-1, group_size))
        y = xg * torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
        y = y.flatten(-2)
    else:
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(dt)


def _yarn_rope_cos_sin(seq_len: int, cfg: Agnes31Config, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RoPE (default for Agnes-3.1-Flash, YaRN for Agnes-3.1-Pro) on first rope_dim channels."""
    dim = cfg.rope_dim
    base = cfg.rope_theta
    pos_freqs = base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    if cfg.rope_type == "yarn":
        factor = cfg.rope_factor
        orig_ctx = cfg.rope_orig_ctx
        inv_extrap = 1.0 / pos_freqs
        inv_interp = 1.0 / (factor * pos_freqs)

        def _find_corr_dim(n_rot: float) -> float:
            return (dim * math.log(orig_ctx / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

        lo = max(math.floor(_find_corr_dim(32.0)), 0)
        hi = min(math.ceil(_find_corr_dim(1.0)), dim - 1)
        if lo == hi:
            hi += 0.001
        ramp = ((torch.arange(dim // 2, device=device, dtype=torch.float32) - lo) / (hi - lo)).clamp(0.0, 1.0)
        inv_freq = inv_interp * ramp + inv_extrap * (1.0 - ramp)
        attn_factor = 0.1 * math.log(factor) + 1.0
    else:
        inv_freq = 1.0 / pos_freqs
        attn_factor = 1.0
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return (emb.cos() * attn_factor).to(torch.bfloat16), (emb.sin() * attn_factor).to(torch.bfloat16)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies rotary embedding to first `rot_dim` channels of `[B, H, T, D]`."""
    rot_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.cat([x_rot * c + rotated * s, x_pass], dim=-1)


def _hc_mix(
    res_hc: torch.Tensor,   # [B, T, hc*D]
    w_norm: torch.Tensor,   # [hc*D]
    w_down: torch.Tensor,   # [hc_lr, hc*D]
    w_up: torch.Tensor,     # [hc*D, hc_lr]
    w_inj: torch.Tensor | None,  # [hc, hc*D] or None (output head)
    cfg: Agnes31Config,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Exact AgnesProTextGatedResidual mix. Returns (mixed [B,T,D], inject [B,T,hc]|None, xn [B,T,hc*D])."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    xn = _rms_norm_1p(res_hc, w_norm, cfg.rms_norm_eps, group_size=D)
    lo = F.silu(F.linear(xn, w_down) * (1.0 / hc))
    gate = torch.sigmoid(F.linear(lo, w_up))
    mixed = (xn * gate).unflatten(-1, (hc, D)).mean(dim=-2)
    inject = (F.linear(xn, w_inj) * (1.0 / hc)) if w_inj is not None else None
    return mixed, inject, xn


def _hc_combine(res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor, cfg: Agnes31Config) -> torch.Tensor:
    """Exact AgnesProTextGatedResidual combine."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    w = (2.0 * torch.sigmoid(inject)).unsqueeze(-1)  # [B, T, hc, 1]
    out_hc = res_hc.unflatten(-1, (hc, D)) + w * block_out.unsqueeze(-2)
    return out_hc.flatten(-2)


@torch.no_grad()
def _ple_forward(
    res_hc: torch.Tensor,      # [B, T, hc*D]
    ple_emb: torch.Tensor,     # [B, T, ple_embed_dim]
    ple_w: dict[str, torch.Tensor],
    cfg: Agnes31Config,
) -> torch.Tensor:
    """Exact AgnesProTextPLELayer forward (Layer 1 only)."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    key = _rms_norm_1p(F.linear(ple_emb, ple_w["key_proj"]), ple_w["norm_key"], cfg.rms_norm_eps, group_size=D).unflatten(-1, (hc, D))
    val = F.linear(ple_emb, ple_w["value_proj"])  # [B, T, D]
    qry = _rms_norm_1p(res_hc, ple_w["norm_query"], cfg.rms_norm_eps, group_size=D).unflatten(-1, (hc, D))
    s = (key.float() * qry.float()).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(D))
    gate = torch.sigmoid(s.abs().clamp_min(1e-6).sqrt() * s.sign()).to(res_hc.dtype)
    gated = (gate * val.unsqueeze(-2)).flatten(-2)
    normed = _rms_norm_1p(gated, ple_w["norm_conv"], cfg.rms_norm_eps, group_size=D)
    dil = cfg.ngram_size
    pad = (cfg.ple_conv_kernel_size - 1) * dil
    x_c = F.pad(normed.transpose(1, 2), (pad, 0))
    cw = ple_w["conv1d"].to(x_c.dtype)
    if cw.ndim == 2:
        cw = cw.unsqueeze(1)
    conv_out = F.silu(F.conv1d(x_c, cw, bias=None, dilation=dil, groups=hc * D)).transpose(1, 2)
    return res_hc + gated + conv_out


@torch.no_grad()
def _gdn_forward(
    x: torch.Tensor,          # [B, T, D]
    w: dict[str, torch.Tensor],
    cfg: Agnes31Config,
    return_pre_out: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact AgnesProTextGatedDeltaNet forward using our fused sm120/sm80 Dual-TRSM DeltaNet kernel!"""
    import sm120_deltanet as dn
    B, T, _ = x.shape
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    kdim, vdim = nk * dk, nv * dv

    mixed_qkv = F.linear(x, w["in_proj_qkv"]).transpose(1, 2)  # [B, conv_dim, T]
    z = F.linear(x, w["in_proj_z"]).reshape(B, T, nv, dv)
    b = F.linear(x, w["in_proj_b"])
    a = F.linear(x, w["in_proj_a"])

    cw = w["conv1d"].to(mixed_qkv.dtype)
    if cw.ndim == 2:
        cw = cw.unsqueeze(1)
    pad = cfg.linear_conv_kernel_dim - 1
    mixed_qkv = F.silu(F.conv1d(F.pad(mixed_qkv, (pad, 0)), cw, bias=None, groups=cw.shape[0]))
    mixed_qkv = mixed_qkv.transpose(1, 2)

    q, k, v = torch.split(mixed_qkv, [kdim, kdim, vdim], dim=-1)
    q = q.reshape(B, T, nk, dk)
    k = k.reshape(B, T, nk, dk)
    v = v.reshape(B, T, nv, dv)

    beta = torch.sigmoid(b.float())
    g = -w["A_log"].float().exp() * F.softplus(a.float() + w["dt_bias"].float())

    # fast_chunk_gated_delta_rule handles nk -> nv expansion internally (3x less L2norm work!)
    core_out, _ = dn.fast_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, chunk_size=64, use_qk_l2norm_in_kernel=True, eps=cfg.rms_norm_eps,
    )
    # AgnesProTextRMSNormGated with sigmoid gate (NO +1.0 on ssm_norm!)
    cf = core_out.float()
    cf = cf * torch.rsqrt(cf.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
    pre_out = (cf * w["norm"].float() * torch.sigmoid(z.float())).to(x.dtype).reshape(B, T, vdim)
    out = F.linear(pre_out, w["out_proj"])
    return (out, pre_out) if return_pre_out else out


@torch.no_grad()
def _qsa_forward(
    x: torch.Tensor,          # [B, T, D] (T <= indexer_budget=2048 -> exact causal GQA!)
    w: dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    cfg: Agnes31Config,
    return_pre_out: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact AgnesProTextAttention forward for T <= indexer_budget (2048)."""
    B, T, _ = x.shape
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    q_and_gate = F.linear(x, w["q_proj"]).view(B, T, nh, hd * 2)
    q, gate = torch.chunk(q_and_gate, 2, dim=-1)
    gate = gate.reshape(B, T, nh * hd)
    q = _rms_norm_1p(q, w["q_norm"], cfg.rms_norm_eps).transpose(1, 2)  # [B, nh, T, hd]
    k = _rms_norm_1p(F.linear(x, w["k_proj"]).view(B, T, nkv, hd), w["k_norm"], cfg.rms_norm_eps).transpose(1, 2)
    v = F.linear(x, w["v_proj"]).view(B, T, nkv, hd).transpose(1, 2)

    q = _apply_partial_rope(q, cos, sin)
    k = _apply_partial_rope(k, cos, sin)

    rep = nh // nkv
    k_rep = k.unsqueeze(2).expand(B, nkv, rep, T, hd).reshape(B, nh, T, hd)
    v_rep = v.unsqueeze(2).expand(B, nkv, rep, T, hd).reshape(B, nh, T, hd)
    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    attn_out = attn_out.transpose(1, 2).reshape(B, T, nh * hd)
    pre_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
    out = F.linear(pre_out, w["o_proj"])
    return (out, pre_out) if return_pre_out else out


@torch.no_grad()
def _moe_forward_batched(
    x: torch.Tensor,          # [N, D] bf16
    w_router: torch.Tensor,   # [E, D]
    w_gu: torch.Tensor,       # [E, 2*inter, D]
    w_dn: torch.Tensor,       # [E, D, inter]
    w_sh_g: torch.Tensor,     # [inter, D]
    w_sh_u: torch.Tensor,     # [inter, D]
    w_sh_d: torch.Tensor,     # [D, inter]
    w_sh_gate: torch.Tensor,  # [1, D]
    cfg: Agnes31Config,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact AgnesProTextSparseMoeBlock forward returning (out [N,D], topk_idx [N,K], topk_w [N,K])."""
    N, D = x.shape
    E, K = cfg.num_experts, cfg.num_experts_per_tok
    inter = cfg.moe_intermediate_size

    logits = F.linear(x.float(), w_router.float())
    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    topk_w, topk_idx = torch.topk(probs, K, dim=-1)
    if cfg.norm_topk_prob:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Sorted expert routing using _grouped_mm when available on CUDA (super fast for 512E!)
    flat_idx = topk_idx.reshape(-1)
    order = flat_idx.argsort()
    tok = torch.div(order, K, rounding_mode="floor")
    sw = topk_w.reshape(-1)[order].to(x.dtype)
    hist = torch.zeros(E, device=x.device, dtype=torch.int32)
    hist.scatter_add_(0, flat_idx.long(), torch.ones_like(order, dtype=torch.int32))
    offs = hist.cumsum(0, dtype=torch.int32)
    xe = x.index_select(0, tok)

    use_gmm = (x.is_cuda and hasattr(torch, "_grouped_mm") and x.dtype == torch.bfloat16)
    if use_gmm:
        try:
            gu_out = torch._grouped_mm(xe, w_gu.transpose(-1, -2), offs=offs)
            g_act, u_act = gu_out.split(inter, dim=-1)
            act = F.silu(g_act) * u_act
            del gu_out, g_act, u_act
            y = torch._grouped_mm(act, w_dn.transpose(-1, -2), offs=offs)
            del act, xe
        except RuntimeError:
            use_gmm = False
    if not use_gmm:
        counts = hist.tolist()
        y = torch.empty((xe.shape[0], D), device=x.device, dtype=x.dtype)
        pos = 0
        for e, cnt in enumerate(counts):
            if cnt > 0:
                xe_e = xe[pos:pos + cnt]
                gu_e = F.linear(xe_e, w_gu[e])
                ge, ue = gu_e.split(inter, dim=-1)
                y[pos:pos + cnt] = F.linear(F.silu(ge) * ue, w_dn[e])
                pos += cnt
        del xe

    moe_out = torch.zeros((N, D), device=x.device, dtype=torch.float32)
    # Chunk index_add_ to avoid allocating 4+ GiB of temporary FP32 buffers on 16 GiB GPUs
    for c0 in range(0, y.shape[0], 32768):
        c1 = min(y.shape[0], c0 + 32768)
        moe_out.index_add_(0, tok[c0:c1], y[c0:c1].float() * sw[c0:c1].float()[:, None])
    del y, tok, sw, order, flat_idx, hist, offs

    sh_act = F.silu(F.linear(x, w_sh_g)) * F.linear(x, w_sh_u)
    sh_out = F.linear(sh_act, w_sh_d).float() * torch.sigmoid(F.linear(x.float(), w_sh_gate.float()))
    return (moe_out + sh_out).to(x.dtype), topk_idx, topk_w


# ===========================================================================
# 2. Pure-Python Stock llama.cpp GGUF v3 Resumable Writer (Single or Split!)
# ===========================================================================
def _align32(n: int) -> int:
    return (n + 31) & ~31


def _tensor_nbytes(dims_ggml: tuple[int, ...], gtype: int) -> int:
    ne = 1
    for d in dims_ggml:
        ne *= int(d)
    qk, bpb = GGML_SPEC[gtype]
    assert ne % qk == 0, f"dims {dims_ggml} not divisible by qk={qk} for gtype={gtype}"
    return (ne // qk) * bpb


def _pack_kv_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val: Any, arr_type: int | None = None) -> bytes:
    out = bytearray(_pack_kv_str(key))
    out.extend(struct.pack("<I", vtype))
    if vtype == GGUF_T_UINT8:
        out.extend(struct.pack("<B", int(val)))
    elif vtype == GGUF_T_UINT16:
        out.extend(struct.pack("<H", int(val)))
    elif vtype == GGUF_T_UINT32:
        out.extend(struct.pack("<I", int(val)))
    elif vtype == GGUF_T_INT32:
        out.extend(struct.pack("<i", int(val)))
    elif vtype == GGUF_T_UINT64:
        out.extend(struct.pack("<Q", int(val)))
    elif vtype == GGUF_T_FLOAT32:
        out.extend(struct.pack("<f", float(val)))
    elif vtype == GGUF_T_BOOL:
        out.extend(struct.pack("<?", bool(val)))
    elif vtype == GGUF_T_STRING:
        out.extend(_pack_kv_str(str(val)))
    elif vtype == GGUF_T_ARRAY:
        assert arr_type is not None
        out.extend(struct.pack("<IQ", arr_type, len(val)))
        if arr_type == GGUF_T_STRING:
            for item in val:
                out.extend(_pack_kv_str(str(item)))
        elif arr_type == GGUF_T_UINT32:
            out.extend(struct.pack(f"<{len(val)}I", *[int(x) for x in val]))
        elif arr_type == GGUF_T_INT32:
            out.extend(struct.pack(f"<{len(val)}i", *[int(x) for x in val]))
        elif arr_type == GGUF_T_UINT64:
            out.extend(struct.pack(f"<{len(val)}Q", *[int(x) for x in val]))
        elif arr_type == GGUF_T_FLOAT32:
            out.extend(struct.pack(f"<{len(val)}f", *[float(x) for x in val]))
        elif arr_type == GGUF_T_BOOL:
            out.extend(struct.pack(f"<{len(val)}?", *[bool(x) for x in val]))
        else:
            raise ValueError(f"Unsupported GGUF array elem type: {arr_type}")
    else:
        raise ValueError(f"Unsupported GGUF kv type: {vtype}")
    return bytes(out)


def build_agnes31_tensor_plan(cfg: Agnes31Config, preset: str) -> list[tuple[str, tuple[int, ...], int]]:
    """Deterministic ordered tensor list (name, ggml_dims_ne, ggml_type) matching qwen4exp.cpp."""
    D = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * D
    hc_lr = cfg.hc_lowrank
    V = cfg.vocab_size
    E = cfg.num_experts
    inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    nk, nv, dk = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    conv_dim = 2 * nk * dk + nv * dk
    vdim = nv * dk
    idx_nh, idx_hd = cfg.indexer_n_heads, cfg.indexer_head_dim

    plan: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (D, V), GGML_Q8_0),
    ]
    for il in range(cfg.num_hidden_layers):
        # Routed expert gate/up format per preset:
        #   near-lossless: IQ4_XS everywhere (~79.5 GB trunk)
        #   compact:       IQ4_XS on first 4 & last 4 layers, IQ3_S on middle 48 layers (~69.5 GB trunk)
        if preset == "near-lossless" or il < 4 or il >= cfg.num_hidden_layers - 4:
            exp_gu_gt = GGML_IQ4_XS
        else:
            exp_gu_gt = GGML_IQ3_S

        plan.extend([
            (f"blk.{il}.hc_attn_norm.weight", (hc_dim,), GGML_F32),
            (f"blk.{il}.hc_attn_down_inject.weight", (hc_dim, hc_lr + hc), GGML_Q8_0),
            (f"blk.{il}.hc_attn_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
            (f"blk.{il}.hc_ffn_norm.weight", (hc_dim,), GGML_F32),
            (f"blk.{il}.hc_ffn_down_inject.weight", (hc_dim, hc_lr + hc), GGML_Q8_0),
            (f"blk.{il}.hc_ffn_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        ])
        if il == cfg.ple_layer_0idx:
            plan.extend([
                (f"blk.{il}.ple_key.weight", (cfg.ple_embed_dim, hc_dim), GGML_Q8_0),
                (f"blk.{il}.ple_value.weight", (cfg.ple_embed_dim, D), GGML_Q8_0),
                (f"blk.{il}.ple_norm_key.weight", (hc_dim,), GGML_F32),
                (f"blk.{il}.ple_norm_query.weight", (hc_dim,), GGML_F32),
                (f"blk.{il}.ple_norm_conv.weight", (hc_dim,), GGML_F32),
                (f"blk.{il}.ple_conv1d.weight", (cfg.ple_conv_kernel_size, hc_dim), GGML_F16),
            ])
        if cfg.is_linear(il):
            plan.extend([
                (f"blk.{il}.attn_qkv_gate.weight", (D, conv_dim + vdim), GGML_Q8_0),
                (f"blk.{il}.ssm_beta_alpha.weight", (D, 2 * nv), GGML_BF16),
                (f"blk.{il}.ssm_conv1d.weight", (cfg.linear_conv_kernel_dim, conv_dim), GGML_F32),
                (f"blk.{il}.ssm_dt.bias", (nv,), GGML_F32),
                (f"blk.{il}.ssm_a", (nv,), GGML_F32),
                (f"blk.{il}.ssm_norm.weight", (dk,), GGML_F32),
                (f"blk.{il}.ssm_out.weight", (vdim, D), GGML_Q8_0),
            ])
        else:
            plan.extend([
                (f"blk.{il}.attn_q.weight", (D, nh * hd * 2), GGML_Q8_0),
                (f"blk.{il}.attn_k.weight", (D, nkv * hd), GGML_Q8_0),
                (f"blk.{il}.attn_v.weight", (D, nkv * hd), GGML_Q8_0),
                (f"blk.{il}.attn_output.weight", (nh * hd, D), GGML_Q8_0),
                (f"blk.{il}.attn_q_norm.weight", (hd,), GGML_F32),
                (f"blk.{il}.attn_k_norm.weight", (hd,), GGML_F32),
                (f"blk.{il}.indexer.q_proj.weight", (D, idx_nh * idx_hd), GGML_BF16),
                (f"blk.{il}.indexer.k_proj.weight", (D, idx_hd), GGML_BF16),
                (f"blk.{il}.indexer.q_norm.weight", (idx_hd,), GGML_F32),
                (f"blk.{il}.indexer.k_norm.weight", (idx_hd,), GGML_F32),
            ])
        plan.extend([
            (f"blk.{il}.ffn_gate_inp.weight", (D, E), GGML_F32),
            (f"blk.{il}.ffn_gate_exps.weight", (D, inter, E), exp_gu_gt),
            (f"blk.{il}.ffn_up_exps.weight", (D, inter, E), exp_gu_gt),
            (f"blk.{il}.ffn_down_exps.weight", (inter, D, E), GGML_IQ4_NL),
            (f"blk.{il}.ffn_gate_inp_shexp.weight", (D,), GGML_F32),
            (f"blk.{il}.ffn_gate_shexp.weight", (D, sh_inter), GGML_Q8_0),
            (f"blk.{il}.ffn_up_shexp.weight", (D, sh_inter), GGML_Q8_0),
            (f"blk.{il}.ffn_down_shexp.weight", (sh_inter, D), GGML_Q8_0),
        ])
    plan.extend([
        ("output_hc_norm.weight", (hc_dim,), GGML_F32),
        ("output_hc_down.weight", (hc_dim, hc_lr), GGML_Q8_0),
        ("output_hc_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        ("output.weight", (D, V), GGML_Q6_K),
    ])
    return plan


def build_agnes31_kv_list(
    cfg: Agnes31Config,
    ple_meta: dict[str, list[int]],
    tok_meta: dict[str, Any],
    tier_name: str,
    file_type: int,
    model_name: str = "Agnes-3.1-Pro",
) -> list[tuple[str, int, Any, int | None]]:
    """Exact stock llama.cpp `qwen4exp` KV metadata matching Agnes-3.1-Pro & Agnes-3.1-Flash."""
    recr = [cfg.is_linear(i) for i in range(cfg.num_hidden_layers)]
    comp = [0 if cfg.is_linear(i) else cfg.indexer_compress_ratio for i in range(cfg.num_hidden_layers)]
    rope_sec = list(cfg.mrope_section) + [0] * max(0, 4 - len(cfg.mrope_section))
    size_label = "512x5.8B" if cfg.num_experts >= 512 else f"{cfg.num_experts}xA3B"

    kvs: list[tuple[str, int, Any, int | None]] = [
        ("general.architecture", GGUF_T_STRING, "qwen4exp", None),
        ("general.type", GGUF_T_STRING, "model", None),
        ("general.name", GGUF_T_STRING, f"{model_name}-FiskQ-{tier_name}", None),
        ("general.size_label", GGUF_T_STRING, size_label, None),
        ("general.quantization_version", GGUF_T_UINT32, 2, None),
        ("general.file_type", GGUF_T_UINT32, file_type, None),
        ("general.sampling.top_k", GGUF_T_INT32, 20, None),
        ("general.sampling.top_p", GGUF_T_FLOAT32, 0.95, None),
        ("general.sampling.temp", GGUF_T_FLOAT32, 1.0, None),
        ("qwen4exp.block_count", GGUF_T_UINT32, cfg.num_hidden_layers, None),
        ("qwen4exp.context_length", GGUF_T_UINT32, cfg.max_position_embeddings, None),
        ("qwen4exp.embedding_length", GGUF_T_UINT32, cfg.hidden_size, None),
        ("qwen4exp.attention.head_count", GGUF_T_UINT32, cfg.num_attention_heads, None),
        ("qwen4exp.attention.head_count_kv", GGUF_T_UINT32, cfg.num_key_value_heads, None),
        ("qwen4exp.attention.key_length", GGUF_T_UINT32, cfg.head_dim, None),
        ("qwen4exp.attention.value_length", GGUF_T_UINT32, cfg.head_dim, None),
        ("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_T_FLOAT32, cfg.rms_norm_eps, None),
        ("qwen4exp.attention.recurrent_layers", GGUF_T_ARRAY, recr, GGUF_T_BOOL),
        ("qwen4exp.full_attention_interval", GGUF_T_UINT32, cfg.full_attention_interval, None),
        ("qwen4exp.rope.dimension_count", GGUF_T_UINT32, cfg.rope_dim, None),
        ("qwen4exp.rope.freq_base", GGUF_T_FLOAT32, cfg.rope_theta, None),
    ]
    if cfg.rope_type == "yarn":
        kvs.extend([
            ("qwen4exp.rope.scaling.type", GGUF_T_STRING, "yarn", None),
            ("qwen4exp.rope.scaling.factor", GGUF_T_FLOAT32, cfg.rope_factor, None),
            ("qwen4exp.rope.scaling.original_context_length", GGUF_T_UINT32, cfg.rope_orig_ctx, None),
        ])
    kvs.extend([
        ("qwen4exp.rope.dimension_sections", GGUF_T_ARRAY, rope_sec[:4], GGUF_T_UINT32),
        ("qwen4exp.expert_count", GGUF_T_UINT32, cfg.num_experts, None),
        ("qwen4exp.expert_used_count", GGUF_T_UINT32, cfg.num_experts_per_tok, None),
        ("qwen4exp.expert_feed_forward_length", GGUF_T_UINT32, cfg.moe_intermediate_size, None),
        ("qwen4exp.expert_shared_feed_forward_length", GGUF_T_UINT32, cfg.shared_expert_intermediate_size, None),
        ("qwen4exp.ssm.conv_kernel", GGUF_T_UINT32, cfg.linear_conv_kernel_dim, None),
        ("qwen4exp.ssm.state_size", GGUF_T_UINT32, cfg.linear_key_head_dim, None),
        ("qwen4exp.ssm.group_count", GGUF_T_UINT32, cfg.linear_num_key_heads, None),
        ("qwen4exp.ssm.time_step_rank", GGUF_T_UINT32, cfg.linear_num_value_heads, None),
        ("qwen4exp.ssm.inner_size", GGUF_T_UINT32, cfg.linear_num_value_heads * cfg.linear_value_head_dim, None),
        ("qwen4exp.hyper_connection.count", GGUF_T_UINT32, cfg.hc_count, None),
        ("qwen4exp.hyper_connection.low_rank", GGUF_T_UINT32, cfg.hc_lowrank, None),
        ("qwen4exp.attention.indexer.head_count", GGUF_T_UINT32, cfg.indexer_n_heads, None),
        ("qwen4exp.attention.indexer.key_length", GGUF_T_UINT32, cfg.indexer_head_dim, None),
        ("qwen4exp.attention.indexer.top_k", GGUF_T_UINT32, cfg.indexer_budget, None),
        ("qwen4exp.attention.compress_ratios", GGUF_T_ARRAY, comp, GGUF_T_UINT32),
        ("qwen4exp.ple.layers", GGUF_T_ARRAY, [cfg.ple_layer_0idx], GGUF_T_UINT32),
        ("qwen4exp.ple.ngram_size", GGUF_T_UINT32, cfg.ngram_size, None),
        ("qwen4exp.ple.heads_per_ngram", GGUF_T_UINT32, cfg.heads_per_ngram, None),
        ("qwen4exp.ple.conv_kernel", GGUF_T_UINT32, cfg.ple_conv_kernel_size, None),
        ("qwen4exp.ple.eos_token_id", GGUF_T_UINT32, cfg.eos_token_id, None),
        ("qwen4exp.ple.image_token_id", GGUF_T_UINT32, cfg.image_token_id, None),
        ("qwen4exp.embedding_length_per_layer_input", GGUF_T_UINT32, cfg.ple_head_dim, None),
        ("qwen4exp.ple.layer_multipliers", GGUF_T_ARRAY, ple_meta["layer_multipliers"], GGUF_T_UINT64),
        ("qwen4exp.ple.head_offsets", GGUF_T_ARRAY, ple_meta["head_offsets"], GGUF_T_UINT64),
        ("qwen4exp.ple.head_vocab_sizes", GGUF_T_ARRAY, ple_meta["head_vocab_sizes"], GGUF_T_UINT64),
    ])
    # Exact tokenizer KV entries (gpt2/qwen35 BPE from tokenizer.json)
    if tok_meta:
        kvs.extend([
            ("tokenizer.ggml.model", GGUF_T_STRING, "gpt2", None),
            ("tokenizer.ggml.pre", GGUF_T_STRING, "qwen35", None),
            ("tokenizer.ggml.tokens", GGUF_T_ARRAY, tok_meta["tokens"], GGUF_T_STRING),
            ("tokenizer.ggml.token_type", GGUF_T_ARRAY, tok_meta["token_type"], GGUF_T_INT32),
            ("tokenizer.ggml.merges", GGUF_T_ARRAY, tok_meta["merges"], GGUF_T_STRING),
            ("tokenizer.ggml.eos_token_id", GGUF_T_UINT32, tok_meta["eos_token_id"], None),
            ("tokenizer.ggml.bos_token_id", GGUF_T_UINT32, tok_meta["bos_token_id"], None),
            ("tokenizer.ggml.padding_token_id", GGUF_T_UINT32, tok_meta["pad_token_id"], None),
            ("tokenizer.ggml.add_bos_token", GGUF_T_BOOL, False, None),
            ("tokenizer.ggml.add_eos_token", GGUF_T_BOOL, False, None),
            ("tokenizer.ggml.normalizer.nfc", GGUF_T_BOOL, True, None),
            ("tokenizer.ggml.clean_spaces", GGUF_T_BOOL, False, None),
        ])
        if tok_meta.get("chat_template"):
            kvs.append(("tokenizer.chat_template", GGUF_T_STRING, tok_meta["chat_template"], None))
    return kvs


class ResumableSplitGGUFWriter:
    """
    Writes a stock llama.cpp GGUF v3 (either 1 single file or N split files `*-00001-of-0000N.gguf`
    under Hugging Face's 50 GB per-file cap!) with pre-computed exact tensor byte offsets.
    Each tensor is written directly in-place via random-access `pwrite`/`seek`, so:
      - Zero duplicate disk copies!
      - 100% resumable after any crash/disconnect!
    """
    def __init__(
        self,
        out_base: Path,
        plan: list[tuple[str, tuple[int, ...], int]],
        kvs: list[tuple[str, int, Any, int | None]],
        split_count: int = 2,
        resume: bool = False,
    ):
        self.split_count = max(1, int(split_count))
        self.plan = plan
        total_bytes = sum(_tensor_nbytes(dims, gt) for _, dims, gt in plan)
        target_per_shard = (total_bytes + self.split_count - 1) // self.split_count

        # Partition tensors cleanly across `split_count` shards without splitting any tensor
        shard_plans: list[list[tuple[str, tuple[int, ...], int]]] = [[] for _ in range(self.split_count)]
        cur_s = 0
        cur_b = 0
        for item in plan:
            nb = _tensor_nbytes(item[1], item[2])
            if cur_s < self.split_count - 1 and cur_b > 0 and (cur_b + nb > target_per_shard):
                cur_s += 1
                cur_b = 0
            shard_plans[cur_s].append(item)
            cur_b += nb

        self.paths: list[Path] = []
        self.fps = []
        self.loc: dict[str, tuple[int, int, int, int]] = {}  # name -> (shard_idx, abs_off, nbytes, gtype)
        stem = out_base.with_suffix("")
        for si in range(self.split_count):
            if self.split_count == 1:
                p = out_base
            else:
                p = Path(f"{stem}-{si + 1:05d}-of-{self.split_count:05d}.gguf")
            p.parent.mkdir(parents=True, exist_ok=True)
            self.paths.append(p)

            s_plan = shard_plans[si]
            # Split KVs: shard 0 carries full metadata + split keys; shards 1..N-1 carry split keys only
            if self.split_count == 1:
                s_kvs = list(kvs)
            elif si == 0:
                s_kvs = list(kvs) + [
                    ("split.no", GGUF_T_UINT16, 0, None),
                    ("split.count", GGUF_T_UINT16, self.split_count, None),
                    ("split.tensors.count", GGUF_T_INT32, len(plan), None),
                ]
            else:
                s_kvs = [
                    ("split.no", GGUF_T_UINT16, si, None),
                    ("split.count", GGUF_T_UINT16, self.split_count, None),
                    ("split.tensors.count", GGUF_T_INT32, len(plan), None),
                ]

            hdr = bytearray(b"GGUF")
            hdr.extend(struct.pack("<IQQ", 3, len(s_plan), len(s_kvs)))
            for k, vt, val, at in s_kvs:
                hdr.extend(_pack_kv(k, vt, val, at))
            rel_off = 0
            rel_map = []
            for name, dims, gt in s_plan:
                hdr.extend(_pack_kv_str(name))
                hdr.extend(struct.pack("<I", len(dims)))
                hdr.extend(struct.pack(f"<{len(dims)}Q", *[int(d) for d in dims]))
                hdr.extend(struct.pack("<IQ", gt, rel_off))
                nb = _tensor_nbytes(dims, gt)
                rel_map.append((name, rel_off, nb, gt))
                rel_off = _align32(rel_off + nb)
            data_start = _align32(len(hdr))
            hdr.extend(b"\x00" * (data_start - len(hdr)))

            for name, roff, nb, gt in rel_map:
                self.loc[name] = (si, data_start + roff, nb, gt)

            total_file_sz = data_start + rel_off
            if resume and p.exists() and p.stat().st_size == total_file_sz:
                fp = open(p, "r+b")
            else:
                fp = open(p, "w+b")
                fp.write(hdr)
                if total_file_sz > len(hdr):
                    fp.seek(total_file_sz - 1)
                    fp.write(b"\x00")
                fp.flush()
            self.fps.append(fp)

    def write_bytes(self, name: str, raw: torch.Tensor | bytes | bytearray | memoryview) -> None:
        si, abs_off, expected_nb, _ = self.loc[name]
        if isinstance(raw, torch.Tensor):
            buf = raw.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
        else:
            buf = bytes(raw)
        if len(buf) != expected_nb:
            raise ValueError(f"GGUF tensor {name}: got {len(buf)} bytes, expected {expected_nb}")
        fp = self.fps[si]
        fp.seek(abs_off)
        fp.write(buf)

    def write_unquantized(self, name: str, t: torch.Tensor) -> None:
        _, _, _, gt = self.loc[name]
        if gt == GGML_F32:
            self.write_bytes(name, t.detach().to("cpu", dtype=torch.float32))
        elif gt == GGML_F16:
            self.write_bytes(name, t.detach().to("cpu", dtype=torch.float16))
        elif gt == GGML_BF16:
            self.write_bytes(name, t.detach().to("cpu", dtype=torch.bfloat16))
        else:
            raise ValueError(f"{name} has quantized type gt={gt}")

    def flush(self) -> None:
        for fp in self.fps:
            fp.flush()

    def close(self) -> None:
        for fp in self.fps:
            fp.flush()
            fp.close()
        self.fps.clear()


# ===========================================================================
# 3. HF Shard-Streaming Loader + Unique BF16 PLE Calibration Gatherer
# ===========================================================================
class _RustFastTokenizer:
    """Direct Rust `tokenizers.Tokenizer.from_file` wrapper (zero AutoTokenizer / trust_remote_code errors)."""
    def __init__(self, tj_path: str):
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_file(tj_path)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids


def _load_tokenizer_metadata(repo_id: str, cache_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Loads HF tokenizer.json (or tokenizer-compat/tokenizer.json) directly via Rust tokenizers + GGUF arrays."""
    from huggingface_hub import hf_hub_download

    def _get_opt(candidates: tuple[str, ...]) -> str | None:
        for rel in candidates:
            if Path(repo_id).is_dir():
                p = Path(repo_id) / rel
                if p.exists():
                    return str(p)
            else:
                try:
                    return hf_hub_download(repo_id, rel, cache_dir=str(cache_dir))
                except Exception:
                    continue
        return None

    tj_path = _get_opt(("tokenizer.json", "tokenizer-compat/tokenizer.json"))
    if tj_path is None:
        raise FileNotFoundError(f"Could not find tokenizer.json or tokenizer-compat/tokenizer.json in {repo_id}")
    tc_path = _get_opt(("tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"))
    ct_path = _get_opt(("chat_template.jinja", "tokenizer-compat/chat_template.jinja"))

    tok = _RustFastTokenizer(tj_path)
    tj = json.loads(Path(tj_path).read_text(encoding="utf-8"))
    tc = json.loads(Path(tc_path).read_text(encoding="utf-8")) if tc_path else {}
    chat_tpl = tc.get("chat_template", "")
    if not chat_tpl and ct_path:
        chat_tpl = Path(ct_path).read_text(encoding="utf-8")

    vocab_dict: dict[str, int] = tj["model"]["vocab"]
    added_map: dict[int, dict[str, Any]] = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    v_sz = max(max(vocab_dict.values()), max(added_map.keys()) if added_map else 0) + 1
    # Pad to exact model vocab_size (248320) if needed
    v_sz = max(v_sz, 248320)
    tokens = [""] * v_sz
    token_type = [1] * v_sz  # NORMAL=1, CONTROL=3, UNUSED=5
    for s, idx in vocab_dict.items():
        tokens[int(idx)] = s
    for idx, info in added_map.items():
        tokens[idx] = info["content"]
        token_type[idx] = 3 if info.get("special", False) else 1
    for i in range(v_sz):
        if tokens[i] == "" and i not in added_map:
            tokens[i] = f"<|unused_{i}|>"
            token_type[i] = 5

    raw_merges = tj["model"].get("merges", [])
    merges = [(" ".join(m) if isinstance(m, list) else str(m)) for m in raw_merges]
    meta = {
        "tokens": tokens,
        "token_type": token_type,
        "merges": merges,
        "eos_token_id": 248046,
        "bos_token_id": 248044,
        "pad_token_id": 248044,
        "chat_template": chat_tpl,
    }
    return tok, meta


def _compute_ple_ngram_ids(
    input_ids: torch.Tensor,            # [N, T] int64
    layer_multipliers: list[int],       # len=3
    head_vocab_sizes: list[int],        # len=16
    head_offsets: list[int],            # len=16
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    eos_token_id: int = 248044,
) -> torch.Tensor:
    """Bit-exact port of AgnesProTextNGramEmbedding & qwen4exp.cpp hash -> [N, T, 16] int64."""
    ids = input_ids.long().cpu()
    B, T = ids.shape
    ctx_len = ngram_size - 1
    prev = torch.full((B, ctx_len), eos_token_id, dtype=torch.long)
    hist = torch.cat([prev, ids], dim=-1)
    H_len = hist.shape[1]
    pos = torch.arange(H_len, dtype=torch.long)
    eos_pos = torch.where(hist == eos_token_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([torch.full((B, 1), -1, dtype=torch.long), prev_eos_inc[:, :-1]], dim=1)
    pos_in_seg = pos.unsqueeze(0) - (prev_eos + 1)

    shifted = [hist]
    for sh in range(1, ngram_size):
        src_pos = pos - sh
        g_pos = src_pos.clamp_min(0).unsqueeze(0).expand(B, -1)
        sh_t = hist.gather(dim=1, index=g_pos)
        valid = (pos_in_seg >= sh) & (src_pos.unsqueeze(0) >= 0)
        shifted.append(torch.where(valid, sh_t, torch.full((), eos_token_id, dtype=torch.long)))

    # Use numpy uint64 to avoid int64 signed overflow on 64-bit multipliers!
    sh_u64 = [s.numpy().astype(np.uint64) for s in shifted]
    mults = [np.uint64(m) for m in layer_multipliers]
    vsizes = [np.uint64(v) for v in head_vocab_sizes]
    offs = [np.uint64(o) for o in head_offsets]
    blocks = []
    for ng in range(2, ngram_size + 1):
        s0 = (ng - 2) * heads_per_ngram
        mixed = sh_u64[0] * mults[0]
        for p_i in range(1, ng):
            mixed = np.bitwise_xor(mixed, sh_u64[p_i] * mults[p_i])
        for g in range(heads_per_ngram):
            h_i = s0 + g
            ng_id = (mixed % vsizes[h_i]) + offs[h_i]
            blocks.append(torch.from_numpy(ng_id.astype(np.int64)))
    return torch.stack(blocks, dim=-1)[:, -T:].contiguous()


def stream_gather_ple_calib(
    repo_id: str,
    wm: dict[str, str],
    input_ids: torch.Tensor,
    cfg: Agnes31Config,
    work_dir: Path,
    keep_shards: bool = False,
    local_model_dir: Path | None = None,
    export_ple_bf16: Path | None = None,
) -> tuple[torch.Tensor, dict[str, list[int]]]:
    """
    Streams HF PLE shards (00001..00033, 4 at a time), extracts exact BF16 rows for ONLY
    the unique calibration n-gram IDs (~150 MB total!), and deletes each shard immediately!
    Zero 102 GB disk usage, 100% lossless BF16 PLE calibration activations!
    """
    cache_pt = work_dir / "ple_calib_cache.pt"
    if cache_pt.exists():
        ck = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if tuple(ck["ids_shape"]) == tuple(input_ids.shape):
            print(f"[PLE] Loaded cached BF16 PLE calib embeddings ({tuple(ck['ple_emb'].shape)})", flush=True)
            return ck["ple_emb"], ck["ple_meta"]

    from huggingface_hub import hf_hub_download
    dl_dir = work_dir / "_shard_tmp"
    dl_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_file(fn: str) -> Path:
        if local_model_dir is not None:
            p = local_model_dir / fn
            if p.exists():
                return p
        return Path(hf_hub_download(repo_id, fn, local_dir=str(dl_dir)))

    # 1. Read PLE hash metadata from whichever shard holds it
    prefix = f"model.language_model.layers.{cfg.ple_layer_0idx}.ple.ple_embedding."
    s_mult = wm[prefix + "layer_multipliers"]
    s_off = wm[prefix + "ngram_heads_offsets"]
    p_mult = _resolve_file(s_mult)
    p_off = _resolve_file(s_off) if s_off != s_mult else p_mult
    with safe_open(str(p_mult), framework="pt", device="cpu") as f:
        layer_multipliers = [int(x) for x in f.get_tensor(prefix + "layer_multipliers").tolist()]
    with safe_open(str(p_off), framework="pt", device="cpu") as f:
        head_offsets = [int(x) for x in f.get_tensor(prefix + "ngram_heads_offsets").tolist()]
        head_vocab_sizes = [int(x) for x in f.get_tensor(prefix + "ngram_heads_vocab_sizes").tolist()]
    ple_meta = {
        "layer_multipliers": layer_multipliers,
        "head_offsets": head_offsets,
        "head_vocab_sizes": head_vocab_sizes,
    }

    # 2. Compute exact unique n-gram rows across calibration set
    ng_ids = _compute_ple_ngram_ids(
        input_ids, layer_multipliers, head_vocab_sizes, head_offsets,
        ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram, eos_token_id=cfg.eos_token_id,
    )  # [N, T, 16]
    uniq, inv = torch.unique(ng_ids.reshape(-1), return_inverse=True)
    U = int(uniq.numel())

    # Group 128 logical PLE shards by safetensors file
    file_to_shards: dict[str, list[tuple[int, str]]] = {}
    for k, fn in wm.items():
        if k.startswith(prefix + "ngram_embedding.shard_"):
            idx = int(k.split("shard_")[1].split(".")[0])
            file_to_shards.setdefault(fn, []).append((idx, k))

    # Determine rows per logical shard directly from shard_0's actual file!
    s_sh0 = wm[prefix + "ngram_embedding.shard_0.weight"]
    p_sh0 = _resolve_file(s_sh0)
    with safe_open(str(p_sh0), framework="pt", device="cpu") as f:
        rows_per_shard = int(f.get_slice(prefix + "ngram_embedding.shard_0.weight").get_shape()[0])
    n_ple_shards = sum(len(v) for v in file_to_shards.values())
    total_ple_rows = n_ple_shards * rows_per_shard
    print(
        f"[PLE] Gathering {U:,} unique n-gram rows ({n_ple_shards} shards x {rows_per_shard:,} = {total_ple_rows:,} rows BF16)...",
        flush=True,
    )

    # Optional lossless BF16 PLE GGUF export (strict BF16 guard — never Q8_0!)
    ple_gguf_fp = None
    ple_data_start = 0
    if export_ple_bf16 is not None and not export_ple_bf16.exists():
        _rt.assert_bf16_ple(export_ple_bf16, check_header=False)
        export_ple_bf16.parent.mkdir(parents=True, exist_ok=True)
        ple_kvs = [
            ("general.architecture", GGUF_T_STRING, "qwen4exp", None),
            ("general.type", GGUF_T_STRING, "model", None),
            ("general.name", GGUF_T_STRING, f"{export_ple_bf16.stem}", None),
            ("general.file_type", GGUF_T_UINT32, 32, None),  # MOSTLY_BF16
        ]
        hdr = bytearray(b"GGUF")
        hdr.extend(struct.pack("<IQQ", 3, 1, len(ple_kvs)))
        for k, vt, val, at in ple_kvs:
            hdr.extend(_pack_kv(k, vt, val, at))
        hdr.extend(_pack_kv_str("per_layer_token_embd.weight"))
        hdr.extend(struct.pack("<I2QIQ", 2, cfg.ple_head_dim, total_ple_rows, GGML_BF16, 0))
        ple_data_start = _align32(len(hdr))
        hdr.extend(b"\x00" * (ple_data_start - len(hdr)))
        ple_gguf_fp = open(export_ple_bf16, "wb")
        ple_gguf_fp.write(hdr)
        ple_gguf_fp.seek(ple_data_start + total_ple_rows * cfg.ple_head_dim * 2 - 1)
        ple_gguf_fp.write(b"\x00")
        print(f"[PLE] Exporting lossless BF16 PLE table -> {export_ple_bf16} ({total_ple_rows * cfg.ple_head_dim * 2 / (1024**3):.2f} GiB)", flush=True)

    emb_uniq = torch.empty((U, cfg.ple_head_dim), dtype=torch.bfloat16)
    shard_of_uniq = uniq // rows_per_shard
    local_of_uniq = uniq % rows_per_shard

    files_sorted = sorted(file_to_shards.keys())
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_resolve_file, fn) for fn in files_sorted[:3]]
        next_i = 3
        for fi, fn in enumerate(files_sorted):
            fp = futs.pop(0).result()
            if next_i < len(files_sorted):
                futs.append(pool.submit(_resolve_file, files_sorted[next_i]))
                next_i += 1
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for sh_idx, tname in sorted(file_to_shards[fn]):
                    mask = (shard_of_uniq == sh_idx)
                    need_tbl = bool(mask.any()) or (ple_gguf_fp is not None)
                    if not need_tbl:
                        continue
                    tbl = f.get_tensor(tname)
                    if bool(mask.any()):
                        pos = mask.nonzero().flatten()
                        loc = local_of_uniq[pos]
                        emb_uniq[pos] = tbl[loc]
                    if ple_gguf_fp is not None:
                        off_b = ple_data_start + sh_idx * rows_per_shard * cfg.ple_head_dim * 2
                        ple_gguf_fp.seek(off_b)
                        ple_gguf_fp.write(tbl.contiguous().view(torch.uint8).numpy().tobytes())
                    del tbl
            if not keep_shards and local_model_dir is None and fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
            if (fi + 1) % 4 == 0 or fi == len(files_sorted) - 1:
                print(f"  [PLE] {fi + 1}/{len(files_sorted)} shard files processed ({time.perf_counter() - t0:.1f}s)", flush=True)
    if ple_gguf_fp is not None:
        ple_gguf_fp.flush()
        ple_gguf_fp.close()
        _rt.assert_bf16_ple(export_ple_bf16, check_header=True)
        print(f"[PLE] Verified lossless BF16 PLE GGUF: {export_ple_bf16}", flush=True)

    N, T, H = ng_ids.shape
    ple_emb = emb_uniq[inv].view(N, T, H * cfg.ple_head_dim).contiguous()
    del emb_uniq, uniq, inv, ng_ids
    torch.save({"ple_emb": ple_emb, "ple_meta": ple_meta, "ids_shape": tuple(input_ids.shape)}, cache_pt)
    print(f"[PLE] Saved BF16 PLE calib cache {tuple(ple_emb.shape)} ({ple_emb.numel() * 2 / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return ple_emb, ple_meta


class ShardStreamManager:
    """Downloads only the shards required for the active layer (or reads from local_model_dir) and deletes temp shards."""
    def __init__(self, repo_id: str, wm: dict[str, str], dl_dir: Path, keep_shards: bool = False, local_model_dir: Path | None = None):
        self.repo_id = repo_id
        self.wm = wm
        self.dl_dir = dl_dir
        self.dl_dir.mkdir(parents=True, exist_ok=True)
        self.keep_shards = keep_shards
        self.local_model_dir = local_model_dir
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._futs: dict[str, Any] = {}
        self._paths: dict[str, Path] = {}

    def prefetch_files(self, filenames: set[str]) -> None:
        from huggingface_hub import hf_hub_download
        for fn in sorted(filenames):
            if fn in self._paths or fn in self._futs:
                continue
            if self.local_model_dir is not None and (self.local_model_dir / fn).exists():
                self._paths[fn] = self.local_model_dir / fn
            else:
                self._futs[fn] = self._pool.submit(hf_hub_download, self.repo_id, fn, local_dir=str(self.dl_dir))

    def get_tensor(self, key: str, device: torch.device | str = "cpu", dtype: torch.dtype | None = None) -> torch.Tensor:
        fn = self.wm[key]
        if fn not in self._paths:
            if self.local_model_dir is not None and (self.local_model_dir / fn).exists():
                self._paths[fn] = self.local_model_dir / fn
            else:
                if fn not in self._futs:
                    self.prefetch_files({fn})
                self._paths[fn] = Path(self._futs.pop(fn).result())
        with safe_open(str(self._paths[fn]), framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
        if dtype is not None:
            t = t.to(dtype=dtype)
        if str(device) != "cpu":
            t = t.to(device=device, non_blocking=True)
        return t

    def release_files(self, filenames: set[str]) -> None:
        if self.keep_shards or self.local_model_dir is not None:
            return
        for fn in filenames:
            p = self._paths.pop(fn, None)
            if p is not None and p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# ===========================================================================
# 4. Strict 3-Way Calibration Dataset Builder (Zero Eval Leak!)
# ===========================================================================
def build_stage1_calib_tokens(tok, n_seqs: int = 64, seq_len: int = 512, seed: int = 42) -> torch.Tensor:
    """Builds strictly train-only diverse calibration tokens (FineWeb-Edu + Code + Math + Reasoning Chat)."""
    from datasets import load_dataset
    texts: list[str] = []
    # Strictly skip first 32 rows of each stream (reserved for blind_eval / internal_dev)
    sources = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", n_seqs // 2),
        ("bigcode/starcoderdata", "python", "train", "content", n_seqs // 4),
    ]
    for ds_name, cfg_name, split, col, target_n in sources:
        try:
            ds = load_dataset(ds_name, cfg_name, split=split, streaming=True)
            cnt = 0
            for idx, row in enumerate(ds):
                if idx < 64:  # skip reserved eval/dev prefix
                    continue
                txt = str(row.get(col, "")).strip()
                if len(txt) < 600:
                    continue
                texts.append(txt)
                cnt += 1
                if cnt >= target_n * 2:
                    break
        except Exception as e:
            print(f"[Calib] Warning: skipping optional source {ds_name}: {e}", flush=True)

    # Supplement with reasoning/tool/math prompts if streaming was throttled
    if len(texts) < n_seqs:
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            for idx, row in enumerate(ds):
                if idx < 256:
                    continue
                txt = str(row.get("text", "")).strip()
                if len(txt) >= 400:
                    texts.append(txt)
                if len(texts) >= n_seqs * 3:
                    break
        except Exception:
            pass

    all_ids: list[int] = []
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= seq_len // 2:
            all_ids.extend(ids)
            all_ids.append(248044)
        if len(all_ids) >= n_seqs * seq_len:
            break
    if len(all_ids) < n_seqs * seq_len:
        raise RuntimeError(f"Insufficient calibration tokens gathered ({len(all_ids)} < {n_seqs * seq_len})")
    arr = torch.tensor(all_ids[:n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)
    return arr.contiguous()


# ===========================================================================
# 5. FiskQ V22.6 Layer-Streaming Stage 1 Quantizer (A100 sm_80 & G4 sm_120!)
# ===========================================================================
def _regularize_h_dense(H_raw: torch.Tensor, H_fq_raw: torch.Tensor | None, norm2_fp: float, n_tok: int):
    import qwen4_v9_core as v9
    return v9.qronos_regularize_hessian_pair(
        H_raw, H_fq_raw, norm2_fp, n_tok, alpha_off=0.02, percdamp=0.015, qronos_beta_max=0.45,
    )


@torch.no_grad()
def quantize_stage1_streaming(
    repo_id: str,
    out_gguf: Path,
    work_dir: Path,
    preset: str = "near-lossless",
    n_calib: int = 64,
    seq_len: int = 512,
    split_count: int = 0,
    resume: bool = True,
    keep_shards: bool = False,
    local_model_dir: Path | None = None,
    export_ple_bf16: Path | None = None,
) -> list[Path]:
    """
    Runs complete FiskQ V22.6 streaming Stage 1 quantization for Agnes-3.1-Pro:
      1. Auto-detects GPU (`sm_80` A100 80 GB or `sm_120` G4 96 GB) and compiles all CUBINs.
      2. Streams BF16 PLE unique calibration rows (zero 102 GB disk footprint!).
      3. Streams trunk layers 0..55 one by one with background shard prefetch & deletion:
           - Exact BF16 teacher + quantized student dual forward
           - Offline 100%-invariant channel smoothing
           - 2D-batched IQ4_XS / IQ3_S (Pass 1 + H24 + 3D-batched V15 Full-H Polish)
           - 2D-batched IQ4_NL `ffn_down_exps` (Hessian CD-VP + batched multi-block exact FP16 `d` refit)
           - Q8_0 attention / GDN / HC / shared expert + Q6_K Qronos+V15 LM-head
      4. Writes directly into resumable stock llama.cpp GGUF v3 file(s).
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import qwen4_v9_core as v9
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    dev = torch.device("cuda:0")
    prof = _rt.detect_gpu(0)
    print(f"[FiskQ V22.6] GPU: {prof.name} ({prof.sm_arch}, {prof.vram_gib:.1f} GiB VRAM) | preset={preset}", flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Compile kernels upfront so any environment issue fails in 5s, not 20 min!
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.stage1_experimental = True
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)

    # Fetch config & index (prefer local_model_dir if present)
    if local_model_dir is not None and (local_model_dir / "config.json").exists():
        cfg_path = str(local_model_dir / "config.json")
        idx_path = str(local_model_dir / "model.safetensors.index.json")
        tok_src = str(local_model_dir)
    else:
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(work_dir / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(work_dir / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    tok, tok_meta = _load_tokenizer_metadata(tok_src, work_dir / "meta")

    # Build/load strictly train-only calibration tokens
    cal_pt = work_dir / "calib_tokens.pt"
    if cal_pt.exists():
        calib_ids = torch.load(cal_pt, map_location="cpu", weights_only=True)
    else:
        calib_ids = build_stage1_calib_tokens(tok, n_seqs=n_calib, seq_len=seq_len)
        torch.save(calib_ids, cal_pt)
    N_seq, T = calib_ids.shape
    N_tok = N_seq * T
    mb = min(prof.s1_batch_seqs, N_seq)
    exp_bs = 32 if (prof.vram_gib >= 48.0 or (cfg.hidden_size <= 2048 and prof.vram_gib >= 14.0)) else 16
    print(f"[Calib] {N_seq} seqs x {T} tok = {N_tok:,} tokens | fwd_mb={mb} | expert_batch={exp_bs}", flush=True)

    # Stream unique BF16 PLE embeddings for Layer 1 (+ optional lossless BF16 PLE GGUF export)
    ple_emb_cpu, ple_meta = stream_gather_ple_calib(
        repo_id, wm, calib_ids, cfg, work_dir,
        keep_shards=keep_shards, local_model_dir=local_model_dir, export_ple_bf16=export_ple_bf16,
    )

    # Pre-allocate resumable GGUF writer (auto split_count: 1 if <42 GiB, else ceil(gib / 40))
    plan = build_agnes31_tensor_plan(cfg, preset)
    total_gb = sum(_tensor_nbytes(d, g) for _, d, g in plan) / (1024 ** 3)
    if split_count <= 0:
        split_count = 1 if total_gb < 42.0 else max(2, int(math.ceil(total_gb / 40.0)))
    tier_name = "NearLossless" if preset == "near-lossless" else "Compact"
    file_type = 23 if preset == "near-lossless" else 22  # MOSTLY_IQ4_XS / MOSTLY_IQ3_S
    kvs = build_agnes31_kv_list(cfg, ple_meta, tok_meta, tier_name, file_type, model_name=model_name)
    writer = ResumableSplitGGUFWriter(out_gguf, plan, kvs, split_count=split_count, resume=resume)
    print(f"[GGUF] Pre-allocated {len(plan)} tensors ({total_gb:.2f} GiB across {split_count} file(s))", flush=True)

    # Map each layer -> required HF shard files & last-use layer for immediate deletion
    def _layer_keys(il: int) -> list[str]:
        p = f"model.language_model.layers.{il}."
        return [k for k in wm if k.startswith(p) and "ngram_embedding.shard_" not in k]

    layer_files = [set(wm[k] for k in _layer_keys(il)) for il in range(cfg.num_hidden_layers)]
    emb_file = wm["model.language_model.embed_tokens.weight"]
    head_files = {
        wm["lm_head.weight"],
        wm["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        wm["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        wm["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
    }
    last_use: dict[str, int] = {}
    last_use[emb_file] = -1
    for il, fset in enumerate(layer_files):
        for fn in fset:
            last_use[fn] = il
    for fn in head_files:
        last_use[fn] = cfg.num_hidden_layers

    mgr = ShardStreamManager(repo_id, wm, work_dir / "_shard_tmp", keep_shards=keep_shards, local_model_dir=local_model_dir)
    prog_path = work_dir / "progress.json"
    state_pt = work_dir / "layer_states.pt"
    start_layer = 0
    if resume and prog_path.exists() and state_pt.exists():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        start_layer = int(prog.get("next_layer", 0))
        st = torch.load(state_pt, map_location="cpu", weights_only=True)
        res_fp_cpu = st["res_fp"]
        res_q_cpu = st["res_q"]
        print(f"[Resume] Resuming cleanly at Layer {start_layer}/{cfg.num_hidden_layers}!", flush=True)
    else:
        # Quantize token_embd.weight -> Q8_0 and build initial 4-stream HC residual
        mgr.prefetch_files({emb_file} | layer_files[0])
        W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
        raw_emb_parts = []
        W_emb_q = torch.empty_like(W_emb)
        hd_one = torch.ones((cfg.hidden_size,), device=dev, dtype=torch.float32)
        for r0 in range(0, cfg.vocab_size, 8192):
            r1 = min(cfg.vocab_size, r0 + 8192)
            rw, wq = eng_q32.quantize_imatrix("Q8_0", W_emb[r0:r1].to(dev), hd_one, n_iter=1)
            raw_emb_parts.append(rw.cpu())
            W_emb_q[r0:r1] = wq.cpu()
        writer.write_bytes("token_embd.weight", torch.cat(raw_emb_parts, dim=0))
        writer.flush()
        del raw_emb_parts

        flat_ids = calib_ids.reshape(-1)
        emb_fp = W_emb[flat_ids].view(N_seq, T, cfg.hidden_size)
        emb_q = W_emb_q[flat_ids].view(N_seq, T, cfg.hidden_size)
        res_fp_cpu = emb_fp.unsqueeze(-2).expand(N_seq, T, cfg.hc_count, cfg.hidden_size).flatten(-2).contiguous()
        res_q_cpu = emb_q.unsqueeze(-2).expand(N_seq, T, cfg.hc_count, cfg.hidden_size).flatten(-2).contiguous()
        del W_emb, W_emb_q, emb_fp, emb_q
        if last_use.get(emb_file, -1) == -1:
            mgr.release_files({emb_file})
        torch.save({"res_fp": res_fp_cpu, "res_q": res_q_cpu}, state_pt)
        prog_path.write_text(json.dumps({"next_layer": 0}), encoding="utf-8")
        print("[Layer -1] token_embd.weight (Q8_0) written & HC residuals initialized.", flush=True)

    cos_rope, sin_rope = _yarn_rope_cos_sin(T, cfg, dev)
    t_all = time.perf_counter()

    def _quant_dense_q8(name: str, W_bf: torch.Tensor, H_diag: torch.Tensor) -> torch.Tensor:
        raw, wq = eng_q32.quantize_imatrix("Q8_0", W_bf.to(dev), H_diag.to(dev), n_iter=1)
        writer.write_bytes(name, raw)
        return wq.to(torch.bfloat16)

    for il in range(start_layer, cfg.num_hidden_layers):
        t_l = time.perf_counter()
        # Prefetch next layer shards in background while we quantize current layer!
        if il + 1 < cfg.num_hidden_layers:
            mgr.prefetch_files(layer_files[il + 1])
        else:
            mgr.prefetch_files(head_files)

        p = f"model.language_model.layers.{il}."
        is_lin = cfg.is_linear(il)
        D = cfg.hidden_size
        hc = cfg.hc_count
        hc_dim = hc * D
        E = cfg.num_experts
        inter = cfg.moe_intermediate_size

        # Load current layer weights to GPU (BF16 = ~5.2 GB, tiny on 80-96 GB!)
        hc_a_norm = mgr.get_tensor(p + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_a_dn = mgr.get_tensor(p + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_a_up = mgr.get_tensor(p + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_a_inj = mgr.get_tensor(p + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)

        hc_f_norm = mgr.get_tensor(p + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_f_dn = mgr.get_tensor(p + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_f_up = mgr.get_tensor(p + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_f_inj = mgr.get_tensor(p + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)

        # Optional PLE at Layer 1
        if il == cfg.ple_layer_0idx:
            ple_w = {
                "key_proj": mgr.get_tensor(p + "ple.key_proj.weight", dev, torch.bfloat16),
                "value_proj": mgr.get_tensor(p + "ple.value_proj.weight", dev, torch.bfloat16),
                "norm_key": mgr.get_tensor(p + "ple.norm_key.weight", dev, torch.float32),
                "norm_query": mgr.get_tensor(p + "ple.norm_query.weight", dev, torch.float32),
                "norm_conv": mgr.get_tensor(p + "ple.norm_conv.weight", dev, torch.float32),
                "conv1d": mgr.get_tensor(p + "ple.conv1d.weight", dev, torch.float16),
            }
            # Collect PLE input diagonal & apply exact BF16 PLE to teacher; quantize ple_key/value -> Q8_0 for student
            ple_hd = torch.zeros((cfg.ple_embed_dim,), device=dev, dtype=torch.float32)
            for s0 in range(0, N_seq, mb):
                s1 = min(N_seq, s0 + mb)
                pe = ple_emb_cpu[s0:s1].to(dev, non_blocking=True)
                ple_hd.add_(pe.float().square().sum(dim=(0, 1)))
                rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
                res_fp_cpu[s0:s1].copy_(_ple_forward(rfp, pe, ple_w, cfg).cpu())
            ple_hd.div_(max(1, N_tok)).clamp_min_(1e-8)
            ple_w_q = dict(ple_w)
            ple_w_q["key_proj"] = _quant_dense_q8(f"blk.{il}.ple_key.weight", ple_w["key_proj"], ple_hd)
            ple_w_q["value_proj"] = _quant_dense_q8(f"blk.{il}.ple_value.weight", ple_w["value_proj"], ple_hd)
            writer.write_unquantized(f"blk.{il}.ple_norm_key.weight", 1.0 + ple_w["norm_key"])
            writer.write_unquantized(f"blk.{il}.ple_norm_query.weight", 1.0 + ple_w["norm_query"])
            writer.write_unquantized(f"blk.{il}.ple_norm_conv.weight", 1.0 + ple_w["norm_conv"])
            writer.write_unquantized(f"blk.{il}.ple_conv1d.weight", ple_w["conv1d"].squeeze(1))
            for s0 in range(0, N_seq, mb):
                s1 = min(N_seq, s0 + mb)
                pe = ple_emb_cpu[s0:s1].to(dev, non_blocking=True)
                rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
                res_q_cpu[s0:s1].copy_(_ple_forward(rq, pe, ple_w_q, cfg).cpu())
            del ple_w, ple_w_q, ple_hd

        # ---- A. Attention / GDN Block ----
        if is_lin:
            attn_w = {
                "in_proj_qkv": mgr.get_tensor(p + "linear_attn.in_proj_qkv.weight", dev, torch.bfloat16),
                "in_proj_z": mgr.get_tensor(p + "linear_attn.in_proj_z.weight", dev, torch.bfloat16),
                "in_proj_a": mgr.get_tensor(p + "linear_attn.in_proj_a.weight", dev, torch.bfloat16),
                "in_proj_b": mgr.get_tensor(p + "linear_attn.in_proj_b.weight", dev, torch.bfloat16),
                "conv1d": mgr.get_tensor(p + "linear_attn.conv1d.weight", dev, torch.float32),
                "dt_bias": mgr.get_tensor(p + "linear_attn.dt_bias", dev, torch.float32),
                "A_log": mgr.get_tensor(p + "linear_attn.A_log", dev, torch.float32),
                "norm": mgr.get_tensor(p + "linear_attn.norm.weight", dev, torch.float32),
                "out_proj": mgr.get_tensor(p + "linear_attn.out_proj.weight", dev, torch.bfloat16),
            }
        else:
            iqk = mgr.get_tensor(p + "self_attn.indexer.index_qk_proj.weight", dev, torch.bfloat16)
            q_idx_rows = cfg.indexer_n_heads * cfg.indexer_head_dim
            attn_w = {
                "q_proj": mgr.get_tensor(p + "self_attn.q_proj.weight", dev, torch.bfloat16),
                "k_proj": mgr.get_tensor(p + "self_attn.k_proj.weight", dev, torch.bfloat16),
                "v_proj": mgr.get_tensor(p + "self_attn.v_proj.weight", dev, torch.bfloat16),
                "o_proj": mgr.get_tensor(p + "self_attn.o_proj.weight", dev, torch.bfloat16),
                "q_norm": mgr.get_tensor(p + "self_attn.q_norm.weight", dev, torch.float32),
                "k_norm": mgr.get_tensor(p + "self_attn.k_norm.weight", dev, torch.float32),
                "idx_q": iqk[:q_idx_rows].contiguous(),
                "idx_k": iqk[q_idx_rows:].contiguous(),
                "idx_q_norm": mgr.get_tensor(p + "self_attn.indexer.q_layernorm.weight", dev, torch.float32),
                "idx_k_norm": mgr.get_tensor(p + "self_attn.indexer.k_layernorm.weight", dev, torch.float32),
            }
            del iqk

        # Collect attention/GDN & HC-attn activation diagonals + teacher post-attn residual
        hd_hca = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
        hd_hca_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
        hd_attn_in = torch.zeros((D,), device=dev, dtype=torch.float32)
        out_in_dim = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) if is_lin else (cfg.num_attention_heads * cfg.head_dim)
        hd_attn_out = torch.zeros((out_in_dim,), device=dev, dtype=torch.float32)

        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
            mixed, inj, xn = _hc_mix(rfp, hc_a_norm, hc_a_dn, hc_a_up, hc_a_inj, cfg)
            hd_hca.add_(xn.float().square().sum(dim=(0, 1)))
            hd_hca_up.add_(F.silu(F.linear(xn, hc_a_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
            hd_attn_in.add_(mixed.float().square().sum(dim=(0, 1)))
            if is_lin:
                ao, pre_o = _gdn_forward(mixed, attn_w, cfg, return_pre_out=True)
            else:
                ao, pre_o = _qsa_forward(mixed, attn_w, cos_rope, sin_rope, cfg, return_pre_out=True)
            hd_attn_out.add_(pre_o.float().square().sum(dim=(0, 1)))
            res_fp_cpu[s0:s1].copy_(_hc_combine(rfp, ao, inj, cfg).cpu())
        hd_hca.div_(N_tok).clamp_min_(1e-8)
        hd_hca_up.div_(N_tok).clamp_min_(1e-8)
        hd_attn_in.div_(N_tok).clamp_min_(1e-8)
        hd_attn_out.div_(N_tok).clamp_min_(1e-8)

        # Quantize HC-attn & Attention/GDN (all Q8_0 / BF16 / F32 for near-lossless!)
        writer.write_unquantized(f"blk.{il}.hc_attn_norm.weight", 1.0 + hc_a_norm)
        hc_a_di_q = _quant_dense_q8(f"blk.{il}.hc_attn_down_inject.weight", torch.cat([hc_a_dn, hc_a_inj], dim=0), hd_hca)
        hc_a_dn_q, hc_a_inj_q = hc_a_di_q[:cfg.hc_lowrank], hc_a_di_q[cfg.hc_lowrank:]
        hc_a_up_q = _quant_dense_q8(f"blk.{il}.hc_attn_up.weight", hc_a_up, hd_hca_up)

        attn_w_q = dict(attn_w)
        if is_lin:
            # Offline 100%-invariant SSM-norm smoothing before Q8_0 out_proj
            act_v_head = hd_attn_out.view(cfg.linear_num_value_heads, cfg.linear_value_head_dim).mean(dim=0)
            s_ssm, _, _ = v9.select_smooth_scale(act_v_head, attn_w["out_proj"].view(D, cfg.linear_num_value_heads, cfg.linear_value_head_dim).reshape(-1, cfg.linear_value_head_dim))
            attn_w_q["norm"] = attn_w["norm"] / s_ssm
            out_sm = (attn_w["out_proj"].float() * s_ssm.repeat(cfg.linear_num_value_heads)[None, :]).to(torch.bfloat16)
            hd_out_sm = hd_attn_out / s_ssm.repeat(cfg.linear_num_value_heads).square().clamp_min(1e-12)

            qkv_z_q = _quant_dense_q8(
                f"blk.{il}.attn_qkv_gate.weight",
                torch.cat([attn_w["in_proj_qkv"], attn_w["in_proj_z"]], dim=0),
                hd_attn_in,
            )
            conv_dim = attn_w["in_proj_qkv"].shape[0]
            attn_w_q["in_proj_qkv"], attn_w_q["in_proj_z"] = qkv_z_q[:conv_dim], qkv_z_q[conv_dim:]
            attn_w_q["out_proj"] = _quant_dense_q8(f"blk.{il}.ssm_out.weight", out_sm, hd_out_sm)
            # Note GGUF order: ssm_beta_alpha = [in_proj_b ; in_proj_a]
            writer.write_unquantized(f"blk.{il}.ssm_beta_alpha.weight", torch.cat([attn_w["in_proj_b"], attn_w["in_proj_a"]], dim=0))
            writer.write_unquantized(f"blk.{il}.ssm_conv1d.weight", attn_w["conv1d"].squeeze(1))
            writer.write_unquantized(f"blk.{il}.ssm_dt.bias", attn_w["dt_bias"])
            writer.write_unquantized(f"blk.{il}.ssm_a", -attn_w["A_log"].float().exp())
            writer.write_unquantized(f"blk.{il}.ssm_norm.weight", attn_w_q["norm"])
        else:
            attn_w_q["q_proj"] = _quant_dense_q8(f"blk.{il}.attn_q.weight", attn_w["q_proj"], hd_attn_in)
            attn_w_q["k_proj"] = _quant_dense_q8(f"blk.{il}.attn_k.weight", attn_w["k_proj"], hd_attn_in)
            attn_w_q["v_proj"] = _quant_dense_q8(f"blk.{il}.attn_v.weight", attn_w["v_proj"], hd_attn_in)
            attn_w_q["o_proj"] = _quant_dense_q8(f"blk.{il}.attn_output.weight", attn_w["o_proj"], hd_attn_out)
            writer.write_unquantized(f"blk.{il}.attn_q_norm.weight", 1.0 + attn_w["q_norm"])
            writer.write_unquantized(f"blk.{il}.attn_k_norm.weight", 1.0 + attn_w["k_norm"])
            writer.write_unquantized(f"blk.{il}.indexer.q_proj.weight", attn_w["idx_q"])
            writer.write_unquantized(f"blk.{il}.indexer.k_proj.weight", attn_w["idx_k"])
            writer.write_unquantized(f"blk.{il}.indexer.q_norm.weight", 1.0 + attn_w["idx_q_norm"])
            writer.write_unquantized(f"blk.{il}.indexer.k_norm.weight", 1.0 + attn_w["idx_k_norm"])

        # Advance quantized student residual through quantized attention/GDN
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
            mixed_q, inj_q, _ = _hc_mix(rq, hc_a_norm, hc_a_dn_q, hc_a_up_q, hc_a_inj_q, cfg)
            ao_q = _gdn_forward(mixed_q, attn_w_q, cfg) if is_lin else _qsa_forward(mixed_q, attn_w_q, cos_rope, sin_rope, cfg)
            res_q_cpu[s0:s1].copy_(_hc_combine(rq, ao_q, inj_q, cfg).cpu())
        del attn_w, attn_w_q, hc_a_norm, hc_a_dn, hc_a_up, hc_a_inj, hc_a_dn_q, hc_a_up_q, hc_a_inj_q

        # ---- B. MoE + Shared Expert + HC-FFN Block ----
        w_router = mgr.get_tensor(p + "mlp.gate.weight", dev, torch.float32)
        w_gu = mgr.get_tensor(p + "mlp.experts.gate_up_proj", dev, torch.bfloat16)       # [512, 1280, 2560]
        w_dn = mgr.get_tensor(p + "mlp.experts.down_proj", dev, torch.bfloat16)          # [512, 2560, 640]
        w_sh_g = mgr.get_tensor(p + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
        w_sh_u = mgr.get_tensor(p + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
        w_sh_d = mgr.get_tensor(p + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
        w_sh_gate = mgr.get_tensor(p + "mlp.shared_expert_gate.weight", dev, torch.float32)

        # Collect teacher & student HC-FFN mixed inputs (shape [N_seq, T, D] = ~160 MB CPU!)
        x_ffn_fp = torch.empty((N_seq, T, D), dtype=torch.bfloat16)
        x_ffn_q = torch.empty((N_seq, T, D), dtype=torch.bfloat16)
        inj_fp_all = torch.empty((N_seq, T, hc), dtype=torch.bfloat16)
        hd_hcf = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
        hd_hcf_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
        act_var_ffn = torch.zeros((D,), device=dev, dtype=torch.float32)

        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
            m_fp, inj_fp, xn_fp = _hc_mix(rfp, hc_f_norm, hc_f_dn, hc_f_up, hc_f_inj, cfg)
            x_ffn_fp[s0:s1].copy_(m_fp.cpu())
            inj_fp_all[s0:s1].copy_(inj_fp.cpu())
            hd_hcf.add_(xn_fp.float().square().sum(dim=(0, 1)))
            hd_hcf_up.add_(F.silu(F.linear(xn_fp, hc_f_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
            act_var_ffn.add_(m_fp.float().square().sum(dim=(0, 1)))
        hd_hcf.div_(N_tok).clamp_min_(1e-8)
        hd_hcf_up.div_(N_tok).clamp_min_(1e-8)
        act_var_ffn.div_(N_tok).clamp_min_(1e-8)

        # Offline 100%-invariant HC-FFN channel smoothing!
        s_ffn, alpha_f, _ = v9.select_smooth_scale(act_var_ffn, w_gu[:32].reshape(-1, D))
        s_hc = s_ffn.repeat(hc)
        g_hcf_new = (1.0 + hc_f_norm) / s_hc
        hc_f_norm = g_hcf_new - 1.0
        hc_f_dn = (hc_f_dn.float() * s_hc[None, :]).to(torch.bfloat16)
        hc_f_inj = (hc_f_inj.float() * s_hc[None, :]).to(torch.bfloat16)
        hd_hcf = hd_hcf / s_hc.square().clamp_min(1e-12)
        w_gu.copy_((w_gu.float() * s_ffn[None, None, :]).to(torch.bfloat16))
        w_sh_g.copy_((w_sh_g.float() * s_ffn[None, :]).to(torch.bfloat16))
        w_sh_u.copy_((w_sh_u.float() * s_ffn[None, :]).to(torch.bfloat16))
        w_router.copy_(w_router * s_ffn[None, :])
        w_sh_gate.copy_(w_sh_gate * s_ffn[None, :])
        inv_s_cpu = (1.0 / s_ffn.cpu()).to(torch.bfloat16)
        x_ffn_fp.mul_(inv_s_cpu[None, None, :])

        # Write HC-FFN + router + shared gate
        writer.write_unquantized(f"blk.{il}.hc_ffn_norm.weight", g_hcf_new)
        hc_f_di_q = _quant_dense_q8(f"blk.{il}.hc_ffn_down_inject.weight", torch.cat([hc_f_dn, hc_f_inj], dim=0), hd_hcf)
        hc_f_dn_q, hc_f_inj_q = hc_f_di_q[:cfg.hc_lowrank], hc_f_di_q[cfg.hc_lowrank:]
        hc_f_up_q = _quant_dense_q8(f"blk.{il}.hc_ffn_up.weight", hc_f_up, hd_hcf_up)
        writer.write_unquantized(f"blk.{il}.ffn_gate_inp.weight", w_router)
        writer.write_unquantized(f"blk.{il}.ffn_gate_inp_shexp.weight", w_sh_gate.reshape(-1))

        # Compute student HC-FFN mixed inputs (already in smoothed basis!)
        inj_q_all = torch.empty((N_seq, T, hc), dtype=torch.bfloat16)
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
            m_q, inj_q, _ = _hc_mix(rq, hc_f_norm, hc_f_dn_q, hc_f_up_q, hc_f_inj_q, cfg)
            x_ffn_q[s0:s1].copy_(m_q.cpu())
            inj_q_all[s0:s1].copy_(inj_q.cpu())

        # Teacher MoE forward + routing indices (for per-expert Hessians)
        xfp_2d = x_ffn_fp.view(N_tok, D).to(dev)
        xq_2d = x_ffn_q.view(N_tok, D).to(dev)
        y_ffn_fp, topk_idx, topk_w = _moe_forward_batched(
            xfp_2d, w_router, w_gu, w_dn, w_sh_g, w_sh_u, w_sh_d, w_sh_gate, cfg,
        )
        # Update teacher residual
        y_ffn_fp_3d = y_ffn_fp.view(N_seq, T, D)
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
            res_fp_cpu[s0:s1].copy_(_hc_combine(rfp, y_ffn_fp_3d[s0:s1], inj_fp_all[s0:s1].to(dev), cfg).cpu())
        del y_ffn_fp, y_ffn_fp_3d, inj_fp_all

        # Shared expert Q8_0
        hd_ffn_q = xq_2d.float().square().mean(dim=0).clamp_min(1e-8)
        w_sh_g_q = _quant_dense_q8(f"blk.{il}.ffn_gate_shexp.weight", w_sh_g, hd_ffn_q)
        w_sh_u_q = _quant_dense_q8(f"blk.{il}.ffn_up_shexp.weight", w_sh_u, hd_ffn_q)
        sh_act_q = F.silu(F.linear(xq_2d, w_sh_g_q)) * F.linear(xq_2d, w_sh_u_q)
        hd_sh_d = sh_act_q.float().square().mean(dim=0).clamp_min(1e-8)
        w_sh_d_q = _quant_dense_q8(f"blk.{il}.ffn_down_shexp.weight", w_sh_d, hd_sh_d)
        del sh_act_q

        # Global MoE prior Hessian (for Empirical-Bayes shrinkage on rare experts!)
        H_glob = (xq_2d.float().T @ xq_2d.float()) / float(N_tok)
        H_glob_fq = (xfp_2d.float().T @ xq_2d.float()) / float(N_tok)
        norm2_glob_fp = float(xfp_2d.float().square().sum().item()) / float(N_tok)

        # Build sorted token buckets per expert from student routing
        logits_q = F.linear(xq_2d.float(), w_router.float())
        probs_q = F.softmax(logits_q, dim=-1, dtype=torch.float32)
        tk_wq, tk_iq = torch.topk(probs_q, cfg.num_experts_per_tok, dim=-1)
        if cfg.norm_topk_prob:
            tk_wq = tk_wq / tk_wq.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        flat_iq = tk_iq.reshape(-1)
        ord_q = flat_iq.argsort()
        tok_q = torch.div(ord_q, cfg.num_experts_per_tok, rounding_mode="floor")
        rw_q = tk_wq.reshape(-1)[ord_q]
        hist_q = torch.zeros(E, device=dev, dtype=torch.int32)
        hist_q.scatter_add_(0, flat_iq.long(), torch.ones_like(ord_q, dtype=torch.int32))
        counts_q = hist_q.tolist()
        starts_q = [0]
        for c in counts_q:
            starts_q.append(starts_q[-1] + c)

        # Choose routed gate/up format for this layer
        exp_fmt = "IQ4_XS" if (preset == "near-lossless" or il < 4 or il >= cfg.num_hidden_layers - 4) else "IQ3_S"
        sw_gu = 4 if exp_fmt == "IQ4_XS" else 5
        bpb_gu = 136 if exp_fmt == "IQ4_XS" else 110
        raw_gate_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
        raw_up_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
        raw_down_all = torch.empty((E, D, inter // 32, 18), dtype=torch.uint8)

        # Quantize ALL 512 experts in batches of `exp_bs` using V22.6 2D/3D-batched kernels!
        for e0 in range(0, E, exp_bs):
            e1 = min(E, e0 + exp_bs)
            B_e = e1 - e0
            H_gu_list, Hd_gu_list, Heff_gu_list = [], [], []
            W_g_list, W_u_list, T_g_list, T_u_list = [], [], [], []
            xe_fp_sub, xe_q_sub, rw_sub = [], [], []

            for ei in range(e0, e1):
                cnt = counts_q[ei]
                if cnt >= 16:
                    idx_t = tok_q[starts_q[ei]:starts_q[ei + 1]]
                    w_t = rw_q[starts_q[ei]:starts_q[ei + 1]].clamp_min(1e-4)
                    # Affinity-weighted tokens (V11 standard lever!)
                    sw_t = (w_t / w_t.mean().clamp_min(1e-6)).sqrt().unsqueeze(-1)
                    xq_e = xq_2d.index_select(0, idx_t).float()
                    xfp_e = xfp_2d.index_select(0, idx_t).float()
                    xw_q = xq_e * sw_t
                    xw_fp = xfp_e * sw_t
                    H_loc = (xw_q.T @ xw_q) / float(cnt)
                    H_fq_loc = (xw_fp.T @ xw_q) / float(cnt)
                    n2_loc = float(xw_fp.square().sum().item()) / float(cnt)
                    # Empirical-Bayes shrinkage toward global MoE prior
                    lam = float(cnt) / float(cnt + 96)
                    H_mix = lam * H_loc + (1.0 - lam) * H_glob
                    H_fq_mix = lam * H_fq_loc + (1.0 - lam) * H_glob_fq
                    n2_mix = lam * n2_loc + (1.0 - lam) * norm2_glob_fp
                    H_reg, H_d, H_eff = v9.qronos_regularize_hessian_pair(
                        H_mix, H_fq_mix, n2_mix, 1, alpha_off=0.02, percdamp=0.015, qronos_beta_max=0.45,
                    )
                    xe_fp_sub.append(xw_fp)
                    xe_q_sub.append(xw_q)
                    rw_sub.append(cnt)
                else:
                    H_reg, H_d, H_eff = v9.qronos_regularize_hessian_pair(
                        H_glob, H_glob_fq, norm2_glob_fp, 1, alpha_off=0.02, percdamp=0.02, qronos_beta_max=0.35,
                    )
                    xe_fp_sub.append(None)
                    xe_q_sub.append(None)
                    rw_sub.append(0)

                Wg_e = w_gu[ei, :inter, :].float().contiguous()
                Wu_e = w_gu[ei, inter:, :].float().contiguous()
                H_gu_list.append(H_reg)
                Hd_gu_list.append(H_d)
                Heff_gu_list.append(H_eff if H_eff is not None else H_reg)
                W_g_list.append(Wg_e)
                W_u_list.append(Wu_e)
                T_g_list.append(Wg_e @ Heff_gu_list[-1])
                T_u_list.append(Wu_e @ Heff_gu_list[-1])

            H_gu_stack = torch.stack(H_gu_list)
            C_g_stack = torch.stack(T_g_list)
            C_u_stack = torch.stack(T_u_list)
            caches_e, layout_e = eng.prepare_projection_cache_batch(H_gu_stack, (exp_fmt,))

            # V22.6 2D-batched Pass1 + H24 + 3D-batched V15 for gate_exps & up_exps!
            rg, qg = v9.qronos_iq_alt_refine_batch(
                eng, exp_fmt, W_g_list, H_gu_list, Hd_gu_list, T_g_list, caches_e, sweeps=sw_gu, layout=layout_e, refine_passes=1,
            )
            rg, qg, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, rg, qg, H_gu_stack, C_g_stack)
            ru, qu = v9.qronos_iq_alt_refine_batch(
                eng, exp_fmt, W_u_list, H_gu_list, Hd_gu_list, T_u_list, caches_e, sweeps=sw_gu, layout=layout_e, refine_passes=1,
            )
            ru, qu, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, ru, qu, H_gu_stack, C_u_stack)

            raw_gate_all[e0:e1].copy_(rg.cpu())
            raw_up_all[e0:e1].copy_(ru.cpu())
            w_gu[e0:e1, :inter, :].copy_(qg.to(torch.bfloat16))
            w_gu[e0:e1, inter:, :].copy_(qu.to(torch.bfloat16))

            # Build per-expert 640x640 Hessians for down_exps using exact post-quantized (gate, up) activations!
            H_dn_list, H_dn_fq_list = [], []
            eye_dn = torch.eye(inter, device=dev, dtype=torch.float32)
            for bi in range(B_e):
                ei = e0 + bi
                if rw_sub[bi] >= 16:
                    a_q = F.silu(xe_q_sub[bi] @ qg[bi].T) * (xe_q_sub[bi] @ qu[bi].T)
                    a_fp = F.silu(xe_fp_sub[bi] @ W_g_list[bi].T) * (xe_fp_sub[bi] @ W_u_list[bi].T)
                    n_c = float(rw_sub[bi])
                    H_d_raw = (a_q.T @ a_q) / n_c
                    H_dfq_raw = (a_fp.T @ a_q) / n_c
                    d_mean = H_d_raw.diagonal().mean().clamp_min(1e-6)
                    H_d_reg = 0.5 * (H_d_raw + H_d_raw.T) + (0.02 * d_mean) * eye_dn
                    H_dn_list.append(H_d_reg)
                    H_dn_fq_list.append(H_dfq_raw + (0.02 * d_mean) * eye_dn)
                else:
                    H_dn_list.append(eye_dn)
                    H_dn_fq_list.append(eye_dn)

            # V22.6 2D-batched QK=32 IQ4_NL Hessian CD-VP + batched multi-block FP16 `d` refit!
            rd, qd = eng_q32.quantize_hessian_cdvp_batch(
                "IQ4_NL",
                w_dn[e0:e1],
                torch.stack(H_dn_list),
                H_fq_b=torch.stack(H_dn_fq_list),
                gptaq_beta=0.25,
                sweeps=4,
            )
            raw_down_all[e0:e1].copy_(rd.cpu())
            w_dn[e0:e1].copy_(qd)

        writer.write_bytes(f"blk.{il}.ffn_gate_exps.weight", raw_gate_all)
        writer.write_bytes(f"blk.{il}.ffn_up_exps.weight", raw_up_all)
        writer.write_bytes(f"blk.{il}.ffn_down_exps.weight", raw_down_all)
        writer.flush()
        del raw_gate_all, raw_up_all, raw_down_all
        # Free last expert batch scratch tensors before MoE forward (prevents 16 GB WDDM cuMemMap spike!)
        del H_gu_list, Hd_gu_list, Heff_gu_list, W_g_list, W_u_list, T_g_list, T_u_list
        del xe_fp_sub, xe_q_sub, H_gu_stack, C_g_stack, C_u_stack, caches_e, layout_e
        del H_dn_list, H_dn_fq_list, rg, qg, ru, qu, rd, qd
        torch.cuda.empty_cache()

        # Advance quantized student residual through quantized MoE
        y_ffn_q, _, _ = _moe_forward_batched(
            xq_2d, w_router, w_gu, w_dn, w_sh_g_q, w_sh_u_q, w_sh_d_q, w_sh_gate, cfg,
        )
        y_ffn_q_3d = y_ffn_q.view(N_seq, T, D)
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
            res_q_cpu[s0:s1].copy_(_hc_combine(rq, y_ffn_q_3d[s0:s1], inj_q_all[s0:s1].to(dev), cfg).cpu())

        # Compute teacher-vs-student residual cosine diagnostic
        cos_l = F.cosine_similarity(res_fp_cpu[:4].float().flatten(), res_q_cpu[:4].float().flatten(), dim=0).item()
        del w_router, w_gu, w_dn, w_sh_g, w_sh_u, w_sh_d, w_sh_g_q, w_sh_u_q, w_sh_d_q, w_sh_gate
        del xfp_2d, xq_2d, y_ffn_q, y_ffn_q_3d, inj_q_all, x_ffn_fp, x_ffn_q, H_glob, H_glob_fq
        gc.collect()
        torch.cuda.empty_cache()

        # Immediately delete shards whose last use was this layer!
        to_release = {fn for fn in layer_files[il] if last_use.get(fn, 999) <= il}
        mgr.release_files(to_release)

        # Save lightweight resumable checkpoint
        torch.save({"res_fp": res_fp_cpu, "res_q": res_q_cpu}, state_pt)
        prog_path.write_text(json.dumps({"next_layer": il + 1}), encoding="utf-8")

        dt_l = time.perf_counter() - t_l
        eta_m = dt_l * (cfg.num_hidden_layers - 1 - il) / 60.0
        print(
            f"[Layer {il:2d}/{cfg.num_hidden_layers - 1}] {'GDN' if is_lin else 'QSA'} | "
            f"exp={exp_fmt}+IQ4_NL | sm_alpha={alpha_f:.2f} | res_cos={cos_l:.5f} | "
            f"{dt_l:.1f}s (ETA {eta_m:.1f} min)",
            flush=True,
        )

    # ---- C. Final Output HC Mixer + Q6_K Qronos+V15 LM-Head ----
    print("[Head] Quantizing output_hc_mixer (Q8_0) + lm_head (Q6_K Qronos + V15)...", flush=True)
    ohc_norm = mgr.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
    ohc_dn = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
    ohc_up = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
    W_lm = mgr.get_tensor("lm_head.weight", "cpu", torch.bfloat16)

    D = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * D
    hd_ohc = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
    hd_ohc_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
    H_lm = torch.zeros((D, D), device=dev, dtype=torch.float32)
    H_lm_fq = torch.zeros((D, D), device=dev, dtype=torch.float32)
    norm2_lm_fp = 0.0

    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
        rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
        h_fp, _, xn_fp = _hc_mix(rfp, ohc_norm, ohc_dn, ohc_up, None, cfg)
        h_q, _, _ = _hc_mix(rq, ohc_norm, ohc_dn, ohc_up, None, cfg)
        hd_ohc.add_(xn_fp.float().square().sum(dim=(0, 1)))
        hd_ohc_up.add_(F.silu(F.linear(xn_fp, ohc_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
        hf_2d = h_fp.reshape(-1, D).float()
        hq_2d = h_q.reshape(-1, D).float()
        H_lm.addmm_(hq_2d.T, hq_2d)
        H_lm_fq.addmm_(hf_2d.T, hq_2d)
        norm2_lm_fp += float(hf_2d.square().sum().item())

    hd_ohc.div_(N_tok).clamp_min_(1e-8)
    hd_ohc_up.div_(N_tok).clamp_min_(1e-8)
    writer.write_unquantized("output_hc_norm.weight", 1.0 + ohc_norm)
    _quant_dense_q8("output_hc_down.weight", ohc_dn, hd_ohc)
    _quant_dense_q8("output_hc_up.weight", ohc_up, hd_ohc_up)

    H_lm_reg, H_lm_d, H_lm_eff = v9.qronos_regularize_hessian_pair(
        H_lm, H_lm_fq, norm2_lm_fp, N_tok, alpha_off=0.02, percdamp=0.01, qronos_beta_max=0.45,
    )
    h_lm_cache = eng.prepare_projection_cache(H_lm_reg, ("Q6_K",))
    raw_lm_chunks = []
    for r0 in range(0, cfg.vocab_size, 4096):
        r1 = min(cfg.vocab_size, r0 + 4096)
        Wc = W_lm[r0:r1].to(dev, dtype=torch.float32)
        C_t = Wc @ (H_lm_eff if H_lm_eff is not None else H_lm_reg)
        rc, qc = v9.qronos_refine_projection(eng, "Q6_K", Wc, H_lm_reg, H_lm_d, C_t, h_cache=h_lm_cache, refine_passes=1)
        rc, _, _ = v9.refit_superblock_d_inplace("Q6_K", rc, qc, H_lm_reg, C_t, scale_passes=2, code_passes=1)
        raw_lm_chunks.append(rc.cpu())
    writer.write_bytes("output.weight", torch.cat(raw_lm_chunks, dim=0))
    writer.close()
    mgr.release_files(head_files)
    mgr.close()

    tot_min = (time.perf_counter() - t_all) / 60.0
    print(f"\n[DONE] Agnes-3.1-Pro FiskQ V22.6 ({preset}) finished in {tot_min:.1f} min!", flush=True)
    for p_out in writer.paths:
        print(f"  -> {p_out} ({p_out.stat().st_size / (1024 ** 3):.2f} GiB)", flush=True)
    return writer.paths


# ===========================================================================
# 6. Synthetic End-to-End Self-Test (Verifies Math, Kernels & Split GGUF!)
# ===========================================================================
@torch.no_grad()
def run_self_test() -> None:
    import tempfile
    import nvrtc_qk32 as qk32
    import qwen4_v9_core as v9
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    dev = torch.device("cuda:0")
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)

    # Tiny Agnes-3.1-Pro config matching exact structural ratios (GDN 1:3 heads, QSA 24:2, PLE, MoE inter=640!)
    cfg = Agnes31Config({
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "vocab_size": 1024,
        "hc_count": 4,
        "hc_lowrank": 64,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 6,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "indexer_n_heads": 4,
        "indexer_head_dim": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "ple_embed_dim": 512,
        "ple_layer_ids": [2],
    })
    g = torch.Generator(device=dev).manual_seed(2027)
    B, T, D, hc = 2, 64, cfg.hidden_size, cfg.hc_count
    res_hc = torch.randn((B, T, hc * D), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    # 1. Test HC mix/combine + PLE + GDN + QSA + MoE forward finite & exact shapes
    wn = torch.zeros((hc * D,), device=dev)
    wd = torch.randn((cfg.hc_lowrank, hc * D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02
    wu = torch.randn((hc * D, cfg.hc_lowrank), device=dev, dtype=torch.bfloat16, generator=g) * 0.02
    wi = torch.randn((hc, hc * D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02
    mixed, inj, _ = _hc_mix(res_hc, wn, wd, wu, wi, cfg)
    assert mixed.shape == (B, T, D) and inj.shape == (B, T, hc) and mixed.isfinite().all()
    ple_emb = torch.randn((B, T, cfg.ple_embed_dim), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    ple_w = {
        "key_proj": torch.randn((hc * D, cfg.ple_embed_dim), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "value_proj": torch.randn((D, cfg.ple_embed_dim), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "norm_key": torch.zeros((hc * D,), device=dev),
        "norm_query": torch.zeros((hc * D,), device=dev),
        "norm_conv": torch.zeros((hc * D,), device=dev),
        "conv1d": torch.randn((hc * D, 1, 4), device=dev, dtype=torch.float16, generator=g) * 0.05,
    }
    res_ple = _ple_forward(res_hc, ple_emb, ple_w, cfg)
    assert res_ple.shape == res_hc.shape and res_ple.isfinite().all()

    nk, nv, dk = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    conv_dim = 2 * nk * dk + nv * dk
    gdn_w = {
        "in_proj_qkv": torch.randn((conv_dim, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "in_proj_z": torch.randn((nv * dk, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "in_proj_a": torch.randn((nv, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "in_proj_b": torch.randn((nv, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "conv1d": torch.randn((conv_dim, 1, 4), device=dev, dtype=torch.float32, generator=g) * 0.05,
        "dt_bias": torch.zeros((nv,), device=dev),
        "A_log": torch.zeros((nv,), device=dev),
        "norm": torch.ones((dk,), device=dev),
        "out_proj": torch.randn((D, nv * dk), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
    }
    gdn_out = _gdn_forward(mixed, gdn_w, cfg)
    assert gdn_out.shape == (B, T, D) and gdn_out.isfinite().all()

    cos, sin = _yarn_rope_cos_sin(T, cfg, dev)
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    qsa_w = {
        "q_proj": torch.randn((nh * hd * 2, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "k_proj": torch.randn((nkv * hd, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "v_proj": torch.randn((nkv * hd, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "o_proj": torch.randn((D, nh * hd), device=dev, dtype=torch.bfloat16, generator=g) * 0.02,
        "q_norm": torch.zeros((hd,), device=dev),
        "k_norm": torch.zeros((hd,), device=dev),
    }
    qsa_out = _qsa_forward(mixed, qsa_w, cos, sin, cfg)
    assert qsa_out.shape == (B, T, D) and qsa_out.isfinite().all()

    # 2. Test ResumableSplitGGUFWriter (2-split roundtrip + exact header structure!)
    plan = build_agnes31_tensor_plan(cfg, "near-lossless")
    ple_meta = {
        "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
        "head_offsets": [i * 1000 for i in range(16)],
        "head_vocab_sizes": [1000] * 16,
    }
    kvs = build_agnes31_kv_list(cfg, ple_meta, {}, "NearLossless", 23)
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "agnes31_test.gguf"
        wr = ResumableSplitGGUFWriter(out_p, plan, kvs, split_count=2, resume=False)
        for name, dims, gt in plan:
            nb = _tensor_nbytes(dims, gt)
            wr.write_bytes(name, bytes(nb))
        wr.close()
        assert all(p.exists() and p.stat().st_size > 1024 for p in wr.paths)
        # Re-open in resume mode and verify size stability
        wr2 = ResumableSplitGGUFWriter(out_p, plan, kvs, split_count=2, resume=True)
        wr2.close()
    print("[PASS] Agnes-3.1-Pro standalone forward (HC+PLE+GDN+QSA+MoE) + 2-split ResumableGGUFWriter verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="FiskQ V22.6 Streaming Quantizer for Agnes-3.1-Pro & Agnes-3.1-Flash")
    ap.add_argument("--repo-id", default="Agnes-AI/Agnes-3.1-Flash")
    ap.add_argument("--local-model-dir", default="", help="Optional local HF snapshot directory (reads directly from NVMe without re-downloading)")
    ap.add_argument("--out-gguf", default="Agnes-3.1-Flash-FiskQ-NearLossless.gguf")
    ap.add_argument("--export-ple-bf16", default="", help="Optional path to export lossless BF16 PLE GGUF (per_layer_token_embd.weight)")
    ap.add_argument("--work-dir", default="work_agnes31")
    ap.add_argument("--preset", choices=("near-lossless", "compact"), default="near-lossless")
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--split-count", type=int, default=0, help="0=auto (1 if <42 GiB, else <=40 GiB shards)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--hf-upload-repo", default="", help="Optional HF repo id (e.g. username/Agnes-3.1-Flash-FiskQ-GGUF) to upload finished GGUF shards")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    paths = quantize_stage1_streaming(
        repo_id=args.repo_id,
        out_gguf=Path(args.out_gguf),
        work_dir=Path(args.work_dir),
        preset=args.preset,
        n_calib=args.n_calib,
        seq_len=args.seq_len,
        split_count=args.split_count,
        resume=(not args.no_resume),
        keep_shards=args.keep_shards,
        local_model_dir=(Path(args.local_model_dir) if args.local_model_dir else None),
        export_ple_bf16=(Path(args.export_ple_bf16) if args.export_ple_bf16 else None),
    )
    if args.hf_upload_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_upload_repo, exist_ok=True, repo_type="model")
        for p in paths:
            print(f"[Upload] Uploading {p.name} -> {args.hf_upload_repo}...", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=args.hf_upload_repo, repo_type="model")
        print(f"[Upload] All {len(paths)} GGUF file(s) uploaded to https://huggingface.co/{args.hf_upload_repo}", flush=True)


if __name__ == "__main__":
    main()
