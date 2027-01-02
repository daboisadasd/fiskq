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
GGML_Q5_0 = 6
GGML_Q8_0 = 8
GGML_Q2_K = 10
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ2_XXS = 16
GGML_IQ2_XS = 17
GGML_IQ3_XXS = 18
GGML_IQ1_S = 19
GGML_IQ4_NL = 20
GGML_IQ3_S = 21
GGML_IQ2_S = 22
GGML_IQ4_XS = 23
GGML_IQ1_M = 29
GGML_BF16 = 30
GGML_MXFP4 = 39

GGML_SPEC = {
    GGML_F32:     (1,   4),
    GGML_F16:     (1,   2),
    GGML_BF16:    (1,   2),
    GGML_Q5_0:    (32,  22),
    GGML_Q8_0:    (32,  34),
    GGML_MXFP4:   (32,  17),
    GGML_IQ4_NL:  (32,  18),
    GGML_Q2_K:    (256, 84),
    GGML_Q3_K:    (256, 110),
    GGML_Q4_K:    (256, 144),
    GGML_Q5_K:    (256, 176),
    GGML_Q6_K:    (256, 210),
    GGML_IQ1_S:   (256, 50),
    GGML_IQ1_M:   (256, 56),
    GGML_IQ2_XXS: (256, 66),
    GGML_IQ2_XS:  (256, 74),
    GGML_IQ2_S:   (256, 82),
    GGML_IQ3_XXS: (256, 98),
    GGML_IQ3_S:   (256, 110),
    GGML_IQ4_XS:  (256, 136),
}
FMT_TO_GGML = {
    "F32": GGML_F32,
    "F16": GGML_F16,
    "BF16": GGML_BF16,
    "Q5_0": GGML_Q5_0,
    "Q8_0": GGML_Q8_0,
    "MXFP4": GGML_MXFP4,
    "IQ4_NL": GGML_IQ4_NL,
    "Q2_K": GGML_Q2_K,
    "Q3_K": GGML_Q3_K,
    "Q4_K": GGML_Q4_K,
    "Q5_K": GGML_Q5_K,
    "Q6_K": GGML_Q6_K,
    "IQ1_S": GGML_IQ1_S,
    "IQ1_M": GGML_IQ1_M,
    "IQ2_XXS": GGML_IQ2_XXS,
    "IQ2_XS": GGML_IQ2_XS,
    "IQ2_S": GGML_IQ2_S,
    "IQ3_XXS": GGML_IQ3_XXS,
    "IQ3_S": GGML_IQ3_S,
    "IQ4_XS": GGML_IQ4_XS,
}
GGML_TO_FMT = {v: k for k, v in FMT_TO_GGML.items()}

# Complete Agnes-3.1 preset ladder (bottom-up: ultra-compact -> max-quality; 100% stock llama.cpp GGUF)
# Sub-4-bit tiers protect BOTH edge layers (first 4 + last 4) AND global QSA attention layers (`qsa_gu`)!
PRESET_CONFIG: dict[str, dict[str, Any]] = {
    "iq2_xxs":       {"edge_gu": "IQ3_XXS", "qsa_gu": "IQ3_XXS", "mid_gu": "IQ2_XXS", "down": "MXFP4",  "lm_head": "Q6_K", "file_type": 19, "label": "IQ2_XXS",      "sweeps": 5},
    "iq2_s":         {"edge_gu": "IQ3_S",   "qsa_gu": "IQ3_S",   "mid_gu": "IQ2_S",   "down": "IQ4_NL", "lm_head": "Q6_K", "file_type": 28, "label": "IQ2_S",        "sweeps": 5},
    "iq3_xxs":       {"edge_gu": "IQ4_XS",  "qsa_gu": "IQ3_S",   "mid_gu": "IQ3_XXS", "down": "IQ4_NL", "lm_head": "Q6_K", "file_type": 23, "label": "IQ3_XXS",      "sweeps": 5},
    "compact":       {"edge_gu": "IQ4_XS",  "qsa_gu": "IQ4_XS",  "mid_gu": "IQ3_S",   "down": "IQ4_NL", "lm_head": "Q6_K", "file_type": 26, "label": "Compact",      "sweeps": 5},
    "near-lossless": {"edge_gu": "IQ4_XS",  "qsa_gu": "IQ4_XS",  "mid_gu": "IQ4_XS",  "down": "IQ4_NL", "lm_head": "Q6_K", "file_type": 30, "label": "NearLossless", "sweeps": 4},
    "max-quality":   {"edge_gu": "Q4_K",    "qsa_gu": "Q4_K",    "mid_gu": "Q4_K",    "down": "Q5_0",   "lm_head": "Q8_0", "file_type": 15, "label": "MaxQuality",   "sweeps": 4},
    "q5_k":          {"edge_gu": "Q5_K",    "qsa_gu": "Q5_K",    "mid_gu": "Q5_K",    "down": "Q5_0",   "lm_head": "Q8_0", "file_type": 17, "label": "Q5_K",         "sweeps": 3},
}


def _exp_gu_fmt_for_layer(il: int, cfg: "Agnes31Config", pcfg: dict[str, Any]) -> str:
    if il < 4 or il >= cfg.num_hidden_layers - 4:
        return str(pcfg["edge_gu"])
    if not cfg.is_linear(il):
        return str(pcfg.get("qsa_gu", pcfg["mid_gu"]))
    return str(pcfg["mid_gu"])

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
        raw_d = d or {}
        d = raw_d["text_config"] if ("text_config" in raw_d and isinstance(raw_d["text_config"], dict)) else raw_d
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
        raw_eos = d.get("eos_token_id", 248044)
        self.eos_token_id = int(raw_eos[-1]) if isinstance(raw_eos, list) else int(raw_eos)
        raw_bos = d.get("bos_token_id", self.eos_token_id)
        self.bos_token_id = int(raw_bos[-1]) if isinstance(raw_bos, list) else int(raw_bos)
        self.image_token_id = int(raw_d.get("image_token_id", d.get("image_token_id", 248056)))
        raw_lt = d.get("layer_types")
        if isinstance(raw_lt, list) and len(raw_lt) == self.num_hidden_layers:
            self._is_linear_map = [
                str(t) in ("linear_attention", "agnes_delta_attention") for t in raw_lt
            ]
        else:
            self._is_linear_map = [((il + 1) % self.full_attention_interval) != 0 for il in range(self.num_hidden_layers)]

    def is_linear(self, il: int) -> bool:
        return bool(self._is_linear_map[il])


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


def _launch_scale_grad_bf16(
    eng: Any,
    dW_bf16: torch.Tensor,
    W_scaled_bf16: torch.Tensor,
    s_d_f32: torch.Tensor,
    qk: int,
) -> torch.Tensor:
    """Blackwell/Ampere NVRTC fused BF16->FP32 superblock dot-product + exact `W_base = W_scaled / s_d` identity."""
    import ctypes
    s_c = s_d_f32.detach().float().contiguous()
    dW_c = dW_bf16.contiguous()
    Ws_c = W_scaled_bf16.contiguous()
    n_sb_tot = int(s_c.numel())
    grad_sd = torch.empty_like(s_c)
    args = [
        ctypes.c_uint64(dW_c.data_ptr()),
        ctypes.c_uint64(Ws_c.data_ptr()),
        ctypes.c_uint64(0),
        ctypes.c_uint64(s_c.data_ptr()),
        ctypes.c_uint64(0),
        ctypes.c_uint64(grad_sd.data_ptr()),
        ctypes.c_uint64(0),
        ctypes.c_int(n_sb_tot),
        ctypes.c_int(int(qk)),
        ctypes.c_int(0),
        ctypes.c_int(0),
    ]
    argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
    stream = ctypes.c_void_p(torch.cuda.current_stream(eng.device).cuda_stream)
    warps_per_blk = 8
    grid_x = (n_sb_tot + warps_per_blk - 1) // warps_per_blk
    with torch.cuda.device(eng.device):
        rc = eng.base_kernels.cuda.cuLaunchKernel(
            eng.fn_scale_grad_bf16, grid_x, 1, 1, warps_per_blk * 32, 1, 1, 0, stream, argv, None
        )
    if rc:
        raise RuntimeError(f"scale_grad_bf16_k launch failed: rc={rc}")
    return grad_sd.div_(s_c.clamp_min(1e-6))


class _BlackwellDenseSBLinear(torch.autograd.Function):
    """Zero-extra-VRAM dense linear with per-superblock canonical `d` scale STE gradients."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, W_scaled: torch.Tensor, s_d: torch.Tensor, eng: Any, qk: int) -> torch.Tensor:
        y = F.linear(x, W_scaled)
        ctx.save_for_backward(x, W_scaled, s_d)
        ctx.eng = eng
        ctx.qk = int(qk)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, W_scaled, s_d = ctx.saved_tensors
        with torch.cuda.device(W_scaled.device):
            gy_2d = grad_y.reshape(-1, W_scaled.shape[0]).to(torch.bfloat16).contiguous()
            grad_x = (gy_2d @ W_scaled).reshape_as(x).to(x.dtype) if ctx.needs_input_grad[0] else None
            grad_sd = None
            if ctx.needs_input_grad[2]:
                x_2d = x.reshape(-1, W_scaled.shape[1]).to(torch.bfloat16).contiguous()
                dW = torch.mm(gy_2d.T, x_2d)
                grad_sd = _launch_scale_grad_bf16(ctx.eng, dW, W_scaled, s_d, ctx.qk)
                del dW, x_2d
        return grad_x, None, grad_sd, None, None


class _BlackwellGroupedSBLinear(torch.autograd.Function):
    """Blackwell sm_120 native `_grouped_mm(dY.T, X)` + NVRTC `scale_grad_bf16_k` MoE superblock scale op."""
    @staticmethod
    def forward(
        ctx,
        xe: torch.Tensor,
        W_scaled: torch.Tensor,
        offs: torch.Tensor,
        s_d: torch.Tensor,
        eng: Any,
        qk: int,
    ) -> torch.Tensor:
        y = torch._grouped_mm(xe, W_scaled.transpose(-1, -2), offs=offs)
        ctx.save_for_backward(xe, W_scaled, offs, s_d)
        ctx.eng = eng
        ctx.qk = int(qk)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        xe, W_scaled, offs, s_d = ctx.saved_tensors
        with torch.cuda.device(W_scaled.device):
            gy = grad_y.to(torch.bfloat16).contiguous()
            grad_xe = torch._grouped_mm(gy, W_scaled, offs=offs).to(xe.dtype) if ctx.needs_input_grad[0] else None
            grad_sd = None
            if ctx.needs_input_grad[3]:
                if xe.shape[0] == 0:
                    grad_sd = torch.zeros_like(s_d)
                else:
                    dW = torch._grouped_mm(gy.T, xe.to(torch.bfloat16).contiguous(), offs=offs)
                    grad_sd = _launch_scale_grad_bf16(ctx.eng, dW, W_scaled, s_d, ctx.qk)
                    del dW
        return grad_xe, None, None, grad_sd, None, None


def _s_lin(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor | None = None, eng: Any = None) -> torch.Tensor:
    if s is None:
        return F.linear(x, w)
    if s.ndim == w.ndim:
        # Per-superblock canonical `d` scale (ALREADY baked into `w` via STE FP16 CUDA unpack!)
        if torch.is_grad_enabled() and s.requires_grad and eng is not None:
            qk = int(w.shape[-1] // s.shape[-1])
            return _BlackwellDenseSBLinear.apply(x, w, s, eng, qk)
        return F.linear(x, w)
    y = F.linear(x, w)
    return y * s.to(y.dtype)


def _hc_mix(
    res_hc: torch.Tensor,   # [B, T, hc*D]
    w_norm: torch.Tensor,   # [hc*D]
    w_down: torch.Tensor,   # [hc_lr, hc*D]
    w_up: torch.Tensor,     # [hc*D, hc_lr]
    w_inj: torch.Tensor | None,  # [hc, hc*D] or None (output head)
    cfg: Agnes31Config,
    s_down: torch.Tensor | None = None,
    s_up: torch.Tensor | None = None,
    s_inj: torch.Tensor | None = None,
    eng: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Exact AgnesProTextGatedResidual mix. Returns (mixed [B,T,D], inject [B,T,hc]|None, xn [B,T,hc*D])."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    xn = _rms_norm_1p(res_hc, w_norm, cfg.rms_norm_eps, group_size=D)
    lo = F.silu(_s_lin(xn, w_down, s_down, eng=eng) * (1.0 / hc))
    gate = torch.sigmoid(_s_lin(lo, w_up, s_up, eng=eng))
    mixed = (xn * gate).unflatten(-1, (hc, D)).mean(dim=-2)
    inject = (_s_lin(xn, w_inj, s_inj, eng=eng) * (1.0 / hc)) if w_inj is not None else None
    return mixed, inject, xn


def _hc_combine(res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor, cfg: Agnes31Config) -> torch.Tensor:
    """Exact AgnesProTextGatedResidual combine."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    w = (2.0 * torch.sigmoid(inject)).unsqueeze(-1)  # [B, T, hc, 1]
    out_hc = res_hc.unflatten(-1, (hc, D)) + w * block_out.unsqueeze(-2)
    return out_hc.flatten(-2)


def _ple_forward(
    res_hc: torch.Tensor,      # [B, T, hc*D]
    ple_emb: torch.Tensor,     # [B, T, ple_embed_dim]
    ple_w: dict[str, torch.Tensor],
    cfg: Agnes31Config,
    eng: Any = None,
) -> torch.Tensor:
    """Exact AgnesProTextPLELayer forward (Layer 1 only)."""
    hc = cfg.hc_count
    D = cfg.hidden_size
    key = _rms_norm_1p(_s_lin(ple_emb, ple_w["key_proj"], ple_w.get("s_key"), eng=eng), ple_w["norm_key"], cfg.rms_norm_eps, group_size=D).unflatten(-1, (hc, D))
    val = _s_lin(ple_emb, ple_w["value_proj"], ple_w.get("s_val"), eng=eng)  # [B, T, D]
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


def _gdn_vhead_perm(nk: int, nv: int, device: torch.device | None = None) -> torch.Tensor:
    """HF grouped (head // rep) -> stock llama.cpp / Strata tiled (head % nk) value-head permutation."""
    rep = nv // nk
    return torch.tensor([(h % nk) * rep + (h // nk) for h in range(nv)], dtype=torch.long, device=device)


def _gdn_vhead_inv_perm(nk: int, nv: int, device: torch.device | None = None) -> torch.Tensor:
    """Stock llama.cpp / Strata tiled (head % nk) -> HF grouped (head // rep) inverse permutation."""
    rep = nv // nk
    return torch.tensor([(h % rep) * nk + (h // rep) for h in range(nv)], dtype=torch.long, device=device)


def _gdn_permute_v_rows(t: torch.Tensor, kdim: int, nv: int, dv: int, perm: torch.Tensor) -> torch.Tensor:
    """Permute the V (and optional Z) head-blocks along dim 0 of a QKV / QKVZ / conv1d tensor."""
    vdim = nv * dv
    n_rows = t.shape[0]
    rest = t.shape[1:]
    parts = [t[: 2 * kdim]]
    v_part = t[2 * kdim : 2 * kdim + vdim].view(nv, dv, *rest).index_select(0, perm).reshape(vdim, *rest)
    parts.append(v_part)
    if n_rows > 2 * kdim + vdim:
        z_part = t[2 * kdim + vdim : 2 * kdim + 2 * vdim].view(nv, dv, *rest).index_select(0, perm).reshape(vdim, *rest)
        parts.append(z_part)
    return torch.cat(parts, dim=0)


def _gdn_forward(
    x: torch.Tensor,          # [B, T, D]
    w: dict[str, torch.Tensor],
    cfg: Agnes31Config,
    return_pre_out: bool = False,
    eng: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact AgnesProTextGatedDeltaNet forward using our fused sm120/sm80 Dual-TRSM DeltaNet kernel!"""
    import sm120_deltanet as dn
    B, T, _ = x.shape
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    kdim, vdim = nk * dk, nv * dv

    mixed_qkv = _s_lin(x, w["in_proj_qkv"], w.get("s_qkv"), eng=eng).transpose(1, 2)  # [B, conv_dim, T]
    z = _s_lin(x, w["in_proj_z"], w.get("s_z"), eng=eng).reshape(B, T, nv, dv)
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
    out = _s_lin(pre_out, w["out_proj"], w.get("s_out"), eng=eng)
    return (out, pre_out) if return_pre_out else out


def _qsa_forward(
    x: torch.Tensor,          # [B, T, D] (T <= indexer_budget=2048 -> exact causal GQA!)
    w: dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    cfg: Agnes31Config,
    return_pre_out: bool = False,
    eng: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact AgnesProTextAttention forward for T <= indexer_budget (2048)."""
    B, T, _ = x.shape
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    q_and_gate = _s_lin(x, w["q_proj"], w.get("s_q"), eng=eng).view(B, T, nh, hd * 2)
    q, gate = torch.chunk(q_and_gate, 2, dim=-1)
    gate = gate.reshape(B, T, nh * hd)
    q = _rms_norm_1p(q, w["q_norm"], cfg.rms_norm_eps).transpose(1, 2)  # [B, nh, T, hd]
    k = _rms_norm_1p(_s_lin(x, w["k_proj"], w.get("s_k"), eng=eng).view(B, T, nkv, hd), w["k_norm"], cfg.rms_norm_eps).transpose(1, 2)
    v = _s_lin(x, w["v_proj"], w.get("s_v"), eng=eng).view(B, T, nkv, hd).transpose(1, 2)

    q = _apply_partial_rope(q, cos, sin)
    k = _apply_partial_rope(k, cos, sin)

    rep = nh // nkv
    k_rep = k.unsqueeze(2).expand(B, nkv, rep, T, hd).reshape(B, nh, T, hd)
    v_rep = v.unsqueeze(2).expand(B, nkv, rep, T, hd).reshape(B, nh, T, hd)
    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    attn_out = attn_out.transpose(1, 2).reshape(B, T, nh * hd)
    pre_out = (attn_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
    out = _s_lin(pre_out, w["o_proj"], w.get("s_o"), eng=eng)
    return (out, pre_out) if return_pre_out else out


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
    s_gu: torch.Tensor | None = None,    # [E, 2*inter] row OR [E, 2*inter, nb] superblock scale
    s_dn: torch.Tensor | None = None,    # [E, D] row OR [E, D, nb] superblock scale
    s_sh_g: torch.Tensor | None = None,
    s_sh_u: torch.Tensor | None = None,
    s_sh_d: torch.Tensor | None = None,
    eng: Any = None,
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
    exp_sorted = flat_idx[order]
    tok = torch.div(order, K, rounding_mode="floor")
    sw = topk_w.reshape(-1)[order].to(x.dtype)
    hist = torch.zeros(E, device=x.device, dtype=torch.int32)
    hist.scatter_add_(0, flat_idx.long(), torch.ones_like(order, dtype=torch.int32))
    offs = hist.cumsum(0, dtype=torch.int32)
    xe = x.index_select(0, tok)

    use_gmm = (x.is_cuda and hasattr(torch, "_grouped_mm") and x.dtype == torch.bfloat16)
    gu_is_sb = (s_gu is not None and s_gu.ndim == 3)
    dn_is_sb = (s_dn is not None and s_dn.ndim == 3)
    if use_gmm:
        try:
            if gu_is_sb and torch.is_grad_enabled() and s_gu.requires_grad and eng is not None:
                gu_out = _BlackwellGroupedSBLinear.apply(xe, w_gu, offs, s_gu, eng, int(D // s_gu.shape[-1]))
            else:
                gu_out = torch._grouped_mm(xe, w_gu.transpose(-1, -2), offs=offs)
                if s_gu is not None and not gu_is_sb:
                    gu_out = gu_out * s_gu.index_select(0, exp_sorted).to(gu_out.dtype)
            g_act, u_act = gu_out.split(inter, dim=-1)
            act = F.silu(g_act) * u_act
            del gu_out, g_act, u_act
            if dn_is_sb and torch.is_grad_enabled() and s_dn.requires_grad and eng is not None:
                y = _BlackwellGroupedSBLinear.apply(act, w_dn, offs, s_dn, eng, int(inter // s_dn.shape[-1]))
            else:
                y = torch._grouped_mm(act, w_dn.transpose(-1, -2), offs=offs)
                if s_dn is not None and not dn_is_sb:
                    y = y * s_dn.index_select(0, exp_sorted).to(y.dtype)
            del act, xe
        except RuntimeError:
            use_gmm = False
    if not use_gmm:
        counts = hist.tolist()
        y_parts = []
        pos = 0
        for e, cnt in enumerate(counts):
            if cnt > 0:
                xe_e = xe[pos:pos + cnt]
                gu_e = _s_lin(xe_e, w_gu[e], s_gu[e] if s_gu is not None else None, eng=eng)
                ge, ue = gu_e.split(inter, dim=-1)
                ye = _s_lin(F.silu(ge) * ue, w_dn[e], s_dn[e] if s_dn is not None else None, eng=eng)
                y_parts.append(ye)
                pos += cnt
        y = torch.cat(y_parts, dim=0) if y_parts else torch.empty((0, D), device=x.device, dtype=x.dtype)
        del xe

    if torch.is_grad_enabled():
        moe_out = torch.zeros((N, D), device=x.device, dtype=torch.float32)
        moe_out = moe_out.index_add(0, tok, y.float() * sw.float()[:, None])
    else:
        moe_out = torch.zeros((N, D), device=x.device, dtype=torch.float32)
        # Chunk index_add_ to avoid allocating 4+ GiB of temporary FP32 buffers on 16 GiB GPUs
        for c0 in range(0, y.shape[0], 32768):
            c1 = min(y.shape[0], c0 + 32768)
            moe_out.index_add_(0, tok[c0:c1], y[c0:c1].float() * sw[c0:c1].float()[:, None])
    del y, tok, sw, order, flat_idx, hist, offs, exp_sorted

    sh_act = F.silu(_s_lin(x, w_sh_g, s_sh_g, eng=eng)) * _s_lin(x, w_sh_u, s_sh_u, eng=eng)
    sh_out = _s_lin(sh_act, w_sh_d, s_sh_d, eng=eng).float() * torch.sigmoid(F.linear(x.float(), w_sh_gate.float()))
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

    pcfg = PRESET_CONFIG[preset]
    down_gt = FMT_TO_GGML[pcfg["down"]]
    lm_gt = FMT_TO_GGML[pcfg["lm_head"]]

    plan: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (D, V), GGML_Q8_0),
    ]
    for il in range(cfg.num_hidden_layers):
        exp_gu_gt = FMT_TO_GGML[_exp_gu_fmt_for_layer(il, cfg, pcfg)]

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
                (f"blk.{il}.ple_conv1d.weight", (cfg.ple_conv_kernel_size, hc_dim), GGML_F32),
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
                (f"blk.{il}.attn_k.weight", (D, nkv * hd), GGML_BF16),
                (f"blk.{il}.attn_v.weight", (D, nkv * hd), GGML_BF16),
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
            (f"blk.{il}.ffn_down_exps.weight", (inter, D, E), down_gt),
            (f"blk.{il}.ffn_gate_inp_shexp.weight", (D,), GGML_F32),
            (f"blk.{il}.ffn_gate_shexp.weight", (D, sh_inter), GGML_Q8_0),
            (f"blk.{il}.ffn_up_shexp.weight", (D, sh_inter), GGML_Q8_0),
            (f"blk.{il}.ffn_down_shexp.weight", (sh_inter, D), GGML_Q8_0),
        ])
    plan.extend([
        ("output_hc_norm.weight", (hc_dim,), GGML_F32),
        ("output_hc_down.weight", (hc_dim, hc_lr), GGML_Q8_0),
        ("output_hc_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        ("output.weight", (D, V), lm_gt),
    ])
    return plan


def build_agnes31_mtp_tensor_plan(cfg: Agnes31Config, preset: str) -> list[tuple[str, tuple[int, ...], int]]:
    """Deterministic ordered tensor list for a standalone stock llama.cpp `qwen4exp` MTP sidecar GGUF."""
    D = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * D
    hc_lr = cfg.hc_lowrank
    V = cfg.vocab_size
    E = cfg.num_experts
    inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    idx_nh, idx_hd = cfg.indexer_n_heads, cfg.indexer_head_dim
    il = cfg.num_hidden_layers

    pcfg = PRESET_CONFIG[preset]
    exp_gu_gt = FMT_TO_GGML[pcfg["edge_gu"]]
    down_gt = FMT_TO_GGML[pcfg["down"]]
    lm_gt = FMT_TO_GGML[pcfg["lm_head"]]

    return [
        ("token_embd.weight", (D, V), GGML_Q8_0),
        (f"blk.{il}.nextn.enorm.weight", (D,), GGML_F32),
        (f"blk.{il}.nextn.hnorm.weight", (hc_dim,), GGML_F32),
        (f"blk.{il}.nextn.eh_proj.weight", (2 * D, D), GGML_Q8_0),
        (f"blk.{il}.hc_attn_norm.weight", (hc_dim,), GGML_F32),
        (f"blk.{il}.hc_attn_down_inject.weight", (hc_dim, hc_lr + hc), GGML_Q8_0),
        (f"blk.{il}.hc_attn_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        (f"blk.{il}.hc_ffn_norm.weight", (hc_dim,), GGML_F32),
        (f"blk.{il}.hc_ffn_down_inject.weight", (hc_dim, hc_lr + hc), GGML_Q8_0),
        (f"blk.{il}.hc_ffn_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        (f"blk.{il}.attn_q.weight", (D, nh * hd * 2), GGML_Q8_0),
        (f"blk.{il}.attn_k.weight", (D, nkv * hd), GGML_BF16),
        (f"blk.{il}.attn_v.weight", (D, nkv * hd), GGML_BF16),
        (f"blk.{il}.attn_output.weight", (nh * hd, D), GGML_Q8_0),
        (f"blk.{il}.attn_q_norm.weight", (hd,), GGML_F32),
        (f"blk.{il}.attn_k_norm.weight", (hd,), GGML_F32),
        (f"blk.{il}.indexer.q_proj.weight", (D, idx_nh * idx_hd), GGML_BF16),
        (f"blk.{il}.indexer.k_proj.weight", (D, idx_hd), GGML_BF16),
        (f"blk.{il}.indexer.q_norm.weight", (idx_hd,), GGML_F32),
        (f"blk.{il}.indexer.k_norm.weight", (idx_hd,), GGML_F32),
        (f"blk.{il}.ffn_gate_inp.weight", (D, E), GGML_F32),
        (f"blk.{il}.ffn_gate_exps.weight", (D, inter, E), exp_gu_gt),
        (f"blk.{il}.ffn_up_exps.weight", (D, inter, E), exp_gu_gt),
        (f"blk.{il}.ffn_down_exps.weight", (inter, D, E), down_gt),
        (f"blk.{il}.ffn_gate_inp_shexp.weight", (D,), GGML_F32),
        (f"blk.{il}.ffn_gate_shexp.weight", (D, sh_inter), GGML_Q8_0),
        (f"blk.{il}.ffn_up_shexp.weight", (D, sh_inter), GGML_Q8_0),
        (f"blk.{il}.ffn_down_shexp.weight", (sh_inter, D), GGML_Q8_0),
        (f"blk.{il}.nextn.hc_head_norm.weight", (hc_dim,), GGML_F32),
        (f"blk.{il}.nextn.hc_head_down.weight", (hc_dim, hc_lr), GGML_Q8_0),
        (f"blk.{il}.nextn.hc_head_up.weight", (hc_lr, hc_dim), GGML_Q8_0),
        ("output.weight", (D, V), lm_gt),
    ]


def build_agnes31_kv_list(
    cfg: Agnes31Config,
    ple_meta: dict[str, list[int]],
    tok_meta: dict[str, Any],
    tier_name: str,
    file_type: int,
    model_name: str = "Agnes-3.1-Pro",
    mtp_only: bool = False,
) -> list[tuple[str, int, Any, int | None]]:
    """Exact stock llama.cpp `qwen4exp` KV metadata matching Agnes-3.1-Pro & Agnes-3.1-Flash."""
    recr = [cfg.is_linear(i) for i in range(cfg.num_hidden_layers)]
    comp = [0 if cfg.is_linear(i) else cfg.indexer_compress_ratio for i in range(cfg.num_hidden_layers)]
    n_blocks = cfg.num_hidden_layers + (1 if mtp_only else 0)
    if mtp_only:
        recr = recr + [False]
        comp = comp + [cfg.indexer_compress_ratio]
    rope_sec = list(cfg.mrope_section) + [0] * max(0, 4 - len(cfg.mrope_section))
    size_label = "512x5.8B" if cfg.num_experts >= 512 else f"{cfg.num_experts}xA3B"

    kvs: list[tuple[str, int, Any, int | None]] = [
        ("general.architecture", GGUF_T_STRING, "qwen4exp", None),
        ("general.type", GGUF_T_STRING, "model", None),
        ("general.name", GGUF_T_STRING, f"{model_name}-{'MTP-' if mtp_only else ''}FiskQ-{tier_name}", None),
        ("general.size_label", GGUF_T_STRING, size_label, None),
        ("general.quantization_version", GGUF_T_UINT32, 2, None),
        ("general.file_type", GGUF_T_UINT32, file_type, None),
        ("general.sampling.top_k", GGUF_T_INT32, 20, None),
        ("general.sampling.top_p", GGUF_T_FLOAT32, 0.95, None),
        ("general.sampling.temp", GGUF_T_FLOAT32, 1.0, None),
        ("qwen4exp.block_count", GGUF_T_UINT32, n_blocks, None),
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
    if mtp_only:
        kvs.append(("qwen4exp.nextn_predict_layers", GGUF_T_UINT32, 1, None))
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
    ])
    if not mtp_only:
        kvs.extend([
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
    # Exact tokenizer KV entries (gpt2/qwen4 or qwen35 BPE from tokenizer.json — matches llama.cpp qwen4exp.py!)
    if tok_meta:
        pre_tok = str(tok_meta.get("pre", "qwen35"))
        kvs.extend([
            ("tokenizer.ggml.model", GGUF_T_STRING, "gpt2", None),
            ("tokenizer.ggml.pre", GGUF_T_STRING, pre_tok, None),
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
        if tok_meta.get("ignore_merges"):
            kvs.append(("tokenizer.ggml.ignore_merges", GGUF_T_BOOL, True, None))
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
            t_cpu = raw.detach().to("cpu").contiguous().view(torch.uint8)
            buf = memoryview(t_cpu.numpy()).cast("B")
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            buf = raw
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
    ignore_merges = bool(tj["model"].get("ignore_merges", False))
    meta = {
        "tokens": tokens,
        "token_type": token_type,
        "merges": merges,
        "pre": "qwen4" if ignore_merges else "qwen35",
        "ignore_merges": ignore_merges,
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
    """
    Builds strictly train-only 4-domain calibration tokens (FineWeb-Edu + Code + Math + ChatML):
      - Strictly skips idx < 64 of EVERY source (reserved for blind_eval [0,32) & internal_dev [32,64)).
      - Interleaves domains round-robin so every Stage 2 minibatch balances all 4 domains.
    """
    from datasets import load_dataset
    per_dom = max(4, n_seqs // 4)
    buckets: list[list[list[int]]] = []

    def _collect_stream(ds_name: str, cfg_name: str | None, split: str, fmt_fn, target_seqs: int) -> list[list[int]]:
        seq_list: list[list[int]] = []
        buf: list[int] = []
        try:
            ds = load_dataset(ds_name, cfg_name, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx < 64:  # strictly skip reserved blind_eval / internal_dev prefix
                    continue
                txt = fmt_fn(row).strip()
                if len(txt) < 200:
                    continue
                ids = tok.encode(txt, add_special_tokens=False)
                if len(ids) < 64:
                    continue
                buf.extend(ids)
                buf.append(248044)
                while len(buf) >= seq_len and len(seq_list) < target_seqs:
                    seq_list.append(buf[:seq_len])
                    buf = buf[seq_len:]
                if len(seq_list) >= target_seqs:
                    break
        except Exception as e:
            print(f"[Calib] Warning: skipping optional source {ds_name}: {e}", flush=True)
        return seq_list

    def _fmt_chat(row: dict[str, Any]) -> str:
        msgs = row.get("messages") or []
        parts = []
        for m in msgs:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(parts)

    def _fmt_code(row: dict[str, Any]) -> str:
        ins = str(row.get("instruction", "")).strip()
        out = str(row.get("output", "")).strip()
        return f"<|im_start|>user\n{ins}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>" if ins else out

    # 4 ungated, verified parquet streaming sources (FineWeb + Python Code + OpenWebMath + UltraChat)
    buckets.append(_collect_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", lambda r: str(r.get("text", "")), per_dom + 4))
    buckets.append(_collect_stream("iamtarun/python_code_instructions_18k_alpaca", None, "train", _fmt_code, per_dom))
    buckets.append(_collect_stream("open-web-math/open-web-math", None, "train", lambda r: str(r.get("text", "")), per_dom))
    buckets.append(_collect_stream("HuggingFaceH4/ultrachat_200k", None, "train_sft", _fmt_chat, per_dom))

    # Round-robin interleave across domains
    seqs: list[list[int]] = []
    max_b = max((len(b) for b in buckets), default=0)
    for i in range(max_b):
        for b in buckets:
            if i < len(b) and len(seqs) < n_seqs:
                seqs.append(b[i])

    # Top up from FineWeb-Edu train tail (idx >= 512) if any optional source was short
    if len(seqs) < n_seqs:
        extra = _collect_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", lambda r: str(r.get("text", "")), n_seqs - len(seqs) + 8)
        for s in extra:
            if len(seqs) < n_seqs:
                seqs.append(s)

    if len(seqs) < n_seqs:
        raise RuntimeError(f"Insufficient calibration sequences gathered ({len(seqs)} < {n_seqs})")
    counts_str = "/".join(str(len(b)) for b in buckets)
    print(f"[Calib] 4-domain train mix (FineWeb/Code/Math/Chat): {counts_str} -> {len(seqs)} seqs x {seq_len} tok", flush=True)
    return torch.tensor(seqs[:n_seqs], dtype=torch.long).contiguous()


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
    n_calib: int = 128,
    seq_len: int = 512,
    split_count: int = 0,
    resume: bool = True,
    keep_shards: bool = False,
    local_model_dir: Path | None = None,
    export_ple_bf16: Path | None = None,
    shared_cache_dir: Path | None = None,
    ple_bf16_gguf: Path | None = None,
) -> list[Path]:
    """
    Runs complete FiskQ V22.6 streaming Stage 1 quantization for Agnes-3.1-Pro & Agnes-3.1-Flash:
      1. Auto-detects GPU (`sm_80` A100 40/80 GB or `sm_120` 5070Ti/5080/G4) and compiles all CUBINs.
      2. Streams BF16 PLE unique calibration rows once into `shared_cache_dir` (reused across all tiers!).
      3. Streams trunk layers one by one with background shard prefetch & immediate deletion:
           - Exact BF16 teacher + quantized student dual forward
           - Offline 100%-invariant channel smoothing
           - 2D-batched QK=256 `gate_exps`/`up_exps` (Pass 1 + H24 + 3D-batched V15 Full-H Polish)
           - 2D-batched QK=32 `down_exps` (Hessian CD-VP + batched multi-block exact FP16 `d` refit)
           - Q8_0 attention / GDN / HC / shared expert + Q6_K/Q8_0 Qronos+V15 LM-head
      4. Writes directly into resumable stock llama.cpp GGUF v3 file(s).
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import qwen4_v9_core as v9
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    pcfg = PRESET_CONFIG[preset]
    dev = torch.device("cuda:0")
    prof = _rt.detect_gpu(0)
    print(
        f"[FiskQ V22.6] GPU: {prof.name} ({prof.sm_arch}, {prof.vram_gib:.1f} GiB VRAM) | "
        f"preset={preset} (edge={pcfg['edge_gu']}, mid={pcfg['mid_gu']}, down={pcfg['down']}, head={pcfg['lm_head']})",
        flush=True,
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_root = shared_cache_dir if shared_cache_dir is not None else work_dir
    cache_root.mkdir(parents=True, exist_ok=True)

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
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache_root / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(cache_root / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    tok, tok_meta = _load_tokenizer_metadata(tok_src, cache_root / "meta")

    # Build/load strictly train-only calibration tokens (reused across all tiers via cache_root)
    cal_pt = cache_root / f"calib_tokens_{n_calib}x{seq_len}.pt"
    if not cal_pt.exists() and n_calib == 64 and (cache_root / "calib_tokens.pt").exists():
        cal_pt = cache_root / "calib_tokens.pt"
    if cal_pt.exists():
        calib_ids = torch.load(cal_pt, map_location="cpu", weights_only=True)
    else:
        calib_ids = build_stage1_calib_tokens(tok, n_seqs=n_calib, seq_len=seq_len)
        torch.save(calib_ids, cal_pt)
    N_seq, T = calib_ids.shape
    N_tok = N_seq * T
    mb = min(prof.s1_batch_seqs, N_seq)
    # Only offload full 4.69 GiB expert weights to pinned CPU RAM on <=12 GiB GPUs;
    # Pro (512E x 640 x 2560 = 4.69 GiB resident experts) spills into WDDM shared memory on 16 GiB Windows GPUs
    # if kept resident + exp_bs=32 (~15.5 GiB -> 7x slowdown at 73W!). Host-staging experts + exp_bs=16 keeps
    # peak VRAM at ~6.5 GiB (100% GDDR7 at full 280-300W!), while Flash (256E x 512 x 2048) stays resident at exp_bs=32!
    is_large_pro = (cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size >= 512 * 640 * 2048)
    stage_experts_cpu = (prof.vram_gib < 20.0 and is_large_pro)
    exp_bs = 16 if (stage_experts_cpu or prof.vram_gib < 14.0) else 32
    print(f"[Calib] {N_seq} seqs x {T} tok = {N_tok:,} tokens | fwd_mb={mb} | expert_batch={exp_bs} | host_stage={stage_experts_cpu}", flush=True)

    # Stream unique BF16 PLE embeddings for Layer 1 (+ fast <2s local BF16 PLE GGUF path!)
    ple_cache_pt = cache_root / "ple_calib_cache.pt"
    if (
        not ple_cache_pt.exists()
        and ple_bf16_gguf is not None
        and ple_bf16_gguf.exists()
        and export_ple_bf16 is None
    ):
        # Read ONLY the tiny PLE hash metadata shard and gather BF16 rows from local PLE GGUF in <2s!
        t_ple0 = time.perf_counter()
        prefix_p = f"model.language_model.layers.{cfg.ple_layer_0idx}.ple.ple_embedding."
        dl_tmp = cache_root / "_shard_tmp"
        dl_tmp.mkdir(parents=True, exist_ok=True)
        def _res_m(fn: str) -> Path:
            if local_model_dir is not None and (local_model_dir / fn).exists():
                return local_model_dir / fn
            return Path(hf_hub_download(repo_id, fn, local_dir=str(dl_tmp)))
        p_m = _res_m(wm[prefix_p + "layer_multipliers"])
        p_o = _res_m(wm[prefix_p + "ngram_heads_offsets"])
        with safe_open(str(p_m), framework="pt", device="cpu") as f:
            l_mults = [int(x) for x in f.get_tensor(prefix_p + "layer_multipliers").tolist()]
        with safe_open(str(p_o), framework="pt", device="cpu") as f:
            h_offs = [int(x) for x in f.get_tensor(prefix_p + "ngram_heads_offsets").tolist()]
            h_vs = [int(x) for x in f.get_tensor(prefix_p + "ngram_heads_vocab_sizes").tolist()]
        ple_meta = {"layer_multipliers": l_mults, "head_offsets": h_offs, "head_vocab_sizes": h_vs}
        print(f"[PLE] Fast local BF16 PLE gather from {ple_bf16_gguf.name}...", flush=True)
        ple_emb_cpu = _gather_ple_for_ids_from_local_gguf(ple_bf16_gguf, calib_ids, ple_meta, cfg)
        torch.save({"ple_emb": ple_emb_cpu, "ple_meta": ple_meta, "ids_shape": tuple(calib_ids.shape)}, ple_cache_pt)
        print(f"[PLE] Cached BF16 PLE calib {tuple(ple_emb_cpu.shape)} in {time.perf_counter() - t_ple0:.2f}s!", flush=True)
    else:
        ple_emb_cpu, ple_meta = stream_gather_ple_calib(
            repo_id, wm, calib_ids, cfg, cache_root,
            keep_shards=keep_shards, local_model_dir=local_model_dir, export_ple_bf16=export_ple_bf16,
        )

    # Pre-allocate resumable GGUF writer (auto split_count: 1 if <42 GiB, else ceil(gib / 40))
    plan = build_agnes31_tensor_plan(cfg, preset)
    total_gb = sum(_tensor_nbytes(d, g) for _, d, g in plan) / (1024 ** 3)
    if split_count <= 0:
        split_count = 1 if total_gb < 42.0 else max(2, int(math.ceil(total_gb / 40.0)))
    tier_name = pcfg["label"]
    file_type = int(pcfg["file_type"])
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
    # Pin calibration residuals for fast async H2D/D2H DMA & use 1-worker background I/O thread for GGUF/checkpointing!
    try:
        res_fp_cpu = res_fp_cpu.pin_memory()
        res_q_cpu = res_q_cpu.pin_memory()
    except RuntimeError:
        pass
    io_pool = ThreadPoolExecutor(max_workers=1)
    pending_io_fut = None
    d2h_stream = torch.cuda.Stream(device=dev)

    def _wait_pending_io() -> None:
        nonlocal pending_io_fut
        if pending_io_fut is not None:
            pending_io_fut.result()
            pending_io_fut = None

    def _quant_dense_q8(name: str, W_bf: torch.Tensor, H_diag: torch.Tensor) -> torch.Tensor:
        raw, wq = eng_q32.quantize_imatrix("Q8_0", W_bf.to(dev), H_diag.to(dev), n_iter=1)
        _wait_pending_io()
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
                "conv1d": mgr.get_tensor(p + "ple.conv1d.weight", dev, torch.float32),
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
            _wait_pending_io()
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
        _wait_pending_io()
        writer.write_unquantized(f"blk.{il}.hc_attn_norm.weight", 1.0 + hc_a_norm)
        hc_a_di_q = _quant_dense_q8(f"blk.{il}.hc_attn_down_inject.weight", torch.cat([hc_a_dn, hc_a_inj], dim=0), hd_hca)
        hc_a_dn_q, hc_a_inj_q = hc_a_di_q[:cfg.hc_lowrank], hc_a_di_q[cfg.hc_lowrank:]
        hc_a_up_q = _quant_dense_q8(f"blk.{il}.hc_attn_up.weight", hc_a_up, hd_hca_up)

        attn_w_q = dict(attn_w)
        if is_lin:
            # Offline 100%-invariant SSM-norm smoothing before Q8_0 out_proj
            nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
            dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
            kdim, vdim = nk * dk, nv * dv
            perm = _gdn_vhead_perm(nk, nv, dev)
            inv_perm = _gdn_vhead_inv_perm(nk, nv, dev)

            act_v_head = hd_attn_out.view(nv, dv).mean(dim=0)
            s_ssm, _, _ = v9.select_smooth_scale(act_v_head, attn_w["out_proj"].view(D, nv, dv).reshape(-1, dv))
            attn_w_q["norm"] = attn_w["norm"] / s_ssm
            # Keep smoothed ssm_out in exact FP32 (zero BF16 double-rounding before Q8_0!)
            out_sm = attn_w["out_proj"].float() * s_ssm.repeat(nv)[None, :]
            hd_out_sm = hd_attn_out / s_ssm.repeat(nv).square().clamp_min(1e-12)

            # Write GDN value heads in stock llama.cpp / Strata TILED order (q_head = head % nk)!
            # Keep attn_w_q in HF grouped order for Python _gdn_forward residual propagation.
            qkv_z_tiled = _gdn_permute_v_rows(
                torch.cat([attn_w["in_proj_qkv"], attn_w["in_proj_z"]], dim=0), kdim, nv, dv, perm,
            )
            qkv_z_tiled_q = _quant_dense_q8(f"blk.{il}.attn_qkv_gate.weight", qkv_z_tiled, hd_attn_in)
            qkv_z_q = _gdn_permute_v_rows(qkv_z_tiled_q, kdim, nv, dv, inv_perm)
            conv_dim = attn_w["in_proj_qkv"].shape[0]
            attn_w_q["in_proj_qkv"], attn_w_q["in_proj_z"] = qkv_z_q[:conv_dim], qkv_z_q[conv_dim:]

            out_sm_tiled = out_sm.view(D, nv, dv).index_select(1, perm).reshape(D, vdim).contiguous()
            hd_out_sm_tiled = hd_out_sm.view(nv, dv).index_select(0, perm).reshape(vdim).contiguous()
            out_tiled_q = _quant_dense_q8(f"blk.{il}.ssm_out.weight", out_sm_tiled, hd_out_sm_tiled)
            attn_w_q["out_proj"] = out_tiled_q.view(D, nv, dv).index_select(1, inv_perm).reshape(D, vdim).contiguous()

            # Note GGUF order: ssm_beta_alpha = [in_proj_b[perm] ; in_proj_a[perm]]
            writer.write_unquantized(
                f"blk.{il}.ssm_beta_alpha.weight",
                torch.cat([attn_w["in_proj_b"].index_select(0, perm), attn_w["in_proj_a"].index_select(0, perm)], dim=0),
            )
            writer.write_unquantized(
                f"blk.{il}.ssm_conv1d.weight",
                _gdn_permute_v_rows(attn_w["conv1d"].squeeze(1), kdim, nv, dv, perm),
            )
            writer.write_unquantized(f"blk.{il}.ssm_dt.bias", attn_w["dt_bias"].index_select(0, perm))
            writer.write_unquantized(f"blk.{il}.ssm_a", (-attn_w["A_log"].float().exp()).index_select(0, perm))
            writer.write_unquantized(f"blk.{il}.ssm_norm.weight", attn_w_q["norm"])
        else:
            attn_w_q["q_proj"] = _quant_dense_q8(f"blk.{il}.attn_q.weight", attn_w["q_proj"], hd_attn_in)
            # Keep tiny GQA attn_k/attn_v (nkv=2, ~22-35 MB total!) in lossless BF16 (0 KV projection error!)
            writer.write_unquantized(f"blk.{il}.attn_k.weight", attn_w["k_proj"])
            writer.write_unquantized(f"blk.{il}.attn_v.weight", attn_w["v_proj"])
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

        # 1) Exact untouched BF16 teacher MoE forward FIRST (ZERO smoothing/BF16 drift in teacher residual!)
        xfp_2d_orig = x_ffn_fp.view(N_tok, D).to(dev)
        y_ffn_fp, _, _ = _moe_forward_batched(
            xfp_2d_orig, w_router, w_gu, w_dn, w_sh_g, w_sh_u, w_sh_d, w_sh_gate, cfg,
        )
        y_ffn_fp_3d = y_ffn_fp.view(N_seq, T, D)
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
            res_fp_cpu[s0:s1].copy_(_hc_combine(rfp, y_ffn_fp_3d[s0:s1], inj_fp_all[s0:s1].to(dev), cfg).cpu())
        del y_ffn_fp, y_ffn_fp_3d, inj_fp_all

        # 2) Offline 100%-invariant HC-FFN channel smoothing evaluated across ALL experts (not just [:32]!)
        s_ffn, alpha_f, _ = v9.select_smooth_scale(act_var_ffn, w_gu.reshape(-1, D))
        s_hc = s_ffn.repeat(hc)
        g_hcf_new = (1.0 + hc_f_norm) / s_hc
        hc_f_norm = g_hcf_new - 1.0
        # Keep HC-FFN down/inject & shared expert weights in exact FP32 before Q8_0 (no BF16 double-rounding!)
        hc_f_dn_f32 = hc_f_dn.float() * s_hc[None, :]
        hc_f_inj_f32 = hc_f_inj.float() * s_hc[None, :]
        hd_hcf = hd_hcf / s_hc.square().clamp_min(1e-12)
        w_sh_g_f32 = w_sh_g.float() * s_ffn[None, :]
        w_sh_u_f32 = w_sh_u.float() * s_ffn[None, :]
        w_router.copy_(w_router * s_ffn[None, :])
        w_sh_gate.copy_(w_sh_gate * s_ffn[None, :])
        xfp_2d = (xfp_2d_orig.float() / s_ffn[None, :]).contiguous()
        del xfp_2d_orig

        # Write HC-FFN + router + shared gate
        writer.write_unquantized(f"blk.{il}.hc_ffn_norm.weight", g_hcf_new)
        hc_f_di_q = _quant_dense_q8(f"blk.{il}.hc_ffn_down_inject.weight", torch.cat([hc_f_dn_f32, hc_f_inj_f32], dim=0), hd_hcf)
        hc_f_dn_q, hc_f_inj_q = hc_f_di_q[:cfg.hc_lowrank], hc_f_di_q[cfg.hc_lowrank:]
        hc_f_up_q = _quant_dense_q8(f"blk.{il}.hc_ffn_up.weight", hc_f_up, hd_hcf_up)
        writer.write_unquantized(f"blk.{il}.ffn_gate_inp.weight", w_router)
        writer.write_unquantized(f"blk.{il}.ffn_gate_inp_shexp.weight", w_sh_gate.reshape(-1))
        del hc_f_dn_f32, hc_f_inj_f32

        # Compute student HC-FFN mixed inputs (already in smoothed basis!)
        inj_q_all = torch.empty((N_seq, T, hc), dtype=torch.bfloat16)
        for s0 in range(0, N_seq, mb):
            s1 = min(N_seq, s0 + mb)
            rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
            m_q, inj_q, _ = _hc_mix(rq, hc_f_norm, hc_f_dn_q, hc_f_up_q, hc_f_inj_q, cfg)
            x_ffn_q[s0:s1].copy_(m_q.cpu())
            inj_q_all[s0:s1].copy_(inj_q.cpu())
        xq_2d = x_ffn_q.view(N_tok, D).to(dev)

        # Shared expert Q8_0 (with exact 0-error V11 SwiGLU up<->down equalization in FP32!)
        hd_ffn_q = xq_2d.float().square().mean(dim=0).clamp_min(1e-8)
        sh_act_fp = F.silu(F.linear(xfp_2d, w_sh_g_f32)) * F.linear(xfp_2d, w_sh_u_f32)
        sh_rms = sh_act_fp.square().mean(dim=0).sqrt()
        _, w_sh_u_f32, w_sh_d_f32 = v11.equalize_swiglu_up_down(sh_rms, w_sh_u_f32, w_sh_d.float(), clamp_range=(0.50, 2.0))
        del sh_act_fp, sh_rms
        w_sh_g_q = _quant_dense_q8(f"blk.{il}.ffn_gate_shexp.weight", w_sh_g_f32, hd_ffn_q)
        w_sh_u_q = _quant_dense_q8(f"blk.{il}.ffn_up_shexp.weight", w_sh_u_f32, hd_ffn_q)
        sh_act_q = F.silu(F.linear(xq_2d, w_sh_g_q)) * F.linear(xq_2d, w_sh_u_q)
        hd_sh_d = sh_act_q.float().square().mean(dim=0).clamp_min(1e-8)
        w_sh_d_q = _quant_dense_q8(f"blk.{il}.ffn_down_shexp.weight", w_sh_d_f32, hd_sh_d)
        del sh_act_q, w_sh_g_f32, w_sh_u_f32, w_sh_d_f32

        # Global MoE prior Hessian (for Empirical-Bayes shrinkage on rare experts!)
        H_glob = (xq_2d.float().T @ xq_2d.float()) / float(N_tok)
        H_glob_fq = (xfp_2d.T @ xq_2d.float()) / float(N_tok)
        norm2_glob_fp = xfp_2d.square().sum() / float(N_tok)
        H_glob_reg, H_glob_d, H_glob_eff_raw = v9.qronos_regularize_hessian_pair(
            H_glob, H_glob_fq, norm2_glob_fp, 1, alpha_off=0.02, percdamp=0.02, qronos_beta_max=0.35,
        )
        H_glob_eff = H_glob_eff_raw if H_glob_eff_raw is not None else H_glob_reg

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

        if stage_experts_cpu:
            w_gu_host = w_gu.to("cpu", non_blocking=False)
            w_dn_host = w_dn.to("cpu", non_blocking=False)
            try:
                w_gu_host = w_gu_host.pin_memory()
                w_dn_host = w_dn_host.pin_memory()
            except RuntimeError:
                pass
            del w_gu, w_dn
            torch.cuda.empty_cache()
        else:
            w_gu_host = None
            w_dn_host = None

        # Choose routed gate/up & down format for this layer from PRESET_CONFIG (edge + QSA protection!)
        exp_fmt = _exp_gu_fmt_for_layer(il, cfg, pcfg)
        down_fmt = pcfg["down"]
        sw_gu = int(pcfg["sweeps"])
        bpb_gu = GGML_SPEC[FMT_TO_GGML[exp_fmt]][1]
        bpb_dn = GGML_SPEC[FMT_TO_GGML[down_fmt]][1]
        try:
            raw_gate_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8, pin_memory=True)
            raw_up_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8, pin_memory=True)
            raw_down_all = torch.empty((E, D, inter // 32, bpb_dn), dtype=torch.uint8, pin_memory=True)
        except RuntimeError:
            raw_gate_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
            raw_up_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
            raw_down_all = torch.empty((E, D, inter // 32, bpb_dn), dtype=torch.uint8)
        eye_dn = torch.eye(inter, device=dev, dtype=torch.float32)

        # Quantize ALL experts in batches of `exp_bs`:
        #   - Exact FP32 smoothed W_g_b / W_u_b (zero BF16 double-rounding!)
        #   - Kish ESS router-affinity weighting + Empirical-Bayes tau=256 blend + adaptive off-diagonal shrinkage
        #   - Reliability-shrunk & QK=32 proxy-gated SwiGLU up<->down equalization (prevents low-count OOD spikes!)
        #   - Properly EB-shrunk & De-Wiener cosine-gated down_exps Hessians (eliminates OOD WikiText-2 overfitting!)
        for e0 in range(0, E, exp_bs):
            e1 = min(E, e0 + exp_bs)
            B_e = e1 - e0
            if stage_experts_cpu:
                wgu_b = w_gu_host[e0:e1].to(dev, non_blocking=True)
                wdn_b = w_dn_host[e0:e1].to(dev, non_blocking=True).float()
            else:
                wgu_b = w_gu[e0:e1]
                wdn_b = w_dn[e0:e1].float().clone()

            # Apply exact FP32 s_ffn scaling directly to untouched original BF16 expert weights (0 BF16 double-rounding!)
            W_g_b = (wgu_b[:, :inter, :].float() * s_ffn[None, None, :]).contiguous()
            W_u_b = (wgu_b[:, inter:, :].float() * s_ffn[None, None, :]).contiguous()

            xe_fp_sub: list[torch.Tensor | None] = [None] * B_e
            xe_q_sub: list[torch.Tensor | None] = [None] * B_e
            ess_sub: list[float] = [0.0] * B_e
            H_gu_stack = torch.empty((B_e, D, D), device=dev, dtype=torch.float32)
            Hd_gu_stack = torch.empty((B_e, D), device=dev, dtype=torch.float32)
            Heff_stack = torch.empty((B_e, D, D), device=dev, dtype=torch.float32)

            for bi in range(B_e):
                ei = e0 + bi
                cnt = counts_q[ei]
                if cnt >= 16:
                    idx_t = tok_q[starts_q[ei]:starts_q[ei + 1]]
                    # Gold Qwen4 router-affinity weighting (prob^2) + exact Kish ESS!
                    w_aff = rw_q[starts_q[ei]:starts_q[ei + 1]].float().clamp_min(1e-6).square()
                    p_aff = w_aff / w_aff.sum().clamp_min(1e-12)
                    ess_t = 1.0 / (p_aff * p_aff).sum().clamp_min(1e-12)
                    ess_f = min(float(cnt), float(ess_t.item())) if cnt < 256 else float(cnt)
                    sw_t = p_aff.sqrt().unsqueeze(-1)
                    xw_q = xq_2d.index_select(0, idx_t).float().mul_(sw_t)
                    xw_fp = xfp_2d.index_select(0, idx_t).mul(sw_t)
                    H_loc = xw_q.T @ xw_q
                    H_fq_loc = xw_fp.T @ xw_q
                    n2_loc = xw_fp.square().sum()
                    # Empirical-Bayes blend toward H_glob with tau=256 + adaptive off-diagonal shrinkage!
                    lam = ess_f / (ess_f + 256.0)
                    alpha_off_gu = min(0.20, 0.02 + 0.15 * (1.0 - lam))
                    H_loc.mul_(lam).add_(H_glob, alpha=1.0 - lam)
                    H_fq_loc.mul_(lam).add_(H_glob_fq, alpha=1.0 - lam)
                    n2_mix = n2_loc * lam + norm2_glob_fp * (1.0 - lam)
                    H_reg, H_d, H_eff = v9.qronos_regularize_hessian_pair(
                        H_loc, H_fq_loc, n2_mix, 1, alpha_off=alpha_off_gu, percdamp=0.015, qronos_beta_max=0.40,
                    )
                    H_gu_stack[bi].copy_(H_reg)
                    Hd_gu_stack[bi].copy_(H_d)
                    Heff_stack[bi].copy_(H_eff if H_eff is not None else H_reg)
                    del H_loc, H_fq_loc, H_reg, H_d, H_eff

                    # Reliability-shrunk & QK=32 group-amax proxy-gated SwiGLU up<->down equalization!
                    if ess_f >= 32.0:
                        a_eq = F.silu(xw_fp @ W_g_b[bi].T) * (xw_fp @ W_u_b[bi].T)
                        var_eq = a_eq.square().sum(dim=0).clamp_min(1e-12)
                        rms_eq = var_eq.sqrt()
                        med_eq = rms_eq.median().clamp_min(1e-6)
                        # Shrink channel RMS toward median when sample count is small (prevents 3x scaling on dead calib channels!)
                        w_eq = ess_f / (ess_f + 128.0)
                        rms_shrunk = w_eq * rms_eq + (1.0 - w_eq) * med_eq
                        s_eq = (rms_shrunk / med_eq).pow(-0.25).clamp(0.50, 2.0)
                        # Gate strictly on QK=32 group-amax distortion proxy on down_proj!
                        ng32 = inter // 32
                        h0 = var_eq.view(1, ng32, 32).sum(dim=-1)
                        h1 = (var_eq * s_eq.square()).view(1, ng32, 32).sum(dim=-1)
                        e0_p = (wdn_b[bi].view(D, ng32, 32).abs().amax(dim=-1).square() * h0).sum()
                        wd_cand = wdn_b[bi] / s_eq[None, :]
                        e1_p = (wd_cand.view(D, ng32, 32).abs().amax(dim=-1).square() * h1).sum()
                        if float((e1_p - 0.995 * e0_p).item()) < 0.0:
                            W_u_b[bi].mul_(s_eq[:, None])
                            wdn_b[bi].copy_(wd_cand)
                        del a_eq, var_eq, rms_eq, s_eq, wd_cand

                    xe_fp_sub[bi] = xw_fp
                    xe_q_sub[bi] = xw_q
                    ess_sub[bi] = ess_f
                else:
                    H_gu_stack[bi].copy_(H_glob_reg)
                    Hd_gu_stack[bi].copy_(H_glob_d)
                    Heff_stack[bi].copy_(H_glob_eff)

            # 2 single batched GEMMs instead of 1024 separate tiny W @ Heff matmuls!
            C_g_stack = torch.bmm(W_g_b, Heff_stack)
            C_u_stack = torch.bmm(W_u_b, Heff_stack)
            del Heff_stack
            H_gu_list = list(H_gu_stack.unbind(0))
            Hd_gu_list = list(Hd_gu_stack.unbind(0))
            W_g_list = list(W_g_b.unbind(0))
            W_u_list = list(W_u_b.unbind(0))
            T_g_list = list(C_g_stack.unbind(0))
            T_u_list = list(C_u_stack.unbind(0))

            caches_e, layout_e = eng.prepare_projection_cache_batch(H_gu_stack, (exp_fmt,))
            h24_shared: dict[str, torch.Tensor] = {}

            # V22.6 2D-batched Pass1 + H24 (shared Cholesky inverse!) + 3D-batched V15 for gate_exps & up_exps!
            rg, qg = v9.qronos_iq_alt_refine_batch(
                eng, exp_fmt, W_g_list, H_gu_list, Hd_gu_list, T_g_list, caches_e,
                sweeps=sw_gu, layout=layout_e, refine_passes=1, h24_cache=h24_shared,
            )
            rg, qg, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, rg, qg, H_gu_stack, C_g_stack)
            ru, qu = v9.qronos_iq_alt_refine_batch(
                eng, exp_fmt, W_u_list, H_gu_list, Hd_gu_list, T_u_list, caches_e,
                sweeps=sw_gu, layout=layout_e, refine_passes=1, h24_cache=h24_shared,
            )
            ru, qu, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, ru, qu, H_gu_stack, C_u_stack)
            del h24_shared

            # Async D2H copy of quantized gate/up bytes on dedicated copy stream!
            d2h_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(d2h_stream):
                raw_gate_all[e0:e1].copy_(rg, non_blocking=True)
                raw_up_all[e0:e1].copy_(ru, non_blocking=True)
            qg_bf = qg.to(torch.bfloat16)
            qu_bf = qu.to(torch.bfloat16)
            if stage_experts_cpu:
                with torch.cuda.stream(d2h_stream):
                    w_gu_host[e0:e1, :inter, :].copy_(qg_bf, non_blocking=True)
                    w_gu_host[e0:e1, inter:, :].copy_(qu_bf, non_blocking=True)
            else:
                w_gu[e0:e1, :inter, :].copy_(qg_bf)
                w_gu[e0:e1, inter:, :].copy_(qu_bf)
            del qg_bf, qu_bf

            # Build EB-shrunk, De-Wiener cosine-gated per-expert Hessians for down_exps (eliminates OOD overfitting!)
            H_dn_list, H_dn_fq_list = [], []
            for bi in range(B_e):
                ess_i = ess_sub[bi]
                if ess_i >= 16.0:
                    # Note: xe_q_sub / xe_fp_sub are already sqrt(p_aff)-weighted -> a_q.T @ a_q is normalized!
                    a_q = F.silu(xe_q_sub[bi] @ qg[bi].T) * (xe_q_sub[bi] @ qu[bi].T)
                    a_fp = F.silu(xe_fp_sub[bi] @ W_g_b[bi].T) * (xe_fp_sub[bi] @ W_u_b[bi].T)
                    H_d_raw = a_q.T @ a_q
                    H_dfq_raw = a_fp.T @ a_q
                    n2_dn = a_fp.square().sum()
                    # Sample-size-aware off-diagonal Empirical-Bayes shrinkage for inter x inter matrix!
                    alpha_off_dn = max(0.04, min(0.35, float(inter) / (float(inter) + 4.0 * ess_i)))
                    H_d_reg, _, H_d_eff = v9.qronos_regularize_hessian_pair(
                        H_d_raw, H_dfq_raw, n2_dn, 1,
                        alpha_off=alpha_off_dn, percdamp=0.02, qronos_beta_max=0.35,
                    )
                    # Reliability-scaled GPTAQ cross-target (low-ESS experts do NOT chase noisy H_fq - H!)
                    rel_dn = ess_i / (ess_i + 128.0)
                    H_d_tgt = H_d_reg + rel_dn * ((H_d_eff if H_d_eff is not None else H_d_reg) - H_d_reg)
                    H_dn_list.append(H_d_reg)
                    H_dn_fq_list.append(H_d_tgt)
                else:
                    H_dn_list.append(eye_dn)
                    H_dn_fq_list.append(eye_dn)

            # V22.6 Curvature-Ordered 2D-batched QK=32 Hessian CD-VP + multi-block d refit + post-refit polish!
            rd, qd = eng_q32.quantize_hessian_cdvp_batch(
                down_fmt,
                wdn_b,
                torch.stack(H_dn_list),
                H_fq_b=torch.stack(H_dn_fq_list),
                gptaq_beta=0.25,
                sweeps=4,
            )
            d2h_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(d2h_stream):
                raw_down_all[e0:e1].copy_(rd, non_blocking=True)
                if stage_experts_cpu:
                    w_dn_host[e0:e1].copy_(qd, non_blocking=True)
            if not stage_experts_cpu:
                w_dn[e0:e1].copy_(qd)
            # Ensure async D2H of previous rg/ru/rd completes before buffers are freed
            d2h_stream.synchronize()

        # Free last expert batch scratch tensors before MoE forward (prevents 16 GB WDDM cuMemMap spike!)
        del H_gu_list, Hd_gu_list, W_g_list, W_u_list, T_g_list, T_u_list
        del xe_fp_sub, xe_q_sub, H_gu_stack, Hd_gu_stack, C_g_stack, C_u_stack, caches_e, layout_e
        del H_dn_list, H_dn_fq_list, rg, qg, ru, qu, rd, qd, W_g_b, W_u_b, wgu_b, wdn_b, eye_dn
        del H_glob_reg, H_glob_d, H_glob_eff_raw, H_glob_eff
        torch.cuda.empty_cache()

        if stage_experts_cpu:
            w_gu = w_gu_host.to(dev, non_blocking=True)
            w_dn = w_dn_host.to(dev, non_blocking=True)
            del w_gu_host, w_dn_host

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

        # Immediately delete shards whose last use was this layer!
        to_release = {fn for fn in layer_files[il] if last_use.get(fn, 999) <= il}
        mgr.release_files(to_release)

        # Offload 1.4 GiB GGUF expert writes + 1.3 GiB checkpoint save to background I/O thread
        # so Layer il+1 GPU compute starts IMMEDIATELY (100% overlapped disk I/O)!
        _wait_pending_io()
        snap_fp = res_fp_cpu.clone()
        snap_q = res_q_cpu.clone()
        def _async_flush_layer(il_c: int, rg_a, ru_a, rd_a, s_fp, s_q):
            writer.write_bytes(f"blk.{il_c}.ffn_gate_exps.weight", rg_a)
            writer.write_bytes(f"blk.{il_c}.ffn_up_exps.weight", ru_a)
            writer.write_bytes(f"blk.{il_c}.ffn_down_exps.weight", rd_a)
            writer.flush()
            torch.save({"res_fp": s_fp, "res_q": s_q}, state_pt)
            prog_path.write_text(json.dumps({"next_layer": il_c + 1}), encoding="utf-8")
        pending_io_fut = io_pool.submit(_async_flush_layer, il, raw_gate_all, raw_up_all, raw_down_all, snap_fp, snap_q)
        del raw_gate_all, raw_up_all, raw_down_all, snap_fp, snap_q
        torch.cuda.empty_cache()

        dt_l = time.perf_counter() - t_l
        eta_m = dt_l * (cfg.num_hidden_layers - 1 - il) / 60.0
        print(
            f"[Layer {il:2d}/{cfg.num_hidden_layers - 1}] {'GDN' if is_lin else 'QSA'} | "
            f"exp={exp_fmt}+{down_fmt} | sm_alpha={alpha_f:.2f} | res_cos={cos_l:.5f} | "
            f"{dt_l:.1f}s (ETA {eta_m:.1f} min)",
            flush=True,
        )

    _wait_pending_io()
    io_pool.shutdown(wait=True)
    # ---- C. Final Output HC Mixer (with 100%-invariant output_hc_smoothing!) + Q6_K/Q8_0 LM-Head ----
    lm_head_fmt = pcfg["lm_head"]
    print(f"[Head] Quantizing output_hc_mixer (Q8_0 + invariant smoothing) + lm_head ({lm_head_fmt})...", flush=True)
    ohc_norm = mgr.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
    ohc_dn = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
    ohc_up = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
    W_lm = mgr.get_tensor("lm_head.weight", "cpu", torch.bfloat16)

    D = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * D
    hd_ohc = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
    hd_ohc_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
    act_var_lm = torch.zeros((D,), device=dev, dtype=torch.float32)
    h_fp_all = torch.empty((N_seq, T, D), dtype=torch.bfloat16)

    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev, non_blocking=True)
        h_fp, _, xn_fp = _hc_mix(rfp, ohc_norm, ohc_dn, ohc_up, None, cfg)
        h_fp_all[s0:s1].copy_(h_fp.cpu())
        hd_ohc.add_(xn_fp.float().square().sum(dim=(0, 1)))
        hd_ohc_up.add_(F.silu(F.linear(xn_fp, ohc_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
        act_var_lm.add_(h_fp.float().square().sum(dim=(0, 1)))

    hd_ohc.div_(N_tok).clamp_min_(1e-8)
    hd_ohc_up.div_(N_tok).clamp_min_(1e-8)
    act_var_lm.div_(N_tok).clamp_min_(1e-8)

    # 100%-invariant output_hc_norm -> output_hc_down + lm_head channel smoothing (slashes Q6_K LM-head KL!)
    s_lm, alpha_lm, _ = v9.select_smooth_scale(act_var_lm, W_lm[::16].to(dev), group_size=16)
    s_ohc = s_lm.repeat(hc)
    g_ohc_new = (1.0 + ohc_norm) / s_ohc
    ohc_norm_sm = g_ohc_new - 1.0
    ohc_dn_sm = ohc_dn.float() * s_ohc[None, :]
    hd_ohc_sm = hd_ohc / s_ohc.square().clamp_min(1e-12)
    print(f"[Head] output_hc smoothing alpha={alpha_lm:.2f} (range {s_lm.min().item():.2f}..{s_lm.max().item():.2f})", flush=True)

    writer.write_unquantized("output_hc_norm.weight", g_ohc_new)
    ohc_dn_q = _quant_dense_q8("output_hc_down.weight", ohc_dn_sm, hd_ohc_sm)
    ohc_up_q = _quant_dense_q8("output_hc_up.weight", ohc_up, hd_ohc_up)

    # Build H_lm / H_lm_fq through ACTUAL quantized output_hc_down/up in the smoothed basis!
    H_lm = torch.zeros((D, D), device=dev, dtype=torch.float32)
    H_lm_fq = torch.zeros((D, D), device=dev, dtype=torch.float32)
    norm2_lm_fp = 0.0
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq = res_q_cpu[s0:s1].to(dev, non_blocking=True)
        h_q, _, _ = _hc_mix(rq, ohc_norm_sm, ohc_dn_q, ohc_up_q, None, cfg)
        hf_2d = h_fp_all[s0:s1].to(dev, non_blocking=True).reshape(-1, D).float() / s_lm[None, :]
        hq_2d = h_q.reshape(-1, D).float()
        H_lm.addmm_(hq_2d.T, hq_2d)
        H_lm_fq.addmm_(hf_2d.T, hq_2d)
        norm2_lm_fp += float(hf_2d.square().sum().item())
    del h_fp_all

    if lm_head_fmt == "Q8_0":
        hd_lm = (H_lm.diagonal() / float(max(1, N_tok))).clamp_min(1e-8)
        raw_lm_chunks = []
        for r0 in range(0, cfg.vocab_size, 8192):
            r1 = min(cfg.vocab_size, r0 + 8192)
            Wc = W_lm[r0:r1].to(dev, dtype=torch.float32) * s_lm[None, :]
            rc, _ = eng_q32.quantize_imatrix("Q8_0", Wc, hd_lm, n_iter=2)
            raw_lm_chunks.append(rc.cpu())
        writer.write_bytes("output.weight", torch.cat(raw_lm_chunks, dim=0))
    else:
        H_lm_reg, H_lm_d, H_lm_eff = v9.qronos_regularize_hessian_pair(
            H_lm, H_lm_fq, norm2_lm_fp, N_tok, alpha_off=0.02, percdamp=0.01, qronos_beta_max=0.45,
        )
        h_lm_cache = eng.prepare_projection_cache(H_lm_reg, (lm_head_fmt,))
        raw_lm_chunks = []
        for r0 in range(0, cfg.vocab_size, 4096):
            r1 = min(cfg.vocab_size, r0 + 4096)
            Wc = W_lm[r0:r1].to(dev, dtype=torch.float32) * s_lm[None, :]
            C_t = Wc @ (H_lm_eff if H_lm_eff is not None else H_lm_reg)
            rc, qc = v9.qronos_refine_projection(eng, lm_head_fmt, Wc, H_lm_reg, H_lm_d, C_t, h_cache=h_lm_cache, refine_passes=1)
            rc, _, _ = v9.refit_superblock_d_inplace(lm_head_fmt, rc, qc, H_lm_reg, C_t, scale_passes=2, code_passes=1)
            raw_lm_chunks.append(rc.cpu())
        writer.write_bytes("output.weight", torch.cat(raw_lm_chunks, dim=0))
    writer.close()
    mgr.release_files(head_files)
    mgr.close()

    tot_min = (time.perf_counter() - t_all) / 60.0
    print(f"\n[DONE] {model_name} FiskQ V22.6 ({preset}) finished in {tot_min:.1f} min!", flush=True)
    for p_out in writer.paths:
        print(f"  -> {p_out} ({p_out.stat().st_size / (1024 ** 3):.2f} GiB)", flush=True)
    return writer.paths


# ===========================================================================
# 5.5. Pure-Python Split GGUF Reader + Strict Zero-Leak Blind KL Evaluator
# ===========================================================================
def _resolve_split_gguf_paths(path: Path) -> list[Path]:
    """Resolves a single GGUF, a base stem before `-00001-of-0000N.gguf`, or any shard path."""
    import re
    if path.exists():
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
        if m:
            stem, total = m.group(1), int(m.group(3))
            cands = [path.parent / f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
            if all(c.exists() for c in cands):
                return cands
        return [path]
    stem = path.with_suffix("").name
    found = sorted(path.parent.glob(f"{stem}-*-of-*.gguf"))
    if found:
        return found
    raise FileNotFoundError(f"Could not find GGUF file(s) matching {path}")


def _skip_gguf_val(fp, vtype: int) -> None:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        fp.seek(fixed[vtype], 1)
    elif vtype == 8:
        n = struct.unpack("<Q", fp.read(8))[0]
        fp.seek(n, 1)
    elif vtype == 9:
        atype, cnt = struct.unpack("<IQ", fp.read(12))
        if atype in fixed:
            fp.seek(fixed[atype] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(fp, atype)
    else:
        raise ValueError(f"Unsupported GGUF KV type {vtype}")


class SplitGGUFReader:
    """Zero-dependency pure-Python GGUF v3 reader supporting single & multi-split files + GPU unpack."""
    def __init__(self, path: Path):
        self.paths = _resolve_split_gguf_paths(path)
        self.fps = [open(p, "rb") for p in self.paths]
        self.tensors: dict[str, tuple[int, int, tuple[int, ...], int, int]] = {}
        for si, fp in enumerate(self.fps):
            magic = fp.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {self.paths[si]}")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", fp.read(20))
            if ver not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {ver}")
            for _ in range(n_kv):
                klen = struct.unpack("<Q", fp.read(8))[0]
                fp.seek(klen, 1)
                vtype = struct.unpack("<I", fp.read(4))[0]
                _skip_gguf_val(fp, vtype)
            entries = []
            for _ in range(n_tensors):
                nlen = struct.unpack("<Q", fp.read(8))[0]
                name = fp.read(nlen).decode("utf-8")
                ndims = struct.unpack("<I", fp.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", fp.read(8 * ndims))
                gt, rel_off = struct.unpack("<IQ", fp.read(12))
                nb = _tensor_nbytes(dims, gt)
                entries.append((name, dims, gt, rel_off, nb))
            data_start = _align32(fp.tell())
            for name, dims, gt, rel_off, nb in entries:
                self.tensors[name] = (si, data_start + rel_off, dims, gt, nb)

    def read_tensor(
        self,
        name: str,
        dev: torch.device,
        eng: Any,
        eng_q32: Any,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        si, abs_off, dims_ggml, gt, nb = self.tensors[name]
        fp = self.fps[si]
        fp.seek(abs_off)
        raw_np = np.frombuffer(fp.read(nb), dtype=np.uint8).copy()
        shape_pt = tuple(int(d) for d in reversed(dims_ggml))
        if gt == GGML_F32:
            return torch.from_numpy(raw_np).view(torch.float32).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_F16:
            return torch.from_numpy(raw_np).view(torch.float16).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_BF16:
            return torch.from_numpy(raw_np).view(torch.bfloat16).reshape(shape_pt).to(dev, dtype=dtype)
        fmt = GGML_TO_FMT[gt]
        qk, bpb = GGML_SPEC[gt]
        raw_t = torch.from_numpy(raw_np)
        if qk == 32:
            out = eng_q32.unpack_bf16(fmt, raw_t.to(dev), shape_pt)
            return out.to(dtype=dtype) if dtype != torch.bfloat16 else out
        # QK=256 K/I-quant: direct 1-pass sm_120/sm_80 BF16 CUDA unpack (2x faster, half peak VRAM!)
        n_rows = int(math.prod(shape_pt[:-1])) if len(shape_pt) > 1 else 1
        k_dim = shape_pt[-1]
        raw_2d = raw_t.view(n_rows, k_dim // 256, bpb)
        if dtype == torch.bfloat16 and hasattr(eng, "unpack_scaled_bf16_cuda"):
            out_bf, _, _ = eng.unpack_scaled_bf16_cuda(fmt, raw_2d.to(dev), want_hf=True)
            return out_bf.reshape(shape_pt)
        if n_rows <= 32768:
            return eng.unpack(fmt, raw_2d.to(dev)).to(dtype=dtype).reshape(shape_pt)
        out = torch.empty((n_rows, k_dim), device=dev, dtype=dtype)
        for r0 in range(0, n_rows, 32768):
            r1 = min(n_rows, r0 + 32768)
            out[r0:r1].copy_(eng.unpack(fmt, raw_2d[r0:r1].to(dev)).to(dtype=dtype))
        return out.reshape(shape_pt)

    def read_gate_up_bf16(
        self,
        gate_name: str,
        up_name: str,
        dev: torch.device,
        eng: Any,
        eng_q32: Any,
        E: int,
        inter: int,
        D: int,
    ) -> torch.Tensor:
        """Zero-copy direct BF16 unpack of gate_exps + up_exps into a single [E, 2*inter, D] buffer (saves 3.13 GiB!)."""
        _, _, _, gt_g, _ = self.tensors[gate_name]
        _, _, _, gt_u, _ = self.tensors[up_name]
        qk_g, bpb_g = GGML_SPEC[gt_g]
        qk_u, bpb_u = GGML_SPEC[gt_u]
        if qk_g == 256 and qk_u == 256 and hasattr(eng, "unpack_scaled_bf16_cuda"):
            wgu = torch.empty((E, 2 * inter, D), device=dev, dtype=torch.bfloat16)
            wgu_2d = wgu.view(E * 2 * inter, D)
            for tname, pmode, bpb_t, gt_t in ((gate_name, 4, bpb_g, gt_g), (up_name, 5, bpb_u, gt_u)):
                si, abs_off, _, _, nb = self.tensors[tname]
                fp = self.fps[si]
                fp.seek(abs_off)
                raw_t = torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy()).view(E * inter, D // 256, bpb_t).to(dev)
                eng.unpack_scaled_bf16_cuda(GGML_TO_FMT[gt_t], raw_t, perm_mode=pmode, qk_rows=inter, want_hf=True, out_hf_buf=wgu_2d)
                del raw_t
            return wgu
        wg = self.read_tensor(gate_name, dev, eng, eng_q32, torch.bfloat16)
        wu = self.read_tensor(up_name, dev, eng, eng_q32, torch.bfloat16)
        return torch.cat([wg, wu], dim=1).contiguous()

    def read_indexed_rows(
        self,
        name: str,
        row_indices: torch.Tensor,
        dev: torch.device,
        eng: Any,
        eng_q32: Any,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gathers & unpacks ONLY the specified unique row indices (30x faster than unpacking 248K vocab!)."""
        si, abs_off, dims_ggml, gt, _ = self.tensors[name]
        k_dim = int(dims_ggml[0])
        qk, bpb = GGML_SPEC[gt]
        row_bytes = (k_dim // qk) * bpb
        idx_list = row_indices.long().cpu().tolist()
        U = len(idx_list)
        raw_buf = bytearray(U * row_bytes)
        fp = self.fps[si]
        for i, ridx in enumerate(idx_list):
            fp.seek(abs_off + int(ridx) * row_bytes)
            raw_buf[i * row_bytes : (i + 1) * row_bytes] = fp.read(row_bytes)
        raw_t = torch.from_numpy(np.frombuffer(raw_buf, dtype=np.uint8).copy())
        shape_pt = (U, k_dim)
        if gt == GGML_F32:
            return raw_t.view(torch.float32).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_F16:
            return raw_t.view(torch.float16).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_BF16:
            return raw_t.view(torch.bfloat16).reshape(shape_pt).to(dev, dtype=dtype)
        fmt = GGML_TO_FMT[gt]
        if qk == 32:
            out = eng_q32.unpack_bf16(fmt, raw_t.to(dev), shape_pt)
            return out.to(dtype=dtype) if dtype != torch.bfloat16 else out
        raw_2d = raw_t.view(U, k_dim // 256, bpb).to(dev)
        if dtype == torch.bfloat16 and hasattr(eng, "unpack_scaled_bf16_cuda"):
            return eng.unpack_scaled_bf16_cuda(fmt, raw_2d, want_hf=True)[0]
        return eng.unpack(fmt, raw_2d).to(dtype=dtype)

    def read_rows(
        self,
        name: str,
        r0: int,
        r1: int,
        dev: torch.device,
        eng: Any,
        eng_q32: Any,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Reads a [r0:r1, K] slice of a 2D tensor without loading the entire 248K-row table into VRAM."""
        si, abs_off, dims_ggml, gt, _ = self.tensors[name]
        k_dim, _ = int(dims_ggml[0]), int(dims_ggml[1])
        qk, bpb = GGML_SPEC[gt]
        row_bytes = (k_dim // qk) * bpb
        fp = self.fps[si]
        fp.seek(abs_off + r0 * row_bytes)
        n_rows = r1 - r0
        raw_np = np.frombuffer(fp.read(n_rows * row_bytes), dtype=np.uint8).copy()
        shape_pt = (n_rows, k_dim)
        if gt == GGML_F32:
            return torch.from_numpy(raw_np).view(torch.float32).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_F16:
            return torch.from_numpy(raw_np).view(torch.float16).reshape(shape_pt).to(dev, dtype=dtype)
        if gt == GGML_BF16:
            return torch.from_numpy(raw_np).view(torch.bfloat16).reshape(shape_pt).to(dev, dtype=dtype)
        fmt = GGML_TO_FMT[gt]
        raw_t = torch.from_numpy(raw_np)
        if qk == 32:
            out = eng_q32.unpack_bf16(fmt, raw_t.to(dev), shape_pt)
            return out.to(dtype=dtype) if dtype != torch.bfloat16 else out
        raw_2d = raw_t.view(n_rows, k_dim // 256, bpb).to(dev)
        return eng.unpack(fmt, raw_2d).to(dtype=dtype)

    def close(self) -> None:
        for fp in self.fps:
            fp.close()
        self.fps.clear()


def build_blind_eval_tokens(tok: Any, n_per_domain: int = 8, seq_len: int = 512) -> dict[str, torch.Tensor]:
    """
    Strictly held-out blind evaluation sets (ZERO overlap with Stage 1 train rows idx>=64!):
      - `fineweb_blind`: HuggingFaceFW/fineweb-edu sample-10BT rows idx < 32
      - `wikitext_blind`: Salesforce/wikitext wikitext-2-raw-v1 test split (blind OOD)
    """
    from datasets import load_dataset
    splits: dict[str, torch.Tensor] = {}

    # 1. Held-out FineWeb-Edu prefix (idx < 32; Stage 1 strictly starts at idx >= 64)
    fw_ids: list[int] = []
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for idx, row in enumerate(ds_fw):
        if idx >= 32:
            break
        txt = str(row.get("text", "")).strip()
        if len(txt) < 200:
            continue
        fw_ids.extend(tok.encode(txt, add_special_tokens=False))
        fw_ids.append(248044)
        if len(fw_ids) >= n_per_domain * seq_len:
            break
    if len(fw_ids) >= n_per_domain * seq_len:
        splits["fineweb_blind"] = torch.tensor(fw_ids[:n_per_domain * seq_len], dtype=torch.long).view(n_per_domain, seq_len)

    # 2. Blind OOD WikiText-2 test split
    try:
        wt_ids: list[int] = []
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        joined = "\n".join(str(r["text"]) for r in ds_wt if str(r.get("text", "")).strip())
        wt_ids = tok.encode(joined, add_special_tokens=False)
        if len(wt_ids) >= n_per_domain * seq_len:
            splits["wikitext_blind"] = torch.tensor(wt_ids[:n_per_domain * seq_len], dtype=torch.long).view(n_per_domain, seq_len)
    except Exception as e:
        print(f"[EvalKL] Warning: could not load blind WikiText-2 test split: {e}", flush=True)

    if not splits:
        raise RuntimeError("Could not build any blind evaluation splits!")
    return splits


@torch.no_grad()
def _gather_ple_for_ids_from_local_gguf(
    ple_gguf: Path,
    eval_ids: torch.Tensor,
    ple_meta: dict[str, list[int]],
    cfg: Agnes31Config,
) -> torch.Tensor:
    """Fast <2s unique BF16 PLE row gather directly from local lossless BF16 PLE GGUF."""
    rdr = SplitGGUFReader(ple_gguf)
    si, abs_off, dims_ggml, gt, _ = rdr.tensors["per_layer_token_embd.weight"]
    assert gt == GGML_BF16, f"PLE GGUF must be BF16 (30), got {gt}"
    hdim = int(dims_ggml[0])
    ng_ids = _compute_ple_ngram_ids(
        eval_ids, ple_meta["layer_multipliers"], ple_meta["head_vocab_sizes"], ple_meta["head_offsets"],
        ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram, eos_token_id=cfg.eos_token_id,
    )
    uniq, inv = torch.unique(ng_ids.reshape(-1), return_inverse=True)
    U = int(uniq.numel())
    emb_uniq = torch.empty((U, hdim), dtype=torch.bfloat16)
    row_bytes = hdim * 2
    fp = rdr.fps[si]
    u_list = uniq.tolist()
    for i, ridx in enumerate(u_list):
        fp.seek(abs_off + int(ridx) * row_bytes)
        raw = np.frombuffer(fp.read(row_bytes), dtype=np.uint8).copy()
        emb_uniq[i] = torch.from_numpy(raw).view(torch.bfloat16)
    rdr.close()
    N, T, H = ng_ids.shape
    return emb_uniq[inv].view(N, T, H * hdim).contiguous()


@torch.no_grad()
def evaluate_gguf_blind_kl(
    repo_id: str,
    gguf_path: Path,
    cache_root: Path,
    n_per_domain: int = 8,
    seq_len: int = 512,
    local_model_dir: Path | None = None,
    ple_bf16_gguf: Path | None = None,
) -> dict[str, Any]:
    """
    Post-build zero-leak Blind KL & PPL Evaluator (strictly disjoint from Stage 1 calibration!).
    - Computes exact BF16 teacher top-256 log-probs + tail mass + exact teacher PPL ONCE and caches
      `blind_eval_teacher.pt` (~18 MB) in `cache_root`.
    - Subsequent tiers evaluate ONLY the quantized split GGUF (~60-90s, ZERO HF downloads!).
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)

    cache_root.mkdir(parents=True, exist_ok=True)
    if local_model_dir is not None and (local_model_dir / "config.json").exists():
        cfg_path = str(local_model_dir / "config.json")
        idx_path = str(local_model_dir / "model.safetensors.index.json")
        tok_src = str(local_model_dir)
    else:
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache_root / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(cache_root / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    tok, _ = _load_tokenizer_metadata(tok_src, cache_root / "meta")

    eval_tok_pt = cache_root / "blind_eval_tokens.pt"
    if eval_tok_pt.exists():
        eval_splits: dict[str, torch.Tensor] = torch.load(eval_tok_pt, map_location="cpu", weights_only=True)
    else:
        eval_splits = build_blind_eval_tokens(tok, n_per_domain=n_per_domain, seq_len=seq_len)
        torch.save(eval_splits, eval_tok_pt)

    domain_names = sorted(eval_splits.keys())
    all_ids = torch.cat([eval_splits[k] for k in domain_names], dim=0)  # [N_tot, T]
    dom_slices: dict[str, tuple[int, int]] = {}
    cur = 0
    for k in domain_names:
        n_k = int(eval_splits[k].shape[0])
        dom_slices[k] = (cur, cur + n_k)
        cur += n_k
    N_tot, T = all_ids.shape
    mb = min(4, N_tot)
    D, hc = cfg.hidden_size, cfg.hc_count
    cos_rope, sin_rope = _yarn_rope_cos_sin(T, cfg, dev)

    # 1. Gather or load BF16 PLE embeddings for blind eval tokens (cached once!)
    eval_ple_pt = cache_root / "blind_eval_ple.pt"
    if eval_ple_pt.exists():
        ck_p = torch.load(eval_ple_pt, map_location="cpu", weights_only=False)
        ple_eval_cpu = ck_p["ple_emb"]
    else:
        calib_ple_pt = cache_root / "ple_calib_cache.pt"
        if ple_bf16_gguf is not None and ple_bf16_gguf.exists() and calib_ple_pt.exists():
            ple_meta = torch.load(calib_ple_pt, map_location="cpu", weights_only=False)["ple_meta"]
            print(f"[EvalKL] Gathering blind-eval BF16 PLE rows directly from {ple_bf16_gguf.name}...", flush=True)
            ple_eval_cpu = _gather_ple_for_ids_from_local_gguf(ple_bf16_gguf, all_ids, ple_meta, cfg)
        else:
            eval_ple_work = cache_root / "_eval_ple_tmp"
            ple_eval_cpu, ple_meta = stream_gather_ple_calib(
                repo_id, wm, all_ids, cfg, eval_ple_work,
                keep_shards=False, local_model_dir=local_model_dir, export_ple_bf16=None,
            )
        torch.save({"ple_emb": ple_eval_cpu, "shape": tuple(all_ids.shape)}, eval_ple_pt)

    # 2. Compute or load exact BF16 Teacher top-256 log-probs + tail mass + exact NLL (cached once!)
    teacher_pt = cache_root / "blind_eval_teacher.pt"
    if teacher_pt.exists():
        t_cache = torch.load(teacher_pt, map_location="cpu", weights_only=True)
        print(f"[EvalKL] Loaded cached BF16 teacher blind eval logits ({teacher_pt.name})", flush=True)
    else:
        print(f"[EvalKL] Computing BF16 teacher blind eval reference ({N_tot} seqs x {T} tok, cached for all tiers)...", flush=True)
        mgr = ShardStreamManager(repo_id, wm, cache_root / "_eval_shard_tmp", keep_shards=False, local_model_dir=local_model_dir)
        def _lkeys(il: int) -> list[str]:
            pr = f"model.language_model.layers.{il}."
            return [k for k in wm if k.startswith(pr) and "ngram_embedding.shard_" not in k]
        lfiles = [set(wm[k] for k in _lkeys(il)) for il in range(cfg.num_hidden_layers)]
        emb_f = wm["model.language_model.embed_tokens.weight"]
        head_fs = {
            wm["lm_head.weight"],
            wm["model.language_model.hyper_connection_mixer.hc_norm.weight"],
            wm["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
            wm["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
        }
        last_u: dict[str, int] = {emb_f: -1}
        for il, fs in enumerate(lfiles):
            for fn in fs:
                last_u[fn] = il
        for fn in head_fs:
            last_u[fn] = cfg.num_hidden_layers

        mgr.prefetch_files({emb_f} | lfiles[0])
        W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
        x0 = F.embedding(all_ids, W_emb)
        res_t = x0.unsqueeze(2).expand(N_tot, T, hc, D).reshape(N_tot, T, hc * D).contiguous()
        del W_emb, x0
        if last_u.get(emb_f, 999) <= -1:
            mgr.release_files({emb_f})

        for il in range(cfg.num_hidden_layers):
            mgr.prefetch_files(lfiles[il + 1] if il + 1 < cfg.num_hidden_layers else head_fs)
            pr = f"model.language_model.layers.{il}."
            is_lin = cfg.is_linear(il)
            if il == cfg.ple_layer_0idx:
                ple_w = {
                    "key_proj": mgr.get_tensor(pr + "ple.key_proj.weight", dev, torch.bfloat16),
                    "value_proj": mgr.get_tensor(pr + "ple.value_proj.weight", dev, torch.bfloat16),
                    "norm_key": mgr.get_tensor(pr + "ple.norm_key.weight", dev, torch.float32),
                    "norm_query": mgr.get_tensor(pr + "ple.norm_query.weight", dev, torch.float32),
                    "norm_conv": mgr.get_tensor(pr + "ple.norm_conv.weight", dev, torch.float32),
                    "conv1d": mgr.get_tensor(pr + "ple.conv1d.weight", dev, torch.float32),
                }
                for s0 in range(0, N_tot, mb):
                    s1 = min(N_tot, s0 + mb)
                    res_t[s0:s1].copy_(_ple_forward(res_t[s0:s1].to(dev), ple_eval_cpu[s0:s1].to(dev), ple_w, cfg).cpu())
                del ple_w
            hc_an = mgr.get_tensor(pr + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
            hc_ad = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
            hc_au = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
            hc_ai = mgr.get_tensor(pr + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
            if is_lin:
                aw = {
                    "in_proj_qkv": mgr.get_tensor(pr + "linear_attn.in_proj_qkv.weight", dev, torch.bfloat16),
                    "in_proj_z": mgr.get_tensor(pr + "linear_attn.in_proj_z.weight", dev, torch.bfloat16),
                    "in_proj_a": mgr.get_tensor(pr + "linear_attn.in_proj_a.weight", dev, torch.bfloat16),
                    "in_proj_b": mgr.get_tensor(pr + "linear_attn.in_proj_b.weight", dev, torch.bfloat16),
                    "conv1d": mgr.get_tensor(pr + "linear_attn.conv1d.weight", dev, torch.float32),
                    "dt_bias": mgr.get_tensor(pr + "linear_attn.dt_bias", dev, torch.float32),
                    "A_log": mgr.get_tensor(pr + "linear_attn.A_log", dev, torch.float32),
                    "norm": mgr.get_tensor(pr + "linear_attn.norm.weight", dev, torch.float32),
                    "out_proj": mgr.get_tensor(pr + "linear_attn.out_proj.weight", dev, torch.bfloat16),
                }
            else:
                aw = {
                    "q_proj": mgr.get_tensor(pr + "self_attn.q_proj.weight", dev, torch.bfloat16),
                    "k_proj": mgr.get_tensor(pr + "self_attn.k_proj.weight", dev, torch.bfloat16),
                    "v_proj": mgr.get_tensor(pr + "self_attn.v_proj.weight", dev, torch.bfloat16),
                    "o_proj": mgr.get_tensor(pr + "self_attn.o_proj.weight", dev, torch.bfloat16),
                    "q_norm": mgr.get_tensor(pr + "self_attn.q_norm.weight", dev, torch.float32),
                    "k_norm": mgr.get_tensor(pr + "self_attn.k_norm.weight", dev, torch.float32),
                }
            for s0 in range(0, N_tot, mb):
                s1 = min(N_tot, s0 + mb)
                r_s = res_t[s0:s1].to(dev)
                mx, ij, _ = _hc_mix(r_s, hc_an, hc_ad, hc_au, hc_ai, cfg)
                ao = _gdn_forward(mx, aw, cfg) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg)
                res_t[s0:s1].copy_(_hc_combine(r_s, ao, ij, cfg).cpu())
            del aw, hc_an, hc_ad, hc_au, hc_ai

            hc_fn = mgr.get_tensor(pr + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
            hc_fd = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
            hc_fu = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
            hc_fi = mgr.get_tensor(pr + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
            wr = mgr.get_tensor(pr + "mlp.gate.weight", dev, torch.float32)
            wgu = mgr.get_tensor(pr + "mlp.experts.gate_up_proj", dev, torch.bfloat16)
            wdn = mgr.get_tensor(pr + "mlp.experts.down_proj", dev, torch.bfloat16)
            wsg = mgr.get_tensor(pr + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
            wsu = mgr.get_tensor(pr + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
            wsd = mgr.get_tensor(pr + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
            wsgate = mgr.get_tensor(pr + "mlp.shared_expert_gate.weight", dev, torch.float32)
            for s0 in range(0, N_tot, mb):
                s1 = min(N_tot, s0 + mb)
                r_s = res_t[s0:s1].to(dev)
                mx, ij, _ = _hc_mix(r_s, hc_fn, hc_fd, hc_fu, hc_fi, cfg)
                yo, _, _ = _moe_forward_batched(mx.reshape(-1, D), wr, wgu, wdn, wsg, wsu, wsd, wsgate, cfg)
                res_t[s0:s1].copy_(_hc_combine(r_s, yo.view(s1 - s0, T, D), ij, cfg).cpu())
            del hc_fn, hc_fd, hc_fu, hc_fi, wr, wgu, wdn, wsg, wsu, wsd, wsgate
            torch.cuda.empty_cache()
            mgr.release_files({fn for fn in lfiles[il] if last_u.get(fn, 999) <= il})
            if (il + 1) % 8 == 0 or il == cfg.num_hidden_layers - 1:
                print(f"  [EvalKL Teacher] Layer {il + 1}/{cfg.num_hidden_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

        ohc_n = mgr.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
        ohc_d = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
        ohc_u = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
        W_lm = mgr.get_tensor("lm_head.weight", dev, torch.bfloat16)
        h_fin = torch.empty((N_tot, T, D), dtype=torch.bfloat16)
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            hf, _, _ = _hc_mix(res_t[s0:s1].to(dev), ohc_n, ohc_d, ohc_u, None, cfg)
            h_fin[s0:s1].copy_(hf.cpu())
        # Compute exact top-256 log-probs + tail mass + target NLL on next-token positions [:, :-1]
        h_flat = h_fin[:, :-1, :].reshape(-1, D)
        tgt_flat = all_ids[:, 1:].reshape(-1)
        M_pos = int(h_flat.shape[0])
        K_top = 256
        top_idx = torch.empty((M_pos, K_top), dtype=torch.int32)
        top_logp = torch.empty((M_pos, K_top), dtype=torch.float32)
        tail_p = torch.empty((M_pos,), dtype=torch.float32)
        t_nll = torch.empty((M_pos,), dtype=torch.float32)
        for c0 in range(0, M_pos, 256):
            c1 = min(M_pos, c0 + 256)
            lg = F.linear(h_flat[c0:c1].to(dev), W_lm).float()
            lp = F.log_softmax(lg, dim=-1)
            tv, ti = torch.topk(lp, K_top, dim=-1)
            top_idx[c0:c1].copy_(ti.to(torch.int32).cpu())
            top_logp[c0:c1].copy_(tv.cpu())
            mass = tv.exp().sum(dim=-1)
            tail_p[c0:c1].copy_((1.0 - mass).clamp_min(1e-12).cpu())
            tgt_c = tgt_flat[c0:c1].to(dev)
            t_nll[c0:c1].copy_((-lp.gather(-1, tgt_c[:, None]).squeeze(-1)).cpu())
        del W_lm, ohc_n, ohc_d, ohc_u, res_t, h_fin
        mgr.release_files(head_fs)
        mgr.close()
        torch.cuda.empty_cache()
        t_cache = {"top_idx": top_idx, "top_logp": top_logp, "tail_p": tail_p, "t_nll": t_nll}
        torch.save(t_cache, teacher_pt)
        print(f"[EvalKL] Saved BF16 teacher blind reference -> {teacher_pt} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 3. Stream Quantized GGUF Layer-by-Layer and Score Exact Blind KL & ΔPPL!
    t_q0 = time.perf_counter()
    rdr = SplitGGUFReader(gguf_path)
    print(f"[EvalKL] Evaluating {len(rdr.paths)} GGUF file(s): {rdr.paths[0].name}...", flush=True)

    # Gather ONLY unique eval token rows (30x faster than unpacking full 248K vocab!)
    uniq_toks, inv_toks = torch.unique(all_ids.reshape(-1), return_inverse=True)
    emb_uniq = rdr.read_indexed_rows("token_embd.weight", uniq_toks, dev, eng, eng_q32, torch.bfloat16).cpu()
    x0_q = emb_uniq[inv_toks].view(N_tot, T, D)
    res_q = x0_q.unsqueeze(2).expand(N_tot, T, hc, D).reshape(N_tot, T, hc * D).contiguous()
    del emb_uniq, x0_q, uniq_toks, inv_toks

    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    kdim, vdim = nk * dk, nv * dv
    conv_dim = 2 * kdim + vdim
    gdn_inv_perm = _gdn_vhead_inv_perm(nk, nv, dev)
    for il in range(cfg.num_hidden_layers):
        is_lin = cfg.is_linear(il)
        if il == cfg.ple_layer_0idx:
            ple_w = {
                "key_proj": rdr.read_tensor(f"blk.{il}.ple_key.weight", dev, eng, eng_q32, torch.bfloat16),
                "value_proj": rdr.read_tensor(f"blk.{il}.ple_value.weight", dev, eng, eng_q32, torch.bfloat16),
                "norm_key": rdr.read_tensor(f"blk.{il}.ple_norm_key.weight", dev, eng, eng_q32, torch.float32) - 1.0,
                "norm_query": rdr.read_tensor(f"blk.{il}.ple_norm_query.weight", dev, eng, eng_q32, torch.float32) - 1.0,
                "norm_conv": rdr.read_tensor(f"blk.{il}.ple_norm_conv.weight", dev, eng, eng_q32, torch.float32) - 1.0,
                "conv1d": rdr.read_tensor(f"blk.{il}.ple_conv1d.weight", dev, eng, eng_q32, torch.float32).unsqueeze(1),
            }
            for s0 in range(0, N_tot, mb):
                s1 = min(N_tot, s0 + mb)
                res_q[s0:s1].copy_(_ple_forward(res_q[s0:s1].to(dev), ple_eval_cpu[s0:s1].to(dev), ple_w, cfg).cpu())
            del ple_w

        hc_an = rdr.read_tensor(f"blk.{il}.hc_attn_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
        hc_adi = rdr.read_tensor(f"blk.{il}.hc_attn_down_inject.weight", dev, eng, eng_q32, torch.bfloat16)
        hc_ad, hc_ai = hc_adi[:cfg.hc_lowrank], hc_adi[cfg.hc_lowrank:]
        hc_au = rdr.read_tensor(f"blk.{il}.hc_attn_up.weight", dev, eng, eng_q32, torch.bfloat16)
        if is_lin:
            # GGUF stores GDN value heads in stock llama.cpp tiled order -> un-permute to HF grouped order for _gdn_forward
            qkvz = _gdn_permute_v_rows(
                rdr.read_tensor(f"blk.{il}.attn_qkv_gate.weight", dev, eng, eng_q32, torch.bfloat16),
                kdim, nv, dv, gdn_inv_perm,
            )
            ba = rdr.read_tensor(f"blk.{il}.ssm_beta_alpha.weight", dev, eng, eng_q32, torch.bfloat16)
            ssm_a = rdr.read_tensor(f"blk.{il}.ssm_a", dev, eng, eng_q32, torch.float32).index_select(0, gdn_inv_perm)
            conv_w = _gdn_permute_v_rows(
                rdr.read_tensor(f"blk.{il}.ssm_conv1d.weight", dev, eng, eng_q32, torch.float32),
                kdim, nv, dv, gdn_inv_perm,
            ).unsqueeze(1)
            out_w = rdr.read_tensor(f"blk.{il}.ssm_out.weight", dev, eng, eng_q32, torch.bfloat16)
            out_w = out_w.view(D, nv, dv).index_select(1, gdn_inv_perm).reshape(D, vdim).contiguous()
            aw = {
                "in_proj_qkv": qkvz[:conv_dim],
                "in_proj_z": qkvz[conv_dim:],
                "in_proj_b": ba[:nv].index_select(0, gdn_inv_perm),
                "in_proj_a": ba[nv:].index_select(0, gdn_inv_perm),
                "conv1d": conv_w,
                "dt_bias": rdr.read_tensor(f"blk.{il}.ssm_dt.bias", dev, eng, eng_q32, torch.float32).index_select(0, gdn_inv_perm),
                "A_log": torch.log((-ssm_a).clamp_min(1e-30)),
                "norm": rdr.read_tensor(f"blk.{il}.ssm_norm.weight", dev, eng, eng_q32, torch.float32),
                "out_proj": out_w,
            }
            del qkvz, ba, ssm_a, conv_w, out_w
        else:
            aw = {
                "q_proj": rdr.read_tensor(f"blk.{il}.attn_q.weight", dev, eng, eng_q32, torch.bfloat16),
                "k_proj": rdr.read_tensor(f"blk.{il}.attn_k.weight", dev, eng, eng_q32, torch.bfloat16),
                "v_proj": rdr.read_tensor(f"blk.{il}.attn_v.weight", dev, eng, eng_q32, torch.bfloat16),
                "o_proj": rdr.read_tensor(f"blk.{il}.attn_output.weight", dev, eng, eng_q32, torch.bfloat16),
                "q_norm": rdr.read_tensor(f"blk.{il}.attn_q_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0,
                "k_norm": rdr.read_tensor(f"blk.{il}.attn_k_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0,
            }
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r_s = res_q[s0:s1].to(dev)
            mx, ij, _ = _hc_mix(r_s, hc_an, hc_ad, hc_au, hc_ai, cfg)
            ao = _gdn_forward(mx, aw, cfg) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg)
            res_q[s0:s1].copy_(_hc_combine(r_s, ao, ij, cfg).cpu())
        del aw, hc_an, hc_adi, hc_ad, hc_au, hc_ai

        hc_fn = rdr.read_tensor(f"blk.{il}.hc_ffn_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
        hc_fdi = rdr.read_tensor(f"blk.{il}.hc_ffn_down_inject.weight", dev, eng, eng_q32, torch.bfloat16)
        hc_fd, hc_fi = hc_fdi[:cfg.hc_lowrank], hc_fdi[cfg.hc_lowrank:]
        hc_fu = rdr.read_tensor(f"blk.{il}.hc_ffn_up.weight", dev, eng, eng_q32, torch.bfloat16)
        wr = rdr.read_tensor(f"blk.{il}.ffn_gate_inp.weight", dev, eng, eng_q32, torch.float32)
        wgu = rdr.read_gate_up_bf16(
            f"blk.{il}.ffn_gate_exps.weight", f"blk.{il}.ffn_up_exps.weight",
            dev, eng, eng_q32, cfg.num_experts, cfg.moe_intermediate_size, D,
        )
        wdn = rdr.read_tensor(f"blk.{il}.ffn_down_exps.weight", dev, eng, eng_q32, torch.bfloat16)
        wsg = rdr.read_tensor(f"blk.{il}.ffn_gate_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
        wsu = rdr.read_tensor(f"blk.{il}.ffn_up_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
        wsd = rdr.read_tensor(f"blk.{il}.ffn_down_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
        wsgate = rdr.read_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", dev, eng, eng_q32, torch.float32).unsqueeze(0)
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r_s = res_q[s0:s1].to(dev)
            mx, ij, _ = _hc_mix(r_s, hc_fn, hc_fd, hc_fu, hc_fi, cfg)
            yo, _, _ = _moe_forward_batched(mx.reshape(-1, D), wr, wgu, wdn, wsg, wsu, wsd, wsgate, cfg)
            res_q[s0:s1].copy_(_hc_combine(r_s, yo.view(s1 - s0, T, D), ij, cfg).cpu())
        del hc_fn, hc_fdi, hc_fd, hc_fu, hc_fi, wr, wgu, wdn, wsg, wsu, wsd, wsgate
        torch.cuda.empty_cache()
        if (il + 1) % 12 == 0 or il == cfg.num_hidden_layers - 1:
            print(f"  [EvalKL Quant] Layer {il + 1}/{cfg.num_hidden_layers} ({time.perf_counter() - t_q0:.1f}s)", flush=True)

    ohc_n = rdr.read_tensor("output_hc_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
    ohc_d = rdr.read_tensor("output_hc_down.weight", dev, eng, eng_q32, torch.bfloat16)
    ohc_u = rdr.read_tensor("output_hc_up.weight", dev, eng, eng_q32, torch.bfloat16)
    h_qfin = torch.empty((N_tot, T, D), dtype=torch.bfloat16)
    for s0 in range(0, N_tot, mb):
        s1 = min(N_tot, s0 + mb)
        hq, _, _ = _hc_mix(res_q[s0:s1].to(dev), ohc_n, ohc_d, ohc_u, None, cfg)
        h_qfin[s0:s1].copy_(hq.cpu())
    del res_q, ohc_n, ohc_d, ohc_u

    # Unpack output.weight in chunks onto CPU/GPU to fit 16 GB GPUs cleanly
    W_lm_q = torch.empty((cfg.vocab_size, D), dtype=torch.bfloat16)
    for r0 in range(0, cfg.vocab_size, 8192):
        r1 = min(cfg.vocab_size, r0 + 8192)
        W_lm_q[r0:r1].copy_(rdr.read_rows("output.weight", r0, r1, dev, eng, eng_q32, torch.bfloat16).cpu())
    rdr.close()
    W_lm_q = W_lm_q.to(dev)

    hq_flat = h_qfin[:, :-1, :].reshape(-1, D)
    tgt_flat = all_ids[:, 1:].reshape(-1)
    M_pos = int(hq_flat.shape[0])
    top_idx = t_cache["top_idx"]
    top_logp = t_cache["top_logp"]
    tail_p = t_cache["tail_p"]
    t_nll = t_cache["t_nll"]

    kl_arr = torch.empty((M_pos,), dtype=torch.float32)
    q_nll = torch.empty((M_pos,), dtype=torch.float32)
    top1_ok = torch.empty((M_pos,), dtype=torch.float32)
    for c0 in range(0, M_pos, 256):
        c1 = min(M_pos, c0 + 256)
        lg = F.linear(hq_flat[c0:c1].to(dev), W_lm_q).float()
        lp = F.log_softmax(lg, dim=-1)
        ti = top_idx[c0:c1].long().to(dev)
        tlp = top_logp[c0:c1].to(dev)
        tp = tlp.exp()
        qlp = lp.gather(-1, ti)
        q_tail = (1.0 - qlp.exp().sum(dim=-1)).clamp_min(1e-12)
        p_tail = tail_p[c0:c1].to(dev)
        kl_c = (tp * (tlp - qlp)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())
        kl_arr[c0:c1].copy_(kl_c.clamp_min(0.0).cpu())
        tgt_c = tgt_flat[c0:c1].to(dev)
        q_nll[c0:c1].copy_((-lp.gather(-1, tgt_c[:, None]).squeeze(-1)).cpu())
        top1_ok[c0:c1].copy_((lp.argmax(dim=-1) == ti[:, 0]).float().cpu())
    del W_lm_q
    torch.cuda.empty_cache()

    pos_per_seq = T - 1
    results: dict[str, Any] = {"gguf": str(gguf_path), "domains": {}}
    kls = []
    print("\n================ BLIND KL EVALUATION ================", flush=True)
    for dname in domain_names:
        s0, s1 = dom_slices[dname]
        p0, p1 = s0 * pos_per_seq, s1 * pos_per_seq
        d_kl = float(kl_arr[p0:p1].mean().item())
        d_tppl = float(math.exp(min(20.0, float(t_nll[p0:p1].mean().item()))))
        d_qppl = float(math.exp(min(20.0, float(q_nll[p0:p1].mean().item()))))
        d_top1 = float(top1_ok[p0:p1].mean().item()) * 100.0
        results["domains"][dname] = {
            "kl": round(d_kl, 6),
            "teacher_ppl": round(d_tppl, 4),
            "quant_ppl": round(d_qppl, 4),
            "delta_ppl": round(d_qppl - d_tppl, 4),
            "top1_agree_pct": round(d_top1, 2),
        }
        kls.append(d_kl)
        print(
            f"  {dname:15s} | KL={d_kl:.5f} | PPL={d_qppl:.3f} (ref {d_tppl:.3f}, dPPL={d_qppl - d_tppl:+.3f}) | Top1={d_top1:.2f}%",
            flush=True,
        )
    mean_kl = sum(kls) / max(1, len(kls))
    results["mean_blind_kl"] = round(mean_kl, 6)
    results["eval_seconds"] = round(time.perf_counter() - t_q0, 1)
    print(f"  MEAN BLIND KL   | {mean_kl:.5f} ({results['eval_seconds']:.1f}s)", flush=True)
    print("=====================================================\n", flush=True)

    rep_path = gguf_path.with_suffix(".eval_kl.json")
    rep_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EvalKL] Wrote report -> {rep_path}", flush=True)
    return results


# ===========================================================================
# 5.8. Stage 2 End-to-End KL Recovery (Strict 3-Way Split + Exact FP16 Fold!)
# ===========================================================================
def fold_scales_into_gguf_bytes(
    raw_u8: torch.Tensor,
    dims_ggml: tuple[int, ...],
    gt: int,
    scales: torch.Tensor,
) -> torch.Tensor:
    """
    Folds continuous per-row (`shape_pt[:-1]`) OR per-superblock (`(*shape_pt[:-1], nb)`) scales
    bit-exactly into canonical GGML FP16 `d` (and `dmin` for Q2_K/Q4_K/Q5_K) bytes across ALL 16
    GGML formats — ZERO extra bytes, 100% stock llama.cpp GGUF!
    """
    if gt in (GGML_F32, GGML_F16, GGML_BF16, GGML_MXFP4):
        return raw_u8
    shape_pt = tuple(int(d) for d in reversed(dims_ggml))
    k_dim = shape_pt[-1]
    qk, bpb = GGML_SPEC[gt]
    nb = k_dim // qk
    out = raw_u8.clone().reshape(*shape_pt[:-1], nb, bpb)
    sc_cpu = scales.detach().to("cpu", dtype=torch.float32)
    if tuple(sc_cpu.shape) == shape_pt[:-1]:
        sf = sc_cpu.reshape(*shape_pt[:-1], 1)
    elif tuple(sc_cpu.shape) == (*shape_pt[:-1], nb):
        sf = sc_cpu.reshape(*shape_pt[:-1], nb)
    else:
        raise ValueError(f"fold_scales_into_gguf_bytes: scales shape {tuple(sc_cpu.shape)} incompatible with weight {shape_pt} (nb={nb})")

    def _scale_fp16_slice(off: int) -> None:
        blk = out[..., off:off + 2].contiguous().view(torch.float16).squeeze(-1).float()
        blk_new = (blk * sf).clamp(-65504.0, 65504.0).to(torch.float16)
        out[..., off:off + 2] = blk_new.unsqueeze(-1).view(torch.uint8)

    if gt == GGML_Q6_K:
        _scale_fp16_slice(208)
    elif gt == GGML_Q3_K:
        _scale_fp16_slice(108)
    elif gt == GGML_Q2_K:
        _scale_fp16_slice(80)
        _scale_fp16_slice(82)
    elif gt in (GGML_Q4_K, GGML_Q5_K):
        _scale_fp16_slice(0)
        _scale_fp16_slice(2)
    elif gt == GGML_IQ1_M:
        import sm120_gguf_formats_v5 as f5
        flat_3d = out.reshape(-1, nb, bpb)
        d_old = f5.extract_iq1m_fp16_d(flat_3d)
        sf_2d = sf.expand(*shape_pt[:-1], nb).reshape(-1, nb)
        d_new = (d_old * sf_2d).clamp(-65504.0, 65504.0).to(torch.float16).float()
        out = f5.write_iq1m_fp16_d(flat_3d, d_new).reshape(*shape_pt[:-1], nb, bpb)
    elif gt in (GGML_Q8_0, GGML_Q5_0, GGML_IQ4_NL, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S, GGML_IQ4_XS):
        _scale_fp16_slice(0)
    else:
        raise ValueError(f"Unsupported GGML type {gt} in fold_scales_into_gguf_bytes")
    return out.reshape(-1)


fold_row_scales_into_gguf_bytes = fold_scales_into_gguf_bytes


def _build_internal_dev_tokens(tok: Any, n_seqs: int = 8, seq_len: int = 512) -> torch.Tensor:
    """
    Strictly disjoint `internal_dev` split carved from FineWeb-Edu rows `idx in [32, 64)`:
      - blind_eval uses `idx in [0, 32)` (100% untouched!)
      - internal_dev uses `idx in [32, 64)` (checkpoint selection & FP16 fold-back gating ONLY!)
      - train uses `idx >= 64` (Stage 1 calib & Stage 2 gradients ONLY!)
    """
    from datasets import load_dataset
    ids: list[int] = []
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx < 32:
            continue
        if idx >= 64:
            break
        txt = str(row.get("text", "")).strip()
        if len(txt) < 200:
            continue
        ids.extend(tok.encode(txt, add_special_tokens=False))
        ids.append(248044)
        if len(ids) >= n_seqs * seq_len:
            break
    if len(ids) < n_seqs * seq_len:
        raise RuntimeError(f"Insufficient internal_dev tokens ({len(ids)} < {n_seqs * seq_len})")
    return torch.tensor(ids[:n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len).contiguous()


@torch.no_grad()
def _compute_stage2_teacher_cache(
    repo_id: str,
    cfg: Agnes31Config,
    wm: dict[str, str],
    train_ids: torch.Tensor,
    dev_ids: torch.Tensor,
    ple_train: torch.Tensor,
    ple_dev: torch.Tensor,
    cache_root: Path,
    local_model_dir: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Computes BF16 teacher top-64 + V11 16-bucket tail16 targets for Stage 2 train & internal_dev ONCE."""
    N_tr_want = int(train_ids.shape[0])
    N_dv_want = int(dev_ids.shape[0])
    T_want = int(train_ids.shape[1]) - 1
    tr_pt = cache_root / "stage2_teacher_train.pt"
    dv_pt = cache_root / "stage2_teacher_dev.pt"
    if tr_pt.exists() and dv_pt.exists():
        tr_c = torch.load(tr_pt, map_location="cpu", weights_only=True)
        dv_c = torch.load(dv_pt, map_location="cpu", weights_only=True)
        if (
            "tail16" in tr_c and "tail16" in dv_c
            and int(tr_c["top_idx"].shape[0]) == N_tr_want
            and int(tr_c["top_idx"].shape[1]) == T_want
            and int(dv_c["top_idx"].shape[0]) == N_dv_want
        ):
            print("[Stage 2] Loaded cached BF16 teacher train + internal_dev targets (with V11 tail16).", flush=True)
            return tr_c, dv_c
        print("[Stage 2] Recomputing teacher cache to include V11 16-bucket tail16 / updated n_calib...", flush=True)

    dev = torch.device("cuda:0")
    t0 = time.perf_counter()
    all_ids = torch.cat([train_ids, dev_ids], dim=0)
    all_ple = torch.cat([ple_train, ple_dev], dim=0)
    N_tr = int(train_ids.shape[0])
    N_tot, T = all_ids.shape
    D, hc = cfg.hidden_size, cfg.hc_count
    mb = min(4, N_tot)
    cos_rope, sin_rope = _yarn_rope_cos_sin(T, cfg, dev)

    print(f"[Stage 2] Computing BF16 teacher targets ({N_tr} train + {N_tot - N_tr} internal_dev seqs x {T} tok, cached for all tiers)...", flush=True)
    mgr = ShardStreamManager(repo_id, wm, cache_root / "_s2_teacher_tmp", keep_shards=False, local_model_dir=local_model_dir)
    def _lkeys(il: int) -> list[str]:
        pr = f"model.language_model.layers.{il}."
        return [k for k in wm if k.startswith(pr) and "ngram_embedding.shard_" not in k]
    lfiles = [set(wm[k] for k in _lkeys(il)) for il in range(cfg.num_hidden_layers)]
    emb_f = wm["model.language_model.embed_tokens.weight"]
    head_fs = {
        wm["lm_head.weight"],
        wm["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        wm["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        wm["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
    }
    last_u: dict[str, int] = {emb_f: -1}
    for il, fs in enumerate(lfiles):
        for fn in fs:
            last_u[fn] = il
    for fn in head_fs:
        last_u[fn] = cfg.num_hidden_layers

    mgr.prefetch_files({emb_f} | lfiles[0])
    W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
    x0 = F.embedding(all_ids, W_emb)
    res_t = x0.unsqueeze(2).expand(N_tot, T, hc, D).reshape(N_tot, T, hc * D).contiguous()
    del W_emb, x0
    if last_u.get(emb_f, 999) <= -1:
        mgr.release_files({emb_f})

    for il in range(cfg.num_hidden_layers):
        mgr.prefetch_files(lfiles[il + 1] if il + 1 < cfg.num_hidden_layers else head_fs)
        pr = f"model.language_model.layers.{il}."
        is_lin = cfg.is_linear(il)
        if il == cfg.ple_layer_0idx:
            ple_w = {
                "key_proj": mgr.get_tensor(pr + "ple.key_proj.weight", dev, torch.bfloat16),
                "value_proj": mgr.get_tensor(pr + "ple.value_proj.weight", dev, torch.bfloat16),
                "norm_key": mgr.get_tensor(pr + "ple.norm_key.weight", dev, torch.float32),
                "norm_query": mgr.get_tensor(pr + "ple.norm_query.weight", dev, torch.float32),
                "norm_conv": mgr.get_tensor(pr + "ple.norm_conv.weight", dev, torch.float32),
                "conv1d": mgr.get_tensor(pr + "ple.conv1d.weight", dev, torch.float16),
            }
            for s0 in range(0, N_tot, mb):
                s1 = min(N_tot, s0 + mb)
                res_t[s0:s1].copy_(_ple_forward(res_t[s0:s1].to(dev), all_ple[s0:s1].to(dev), ple_w, cfg).cpu())
            del ple_w
        hc_an = mgr.get_tensor(pr + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_ad = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_au = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_ai = mgr.get_tensor(pr + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        if is_lin:
            aw = {
                "in_proj_qkv": mgr.get_tensor(pr + "linear_attn.in_proj_qkv.weight", dev, torch.bfloat16),
                "in_proj_z": mgr.get_tensor(pr + "linear_attn.in_proj_z.weight", dev, torch.bfloat16),
                "in_proj_a": mgr.get_tensor(pr + "linear_attn.in_proj_a.weight", dev, torch.bfloat16),
                "in_proj_b": mgr.get_tensor(pr + "linear_attn.in_proj_b.weight", dev, torch.bfloat16),
                "conv1d": mgr.get_tensor(pr + "linear_attn.conv1d.weight", dev, torch.float32),
                "dt_bias": mgr.get_tensor(pr + "linear_attn.dt_bias", dev, torch.float32),
                "A_log": mgr.get_tensor(pr + "linear_attn.A_log", dev, torch.float32),
                "norm": mgr.get_tensor(pr + "linear_attn.norm.weight", dev, torch.float32),
                "out_proj": mgr.get_tensor(pr + "linear_attn.out_proj.weight", dev, torch.bfloat16),
            }
        else:
            aw = {
                "q_proj": mgr.get_tensor(pr + "self_attn.q_proj.weight", dev, torch.bfloat16),
                "k_proj": mgr.get_tensor(pr + "self_attn.k_proj.weight", dev, torch.bfloat16),
                "v_proj": mgr.get_tensor(pr + "self_attn.v_proj.weight", dev, torch.bfloat16),
                "o_proj": mgr.get_tensor(pr + "self_attn.o_proj.weight", dev, torch.bfloat16),
                "q_norm": mgr.get_tensor(pr + "self_attn.q_norm.weight", dev, torch.float32),
                "k_norm": mgr.get_tensor(pr + "self_attn.k_norm.weight", dev, torch.float32),
            }
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r_s = res_t[s0:s1].to(dev)
            mx, ij, _ = _hc_mix(r_s, hc_an, hc_ad, hc_au, hc_ai, cfg)
            ao = _gdn_forward(mx, aw, cfg) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg)
            res_t[s0:s1].copy_(_hc_combine(r_s, ao, ij, cfg).cpu())
        del aw, hc_an, hc_ad, hc_au, hc_ai

        hc_fn = mgr.get_tensor(pr + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_fd = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_fu = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_fi = mgr.get_tensor(pr + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        wr = mgr.get_tensor(pr + "mlp.gate.weight", dev, torch.float32)
        wgu = mgr.get_tensor(pr + "mlp.experts.gate_up_proj", dev, torch.bfloat16)
        wdn = mgr.get_tensor(pr + "mlp.experts.down_proj", dev, torch.bfloat16)
        wsg = mgr.get_tensor(pr + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
        wsu = mgr.get_tensor(pr + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
        wsd = mgr.get_tensor(pr + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
        wsgate = mgr.get_tensor(pr + "mlp.shared_expert_gate.weight", dev, torch.float32)
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r_s = res_t[s0:s1].to(dev)
            mx, ij, _ = _hc_mix(r_s, hc_fn, hc_fd, hc_fu, hc_fi, cfg)
            yo, _, _ = _moe_forward_batched(mx.reshape(-1, D), wr, wgu, wdn, wsg, wsu, wsd, wsgate, cfg)
            res_t[s0:s1].copy_(_hc_combine(r_s, yo.view(s1 - s0, T, D), ij, cfg).cpu())
        del hc_fn, hc_fd, hc_fu, hc_fi, wr, wgu, wdn, wsg, wsu, wsd, wsgate
        torch.cuda.empty_cache()
        mgr.release_files({fn for fn in lfiles[il] if last_u.get(fn, 999) <= il})
        if (il + 1) % 8 == 0 or il == cfg.num_hidden_layers - 1:
            print(f"  [Stage 2 Teacher] Layer {il + 1}/{cfg.num_hidden_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    ohc_n = mgr.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
    ohc_d = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
    ohc_u = mgr.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
    W_lm = mgr.get_tensor("lm_head.weight", dev, torch.bfloat16)
    h_fin = torch.empty((N_tot, T, D), dtype=torch.bfloat16)
    for s0 in range(0, N_tot, mb):
        s1 = min(N_tot, s0 + mb)
        hf, _, _ = _hc_mix(res_t[s0:s1].to(dev), ohc_n, ohc_d, ohc_u, None, cfg)
        h_fin[s0:s1].copy_(hf.cpu())

    # Pack top-64 + V11 16-bucket conditional tail16 exact teacher distribution per sequence [N, T-1, ...]
    Tm1 = T - 1
    K_top = 64
    top_idx = torch.empty((N_tot, Tm1, K_top), dtype=torch.int32)
    top_logp = torch.empty((N_tot, Tm1, K_top), dtype=torch.float32)
    tail_p = torch.empty((N_tot, Tm1), dtype=torch.float32)
    has_t16 = (cfg.vocab_size % 16 == 0)
    tail16 = torch.empty((N_tot, Tm1, 16), dtype=torch.float16) if has_t16 else None
    for s0 in range(N_tot):
        hs = h_fin[s0, :-1, :].to(dev)  # [Tm1, D]
        for c0 in range(0, Tm1, 256):
            c1 = min(Tm1, c0 + 256)
            lg = F.linear(hs[c0:c1], W_lm).float()
            lp = F.log_softmax(lg, dim=-1)
            tv, ti = torch.topk(lp, K_top, dim=-1)
            top_idx[s0, c0:c1].copy_(ti.to(torch.int32).cpu())
            top_logp[s0, c0:c1].copy_(tv.cpu())
            tail_p[s0, c0:c1].copy_((1.0 - tv.exp().sum(dim=-1)).clamp_min(1e-12).cpu())
            if has_t16 and tail16 is not None:
                t16_c = v11.compute_tail16(lp, ti)
                if t16_c is not None:
                    tail16[s0, c0:c1].copy_(t16_c.to(torch.float16).cpu())
    del W_lm, ohc_n, ohc_d, ohc_u, res_t, h_fin
    mgr.release_files(head_fs)
    mgr.close()
    torch.cuda.empty_cache()

    tr_d: dict[str, torch.Tensor] = {
        "top_idx": top_idx[:N_tr].contiguous(),
        "top_logp": top_logp[:N_tr].contiguous(),
        "tail_p": tail_p[:N_tr].contiguous(),
    }
    dv_d: dict[str, torch.Tensor] = {
        "top_idx": top_idx[N_tr:].contiguous(),
        "top_logp": top_logp[N_tr:].contiguous(),
        "tail_p": tail_p[N_tr:].contiguous(),
    }
    if tail16 is not None:
        tr_d["tail16"] = tail16[:N_tr].contiguous()
        dv_d["tail16"] = tail16[N_tr:].contiguous()
    torch.save(tr_d, tr_pt)
    torch.save(dv_d, dv_pt)
    print(f"[Stage 2] Saved BF16 teacher targets with V11 tail16 ({time.perf_counter() - t0:.1f}s)", flush=True)
    return tr_d, dv_d


def stage2_kl_recovery(
    repo_id: str,
    gguf_path: Path,
    cache_root: Path,
    steps: int = 24,
    mb: int = 8,
    grad_accum: int = 1,
    lr_scale: float = 4.0e-4,
    lr_norm: float = 2.5e-4,
    local_model_dir: Path | None = None,
    ple_bf16_gguf: Path | None = None,
    n_calib: int = 128,
    seq_len: int = 512,
    granularity: str = "auto",
) -> dict[str, float]:
    """
    FiskQ V22.6 Stage 2 End-to-End KL Recovery (Blackwell Per-Superblock Canonical `d` Scale + Norm RCO):
      - Strict 3-way split: gradients on `train` (idx>=64), checkpoint & fold-back gating on
        `internal_dev` (idx in [32,64)), ZERO access to blind eval splits!
      - V11 16-bucket conditional Tail16 Fused Blackwell NVRTC KL loss (`v11.partitioned_kl_loss`).
      - Blackwell `sm_120` Per-Superblock Canonical FP16 `d` Scale Recovery via native
        `torch._grouped_mm(dY.T, X)` + NVRTC `scale_grad_bf16_k` (`W_base = W_scaled / s_d`, 0 extra VRAM!)
        and exact STE FP16 CUDA unpack (0.00% FP16 fold-back drop!).
      - Strict monotonic FP16 fold-back gate: folds scales bit-exactly into stock GGUF bytes and
        re-scores `internal_dev` KL AFTER FP16 rounding — commits ONLY if folded dev KL improves!
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    t_s2 = time.perf_counter()
    dev = torch.device("cuda:0")
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)

    cache_root.mkdir(parents=True, exist_ok=True)
    if local_model_dir is not None and (local_model_dir / "config.json").exists():
        cfg_path = str(local_model_dir / "config.json")
        idx_path = str(local_model_dir / "model.safetensors.index.json")
        tok_src = str(local_model_dir)
    else:
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache_root / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(cache_root / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    tok, _ = _load_tokenizer_metadata(tok_src, cache_root / "meta")

    # 1. Load strictly disjoint train (idx>=64) & internal_dev (idx in [32,64)) tokens + PLE
    cal_pt_sized = cache_root / f"calib_tokens_{n_calib}x{seq_len}.pt"
    cal_pt_legacy = cache_root / "calib_tokens.pt"
    if cal_pt_sized.exists():
        train_ids = torch.load(cal_pt_sized, map_location="cpu", weights_only=True)
    elif cal_pt_legacy.exists():
        train_ids = torch.load(cal_pt_legacy, map_location="cpu", weights_only=True)
    else:
        train_ids = build_stage1_calib_tokens(tok, n_seqs=n_calib, seq_len=seq_len)
        torch.save(train_ids, cal_pt_sized)
    N_tr, T = train_ids.shape

    dev_pt = cache_root / "stage2_dev_tokens.pt"
    if dev_pt.exists():
        dev_ids = torch.load(dev_pt, map_location="cpu", weights_only=True)
    else:
        dev_ids = _build_internal_dev_tokens(tok, n_seqs=8, seq_len=T)
        torch.save(dev_ids, dev_pt)
    N_dv = int(dev_ids.shape[0])

    ple_tr, ple_meta = stream_gather_ple_calib(
        repo_id, wm, train_ids, cfg, cache_root, keep_shards=False, local_model_dir=local_model_dir,
    )
    ple_dv_pt = cache_root / "stage2_dev_ple.pt"
    if ple_dv_pt.exists():
        ple_dv = torch.load(ple_dv_pt, map_location="cpu", weights_only=False)["ple_emb"]
    else:
        if ple_bf16_gguf is not None and ple_bf16_gguf.exists():
            ple_dv = _gather_ple_for_ids_from_local_gguf(ple_bf16_gguf, dev_ids, ple_meta, cfg)
        else:
            ple_dv, _ = stream_gather_ple_calib(
                repo_id, wm, dev_ids, cfg, cache_root / "_s2_dev_ple_tmp", keep_shards=False, local_model_dir=local_model_dir,
            )
        torch.save({"ple_emb": ple_dv}, ple_dv_pt)

    tr_teach, dv_teach = _compute_stage2_teacher_cache(
        repo_id, cfg, wm, train_ids, dev_ids, ple_tr, ple_dv, cache_root, local_model_dir=local_model_dir,
    )

    # 2. Open GGUF, pick optimal scale granularity (superblock vs hybrid vs row), & preload raw GGUF into RAM+VRAM!
    def _avail_ram_gib() -> float:
        try:
            if os.name == "nt":
                import ctypes
                class _MEMSTAT(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                ms = _MEMSTAT(dwLength=ctypes.sizeof(_MEMSTAT))
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
                return float(ms.ullAvailPhys) / (1024 ** 3)
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024 ** 2)
        except Exception:
            pass
        return 32.0

    rdr = SplitGGUFReader(gguf_path)
    tot_gguf_gb = sum(p.stat().st_size for p in rdr.paths) / (1024 ** 3)
    avail_ram_gb = _avail_ram_gib()
    free_vram_gb = float(torch.cuda.mem_get_info(dev)[0]) / (1024 ** 3)

    # Decide per-tensor granularity (`full_sb`, `hybrid_sb`, or `row`) to maximize precision without RAM thrashing!
    skip_scale_names = {"token_embd.weight"}
    full_sb_cnt = 0
    hyb_sb_cnt = 0
    for name, (_, _, dims_ggml, gt, _) in rdr.tensors.items():
        if name in skip_scale_names or gt in (GGML_F32, GGML_F16, GGML_BF16, GGML_MXFP4):
            continue
        shape_pt = tuple(int(d) for d in reversed(dims_ggml))
        qk_t = GGML_SPEC[gt][0]
        nb_t = shape_pt[-1] // qk_t
        rows_t = int(math.prod(shape_pt[:-1]))
        full_sb_cnt += rows_t * nb_t
        is_3d_qk32 = (len(shape_pt) == 3 and qk_t == 32)
        hyb_sb_cnt += rows_t if is_3d_qk32 else (rows_t * nb_t)
    full_sb_ram_gb = (full_sb_cnt * 20) / (1024 ** 3)  # p + m + v + best + ema (5 x fp32)
    hyb_sb_ram_gb = (hyb_sb_cnt * 20) / (1024 ** 3)

    if granularity == "row":
        sb_mode = "row"
        opt_ram_gb = 2.0
    elif granularity == "hybrid":
        sb_mode = "hybrid_sb"
        opt_ram_gb = hyb_sb_ram_gb
    elif granularity == "superblock":
        sb_mode = "full_sb"
        opt_ram_gb = full_sb_ram_gb
    else:
        # Default "auto": prefer `hybrid_sb` (per-superblock on ALL QK=256 MoE gate/up + Q6_K head + dense,
        # per-row on 3D QK=32 down_exps) — avoids 400M-param QK=32 overfitting AND leaves max RAM for GGUF!
        if hyb_sb_ram_gb <= max(14.0, avail_ram_gb * 0.35):
            sb_mode = "hybrid_sb"
            opt_ram_gb = hyb_sb_ram_gb
        else:
            sb_mode = "row"
            opt_ram_gb = 2.0

    # Reserve RAM for optimizer states + 10 GiB OS/staging headroom, and 12.5 GiB VRAM headroom for 1-layer bwd
    ram_budget_b = int(max(0.0, avail_ram_gb - opt_ram_gb - 10.0) * (1024 ** 3))
    vram_budget_b = int(max(0.0, free_vram_gb - 12.5) * (1024 ** 3))

    raw_mem: dict[str, torch.Tensor] = {}
    raw_vram: dict[str, torch.Tensor] = {}
    ram_used_b = 0
    vram_used_b = 0
    ssd_left_b = 0
    skip_preload = {"token_embd.weight"}
    # Always preload output.weight raw bytes first (~190-675 MB) for instant 3ms GPU STE unpack!
    if "output.weight" in rdr.tensors:
        si, abs_off, _, _, nb = rdr.tensors["output.weight"]
        fp = rdr.fps[si]
        fp.seek(abs_off)
        raw_mem["output.weight"] = torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy())
        ram_used_b += nb
    for name, (si, abs_off, dims_ggml, gt, nb) in rdr.tensors.items():
        if name in skip_preload or name in raw_mem:
            continue
        if ram_used_b + nb <= ram_budget_b:
            fp = rdr.fps[si]
            fp.seek(abs_off)
            raw_mem[name] = torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy())
            ram_used_b += nb
        elif vram_used_b + nb <= vram_budget_b:
            fp = rdr.fps[si]
            fp.seek(abs_off)
            raw_vram[name] = torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy()).to(dev)
            vram_used_b += nb
        else:
            ssd_left_b += nb
    print(
        f"[Stage 2] Hybrid GGUF cache ({tot_gguf_gb:.2f} GiB) | mode={sb_mode} (opt~{opt_ram_gb:.1f} GiB): "
        f"RAM={ram_used_b/(1024**3):.2f} GiB | VRAM={vram_used_b/(1024**3):.2f} GiB | SSD={ssd_left_b/(1024**3):.2f} GiB "
        f"(avail RAM={avail_ram_gb:.1f} GiB, free VRAM={free_vram_gb:.1f} GiB)",
        flush=True,
    )

    import threading
    _fp_lock = threading.Lock()
    _pref_fps = [open(p, "rb") for p in rdr.paths]

    def _get_raw(name: str, fps_override: list[Any] | None = None) -> torch.Tensor:
        if name in raw_mem:
            return raw_mem[name]
        if name in raw_vram:
            return raw_vram[name]
        si, abs_off, _, _, nb = rdr.tensors[name]
        if fps_override is not None:
            fp = fps_override[si]
            fp.seek(abs_off)
            return torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy())
        with _fp_lock:
            fp = rdr.fps[si]
            fp.seek(abs_off)
            return torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy())

    # Double-buffered async pinned H2D prefetcher for the 3 large expert tensors per layer (~1.36 GB/layer)!
    # Overlaps PCIe Gen4/5 DMA of Layer il+1 (or il-1 in backward) 100% with GPU compute of Layer il!
    _pref_pool = ThreadPoolExecutor(max_workers=1)
    _h2d_stream = torch.cuda.Stream(device=dev)
    _exp_max_b = max(
        (rdr.tensors[f"blk.{il}.{sfx}"][4]
         for il in range(cfg.num_hidden_layers)
         for sfx in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
         if f"blk.{il}.{sfx}" in rdr.tensors),
        default=0,
    )
    _use_async_pref = (_exp_max_b > 0 and free_vram_gb >= 11.0 and avail_ram_gb >= 20.0)
    _pin_slots = None
    if _use_async_pref:
        try:
            _pin_slots = [
                [torch.empty((_exp_max_b,), dtype=torch.uint8, pin_memory=True) for _ in range(3)]
                for _ in range(2)
            ]
        except RuntimeError:
            _use_async_pref = False
            _pin_slots = None
    _pref_state: dict[str, Any] = {"il": -1, "slot": 0, "fut": None, "slot_ev": [None, None]}

    def _start_prefetch_layer(il: int) -> None:
        if not _use_async_pref or il < 0 or il >= cfg.num_hidden_layers:
            return
        if _pref_state["il"] == il and _pref_state["fut"] is not None:
            return
        slot = _pref_state["slot"] ^ 1
        names = (
            f"blk.{il}.ffn_gate_exps.weight",
            f"blk.{il}.ffn_up_exps.weight",
            f"blk.{il}.ffn_down_exps.weight",
        )
        if _pref_state["fut"] is not None:
            _, prev_ev = _pref_state["fut"].result()
            prev_ev.synchronize()
            _pref_state["fut"] = None
        prev_slot_ev = _pref_state["slot_ev"][slot]
        def _stage_and_dma():
            if prev_slot_ev is not None:
                prev_slot_ev.synchronize()
            out_gpu: dict[str, torch.Tensor] = {}
            with torch.cuda.stream(_h2d_stream):
                for idx_s, nm in enumerate(names):
                    raw_t = _get_raw(nm, fps_override=_pref_fps)
                    if raw_t.is_cuda:
                        out_gpu[nm] = raw_t
                    else:
                        nb = int(raw_t.numel())
                        pbuf = _pin_slots[slot][idx_s][:nb]
                        pbuf.copy_(raw_t)
                        out_gpu[nm] = pbuf.to(dev, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(_h2d_stream)
            _pref_state["slot_ev"][slot] = ev
            return out_gpu, ev
        _pref_state["il"] = il
        _pref_state["slot"] = slot
        _pref_state["fut"] = _pref_pool.submit(_stage_and_dma)

    def _take_prefetched_layer(il: int) -> dict[str, torch.Tensor]:
        if _pref_state["il"] == il and _pref_state["fut"] is not None:
            out_gpu, ev = _pref_state["fut"].result()
            _pref_state["fut"] = None
            _pref_state["il"] = -1
            torch.cuda.current_stream(dev).wait_event(ev)
            return out_gpu
        return {}

    @torch.no_grad()
    def _unpack_from_raw(
        name: str,
        raw_t: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        s_d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, _, dims_ggml, gt, _ = rdr.tensors[name]
        shape_pt = tuple(int(d) for d in reversed(dims_ggml))
        if gt == GGML_F32:
            return raw_t.view(torch.float32).reshape(shape_pt).to(dev, dtype=dtype, non_blocking=True)
        if gt == GGML_F16:
            return raw_t.view(torch.float16).reshape(shape_pt).to(dev, dtype=dtype, non_blocking=True)
        if gt == GGML_BF16:
            return raw_t.view(torch.bfloat16).reshape(shape_pt).to(dev, dtype=dtype, non_blocking=True)
        fmt = GGML_TO_FMT[gt]
        qk, bpb = GGML_SPEC[gt]
        sb_s = s_d.detach() if (s_d is not None and s_d.ndim == len(shape_pt)) else None
        if qk == 32:
            out = eng_q32.unpack_bf16(
                fmt, raw_t if raw_t.is_cuda else raw_t.to(dev, non_blocking=True), shape_pt, s_d=sb_s,
            )
            return out.to(dtype=dtype) if dtype != torch.bfloat16 else out
        n_rows = int(math.prod(shape_pt[:-1])) if len(shape_pt) > 1 else 1
        k_dim = shape_pt[-1]
        raw_2d = raw_t.view(n_rows, k_dim // 256, bpb)
        if dtype == torch.bfloat16 and hasattr(eng, "unpack_scaled_bf16_cuda"):
            sd_2d = sb_s.reshape(n_rows, k_dim // 256) if sb_s is not None else None
            sdm_2d = sd_2d if (sd_2d is not None and gt in (GGML_Q2_K, GGML_Q4_K, GGML_Q5_K)) else None
            out_bf, _, _ = eng.unpack_scaled_bf16_cuda(
                fmt, raw_2d if raw_2d.is_cuda else raw_2d.to(dev, non_blocking=True),
                s_d=sd_2d, s_dm=sdm_2d, want_hf=True,
            )
            return out_bf.reshape(shape_pt)
        if n_rows <= 32768:
            return eng.unpack(fmt, raw_2d if raw_2d.is_cuda else raw_2d.to(dev)).to(dtype=dtype).reshape(shape_pt)
        out = torch.empty((n_rows, k_dim), device=dev, dtype=dtype)
        for r0 in range(0, n_rows, 32768):
            r1 = min(n_rows, r0 + 32768)
            sl = raw_2d[r0:r1]
            out[r0:r1].copy_(eng.unpack(fmt, sl if sl.is_cuda else sl.to(dev)).to(dtype=dtype))
        return out.reshape(shape_pt)

    @torch.no_grad()
    def _unpack_gate_up_bf16(
        il: int,
        pref: dict[str, torch.Tensor],
        s_ge: torch.Tensor | None = None,
        s_ue: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g_name = f"blk.{il}.ffn_gate_exps.weight"
        u_name = f"blk.{il}.ffn_up_exps.weight"
        _, _, _, gt_g, _ = rdr.tensors[g_name]
        _, _, _, gt_u, _ = rdr.tensors[u_name]
        qk_g, bpb_g = GGML_SPEC[gt_g]
        qk_u, bpb_u = GGML_SPEC[gt_u]
        E_c, inter_c = cfg.num_experts, cfg.moe_intermediate_size
        raw_g = pref.pop(g_name, None)
        if raw_g is None:
            raw_g = _get_raw(g_name)
        raw_u = pref.pop(u_name, None)
        if raw_u is None:
            raw_u = _get_raw(u_name)
        if qk_g == 256 and qk_u == 256 and hasattr(eng, "unpack_scaled_bf16_cuda"):
            wgu = torch.empty((E_c, 2 * inter_c, D), device=dev, dtype=torch.bfloat16)
            wgu_2d = wgu.view(E_c * 2 * inter_c, D)
            rg_gpu = raw_g.view(E_c * inter_c, D // 256, bpb_g)
            if not rg_gpu.is_cuda:
                rg_gpu = rg_gpu.to(dev, non_blocking=True)
            sg_2d = s_ge.detach().reshape(E_c * inter_c, D // 256) if (s_ge is not None and s_ge.ndim == 3) else None
            sg_dm = sg_2d if (sg_2d is not None and gt_g in (GGML_Q2_K, GGML_Q4_K, GGML_Q5_K)) else None
            eng.unpack_scaled_bf16_cuda(
                GGML_TO_FMT[gt_g], rg_gpu, s_d=sg_2d, s_dm=sg_dm,
                perm_mode=4, qk_rows=inter_c, want_hf=True, out_hf_buf=wgu_2d,
            )
            del rg_gpu, raw_g
            ru_gpu = raw_u.view(E_c * inter_c, D // 256, bpb_u)
            if not ru_gpu.is_cuda:
                ru_gpu = ru_gpu.to(dev, non_blocking=True)
            su_2d = s_ue.detach().reshape(E_c * inter_c, D // 256) if (s_ue is not None and s_ue.ndim == 3) else None
            su_dm = su_2d if (su_2d is not None and gt_u in (GGML_Q2_K, GGML_Q4_K, GGML_Q5_K)) else None
            eng.unpack_scaled_bf16_cuda(
                GGML_TO_FMT[gt_u], ru_gpu, s_d=su_2d, s_dm=su_dm,
                perm_mode=5, qk_rows=inter_c, want_hf=True, out_hf_buf=wgu_2d,
            )
            del ru_gpu, raw_u
            return wgu
        wg_e = _unpack_from_raw(g_name, raw_g, s_d=s_ge)
        wu_e = _unpack_from_raw(u_name, raw_u, s_d=s_ue)
        return torch.cat([wg_e, wu_e], dim=1).contiguous()

    # Pre-embed ONLY unique train + dev token IDs (30x faster than unpacking full 248K vocab!)
    D, hc = cfg.hidden_size, cfg.hc_count
    both_ids = torch.cat([train_ids.reshape(-1), dev_ids.reshape(-1)], dim=0)
    u_tok, inv_both = torch.unique(both_ids, return_inverse=True)
    emb_u = rdr.read_indexed_rows("token_embd.weight", u_tok, dev, eng, eng_q32, torch.bfloat16).cpu()
    n_tr_flat = int(train_ids.numel())
    x0_tr = emb_u[inv_both[:n_tr_flat]].view(N_tr, T, D).unsqueeze(2).expand(N_tr, T, hc, D).reshape(N_tr, T, hc * D).contiguous()
    x0_dv = emb_u[inv_both[n_tr_flat:]].view(N_dv, T, D).unsqueeze(2).expand(N_dv, T, hc, D).reshape(N_dv, T, hc * D).contiguous()
    del both_ids, u_tok, inv_both, emb_u

    # 3. Initialize canonical trainable scales (per-superblock or per-row) & F32 norm/bias parameters on CPU
    #    Every single parameter folds 1-to-1 into existing GGUF bytes (0 extra bytes!)
    #    Uses V11 Global-RMS-Floored Anchored Masked AdamW (prevents noise-row explosion across 48-56 layers!)
    scale_params: dict[str, nn.Parameter] = {}
    norm_params: dict[str, nn.Parameter] = {}
    norm_init: dict[str, torch.Tensor] = {}
    m_state: dict[str, torch.Tensor] = {}
    v_state: dict[str, torch.Tensor] = {}
    norm_suffixes = (
        "hc_attn_norm.weight", "hc_ffn_norm.weight", "output_hc_norm.weight",
        "ssm_norm.weight", "ssm_dt.bias", "attn_q_norm.weight", "attn_k_norm.weight",
        "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight",
        "ffn_gate_inp_shexp.weight",
    )
    for name, (_, _, dims_ggml, gt, _) in rdr.tensors.items():
        if name.endswith(norm_suffixes) and gt == GGML_F32:
            raw_t = _get_raw(name)
            if raw_t.is_cuda:
                raw_t = raw_t.cpu()
            shape_pt = tuple(int(d) for d in reversed(dims_ggml))
            t_f32 = raw_t.view(torch.float32).reshape(shape_pt).clone()
            norm_params[name] = nn.Parameter(t_f32)
            norm_init[name] = t_f32.clone()
            m_state[f"n:{name}"] = torch.zeros_like(t_f32)
            v_state[f"n:{name}"] = torch.zeros_like(t_f32)
        elif name not in skip_scale_names and gt not in (GGML_F32, GGML_F16, GGML_BF16, GGML_MXFP4, GGML_Q8_0):
            # Freeze lossless Q8_0 tensors (matches Gold Qwen4 Stage 2: tune ONLY genuinely compressed <Q8_0 tensors!)
            shape_pt = tuple(int(d) for d in reversed(dims_ggml))
            qk_t = GGML_SPEC[gt][0]
            nb_t = shape_pt[-1] // qk_t
            use_sb = (sb_mode == "full_sb") or (sb_mode == "hybrid_sb" and not (len(shape_pt) == 3 and qk_t == 32))
            sc_shape = (*shape_pt[:-1], nb_t) if use_sb else shape_pt[:-1]
            p_sc = torch.ones(sc_shape, dtype=torch.float32)
            scale_params[name] = nn.Parameter(p_sc)
            m_state[f"s:{name}"] = torch.zeros_like(p_sc)
            v_state[f"s:{name}"] = torch.zeros_like(p_sc)

    n_sc = sum(p.numel() for p in scale_params.values())
    n_nm = sum(p.numel() for p in norm_params.values())
    # Auto-scale LR smoothly for deeper models (56L Pro has 705 stacked scale tensors vs 48L Flash!)
    depth_mul = 1.0 if cfg.num_hidden_layers <= 48 else 0.30
    eff_lr_scale = lr_scale * depth_mul
    eff_lr_norm = lr_norm * depth_mul
    print(
        f"[Stage 2] Canonical trainable params: {len(scale_params)} scale tensors ({n_sc/1e6:.2f}M) + "
        f"{len(norm_params)} norms ({n_nm/1e6:.2f}M) | lr_scale={eff_lr_scale:.1e} lr_norm={eff_lr_norm:.1e}",
        flush=True,
    )

    @torch.no_grad()
    def _anchored_rms_adamw_step(
        p: nn.Parameter,
        m_buf: torch.Tensor,
        v_buf: torch.Tensor,
        step_i: int,
        lr: float,
        anchor: torch.Tensor | float,
        anchor_wd: float = 0.02,
        rms_eps_ratio: float = 0.25,
        clamp_range: tuple[float, float] | None = None,
        masked_nonzero: bool = False,
    ) -> None:
        g = p.grad
        if g is None:
            return
        g_rms = float(g.square().mean().sqrt().item())
        if g_rms <= 1e-12:
            p.grad = None
            return
        b1, b2 = 0.9, 0.98
        bc1 = 1.0 - (b1 ** step_i)
        bc2 = 1.0 - (b2 ** step_i)
        eps_floor = max(1e-8, rms_eps_ratio * g_rms)
        if masked_nonzero and g.ndim >= 2:
            # Fast expert-slice Masked AdamW (3.2x faster & zero giant bool-index temp copies on 400M+ superblock scales!)
            red_dims = tuple(range(1, g.ndim))
            act_e = g.abs().amax(dim=red_dims) > 0.0
            if not bool(act_e.any().item()):
                p.grad = None
                return
            if bool(act_e.all().item()):
                m_buf.mul_(b1).add_(g, alpha=1.0 - b1)
                v_buf.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                mh = m_buf / bc1
                vh = (v_buf / bc2).sqrt_().clamp_min_(eps_floor)
                p.data.addcdiv_(mh, vh, value=-lr)
                if anchor_wd > 0.0:
                    p.data.add_(p.data - anchor, alpha=-lr * anchor_wd)
            else:
                idx = act_e.nonzero().flatten()
                gs = g.index_select(0, idx)
                ms = m_buf.index_select(0, idx).mul_(b1).add_(gs, alpha=1.0 - b1)
                vs = v_buf.index_select(0, idx).mul_(b2).addcmul_(gs, gs, value=1.0 - b2)
                ps = p.data.index_select(0, idx)
                mh = ms / bc1
                vh = (vs / bc2).sqrt_().clamp_min_(eps_floor)
                ps.addcdiv_(mh, vh, value=-lr)
                if anchor_wd > 0.0:
                    anc_s = anchor if isinstance(anchor, float) else anchor.index_select(0, idx)
                    ps.add_(ps - anc_s, alpha=-lr * anchor_wd)
                m_buf.index_copy_(0, idx, ms)
                v_buf.index_copy_(0, idx, vs)
                p.data.index_copy_(0, idx, ps)
        elif masked_nonzero:
            mask = g.ne(0.0)
            m_buf[mask] = b1 * m_buf[mask] + (1.0 - b1) * g[mask]
            v_buf[mask] = b2 * v_buf[mask] + (1.0 - b2) * g[mask].square()
            mh = m_buf[mask] / bc1
            vh = (v_buf[mask] / bc2).sqrt().clamp_min(eps_floor)
            upd = mh / vh
            if isinstance(anchor, float):
                p.data[mask].add_(upd, alpha=-lr).add_(p.data[mask] - anchor, alpha=-lr * anchor_wd)
            else:
                p.data[mask].add_(upd, alpha=-lr).add_(p.data[mask] - anchor[mask], alpha=-lr * anchor_wd)
        else:
            m_buf.mul_(b1).add_(g, alpha=1.0 - b1)
            v_buf.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            mh = m_buf / bc1
            vh = (v_buf / bc2).sqrt().clamp_min(eps_floor)
            p.data.addcdiv_(mh, vh, value=-lr)
            if anchor_wd > 0.0:
                if isinstance(anchor, float):
                    p.data.add_(p.data - anchor, alpha=-lr * anchor_wd)
                else:
                    p.data.add_(p.data - anchor, alpha=-lr * anchor_wd)
        if clamp_range is not None:
            p.data.clamp_(clamp_range[0], clamp_range[1])
        p.grad = None

    cos_rope, sin_rope = _yarn_rope_cos_sin(T, cfg, dev)
    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    kdim, vdim = nk * dk, nv * dv
    conv_dim = 2 * kdim + vdim
    gdn_inv_perm = _gdn_vhead_inv_perm(nk, nv, dev)

    def _run_layer(
        il: int,
        x_in: torch.Tensor,
        ple_b: torch.Tensor | None,
        use_params: bool,
        next_prefetch_il: int = -1,
    ) -> torch.Tensor:
        is_lin = cfg.is_linear(il)
        def _sc(k: str) -> torch.Tensor | None:
            return scale_params[k].to(dev) if (use_params and k in scale_params) else None
        def _nm(k: str) -> torch.Tensor:
            if use_params and k in norm_params:
                return norm_params[k].to(dev)
            return _unpack_from_raw(k, _get_raw(k), torch.float32)

        res = x_in
        if il == cfg.ple_layer_0idx and ple_b is not None:
            s_pk = _sc(f"blk.{il}.ple_key.weight")
            s_pv = _sc(f"blk.{il}.ple_value.weight")
            ple_w = {
                "key_proj": _unpack_from_raw(f"blk.{il}.ple_key.weight", _get_raw(f"blk.{il}.ple_key.weight"), s_d=s_pk),
                "value_proj": _unpack_from_raw(f"blk.{il}.ple_value.weight", _get_raw(f"blk.{il}.ple_value.weight"), s_d=s_pv),
                "s_key": s_pk,
                "s_val": s_pv,
                "norm_key": _nm(f"blk.{il}.ple_norm_key.weight") - 1.0,
                "norm_query": _nm(f"blk.{il}.ple_norm_query.weight") - 1.0,
                "norm_conv": _nm(f"blk.{il}.ple_norm_conv.weight") - 1.0,
                "conv1d": _unpack_from_raw(f"blk.{il}.ple_conv1d.weight", _get_raw(f"blk.{il}.ple_conv1d.weight"), torch.float32).unsqueeze(1),
            }
            res = _ple_forward(res, ple_b, ple_w, cfg, eng=eng)
            del ple_w

        hc_an = _nm(f"blk.{il}.hc_attn_norm.weight") - 1.0
        s_adi = _sc(f"blk.{il}.hc_attn_down_inject.weight")
        hc_adi = _unpack_from_raw(f"blk.{il}.hc_attn_down_inject.weight", _get_raw(f"blk.{il}.hc_attn_down_inject.weight"), s_d=s_adi)
        hc_ad, hc_ai = hc_adi[:cfg.hc_lowrank], hc_adi[cfg.hc_lowrank:]
        s_ad = s_adi[:cfg.hc_lowrank] if s_adi is not None else None
        s_ai = s_adi[cfg.hc_lowrank:] if s_adi is not None else None
        s_au = _sc(f"blk.{il}.hc_attn_up.weight")
        hc_au = _unpack_from_raw(f"blk.{il}.hc_attn_up.weight", _get_raw(f"blk.{il}.hc_attn_up.weight"), s_d=s_au)

        if is_lin:
            s_qkvz_raw = _sc(f"blk.{il}.attn_qkv_gate.weight")
            qkvz = _gdn_permute_v_rows(
                _unpack_from_raw(f"blk.{il}.attn_qkv_gate.weight", _get_raw(f"blk.{il}.attn_qkv_gate.weight"), s_d=s_qkvz_raw),
                kdim, nv, dv, gdn_inv_perm,
            )
            s_qkvz = _gdn_permute_v_rows(s_qkvz_raw, kdim, nv, dv, gdn_inv_perm) if s_qkvz_raw is not None else None
            ba = _unpack_from_raw(f"blk.{il}.ssm_beta_alpha.weight", _get_raw(f"blk.{il}.ssm_beta_alpha.weight"))
            ssm_a = _unpack_from_raw(f"blk.{il}.ssm_a", _get_raw(f"blk.{il}.ssm_a"), torch.float32).index_select(0, gdn_inv_perm)
            conv_w = _gdn_permute_v_rows(
                _unpack_from_raw(f"blk.{il}.ssm_conv1d.weight", _get_raw(f"blk.{il}.ssm_conv1d.weight"), torch.float32),
                kdim, nv, dv, gdn_inv_perm,
            ).unsqueeze(1)
            s_out_raw = _sc(f"blk.{il}.ssm_out.weight")
            out_w = _unpack_from_raw(f"blk.{il}.ssm_out.weight", _get_raw(f"blk.{il}.ssm_out.weight"), s_d=s_out_raw)
            out_w = out_w.view(D, nv, dv).index_select(1, gdn_inv_perm).reshape(D, vdim).contiguous()
            if s_out_raw is not None and s_out_raw.ndim == 2:
                s_out_hf = s_out_raw.view(D, nv, dv // 32).index_select(1, gdn_inv_perm).reshape(D, vdim // 32)
            else:
                s_out_hf = s_out_raw
            aw = {
                "in_proj_qkv": qkvz[:conv_dim],
                "in_proj_z": qkvz[conv_dim:],
                "s_qkv": s_qkvz[:conv_dim] if s_qkvz is not None else None,
                "s_z": s_qkvz[conv_dim:] if s_qkvz is not None else None,
                "in_proj_b": ba[:nv].index_select(0, gdn_inv_perm),
                "in_proj_a": ba[nv:].index_select(0, gdn_inv_perm),
                "conv1d": conv_w,
                "dt_bias": _nm(f"blk.{il}.ssm_dt.bias").index_select(0, gdn_inv_perm),
                "A_log": torch.log((-ssm_a).clamp_min(1e-30)),
                "norm": _nm(f"blk.{il}.ssm_norm.weight"),
                "out_proj": out_w,
                "s_out": s_out_hf,
            }
            del qkvz, ba, ssm_a, conv_w, out_w
        else:
            s_q = _sc(f"blk.{il}.attn_q.weight")
            s_k = _sc(f"blk.{il}.attn_k.weight")
            s_v = _sc(f"blk.{il}.attn_v.weight")
            s_o = _sc(f"blk.{il}.attn_output.weight")
            aw = {
                "q_proj": _unpack_from_raw(f"blk.{il}.attn_q.weight", _get_raw(f"blk.{il}.attn_q.weight"), s_d=s_q),
                "k_proj": _unpack_from_raw(f"blk.{il}.attn_k.weight", _get_raw(f"blk.{il}.attn_k.weight"), s_d=s_k),
                "v_proj": _unpack_from_raw(f"blk.{il}.attn_v.weight", _get_raw(f"blk.{il}.attn_v.weight"), s_d=s_v),
                "o_proj": _unpack_from_raw(f"blk.{il}.attn_output.weight", _get_raw(f"blk.{il}.attn_output.weight"), s_d=s_o),
                "s_q": s_q, "s_k": s_k, "s_v": s_v, "s_o": s_o,
                "q_norm": _nm(f"blk.{il}.attn_q_norm.weight") - 1.0,
                "k_norm": _nm(f"blk.{il}.attn_k_norm.weight") - 1.0,
            }
        mx, ij, _ = _hc_mix(res, hc_an, hc_ad, hc_au, hc_ai, cfg, s_down=s_ad, s_up=s_au, s_inj=s_ai, eng=eng)
        ao = _gdn_forward(mx, aw, cfg, eng=eng) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg, eng=eng)
        res = _hc_combine(res, ao, ij, cfg)
        del aw, hc_an, hc_adi, hc_ad, hc_au, hc_ai

        hc_fn = _nm(f"blk.{il}.hc_ffn_norm.weight") - 1.0
        s_fdi = _sc(f"blk.{il}.hc_ffn_down_inject.weight")
        hc_fdi = _unpack_from_raw(f"blk.{il}.hc_ffn_down_inject.weight", _get_raw(f"blk.{il}.hc_ffn_down_inject.weight"), s_d=s_fdi)
        hc_fd, hc_fi = hc_fdi[:cfg.hc_lowrank], hc_fdi[cfg.hc_lowrank:]
        s_fd = s_fdi[:cfg.hc_lowrank] if s_fdi is not None else None
        s_fi = s_fdi[cfg.hc_lowrank:] if s_fdi is not None else None
        s_fu = _sc(f"blk.{il}.hc_ffn_up.weight")
        hc_fu = _unpack_from_raw(f"blk.{il}.hc_ffn_up.weight", _get_raw(f"blk.{il}.hc_ffn_up.weight"), s_d=s_fu)

        # Consume prefetched compressed experts -> zero-copy direct BF16 STE unpack -> immediately prefetch next layer!
        pref = _take_prefetched_layer(il)
        wr = _unpack_from_raw(f"blk.{il}.ffn_gate_inp.weight", _get_raw(f"blk.{il}.ffn_gate_inp.weight"), torch.float32)
        s_ge = _sc(f"blk.{il}.ffn_gate_exps.weight")
        s_ue = _sc(f"blk.{il}.ffn_up_exps.weight")
        wgu = _unpack_gate_up_bf16(il, pref, s_ge=s_ge, s_ue=s_ue)
        s_gu = torch.cat([s_ge, s_ue], dim=1) if (s_ge is not None and s_ue is not None) else None
        dn_name = f"blk.{il}.ffn_down_exps.weight"
        s_dn = _sc(dn_name)
        raw_dn = pref.pop(dn_name, None)
        wdn = _unpack_from_raw(dn_name, raw_dn if raw_dn is not None else _get_raw(dn_name), s_d=s_dn)
        del raw_dn, pref
        if next_prefetch_il >= 0:
            _start_prefetch_layer(next_prefetch_il)
        s_sh_g = _sc(f"blk.{il}.ffn_gate_shexp.weight")
        s_sh_u = _sc(f"blk.{il}.ffn_up_shexp.weight")
        s_sh_d = _sc(f"blk.{il}.ffn_down_shexp.weight")
        wsg = _unpack_from_raw(f"blk.{il}.ffn_gate_shexp.weight", _get_raw(f"blk.{il}.ffn_gate_shexp.weight"), s_d=s_sh_g)
        wsu = _unpack_from_raw(f"blk.{il}.ffn_up_shexp.weight", _get_raw(f"blk.{il}.ffn_up_shexp.weight"), s_d=s_sh_u)
        wsd = _unpack_from_raw(f"blk.{il}.ffn_down_shexp.weight", _get_raw(f"blk.{il}.ffn_down_shexp.weight"), s_d=s_sh_d)
        wsgate = _nm(f"blk.{il}.ffn_gate_inp_shexp.weight").unsqueeze(0)

        mx, ij, _ = _hc_mix(res, hc_fn, hc_fd, hc_fu, hc_fi, cfg, s_down=s_fd, s_up=s_fu, s_inj=s_fi, eng=eng)
        B_cur = mx.shape[0]
        yo, _, _ = _moe_forward_batched(
            mx.reshape(-1, D), wr, wgu, wdn, wsg, wsu, wsd, wsgate, cfg,
            s_gu=s_gu, s_dn=s_dn, s_sh_g=s_sh_g, s_sh_u=s_sh_u, s_sh_d=s_sh_d, eng=eng,
        )
        res = _hc_combine(res, yo.view(B_cur, T, D), ij, cfg)
        del hc_fn, hc_fdi, hc_fd, hc_fu, hc_fi, wr, wgu, wdn, wsg, wsu, wsd, wsgate
        return res

    def _head_kl_loss(
        res_last: torch.Tensor,
        teach_slice: dict[str, torch.Tensor],
        use_params: bool,
        hybrid_rkl: float = 0.15,
    ) -> torch.Tensor:
        ohc_n = (norm_params["output_hc_norm.weight"].to(dev) if (use_params and "output_hc_norm.weight" in norm_params)
                 else _unpack_from_raw("output_hc_norm.weight", _get_raw("output_hc_norm.weight"), torch.float32)) - 1.0
        s_od = scale_params["output_hc_down.weight"].to(dev) if (use_params and "output_hc_down.weight" in scale_params) else None
        s_ou = scale_params["output_hc_up.weight"].to(dev) if (use_params and "output_hc_up.weight" in scale_params) else None
        ohc_d = _unpack_from_raw("output_hc_down.weight", _get_raw("output_hc_down.weight"), s_d=s_od)
        ohc_u = _unpack_from_raw("output_hc_up.weight", _get_raw("output_hc_up.weight"), s_d=s_ou)
        h_fin, _, _ = _hc_mix(res_last, ohc_n, ohc_d, ohc_u, None, cfg, s_down=s_od, s_up=s_ou, eng=eng)
        h_flat = h_fin[:, :-1, :].reshape(-1, D)
        s_lm = scale_params["output.weight"].to(dev) if (use_params and "output.weight" in scale_params) else None
        W_lm_g = _unpack_from_raw("output.weight", _get_raw("output.weight"), torch.bfloat16, s_d=s_lm)

        ti_all = teach_slice["top_idx"].reshape(-1, teach_slice["top_idx"].shape[-1])
        tlp_all = teach_slice["top_logp"].reshape(-1, teach_slice["top_logp"].shape[-1])
        t16_all = teach_slice["tail16"].reshape(-1, 16) if "tail16" in teach_slice else None
        M = int(h_flat.shape[0])
        tot_loss = torch.zeros((), device=dev, dtype=torch.float32)
        chunk_sz = 512 if (cfg.vocab_size % 16 == 0) else 256
        for c0 in range(0, M, chunk_sz):
            c1 = min(M, c0 + chunk_sz)
            lg = _s_lin(h_flat[c0:c1], W_lm_g, s_lm, eng=eng)
            ti = ti_all[c0:c1].long().to(dev)
            tlp = tlp_all[c0:c1].to(dev)
            t16 = t16_all[c0:c1].to(dev, dtype=torch.float32) if t16_all is not None else None
            loss_c = v11.partitioned_kl_loss(lg, ti, tlp, tail16=t16, rkl_weight=hybrid_rkl)
            tot_loss = tot_loss + loss_c * float(c1 - c0)
        del W_lm_g
        return tot_loss / float(M)

    @torch.no_grad()
    def _eval_internal_dev_kl(use_params: bool = True) -> float:
        # Unpack each layer ONCE across ALL N_dv sequences (2x-4x faster than per-microbatch unpack!)
        res_cur = x0_dv.clone()
        _start_prefetch_layer(0)
        for il in range(cfg.num_hidden_layers):
            is_lin = cfg.is_linear(il)
            def _sc(k: str) -> torch.Tensor | None:
                return scale_params[k].to(dev) if (use_params and k in scale_params) else None
            def _nm(k: str) -> torch.Tensor:
                if use_params and k in norm_params:
                    return norm_params[k].to(dev)
                return _unpack_from_raw(k, _get_raw(k), torch.float32)

            if il == cfg.ple_layer_0idx:
                s_pk = _sc(f"blk.{il}.ple_key.weight")
                s_pv = _sc(f"blk.{il}.ple_value.weight")
                ple_w = {
                    "key_proj": _unpack_from_raw(f"blk.{il}.ple_key.weight", _get_raw(f"blk.{il}.ple_key.weight"), s_d=s_pk),
                    "value_proj": _unpack_from_raw(f"blk.{il}.ple_value.weight", _get_raw(f"blk.{il}.ple_value.weight"), s_d=s_pv),
                    "s_key": s_pk,
                    "s_val": s_pv,
                    "norm_key": _nm(f"blk.{il}.ple_norm_key.weight") - 1.0,
                    "norm_query": _nm(f"blk.{il}.ple_norm_query.weight") - 1.0,
                    "norm_conv": _nm(f"blk.{il}.ple_norm_conv.weight") - 1.0,
                    "conv1d": _unpack_from_raw(f"blk.{il}.ple_conv1d.weight", _get_raw(f"blk.{il}.ple_conv1d.weight"), torch.float32).unsqueeze(1),
                }
                for s0 in range(0, N_dv, mb):
                    s1 = min(N_dv, s0 + mb)
                    res_cur[s0:s1].copy_(_ple_forward(res_cur[s0:s1].to(dev), ple_dv[s0:s1].to(dev), ple_w, cfg).cpu())
                del ple_w

            hc_an = _nm(f"blk.{il}.hc_attn_norm.weight") - 1.0
            s_adi = _sc(f"blk.{il}.hc_attn_down_inject.weight")
            hc_adi = _unpack_from_raw(f"blk.{il}.hc_attn_down_inject.weight", _get_raw(f"blk.{il}.hc_attn_down_inject.weight"), s_d=s_adi)
            hc_ad, hc_ai = hc_adi[:cfg.hc_lowrank], hc_adi[cfg.hc_lowrank:]
            s_ad = s_adi[:cfg.hc_lowrank] if s_adi is not None else None
            s_ai = s_adi[cfg.hc_lowrank:] if s_adi is not None else None
            s_au = _sc(f"blk.{il}.hc_attn_up.weight")
            hc_au = _unpack_from_raw(f"blk.{il}.hc_attn_up.weight", _get_raw(f"blk.{il}.hc_attn_up.weight"), s_d=s_au)
            if is_lin:
                s_qkvz_raw = _sc(f"blk.{il}.attn_qkv_gate.weight")
                qkvz = _gdn_permute_v_rows(
                    _unpack_from_raw(f"blk.{il}.attn_qkv_gate.weight", _get_raw(f"blk.{il}.attn_qkv_gate.weight"), s_d=s_qkvz_raw),
                    kdim, nv, dv, gdn_inv_perm,
                )
                s_qkvz = _gdn_permute_v_rows(s_qkvz_raw, kdim, nv, dv, gdn_inv_perm) if s_qkvz_raw is not None else None
                ba = _unpack_from_raw(f"blk.{il}.ssm_beta_alpha.weight", _get_raw(f"blk.{il}.ssm_beta_alpha.weight"))
                ssm_a = _unpack_from_raw(f"blk.{il}.ssm_a", _get_raw(f"blk.{il}.ssm_a"), torch.float32).index_select(0, gdn_inv_perm)
                conv_w = _gdn_permute_v_rows(
                    _unpack_from_raw(f"blk.{il}.ssm_conv1d.weight", _get_raw(f"blk.{il}.ssm_conv1d.weight"), torch.float32),
                    kdim, nv, dv, gdn_inv_perm,
                ).unsqueeze(1)
                s_out_raw = _sc(f"blk.{il}.ssm_out.weight")
                out_w = _unpack_from_raw(f"blk.{il}.ssm_out.weight", _get_raw(f"blk.{il}.ssm_out.weight"), s_d=s_out_raw)
                out_w = out_w.view(D, nv, dv).index_select(1, gdn_inv_perm).reshape(D, vdim).contiguous()
                s_out_hf = (
                    s_out_raw.view(D, nv, dv // 32).index_select(1, gdn_inv_perm).reshape(D, vdim // 32)
                    if (s_out_raw is not None and s_out_raw.ndim == 2) else s_out_raw
                )
                aw = {
                    "in_proj_qkv": qkvz[:conv_dim], "in_proj_z": qkvz[conv_dim:],
                    "s_qkv": s_qkvz[:conv_dim] if s_qkvz is not None else None,
                    "s_z": s_qkvz[conv_dim:] if s_qkvz is not None else None,
                    "in_proj_b": ba[:nv].index_select(0, gdn_inv_perm),
                    "in_proj_a": ba[nv:].index_select(0, gdn_inv_perm),
                    "conv1d": conv_w,
                    "dt_bias": _nm(f"blk.{il}.ssm_dt.bias").index_select(0, gdn_inv_perm),
                    "A_log": torch.log((-ssm_a).clamp_min(1e-30)),
                    "norm": _nm(f"blk.{il}.ssm_norm.weight"),
                    "out_proj": out_w,
                    "s_out": s_out_hf,
                }
                del qkvz, ba, ssm_a, conv_w, out_w
            else:
                s_q = _sc(f"blk.{il}.attn_q.weight")
                s_k = _sc(f"blk.{il}.attn_k.weight")
                s_v = _sc(f"blk.{il}.attn_v.weight")
                s_o = _sc(f"blk.{il}.attn_output.weight")
                aw = {
                    "q_proj": _unpack_from_raw(f"blk.{il}.attn_q.weight", _get_raw(f"blk.{il}.attn_q.weight"), s_d=s_q),
                    "k_proj": _unpack_from_raw(f"blk.{il}.attn_k.weight", _get_raw(f"blk.{il}.attn_k.weight"), s_d=s_k),
                    "v_proj": _unpack_from_raw(f"blk.{il}.attn_v.weight", _get_raw(f"blk.{il}.attn_v.weight"), s_d=s_v),
                    "o_proj": _unpack_from_raw(f"blk.{il}.attn_output.weight", _get_raw(f"blk.{il}.attn_output.weight"), s_d=s_o),
                    "s_q": s_q, "s_k": s_k, "s_v": s_v, "s_o": s_o,
                    "q_norm": _nm(f"blk.{il}.attn_q_norm.weight") - 1.0,
                    "k_norm": _nm(f"blk.{il}.attn_k_norm.weight") - 1.0,
                }
            for s0 in range(0, N_dv, mb):
                s1 = min(N_dv, s0 + mb)
                r_s = res_cur[s0:s1].to(dev)
                mx, ij, _ = _hc_mix(r_s, hc_an, hc_ad, hc_au, hc_ai, cfg, s_down=s_ad, s_up=s_au, s_inj=s_ai)
                ao = _gdn_forward(mx, aw, cfg) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg)
                res_cur[s0:s1].copy_(_hc_combine(r_s, ao, ij, cfg).cpu())
            del aw, hc_an, hc_adi, hc_ad, hc_au, hc_ai

            hc_fn = _nm(f"blk.{il}.hc_ffn_norm.weight") - 1.0
            s_fdi = _sc(f"blk.{il}.hc_ffn_down_inject.weight")
            hc_fdi = _unpack_from_raw(f"blk.{il}.hc_ffn_down_inject.weight", _get_raw(f"blk.{il}.hc_ffn_down_inject.weight"), s_d=s_fdi)
            hc_fd, hc_fi = hc_fdi[:cfg.hc_lowrank], hc_fdi[cfg.hc_lowrank:]
            s_fd = s_fdi[:cfg.hc_lowrank] if s_fdi is not None else None
            s_fi = s_fdi[cfg.hc_lowrank:] if s_fdi is not None else None
            s_fu = _sc(f"blk.{il}.hc_ffn_up.weight")
            hc_fu = _unpack_from_raw(f"blk.{il}.hc_ffn_up.weight", _get_raw(f"blk.{il}.hc_ffn_up.weight"), s_d=s_fu)

            pref = _take_prefetched_layer(il)
            wr = _unpack_from_raw(f"blk.{il}.ffn_gate_inp.weight", _get_raw(f"blk.{il}.ffn_gate_inp.weight"), torch.float32)
            s_ge = _sc(f"blk.{il}.ffn_gate_exps.weight")
            s_ue = _sc(f"blk.{il}.ffn_up_exps.weight")
            wgu = _unpack_gate_up_bf16(il, pref, s_ge=s_ge, s_ue=s_ue)
            s_gu = torch.cat([s_ge, s_ue], dim=1) if (s_ge is not None and s_ue is not None) else None
            dn_name = f"blk.{il}.ffn_down_exps.weight"
            s_dn = _sc(dn_name)
            raw_dn = pref.pop(dn_name, None)
            wdn = _unpack_from_raw(dn_name, raw_dn if raw_dn is not None else _get_raw(dn_name), s_d=s_dn)
            del raw_dn, pref
            if il + 1 < cfg.num_hidden_layers:
                _start_prefetch_layer(il + 1)
            s_sh_g = _sc(f"blk.{il}.ffn_gate_shexp.weight")
            s_sh_u = _sc(f"blk.{il}.ffn_up_shexp.weight")
            s_sh_d = _sc(f"blk.{il}.ffn_down_shexp.weight")
            wsg = _unpack_from_raw(f"blk.{il}.ffn_gate_shexp.weight", _get_raw(f"blk.{il}.ffn_gate_shexp.weight"), s_d=s_sh_g)
            wsu = _unpack_from_raw(f"blk.{il}.ffn_up_shexp.weight", _get_raw(f"blk.{il}.ffn_up_shexp.weight"), s_d=s_sh_u)
            wsd = _unpack_from_raw(f"blk.{il}.ffn_down_shexp.weight", _get_raw(f"blk.{il}.ffn_down_shexp.weight"), s_d=s_sh_d)
            wsgate = _nm(f"blk.{il}.ffn_gate_inp_shexp.weight").unsqueeze(0)
            for s0 in range(0, N_dv, mb):
                s1 = min(N_dv, s0 + mb)
                r_s = res_cur[s0:s1].to(dev)
                mx, ij, _ = _hc_mix(r_s, hc_fn, hc_fd, hc_fu, hc_fi, cfg, s_down=s_fd, s_up=s_fu, s_inj=s_fi)
                yo, _, _ = _moe_forward_batched(
                    mx.reshape(-1, D), wr, wgu, wdn, wsg, wsu, wsd, wsgate, cfg,
                    s_gu=s_gu, s_dn=s_dn, s_sh_g=s_sh_g, s_sh_u=s_sh_u, s_sh_d=s_sh_d,
                )
                res_cur[s0:s1].copy_(_hc_combine(r_s, yo.view(s1 - s0, T, D), ij, cfg).cpu())
            del hc_fn, hc_fdi, hc_fd, hc_fu, hc_fi, wr, wgu, wdn, wsg, wsu, wsd, wsgate
        vals = []
        for s0 in range(0, N_dv, mb):
            s1 = min(N_dv, s0 + mb)
            sl = {k: v[s0:s1] for k, v in dv_teach.items()}
            vals.append(float(_head_kl_loss(res_cur[s0:s1].to(dev), sl, use_params=use_params, hybrid_rkl=0.0).item()))
        torch.cuda.empty_cache()
        return sum(vals) / max(1, len(vals))

    def _snapshot_params() -> dict[str, torch.Tensor]:
        snap = {f"s:{k}": p.detach().clone() for k, p in scale_params.items()}
        for k, p in norm_params.items():
            snap[f"n:{k}"] = p.detach().clone()
        return snap

    def _load_snapshot(snap: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in scale_params.items():
                p.copy_(snap[f"s:{k}"])
            for k, p in norm_params.items():
                p.copy_(snap[f"n:{k}"])

    base_dev_kl = _eval_internal_dev_kl(use_params=True)
    print(f"[Stage 2] Step  0/{steps} | internal_dev KL = {base_dev_kl:.5f} (baseline)", flush=True)
    best_dev_kl = base_dev_kl
    best_snap = _snapshot_params()
    ema_snap = _snapshot_params()
    ema_updates = 0

    g_perm = torch.Generator().manual_seed(2027)
    seq_cursor = 0
    perm = torch.randperm(N_tr, generator=g_perm).tolist()
    ref_train_loss: float | None = None
    eval_every = 4 if steps <= 20 else 6

    for step in range(1, steps + 1):
        t_st = time.perf_counter()
        # Cosine LR schedule with 2-step warmup
        if step <= 2:
            lr_mul = float(step) / 2.0
        else:
            prog = float(step - 2) / float(max(1, steps - 2))
            lr_mul = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr_sc = eff_lr_scale * lr_mul
        cur_lr_nm = eff_lr_norm * lr_mul
        for p in scale_params.values():
            p.grad = None
        for p in norm_params.values():
            p.grad = None

        step_loss = 0.0
        for acc in range(grad_accum):
            if seq_cursor + mb > N_tr:
                perm = torch.randperm(N_tr, generator=g_perm).tolist()
                seq_cursor = 0
            b_idx = perm[seq_cursor:seq_cursor + mb]
            seq_cursor += mb

            # Phase 1: No-grad forward saving only 56 tiny [mb, T, 4*D] layer inputs on CPU
            # Double-buffered async pinned H2D prefetch overlaps Layer il+1 DMA with Layer il compute!
            layer_ins: list[torch.Tensor] = []
            cur_x = x0_tr[b_idx].clone()
            pb_tr = ple_tr[b_idx]
            _start_prefetch_layer(0)
            with torch.no_grad():
                for il in range(cfg.num_hidden_layers):
                    layer_ins.append(cur_x.clone())
                    pb = pb_tr.to(dev) if il == cfg.ple_layer_0idx else None
                    nxt = il + 1 if (il + 1 < cfg.num_hidden_layers) else -1
                    cur_x = _run_layer(il, cur_x.to(dev), pb, use_params=True, next_prefetch_il=nxt).cpu()

            # Phase 2: Head forward + Hybrid FKL/RKL backward -> grad_res for layer L-1
            # Prefetch Layer L-1 experts while head runs!
            _start_prefetch_layer(cfg.num_hidden_layers - 1)
            res_head = cur_x.to(dev).detach().requires_grad_(True)
            sl_tr = {k: v[b_idx] for k, v in tr_teach.items()}
            loss_mb = _head_kl_loss(res_head, sl_tr, use_params=True, hybrid_rkl=0.0) / float(grad_accum)
            step_loss += float(loss_mb.item())
            loss_mb.backward()
            grad_res = res_head.grad.detach().clone()
            del res_head, loss_mb

            # Phase 3: Reverse layer-by-layer activation-checkpointed backward (il = L-1 .. 0)
            for il in range(cfg.num_hidden_layers - 1, -1, -1):
                x_l = layer_ins[il].to(dev).detach().requires_grad_(True)
                pb = pb_tr.to(dev) if il == cfg.ple_layer_0idx else None
                nxt = il - 1 if il > 0 else -1
                y_l = _run_layer(il, x_l, pb, use_params=True, next_prefetch_il=nxt)
                torch.autograd.backward(y_l, grad_res)
                grad_res = x_l.grad.detach().clone()
                del x_l, y_l
            del layer_ins, grad_res, cur_x
            torch.cuda.empty_cache()

        # Automatic instability guard: only roll back on real divergence (>3x Step 1 AND >0.10 KL, not normal batch variance!)
        if ref_train_loss is None:
            ref_train_loss = max(1e-4, step_loss)
        elif step_loss > max(0.10, 3.0 * ref_train_loss) or not math.isfinite(step_loss):
            _load_snapshot(best_snap)
            for buf in m_state.values():
                buf.zero_()
            for buf in v_state.values():
                buf.zero_()
            eff_lr_scale *= 0.5
            eff_lr_norm *= 0.5
            dt_st = time.perf_counter() - t_st
            print(
                f"[Stage 2] Step {step:2d}/{steps} | train_loss={step_loss:.5f} SPIKE -> rolled back to best & halved LR "
                f"(lr_scale={eff_lr_scale:.1e}, lr_norm={eff_lr_norm:.1e}) | {dt_st:.1f}s",
                flush=True,
            )
            continue

        # Separate per-group grad clip + V11 Global-RMS-Floored Anchored Masked AdamW step (matches Gold Qwen4!)
        if scale_params:
            torch.nn.utils.clip_grad_norm_(list(scale_params.values()), 1.0)
        if norm_params:
            torch.nn.utils.clip_grad_norm_(list(norm_params.values()), 1.0)
        for name, p in scale_params.items():
            is_moe_exp = ("_exps.weight" in name)
            _anchored_rms_adamw_step(
                p, m_state[f"s:{name}"], v_state[f"s:{name}"], step, cur_lr_sc,
                anchor=1.0, anchor_wd=0.02, rms_eps_ratio=0.25,
                clamp_range=(0.75, 1.33), masked_nonzero=is_moe_exp,
            )
        for name, p in norm_params.items():
            # Gold Qwen4 per-group norm LRs: shexp_gate is ultra-sensitive (3e-5!), ssm_dt/norm 0.5x!
            if "ffn_gate_inp_shexp" in name:
                nm_lr = min(cur_lr_nm * 0.05, 3.0e-5 * lr_mul)
            elif "ssm_" in name:
                nm_lr = cur_lr_nm * 0.50
            else:
                nm_lr = cur_lr_nm
            _anchored_rms_adamw_step(
                p, m_state[f"n:{name}"], v_state[f"n:{name}"], step, nm_lr,
                anchor=norm_init[name], anchor_wd=0.05, rms_eps_ratio=0.30,
                clamp_range=None, masked_nonzero=False,
            )

        dt_st = time.perf_counter() - t_st
        # Evaluate internal_dev KL periodically + final step
        if step % eval_every == 0 or step == steps:
            dv_kl = _eval_internal_dev_kl(use_params=True)
            tag = ""
            if dv_kl < best_dev_kl:
                best_dev_kl = dv_kl
                best_snap = _snapshot_params()
                tag = " *BEST*"
                # Update Scale Soup EMA on every new champion!
                ema_updates += 1
                alpha_e = 0.25 if ema_updates > 1 else 1.0
                for k in ema_snap:
                    ema_snap[k].mul_(1.0 - alpha_e).add_(best_snap[k], alpha=alpha_e)
            print(
                f"[Stage 2] Step {step:2d}/{steps} | train_loss={step_loss:.5f} | internal_dev KL={dv_kl:.5f} "
                f"(best {best_dev_kl:.5f}){tag} | {dt_st:.1f}s",
                flush=True,
            )
        else:
            print(f"[Stage 2] Step {step:2d}/{steps} | train_loss={step_loss:.5f} | {dt_st:.1f}s", flush=True)

    # Test Scale Soup EMA vs Best single checkpoint on internal_dev
    if ema_updates >= 2:
        _load_snapshot(ema_snap)
        ema_dev_kl = _eval_internal_dev_kl(use_params=True)
        print(f"[Stage 2] Scale Soup EMA internal_dev KL = {ema_dev_kl:.5f} vs best = {best_dev_kl:.5f}", flush=True)
        if ema_dev_kl < best_dev_kl:
            best_dev_kl = ema_dev_kl
            best_snap = ema_snap
    _load_snapshot(best_snap)

    # 4. Streaming Zero-RAM Canonical FP16 Fold-Back Verification & In-Place Commit!
    #    Folds 1 tensor at a time on-the-fly (<1.5 GiB peak RAM even on 80-100 GiB Pro split GGUFs!)
    if _pref_state["fut"] is not None:
        _pref_state["fut"].result()
        _pref_state["fut"] = None
        _pref_state["il"] = -1
    _use_async_pref = False
    _pin_slots = None
    _pref_pool.shutdown(wait=True)
    for _pfp in _pref_fps:
        _pfp.close()
    _pref_fps.clear()

    def _eval_folded_dev_kl() -> float:
        nonlocal _get_raw
        orig_get_raw = _get_raw
        def _get_folded(name: str) -> torch.Tensor:
            raw_b = orig_get_raw(name)
            if name in scale_params and float((scale_params[name].detach() - 1.0).abs().max().item()) >= 1e-6:
                _, _, dims_g, gt_g, _ = rdr.tensors[name]
                raw_cpu = raw_b.cpu() if raw_b.is_cuda else raw_b
                return fold_scales_into_gguf_bytes(raw_cpu, dims_g, gt_g, scale_params[name].detach())
            if name in norm_params:
                return norm_params[name].detach().to("cpu", dtype=torch.float32).contiguous().view(torch.uint8).reshape(-1)
            return raw_b

        _get_raw = _get_folded
        try:
            return _eval_internal_dev_kl(use_params=False)
        finally:
            _get_raw = orig_get_raw

    folded_dev_kl = _eval_folded_dev_kl()
    drop_pct = 100.0 * (base_dev_kl - folded_dev_kl) / max(1e-9, base_dev_kl)
    print(
        f"[Stage 2] Exact FP16 Folded internal_dev KL = {folded_dev_kl:.5f} vs base {base_dev_kl:.5f} "
        f"({drop_pct:+.2f}%) in {(time.perf_counter() - t_s2)/60.0:.1f} min",
        flush=True,
    )

    committed = False
    if folded_dev_kl < base_dev_kl:
        # Commit exact folded bytes 1 tensor at a time in-place into the stock GGUF file(s) (0 extra RAM, 0 extra bytes!)
        raw_mem.clear()
        raw_vram.clear()
        gc.collect()
        torch.cuda.empty_cache()
        rdr.close()
        rw_fps = [open(p, "r+b") for p in rdr.paths]
        for name, p in scale_params.items():
            if float((p.detach() - 1.0).abs().max().item()) < 1e-6:
                continue
            si, abs_off, dims_ggml, gt, nb = rdr.tensors[name]
            fp = rw_fps[si]
            fp.seek(abs_off)
            raw_b = torch.from_numpy(np.frombuffer(fp.read(nb), dtype=np.uint8).copy())
            new_b = fold_row_scales_into_gguf_bytes(raw_b, dims_ggml, gt, p.detach())
            buf = new_b.numpy().tobytes()
            assert len(buf) == nb, f"Folded byte length mismatch for {name}: {len(buf)} != {nb}"
            fp.seek(abs_off)
            fp.write(buf)
        for name, p in norm_params.items():
            si, abs_off, _, _, nb = rdr.tensors[name]
            buf = p.detach().to("cpu", dtype=torch.float32).contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
            assert len(buf) == nb, f"Folded norm length mismatch for {name}: {len(buf)} != {nb}"
            fp = rw_fps[si]
            fp.seek(abs_off)
            fp.write(buf)
        for fp in rw_fps:
            fp.flush()
            fp.close()
        committed = True
        print(f"[Stage 2] Committed exact folded canonical weights -> {gguf_path} (0 extra bytes!)", flush=True)
    else:
        rdr.close()
        print("[Stage 2] Monotonic gate: folded dev KL did not beat baseline; keeping Stage 1 GGUF untouched.", flush=True)

    return {
        "base_dev_kl": round(base_dev_kl, 6),
        "best_cont_dev_kl": round(best_dev_kl, 6),
        "folded_dev_kl": round(folded_dev_kl, 6),
        "delta_pct": round(-drop_pct, 2),
        "committed": committed,
    }


# ===========================================================================
# 5b. Lossless In-Place GDN Value-Head Permutation (Grouped -> Stock Tiled)
# ===========================================================================
def fix_gguf_gdn_to_tiled(gguf_path: Path, force: bool = False) -> tuple[int, int, int]:
    """Losslessly permute GDN value heads in an existing (split or single) Agnes-3.1 GGUF
    from HF grouped order (q_head = head // rep) to stock llama.cpp / Strata tiled order
    (q_head = head % nk). Byte-exact, zero re-quantization, idempotent via sidecar marker.
    """
    import numpy as np

    paths = _resolve_split_gguf_paths(gguf_path)
    marker = Path(str(paths[0]) + ".gdn_tiled_done")
    if marker.exists() and not force:
        print(f"[FixGDN] Already tiled (marker exists): {marker.name}", flush=True)
        return (0, 0, 0)

    def _parse_gguf_hdr(p: Path) -> tuple[dict[str, Any], dict[str, tuple[int, tuple[int, ...], int]]]:
        kvs: dict[str, Any] = {}
        tensors: dict[str, tuple[int, tuple[int, ...], int]] = {}
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Not a GGUF file: {p}")
            _ver, nt, nkv = struct.unpack("<IQQ", f.read(20))

            def _rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def _rval(vt: int) -> Any:
                fixed = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
                if vt in fixed:
                    return struct.unpack(fixed[vt], f.read(struct.calcsize(fixed[vt])))[0]
                if vt == 8:
                    return _rstr()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    if et in sizes:
                        f.seek(cnt * sizes[et], 1)
                    else:
                        for _ in range(cnt):
                            _rval(et)
                    return None
                raise ValueError(f"Unsupported GGUF KV type {vt}")

            for _ in range(nkv):
                k = _rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                v = _rval(vt)
                if v is not None:
                    kvs[k] = v
            entries = []
            for _ in range(nt):
                name = _rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt_pos = f.tell()
                tt, off = struct.unpack("<IQ", f.read(12))
                entries.append((name, dims, tt_pos, tt, off))
            data_start = (f.tell() + 31) & ~31
            file_sz = p.stat().st_size
            for i, (name, dims, tt_pos, tt, off) in enumerate(entries):
                next_off = entries[i + 1][4] if i + 1 < len(entries) else (file_sz - data_start)
                tensors[name] = (data_start + off, dims, tt, tt_pos, next_off - off)
        return kvs, tensors

    kvs0, _ = _parse_gguf_hdr(paths[0])
    nk = int(kvs0["qwen4exp.ssm.group_count"])
    nv = int(kvs0["qwen4exp.ssm.time_step_rank"])
    dk = int(kvs0["qwen4exp.ssm.state_size"])
    dv = int(kvs0["qwen4exp.ssm.inner_size"]) // nv
    rep = nv // nk
    perm = np.array([(h % nk) * rep + (h // nk) for h in range(nv)], dtype=np.int64)
    kdim = nk * dk
    vdim = nv * dv

    t0 = time.perf_counter()
    n_touched = 0
    n_types_fixed = 0
    for p in paths:
        _, ts = _parse_gguf_hdr(p)
        with open(p, "r+b") as f:
            for name, (abs_off, dims, tt, tt_pos, span) in ts.items():
                # Also losslessly repair legacy IQ3_S(22->21) / IQ2_S(28->22) header type IDs if span proves mismatch
                ne = 1
                for d in dims:
                    ne *= int(d)
                if ne % 256 == 0:
                    bpb = span / (ne / 256)
                    if tt == 22 and abs(bpb - 110.0) < 0.01:
                        f.seek(tt_pos); f.write(struct.pack("<I", GGML_IQ3_S)); n_types_fixed += 1
                    elif tt == 28 and abs(bpb - 82.0) < 0.01:
                        f.seek(tt_pos); f.write(struct.pack("<I", GGML_IQ2_S)); n_types_fixed += 1
                if not name.startswith("blk."):
                    continue
                if name.endswith(".attn_qkv_gate.weight"):
                    d_in, out_rows = dims
                    qk, bpb = GGML_SPEC[tt]
                    row_b = (d_in // qk) * bpb
                    f.seek(abs_off)
                    buf = np.frombuffer(f.read(out_rows * row_b), dtype=np.uint8).copy().reshape(out_rows, row_b)
                    buf[2 * kdim : 2 * kdim + vdim] = buf[2 * kdim : 2 * kdim + vdim].reshape(nv, dv, row_b)[perm].reshape(vdim, row_b)
                    buf[2 * kdim + vdim : 2 * kdim + 2 * vdim] = buf[2 * kdim + vdim : 2 * kdim + 2 * vdim].reshape(nv, dv, row_b)[perm].reshape(vdim, row_b)
                    f.seek(abs_off)
                    f.write(buf.tobytes())
                    n_touched += 1
                elif name.endswith(".ssm_conv1d.weight"):
                    kw, cdim = dims
                    qk, bpb = GGML_SPEC[tt]
                    row_b = (kw // qk) * bpb
                    f.seek(abs_off)
                    buf = np.frombuffer(f.read(cdim * row_b), dtype=np.uint8).copy().reshape(cdim, row_b)
                    buf[2 * kdim : 2 * kdim + vdim] = buf[2 * kdim : 2 * kdim + vdim].reshape(nv, dv, row_b)[perm].reshape(vdim, row_b)
                    f.seek(abs_off)
                    f.write(buf.tobytes())
                    n_touched += 1
                elif name.endswith(".ssm_beta_alpha.weight"):
                    d_in, rows = dims
                    qk, bpb = GGML_SPEC[tt]
                    row_b = (d_in // qk) * bpb
                    f.seek(abs_off)
                    buf = np.frombuffer(f.read(rows * row_b), dtype=np.uint8).copy().reshape(rows, row_b)
                    buf[:nv] = buf[:nv][perm]
                    buf[nv : 2 * nv] = buf[nv : 2 * nv][perm]
                    f.seek(abs_off)
                    f.write(buf.tobytes())
                    n_touched += 1
                elif name.endswith(".ssm_dt.bias") or name.endswith(".ssm_a"):
                    qk, bpb = GGML_SPEC[tt]
                    elem_b = bpb // qk
                    f.seek(abs_off)
                    buf = np.frombuffer(f.read(nv * elem_b), dtype=np.uint8).copy().reshape(nv, elem_b)[perm]
                    f.seek(abs_off)
                    f.write(buf.tobytes())
                    n_touched += 1
                elif name.endswith(".ssm_out.weight"):
                    in_dim, d_out = dims
                    qk, bpb = GGML_SPEC[tt]
                    assert in_dim == vdim and dv % qk == 0, f"Cannot byte-permute {name}: in_dim={in_dim}, dv={dv}, qk={qk}"
                    head_b = (dv // qk) * bpb
                    row_b = nv * head_b
                    f.seek(abs_off)
                    buf = np.frombuffer(f.read(d_out * row_b), dtype=np.uint8).copy().reshape(d_out, nv, head_b)[:, perm, :].copy()
                    f.seek(abs_off)
                    f.write(buf.tobytes())
                    n_touched += 1
    marker.write_text(f"tiled nk={nk} nv={nv} tensors={n_touched}\n", encoding="utf-8")
    print(f"[FixGDN] Losslessly permuted {paths[0].name} ({len(paths)} shard(s), nk={nk}, nv={nv}, {n_touched} tensors) in {time.perf_counter() - t0:.2f}s!", flush=True)
    return (nk, nv, n_touched)


# ===========================================================================
# 5B. FiskQ Standalone MTP Sidecar Exporter, Stage 2 KL Recovery & Blind Eval
# ===========================================================================
def _mtp_eh_proj_forward(
    h_in: torch.Tensor,          # [B, T, hc*D] bf16
    e_in: torch.Tensor,          # [B, T, D] bf16
    w_enorm: torch.Tensor,       # [D] f32 (0-centered HF or shifted if already_1p)
    w_hnorm: torch.Tensor,       # [hc*D] f32
    w_eh: torch.Tensor,          # [D, 2*D] bf16
    cfg: Agnes31Config,
    already_1p: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact stock llama.cpp `qwen4exp.cpp::graph_mtp` pre-FC norm & eh_proj."""
    B, T, _ = h_in.shape
    hc, D = cfg.hc_count, cfg.hidden_size
    if already_1p:
        h_n = (h_in.float() * torch.rsqrt(h_in.float().square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * w_hnorm.float()).to(h_in.dtype)
        e_n = (e_in.float() * torch.rsqrt(e_in.float().square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * w_enorm.float()).to(e_in.dtype)
    else:
        # One RMS over the full hc*D trunk residual (matches qwen4exp.cpp line 347!)
        h_n = _rms_norm_1p(h_in, w_hnorm, cfg.rms_norm_eps, group_size=None)
        e_n = _rms_norm_1p(e_in, w_enorm, cfg.rms_norm_eps, group_size=None)
    h_n = h_n.view(B, T, hc, D)
    e_n = e_n.unsqueeze(2).expand(B, T, hc, D)
    eh_in = torch.cat([e_n, h_n], dim=-1)  # [B, T, hc, 2*D]
    res_hc = F.linear(eh_in, w_eh).reshape(B, T, hc * D)
    return res_hc, eh_in


@torch.no_grad()
def _compute_trunk_final_res_fp(
    repo_id: str,
    wm: dict[str, str],
    cfg: Agnes31Config,
    ids: torch.Tensor,           # [N, T]
    ple_emb: torch.Tensor,       # [N, T, ple_embed_dim]
    work_tmp: Path,
    dev: torch.device,
    local_model_dir: Path | None = None,
    mb: int = 4,
) -> torch.Tensor:
    """Exact BF16 trunk forward producing post-final-layer `res_hc` [N, T, hc*D] (bf16 on CPU)."""
    N_tot, T = ids.shape
    D, hc = cfg.hidden_size, cfg.hc_count
    cos_rope, sin_rope = _yarn_rope_cos_sin(T, cfg, dev)
    mgr = ShardStreamManager(repo_id, wm, work_tmp, keep_shards=False, local_model_dir=local_model_dir)
    def _lkeys(il: int) -> list[str]:
        pr = f"model.language_model.layers.{il}."
        return [k for k in wm if k.startswith(pr) and "ngram_embedding.shard_" not in k]
    lfiles = [set(wm[k] for k in _lkeys(il)) for il in range(cfg.num_hidden_layers)]
    emb_f = wm["model.language_model.embed_tokens.weight"]
    last_u: dict[str, int] = {emb_f: -1}
    for il, fs in enumerate(lfiles):
        for fn in fs:
            last_u[fn] = il

    mgr.prefetch_files({emb_f} | lfiles[0])
    W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
    x0 = F.embedding(ids, W_emb)
    res_t = x0.unsqueeze(2).expand(N_tot, T, hc, D).reshape(N_tot, T, hc * D).contiguous()
    del W_emb, x0
    if last_u.get(emb_f, 999) <= -1:
        mgr.release_files({emb_f})

    for il in range(cfg.num_hidden_layers):
        if il + 1 < cfg.num_hidden_layers:
            mgr.prefetch_files(lfiles[il + 1])
        pr = f"model.language_model.layers.{il}."
        is_lin = cfg.is_linear(il)
        if il == cfg.ple_layer_0idx:
            ple_w = {
                "key_proj": mgr.get_tensor(pr + "ple.key_proj.weight", dev, torch.bfloat16),
                "value_proj": mgr.get_tensor(pr + "ple.value_proj.weight", dev, torch.bfloat16),
                "norm_key": mgr.get_tensor(pr + "ple.norm_key.weight", dev, torch.float32),
                "norm_query": mgr.get_tensor(pr + "ple.norm_query.weight", dev, torch.float32),
                "norm_conv": mgr.get_tensor(pr + "ple.norm_conv.weight", dev, torch.float32),
                "conv1d": mgr.get_tensor(pr + "ple.conv1d.weight", dev, torch.float32),
            }
            for s0 in range(0, N_tot, mb):
                s1 = min(N_tot, s0 + mb)
                res_t[s0:s1].copy_(_ple_forward(res_t[s0:s1].to(dev), ple_emb[s0:s1].to(dev), ple_w, cfg).cpu())
            del ple_w

        hc_an = mgr.get_tensor(pr + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_ad = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_au = mgr.get_tensor(pr + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_ai = mgr.get_tensor(pr + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        if is_lin:
            aw = {
                "in_proj_qkv": mgr.get_tensor(pr + "linear_attn.in_proj_qkv.weight", dev, torch.bfloat16),
                "in_proj_z": mgr.get_tensor(pr + "linear_attn.in_proj_z.weight", dev, torch.bfloat16),
                "in_proj_a": mgr.get_tensor(pr + "linear_attn.in_proj_a.weight", dev, torch.bfloat16),
                "in_proj_b": mgr.get_tensor(pr + "linear_attn.in_proj_b.weight", dev, torch.bfloat16),
                "conv1d": mgr.get_tensor(pr + "linear_attn.conv1d.weight", dev, torch.float32),
                "dt_bias": mgr.get_tensor(pr + "linear_attn.dt_bias", dev, torch.float32),
                "A_log": mgr.get_tensor(pr + "linear_attn.A_log", dev, torch.float32),
                "norm": mgr.get_tensor(pr + "linear_attn.norm.weight", dev, torch.float32),
                "out_proj": mgr.get_tensor(pr + "linear_attn.out_proj.weight", dev, torch.bfloat16),
            }
        else:
            aw = {
                "q_proj": mgr.get_tensor(pr + "self_attn.q_proj.weight", dev, torch.bfloat16),
                "k_proj": mgr.get_tensor(pr + "self_attn.k_proj.weight", dev, torch.bfloat16),
                "v_proj": mgr.get_tensor(pr + "self_attn.v_proj.weight", dev, torch.bfloat16),
                "o_proj": mgr.get_tensor(pr + "self_attn.o_proj.weight", dev, torch.bfloat16),
                "q_norm": mgr.get_tensor(pr + "self_attn.q_norm.weight", dev, torch.float32),
                "k_norm": mgr.get_tensor(pr + "self_attn.k_norm.weight", dev, torch.float32),
            }
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r = res_t[s0:s1].to(dev)
            mx, inj, _ = _hc_mix(r, hc_an, hc_ad, hc_au, hc_ai, cfg)
            ao = _gdn_forward(mx, aw, cfg) if is_lin else _qsa_forward(mx, aw, cos_rope, sin_rope, cfg)
            res_t[s0:s1].copy_(_hc_combine(r, ao, inj, cfg).cpu())
        del hc_an, hc_ad, hc_au, hc_ai, aw

        hc_fn = mgr.get_tensor(pr + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_fd = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_fu = mgr.get_tensor(pr + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_fi = mgr.get_tensor(pr + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        w_r = mgr.get_tensor(pr + "mlp.gate.weight", dev, torch.bfloat16)
        w_gu = mgr.get_tensor(pr + "mlp.experts.gate_up_proj", dev, torch.bfloat16)
        w_dn = mgr.get_tensor(pr + "mlp.experts.down_proj", dev, torch.bfloat16)
        w_sg = mgr.get_tensor(pr + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
        w_su = mgr.get_tensor(pr + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
        w_sd = mgr.get_tensor(pr + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
        w_sgi = mgr.get_tensor(pr + "mlp.shared_expert_gate.weight", dev, torch.bfloat16)
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r = res_t[s0:s1].to(dev)
            mx, inj, _ = _hc_mix(r, hc_fn, hc_fd, hc_fu, hc_fi, cfg)
            mo, _, _ = _moe_forward_batched(mx.reshape(-1, D), w_r, w_gu, w_dn, w_sg, w_su, w_sd, w_sgi, cfg)
            res_t[s0:s1].copy_(_hc_combine(r, mo.view(s1 - s0, T, D), inj, cfg).cpu())
        del hc_fn, hc_fd, hc_fu, hc_fi, w_r, w_gu, w_dn, w_sg, w_su, w_sd, w_sgi
        done_fs = {fn for fn in lfiles[il] if last_u.get(fn, 999) <= il}
        if done_fs:
            mgr.release_files(done_fs)
    mgr.close()
    torch.cuda.empty_cache()
    return res_t


@torch.no_grad()
def quantize_mtp_stage1(
    repo_id: str,
    out_gguf: Path,
    work_dir: Path,
    preset: str = "max-quality",
    n_calib: int = 128,
    seq_len: int = 512,
    local_model_dir: Path | None = None,
    shared_cache_dir: Path | None = None,
    ple_bf16_gguf: Path | None = None,
) -> list[Path]:
    """
    FiskQ V22.6 Stage 1 Standalone MTP Sidecar Exporter (100% stock llama.cpp `qwen4exp` MTP GGUF).
    Uses exact post-trunk BF16 `res_hc` (reused from `work_dir/layer_states.pt` if present) and
    shifted next-token embeddings `e_{t+1}` with full Kish-ESS + EB shrinkage + SwiGLU-eq + Blackwell solvers.
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import qwen4_v9_core as v9
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)

    work_dir.mkdir(parents=True, exist_ok=True)
    cache_root = shared_cache_dir if shared_cache_dir is not None else work_dir
    cache_root.mkdir(parents=True, exist_ok=True)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)

    if local_model_dir is not None and (local_model_dir / "config.json").exists():
        cfg_path = str(local_model_dir / "config.json")
        idx_path = str(local_model_dir / "model.safetensors.index.json")
        tok_src = str(local_model_dir)
    else:
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache_root / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(cache_root / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    if "mtp.fc_embedding.weight" not in wm:
        raise RuntimeError(f"Checkpoint {repo_id!r} contains no `mtp.*` weights — cannot export MTP sidecar!")

    tok, tok_meta = _load_tokenizer_metadata(tok_src, cache_root / "meta")
    pcfg = PRESET_CONFIG[preset]
    model_name = repo_id.split("/")[-1]
    il = cfg.num_hidden_layers
    D, hc = cfg.hidden_size, cfg.hc_count
    hc_dim = hc * D
    E, inter = cfg.num_experts, cfg.moe_intermediate_size

    # 1. Load train calibration tokens & exact post-trunk BF16 `res_fp`
    tok_pt = cache_root / f"calib_tokens_{n_calib}x{seq_len}.pt"
    if tok_pt.exists():
        calib_ids = torch.load(tok_pt, map_location="cpu", weights_only=True)
    else:
        calib_ids = build_stage1_calib_tokens(tok, n_seqs=n_calib, seq_len=seq_len, seed=42)
        torch.save(calib_ids, tok_pt)
    N_seq, T = calib_ids.shape

    res_trunk_fp = None
    state_pt = work_dir / "layer_states.pt"
    prog_pt = work_dir / "progress.json"
    if state_pt.exists() and prog_pt.exists():
        prog_j = json.loads(prog_pt.read_text(encoding="utf-8"))
        if int(prog_j.get("next_layer", -1)) == cfg.num_hidden_layers:
            st = torch.load(state_pt, map_location="cpu", weights_only=True)
            if tuple(st["res_fp"].shape) == (N_seq, T, hc_dim):
                res_trunk_fp = st["res_fp"]
                print(f"[MTP Stage 1] Reusing exact post-trunk BF16 res_fp ({tuple(res_trunk_fp.shape)}) from {state_pt}!", flush=True)
    mtp_train_res_pt = cache_root / f"mtp_train_res_fp_{N_seq}x{T}.pt"
    if res_trunk_fp is None and mtp_train_res_pt.exists():
        res_trunk_fp = torch.load(mtp_train_res_pt, map_location="cpu", weights_only=True)
        print(f"[MTP Stage 1] Loaded cached post-trunk BF16 res_fp from {mtp_train_res_pt.name}", flush=True)
    if res_trunk_fp is None:
        ple_cache_pt = cache_root / "ple_calib_cache.pt"
        if ple_cache_pt.exists():
            ple_emb = torch.load(ple_cache_pt, map_location="cpu", weights_only=False)["ple_emb"]
        else:
            ple_emb, _ = stream_gather_ple_calib(
                repo_id, wm, calib_ids, cfg, cache_root, keep_shards=False, local_model_dir=local_model_dir,
            )
        print(f"[MTP Stage 1] Computing exact BF16 trunk post-layer-{il - 1} hidden states ({N_seq}x{T})...", flush=True)
        res_trunk_fp = _compute_trunk_final_res_fp(
            repo_id, wm, cfg, calib_ids, ple_emb, cache_root / "_mtp_trunk_tmp", dev, local_model_dir=local_model_dir,
        )
        torch.save(res_trunk_fp, mtp_train_res_pt)

    # Shifted MTP inputs: pair (h_p, tok_{p+1}) for p = 0 .. T-2
    T_m = T - 1
    N_tok = N_seq * T_m
    h_in_cpu = res_trunk_fp[:, :-1, :].contiguous()
    ids_next = calib_ids[:, 1:].contiguous()
    mb = 8 if D <= 2560 else 4
    cos_rope, sin_rope = _yarn_rope_cos_sin(T_m, cfg, dev)

    # 2. Initialize single-file stock llama.cpp MTP GGUF writer
    plan = build_agnes31_mtp_tensor_plan(cfg, preset)
    kvs = build_agnes31_kv_list(
        cfg, {}, tok_meta, pcfg["label"], pcfg["file_type"], model_name=model_name, mtp_only=True,
    )
    writer = ResumableSplitGGUFWriter(out_gguf, plan, kvs, split_count=1, resume=False)

    mgr = ShardStreamManager(repo_id, wm, work_dir / "_mtp_shard_tmp", keep_shards=False, local_model_dir=local_model_dir)
    mtp_files = {wm[k] for k in wm if k.startswith("mtp.")} | {
        wm["model.language_model.embed_tokens.weight"],
        wm["lm_head.weight"],
    }
    mgr.prefetch_files(mtp_files)

    def _quant_dense_q8(name: str, W_bf: torch.Tensor, H_diag: torch.Tensor) -> torch.Tensor:
        raw, wq = eng_q32.quantize_imatrix("Q8_0", W_bf.to(dev), H_diag.to(dev), n_iter=1)
        writer.write_bytes(name, raw)
        return wq.to(torch.bfloat16)

    # 3. Quantize token_embd.weight (Q8_0 with anti-clipping guard)
    W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
    W_emb_q = torch.empty_like(W_emb)
    raw_emb_parts = []
    ones_d = torch.ones(D, device=dev, dtype=torch.float32)
    for r0 in range(0, cfg.vocab_size, 16384):
        r1 = min(cfg.vocab_size, r0 + 16384)
        rw, wq = eng_q32.quantize_imatrix("Q8_0", W_emb[r0:r1].to(dev), ones_d, n_iter=1)
        raw_emb_parts.append(rw.cpu())
        W_emb_q[r0:r1] = wq.cpu()
    writer.write_bytes("token_embd.weight", torch.cat(raw_emb_parts, dim=0))
    del raw_emb_parts

    e_fp_cpu = F.embedding(ids_next, W_emb)
    e_q_cpu = F.embedding(ids_next, W_emb_q)
    del W_emb, W_emb_q

    # 4. MTP pre-FC norms & eh_proj ([fc_embedding | fc_hidden])
    w_enorm = mgr.get_tensor("mtp.pre_fc_norm_embedding.weight", dev, torch.float32)
    w_hnorm = mgr.get_tensor("mtp.pre_fc_norm_hidden.weight", dev, torch.float32)
    w_eh = torch.cat([
        mgr.get_tensor("mtp.fc_embedding.weight", dev, torch.bfloat16),
        mgr.get_tensor("mtp.fc_hidden.weight", dev, torch.bfloat16),
    ], dim=1).contiguous()
    writer.write_unquantized(f"blk.{il}.nextn.enorm.weight", 1.0 + w_enorm)
    writer.write_unquantized(f"blk.{il}.nextn.hnorm.weight", 1.0 + w_hnorm)

    hd_eh = torch.zeros((2 * D,), device=dev, dtype=torch.float32)
    res_fp_cpu = torch.empty((N_seq, T_m, hc_dim), dtype=torch.bfloat16)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp, eh_in = _mtp_eh_proj_forward(h_in_cpu[s0:s1].to(dev), e_fp_cpu[s0:s1].to(dev), w_enorm, w_hnorm, w_eh, cfg)
        res_fp_cpu[s0:s1].copy_(rfp.cpu())
        hd_eh.add_(eh_in.float().square().sum(dim=(0, 1, 2)))
    hd_eh.div_(float(N_tok * hc)).clamp_min_(1e-8)
    w_eh_q = _quant_dense_q8(f"blk.{il}.nextn.eh_proj.weight", w_eh, hd_eh)

    res_q_cpu = torch.empty((N_seq, T_m, hc_dim), dtype=torch.bfloat16)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq, _ = _mtp_eh_proj_forward(h_in_cpu[s0:s1].to(dev), e_q_cpu[s0:s1].to(dev), w_enorm, w_hnorm, w_eh_q, cfg)
        res_q_cpu[s0:s1].copy_(rq.cpu())
    del h_in_cpu, e_fp_cpu, e_q_cpu, w_enorm, w_hnorm, w_eh, w_eh_q

    # 5. MTP Block QSA Attention + HC-Attn
    pm = "mtp.layers.0."
    hc_a_norm = mgr.get_tensor(pm + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
    hc_a_dn = mgr.get_tensor(pm + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
    hc_a_up = mgr.get_tensor(pm + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
    hc_a_inj = mgr.get_tensor(pm + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)

    iqk = mgr.get_tensor(pm + "self_attn.indexer.index_qk_proj.weight", dev, torch.bfloat16)
    q_idx_rows = cfg.indexer_n_heads * cfg.indexer_head_dim
    attn_w = {
        "q_proj": mgr.get_tensor(pm + "self_attn.q_proj.weight", dev, torch.bfloat16),
        "k_proj": mgr.get_tensor(pm + "self_attn.k_proj.weight", dev, torch.bfloat16),
        "v_proj": mgr.get_tensor(pm + "self_attn.v_proj.weight", dev, torch.bfloat16),
        "o_proj": mgr.get_tensor(pm + "self_attn.o_proj.weight", dev, torch.bfloat16),
        "q_norm": mgr.get_tensor(pm + "self_attn.q_norm.weight", dev, torch.float32),
        "k_norm": mgr.get_tensor(pm + "self_attn.k_norm.weight", dev, torch.float32),
        "idx_q": iqk[:q_idx_rows].contiguous(),
        "idx_k": iqk[q_idx_rows:].contiguous(),
        "idx_q_norm": mgr.get_tensor(pm + "self_attn.indexer.q_layernorm.weight", dev, torch.float32),
        "idx_k_norm": mgr.get_tensor(pm + "self_attn.indexer.k_layernorm.weight", dev, torch.float32),
    }
    del iqk

    hd_hca = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
    hd_hca_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
    hd_attn_in = torch.zeros((D,), device=dev, dtype=torch.float32)
    hd_attn_out = torch.zeros((cfg.num_attention_heads * cfg.head_dim,), device=dev, dtype=torch.float32)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev)
        mx, inj, xn = _hc_mix(rfp, hc_a_norm, hc_a_dn, hc_a_up, hc_a_inj, cfg)
        hd_hca.add_(xn.float().square().sum(dim=(0, 1)))
        hd_hca_up.add_(F.silu(F.linear(xn, hc_a_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
        hd_attn_in.add_(mx.float().square().sum(dim=(0, 1)))
        ao, pre_o = _qsa_forward(mx, attn_w, cos_rope, sin_rope, cfg, return_pre_out=True)
        hd_attn_out.add_(pre_o.float().square().sum(dim=(0, 1)))
        res_fp_cpu[s0:s1].copy_(_hc_combine(rfp, ao, inj, cfg).cpu())
    hd_hca.div_(N_tok).clamp_min_(1e-8)
    hd_hca_up.div_(N_tok).clamp_min_(1e-8)
    hd_attn_in.div_(N_tok).clamp_min_(1e-8)
    hd_attn_out.div_(N_tok).clamp_min_(1e-8)

    writer.write_unquantized(f"blk.{il}.hc_attn_norm.weight", 1.0 + hc_a_norm)
    hc_a_di_q = _quant_dense_q8(f"blk.{il}.hc_attn_down_inject.weight", torch.cat([hc_a_dn, hc_a_inj], dim=0), hd_hca)
    hc_a_dn_q, hc_a_inj_q = hc_a_di_q[:cfg.hc_lowrank], hc_a_di_q[cfg.hc_lowrank:]
    hc_a_up_q = _quant_dense_q8(f"blk.{il}.hc_attn_up.weight", hc_a_up, hd_hca_up)

    attn_w_q = dict(attn_w)
    attn_w_q["q_proj"] = _quant_dense_q8(f"blk.{il}.attn_q.weight", attn_w["q_proj"], hd_attn_in)
    writer.write_unquantized(f"blk.{il}.attn_k.weight", attn_w["k_proj"])
    writer.write_unquantized(f"blk.{il}.attn_v.weight", attn_w["v_proj"])
    attn_w_q["o_proj"] = _quant_dense_q8(f"blk.{il}.attn_output.weight", attn_w["o_proj"], hd_attn_out)
    writer.write_unquantized(f"blk.{il}.attn_q_norm.weight", 1.0 + attn_w["q_norm"])
    writer.write_unquantized(f"blk.{il}.attn_k_norm.weight", 1.0 + attn_w["k_norm"])
    writer.write_unquantized(f"blk.{il}.indexer.q_proj.weight", attn_w["idx_q"])
    writer.write_unquantized(f"blk.{il}.indexer.k_proj.weight", attn_w["idx_k"])
    writer.write_unquantized(f"blk.{il}.indexer.q_norm.weight", 1.0 + attn_w["idx_q_norm"])
    writer.write_unquantized(f"blk.{il}.indexer.k_norm.weight", 1.0 + attn_w["idx_k_norm"])

    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq = res_q_cpu[s0:s1].to(dev)
        mx, inj, _ = _hc_mix(rq, hc_a_norm, hc_a_dn_q, hc_a_up_q, hc_a_inj_q, cfg)
        ao = _qsa_forward(mx, attn_w_q, cos_rope, sin_rope, cfg)
        res_q_cpu[s0:s1].copy_(_hc_combine(rq, ao, inj, cfg).cpu())
    del hc_a_norm, hc_a_dn, hc_a_up, hc_a_inj, hc_a_dn_q, hc_a_up_q, hc_a_inj_q, attn_w, attn_w_q

    # 6. MTP Block 256E MoE + HC-FFN (full FiskQ Kish-ESS + EB-shrunk + SwiGLU-eq + Blackwell solvers!)
    hc_f_norm = mgr.get_tensor(pm + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
    hc_f_dn = mgr.get_tensor(pm + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
    hc_f_up = mgr.get_tensor(pm + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
    hc_f_inj = mgr.get_tensor(pm + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
    w_router = mgr.get_tensor(pm + "mlp.gate.weight", dev, torch.float32)
    w_sh_gate = mgr.get_tensor(pm + "mlp.shared_expert_gate.weight", dev, torch.float32)
    w_sh_g = mgr.get_tensor(pm + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
    w_sh_u = mgr.get_tensor(pm + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
    w_sh_d = mgr.get_tensor(pm + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
    w_gu = mgr.get_tensor(pm + "mlp.experts.gate_up_proj", dev, torch.bfloat16)
    w_dn = mgr.get_tensor(pm + "mlp.experts.down_proj", dev, torch.bfloat16)

    x_ffn_fp = torch.empty((N_seq, T_m, D), dtype=torch.bfloat16)
    x_ffn_q = torch.empty((N_seq, T_m, D), dtype=torch.bfloat16)
    inj_fp_all = torch.empty((N_seq, T_m, hc), dtype=torch.bfloat16)
    hd_hcf = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
    hd_hcf_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
    act_var_ffn = torch.zeros((D,), device=dev, dtype=torch.float32)

    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev)
        m_fp, inj_fp, xn_fp = _hc_mix(rfp, hc_f_norm, hc_f_dn, hc_f_up, hc_f_inj, cfg)
        x_ffn_fp[s0:s1].copy_(m_fp.cpu())
        inj_fp_all[s0:s1].copy_(inj_fp.cpu())
        hd_hcf.add_(xn_fp.float().square().sum(dim=(0, 1)))
        hd_hcf_up.add_(F.silu(F.linear(xn_fp, hc_f_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
        act_var_ffn.add_(m_fp.float().square().sum(dim=(0, 1)))
    hd_hcf.div_(N_tok).clamp_min_(1e-8)
    hd_hcf_up.div_(N_tok).clamp_min_(1e-8)
    act_var_ffn.div_(N_tok).clamp_min_(1e-8)

    # Exact untouched BF16 teacher MoE forward FIRST
    xfp_2d_orig = x_ffn_fp.view(N_tok, D).to(dev)
    y_ffn_fp, _, _ = _moe_forward_batched(xfp_2d_orig, w_router, w_gu, w_dn, w_sh_g, w_sh_u, w_sh_d, w_sh_gate, cfg)
    y_ffn_fp_3d = y_ffn_fp.view(N_seq, T_m, D)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev)
        res_fp_cpu[s0:s1].copy_(_hc_combine(rfp, y_ffn_fp_3d[s0:s1], inj_fp_all[s0:s1].to(dev), cfg).cpu())
    del y_ffn_fp, y_ffn_fp_3d, inj_fp_all

    # 100%-invariant all-expert HC-FFN smoothing
    s_ffn, alpha_f, _ = v9.select_smooth_scale(act_var_ffn, w_gu.reshape(-1, D))
    s_hc = s_ffn.repeat(hc)
    g_hcf_new = (1.0 + hc_f_norm) / s_hc
    hc_f_norm = g_hcf_new - 1.0
    hc_f_dn_f32 = hc_f_dn.float() * s_hc[None, :]
    hc_f_inj_f32 = hc_f_inj.float() * s_hc[None, :]
    hd_hcf = hd_hcf / s_hc.square().clamp_min(1e-12)
    w_sh_g_f32 = w_sh_g.float() * s_ffn[None, :]
    w_sh_u_f32 = w_sh_u.float() * s_ffn[None, :]
    w_router.copy_(w_router * s_ffn[None, :])
    w_sh_gate.copy_(w_sh_gate * s_ffn[None, :])
    xfp_2d = (xfp_2d_orig.float() / s_ffn[None, :]).contiguous()
    del xfp_2d_orig

    writer.write_unquantized(f"blk.{il}.hc_ffn_norm.weight", g_hcf_new)
    hc_f_di_q = _quant_dense_q8(f"blk.{il}.hc_ffn_down_inject.weight", torch.cat([hc_f_dn_f32, hc_f_inj_f32], dim=0), hd_hcf)
    hc_f_dn_q, hc_f_inj_q = hc_f_di_q[:cfg.hc_lowrank], hc_f_di_q[cfg.hc_lowrank:]
    hc_f_up_q = _quant_dense_q8(f"blk.{il}.hc_ffn_up.weight", hc_f_up, hd_hcf_up)
    writer.write_unquantized(f"blk.{il}.ffn_gate_inp.weight", w_router)
    writer.write_unquantized(f"blk.{il}.ffn_gate_inp_shexp.weight", w_sh_gate.reshape(-1))
    del hc_f_dn_f32, hc_f_inj_f32

    inj_q_all = torch.empty((N_seq, T_m, hc), dtype=torch.bfloat16)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq = res_q_cpu[s0:s1].to(dev)
        m_q, inj_q, _ = _hc_mix(rq, hc_f_norm, hc_f_dn_q, hc_f_up_q, hc_f_inj_q, cfg)
        x_ffn_q[s0:s1].copy_(m_q.cpu())
        inj_q_all[s0:s1].copy_(inj_q.cpu())
    xq_2d = x_ffn_q.view(N_tok, D).to(dev)

    hd_ffn_q = xq_2d.float().square().mean(dim=0).clamp_min(1e-8)
    sh_act_fp = F.silu(F.linear(xfp_2d, w_sh_g_f32)) * F.linear(xfp_2d, w_sh_u_f32)
    sh_rms = sh_act_fp.square().mean(dim=0).sqrt()
    _, w_sh_u_f32, w_sh_d_f32 = v11.equalize_swiglu_up_down(sh_rms, w_sh_u_f32, w_sh_d.float(), clamp_range=(0.50, 2.0))
    del sh_act_fp, sh_rms
    w_sh_g_q = _quant_dense_q8(f"blk.{il}.ffn_gate_shexp.weight", w_sh_g_f32, hd_ffn_q)
    w_sh_u_q = _quant_dense_q8(f"blk.{il}.ffn_up_shexp.weight", w_sh_u_f32, hd_ffn_q)
    sh_act_q = F.silu(F.linear(xq_2d, w_sh_g_q)) * F.linear(xq_2d, w_sh_u_q)
    hd_sh_d = sh_act_q.float().square().mean(dim=0).clamp_min(1e-8)
    w_sh_d_q = _quant_dense_q8(f"blk.{il}.ffn_down_shexp.weight", w_sh_d_f32, hd_sh_d)
    del sh_act_q, w_sh_g_f32, w_sh_u_f32, w_sh_d_f32

    H_glob = (xq_2d.float().T @ xq_2d.float()) / float(N_tok)
    H_glob_fq = (xfp_2d.T @ xq_2d.float()) / float(N_tok)
    norm2_glob_fp = xfp_2d.square().sum() / float(N_tok)
    H_glob_reg, H_glob_d, H_glob_eff_raw = v9.qronos_regularize_hessian_pair(
        H_glob, H_glob_fq, norm2_glob_fp, 1, alpha_off=0.02, percdamp=0.02, qronos_beta_max=0.35,
    )
    H_glob_eff = H_glob_eff_raw if H_glob_eff_raw is not None else H_glob_reg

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

    exp_fmt = str(pcfg["edge_gu"])
    down_fmt = str(pcfg["down"])
    sw_gu = int(pcfg["sweeps"])
    bpb_gu = GGML_SPEC[FMT_TO_GGML[exp_fmt]][1]
    bpb_dn = GGML_SPEC[FMT_TO_GGML[down_fmt]][1]
    raw_gate_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
    raw_up_all = torch.empty((E, inter, D // 256, bpb_gu), dtype=torch.uint8)
    raw_down_all = torch.empty((E, D, inter // 32, bpb_dn), dtype=torch.uint8)
    eye_dn = torch.eye(inter, device=dev, dtype=torch.float32)

    exp_bs = 32
    for e0 in range(0, E, exp_bs):
        e1 = min(E, e0 + exp_bs)
        B_e = e1 - e0
        wgu_b = w_gu[e0:e1]
        wdn_b = w_dn[e0:e1].float().clone()
        W_g_b = (wgu_b[:, :inter, :].float() * s_ffn[None, None, :]).contiguous()
        W_u_b = (wgu_b[:, inter:, :].float() * s_ffn[None, None, :]).contiguous()

        xe_fp_sub: list[torch.Tensor | None] = [None] * B_e
        xe_q_sub: list[torch.Tensor | None] = [None] * B_e
        ess_sub: list[float] = [0.0] * B_e
        H_gu_stack = torch.empty((B_e, D, D), device=dev, dtype=torch.float32)
        Hd_gu_stack = torch.empty((B_e, D), device=dev, dtype=torch.float32)
        Heff_stack = torch.empty((B_e, D, D), device=dev, dtype=torch.float32)

        for bi in range(B_e):
            ei = e0 + bi
            cnt = counts_q[ei]
            if cnt >= 16:
                idx_t = tok_q[starts_q[ei]:starts_q[ei + 1]]
                w_aff = rw_q[starts_q[ei]:starts_q[ei + 1]].float().clamp_min(1e-6).square()
                p_aff = w_aff / w_aff.sum().clamp_min(1e-12)
                ess_t = 1.0 / (p_aff * p_aff).sum().clamp_min(1e-12)
                ess_f = min(float(cnt), float(ess_t.item())) if cnt < 256 else float(cnt)
                sw_t = p_aff.sqrt().unsqueeze(-1)
                xw_q = xq_2d.index_select(0, idx_t).float().mul_(sw_t)
                xw_fp = xfp_2d.index_select(0, idx_t).mul(sw_t)
                H_loc = xw_q.T @ xw_q
                H_fq_loc = xw_fp.T @ xw_q
                n2_loc = xw_fp.square().sum()
                lam = ess_f / (ess_f + 256.0)
                alpha_off_gu = min(0.20, 0.02 + 0.15 * (1.0 - lam))
                H_loc.mul_(lam).add_(H_glob, alpha=1.0 - lam)
                H_fq_loc.mul_(lam).add_(H_glob_fq, alpha=1.0 - lam)
                n2_mix = n2_loc * lam + norm2_glob_fp * (1.0 - lam)
                H_reg, H_d, H_eff = v9.qronos_regularize_hessian_pair(
                    H_loc, H_fq_loc, n2_mix, 1, alpha_off=alpha_off_gu, percdamp=0.015, qronos_beta_max=0.40,
                )
                H_gu_stack[bi].copy_(H_reg)
                Hd_gu_stack[bi].copy_(H_d)
                Heff_stack[bi].copy_(H_eff if H_eff is not None else H_reg)
                if ess_f >= 32.0:
                    a_eq = F.silu(xw_fp @ W_g_b[bi].T) * (xw_fp @ W_u_b[bi].T)
                    var_eq = a_eq.square().sum(dim=0).clamp_min(1e-12)
                    rms_eq = var_eq.sqrt()
                    med_eq = rms_eq.median().clamp_min(1e-6)
                    w_eq = ess_f / (ess_f + 128.0)
                    rms_shrunk = w_eq * rms_eq + (1.0 - w_eq) * med_eq
                    s_eq = (rms_shrunk / med_eq).pow(-0.25).clamp(0.50, 2.0)
                    ng32 = inter // 32
                    h0 = var_eq.view(1, ng32, 32).sum(dim=-1)
                    h1 = (var_eq * s_eq.square()).view(1, ng32, 32).sum(dim=-1)
                    e0_p = (wdn_b[bi].view(D, ng32, 32).abs().amax(dim=-1).square() * h0).sum()
                    wd_cand = wdn_b[bi] / s_eq[None, :]
                    e1_p = (wd_cand.view(D, ng32, 32).abs().amax(dim=-1).square() * h1).sum()
                    if float((e1_p - 0.995 * e0_p).item()) < 0.0:
                        W_u_b[bi].mul_(s_eq[:, None])
                        wdn_b[bi].copy_(wd_cand)
                xe_fp_sub[bi] = xw_fp
                xe_q_sub[bi] = xw_q
                ess_sub[bi] = ess_f
            else:
                H_gu_stack[bi].copy_(H_glob_reg)
                Hd_gu_stack[bi].copy_(H_glob_d)
                Heff_stack[bi].copy_(H_glob_eff)

        C_g_stack = torch.bmm(W_g_b, Heff_stack)
        C_u_stack = torch.bmm(W_u_b, Heff_stack)
        caches_e, layout_e = eng.prepare_projection_cache_batch(H_gu_stack, (exp_fmt,))
        h24_shared: dict[str, torch.Tensor] = {}
        rg, qg = v9.qronos_iq_alt_refine_batch(
            eng, exp_fmt, list(W_g_b.unbind(0)), list(H_gu_stack.unbind(0)), list(Hd_gu_stack.unbind(0)),
            list(C_g_stack.unbind(0)), caches_e, sweeps=sw_gu, layout=layout_e, refine_passes=1, h24_cache=h24_shared,
        )
        rg, qg, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, rg, qg, H_gu_stack, C_g_stack)
        ru, qu = v9.qronos_iq_alt_refine_batch(
            eng, exp_fmt, list(W_u_b.unbind(0)), list(H_gu_stack.unbind(0)), list(Hd_gu_stack.unbind(0)),
            list(C_u_stack.unbind(0)), caches_e, sweeps=sw_gu, layout=layout_e, refine_passes=1, h24_cache=h24_shared,
        )
        ru, qu, _ = v9.refit_superblock_d_batch_inplace(exp_fmt, ru, qu, H_gu_stack, C_u_stack)
        raw_gate_all[e0:e1].copy_(rg.cpu())
        raw_up_all[e0:e1].copy_(ru.cpu())
        w_gu[e0:e1, :inter, :].copy_(qg.to(torch.bfloat16))
        w_gu[e0:e1, inter:, :].copy_(qu.to(torch.bfloat16))

        H_dn_list, H_dn_fq_list = [], []
        for bi in range(B_e):
            ess_i = ess_sub[bi]
            if ess_i >= 16.0:
                a_q = F.silu(xe_q_sub[bi] @ qg[bi].T) * (xe_q_sub[bi] @ qu[bi].T)
                a_fp = F.silu(xe_fp_sub[bi] @ W_g_b[bi].T) * (xe_fp_sub[bi] @ W_u_b[bi].T)
                H_d_raw = a_q.T @ a_q
                H_dfq_raw = a_fp.T @ a_q
                n2_dn = a_fp.square().sum()
                alpha_off_dn = max(0.04, min(0.35, float(inter) / (float(inter) + 4.0 * ess_i)))
                H_d_reg, _, H_d_eff = v9.qronos_regularize_hessian_pair(
                    H_d_raw, H_dfq_raw, n2_dn, 1, alpha_off=alpha_off_dn, percdamp=0.02, qronos_beta_max=0.35,
                )
                rel_dn = ess_i / (ess_i + 128.0)
                H_d_tgt = H_d_reg + rel_dn * ((H_d_eff if H_d_eff is not None else H_d_reg) - H_d_reg)
                H_dn_list.append(H_d_reg)
                H_dn_fq_list.append(H_d_tgt)
            else:
                H_dn_list.append(eye_dn)
                H_dn_fq_list.append(eye_dn)
        rd, qd = eng_q32.quantize_hessian_cdvp_batch(
            down_fmt, wdn_b, torch.stack(H_dn_list), H_fq_b=torch.stack(H_dn_fq_list), gptaq_beta=0.25, sweeps=4,
        )
        raw_down_all[e0:e1].copy_(rd.cpu())
        w_dn[e0:e1].copy_(qd)

    writer.write_bytes(f"blk.{il}.ffn_gate_exps.weight", raw_gate_all)
    writer.write_bytes(f"blk.{il}.ffn_up_exps.weight", raw_up_all)
    writer.write_bytes(f"blk.{il}.ffn_down_exps.weight", raw_down_all)
    del raw_gate_all, raw_up_all, raw_down_all

    # Student post-MoE residual
    y_ffn_q, _, _ = _moe_forward_batched(xq_2d, w_router, w_gu, w_dn, w_sh_g_q, w_sh_u_q, w_sh_d_q, w_sh_gate, cfg)
    y_ffn_q_3d = y_ffn_q.view(N_seq, T_m, D)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq = res_q_cpu[s0:s1].to(dev)
        res_q_cpu[s0:s1].copy_(_hc_combine(rq, y_ffn_q_3d[s0:s1], inj_q_all[s0:s1].to(dev), cfg).cpu())
    res_cos = float(F.cosine_similarity(res_fp_cpu[:8].float().flatten(), res_q_cpu[:8].float().flatten(), dim=0).item())
    print(f"[MTP Stage 1] blk.{il} QSA+MoE ({exp_fmt}+{down_fmt}) | sm_alpha={alpha_f:.2f} | res_cos={res_cos:.5f}", flush=True)
    del w_gu, w_dn, w_router, w_sh_g_q, w_sh_u_q, w_sh_d_q, w_sh_gate, xq_2d, xfp_2d, y_ffn_q, y_ffn_q_3d, inj_q_all
    torch.cuda.empty_cache()

    # 7. MTP Output HC Head (`blk.{il}.nextn.hc_head_*`) + `output.weight` (with 100%-invariant smoothing!)
    lm_head_fmt = pcfg["lm_head"]
    ohc_norm = mgr.get_tensor("mtp.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
    ohc_dn = mgr.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
    ohc_up = mgr.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
    W_lm = mgr.get_tensor("lm_head.weight", "cpu", torch.bfloat16)

    hd_ohc = torch.zeros((hc_dim,), device=dev, dtype=torch.float32)
    hd_ohc_up = torch.zeros((cfg.hc_lowrank,), device=dev, dtype=torch.float32)
    act_var_lm = torch.zeros((D,), device=dev, dtype=torch.float32)
    h_fp_all = torch.empty((N_seq, T_m, D), dtype=torch.bfloat16)
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rfp = res_fp_cpu[s0:s1].to(dev)
        h_fp, _, xn_fp = _hc_mix(rfp, ohc_norm, ohc_dn, ohc_up, None, cfg)
        h_fp_all[s0:s1].copy_(h_fp.cpu())
        hd_ohc.add_(xn_fp.float().square().sum(dim=(0, 1)))
        hd_ohc_up.add_(F.silu(F.linear(xn_fp, ohc_dn) * (1.0 / hc)).float().square().sum(dim=(0, 1)))
        act_var_lm.add_(h_fp.float().square().sum(dim=(0, 1)))
    hd_ohc.div_(N_tok).clamp_min_(1e-8)
    hd_ohc_up.div_(N_tok).clamp_min_(1e-8)
    act_var_lm.div_(N_tok).clamp_min_(1e-8)

    s_lm, alpha_lm, _ = v9.select_smooth_scale(act_var_lm, W_lm[::16].to(dev), group_size=16)
    s_ohc = s_lm.repeat(hc)
    g_ohc_new = (1.0 + ohc_norm) / s_ohc
    ohc_norm_sm = g_ohc_new - 1.0
    ohc_dn_sm = ohc_dn.float() * s_ohc[None, :]
    hd_ohc_sm = hd_ohc / s_ohc.square().clamp_min(1e-12)
    print(f"[MTP Head] nextn.hc_head smoothing alpha={alpha_lm:.2f} | lm_head={lm_head_fmt}", flush=True)

    writer.write_unquantized(f"blk.{il}.nextn.hc_head_norm.weight", g_ohc_new)
    ohc_dn_q = _quant_dense_q8(f"blk.{il}.nextn.hc_head_down.weight", ohc_dn_sm, hd_ohc_sm)
    ohc_up_q = _quant_dense_q8(f"blk.{il}.nextn.hc_head_up.weight", ohc_up, hd_ohc_up)

    H_lm = torch.zeros((D, D), device=dev, dtype=torch.float32)
    H_lm_fq = torch.zeros((D, D), device=dev, dtype=torch.float32)
    norm2_lm_fp = 0.0
    for s0 in range(0, N_seq, mb):
        s1 = min(N_seq, s0 + mb)
        rq = res_q_cpu[s0:s1].to(dev)
        h_q, _, _ = _hc_mix(rq, ohc_norm_sm, ohc_dn_q, ohc_up_q, None, cfg)
        hf_2d = h_fp_all[s0:s1].to(dev).reshape(-1, D).float() / s_lm[None, :]
        hq_2d = h_q.reshape(-1, D).float()
        H_lm.addmm_(hq_2d.T, hq_2d)
        H_lm_fq.addmm_(hf_2d.T, hq_2d)
        norm2_lm_fp += float(hf_2d.square().sum().item())
    del h_fp_all

    if lm_head_fmt == "Q8_0":
        hd_lm = (H_lm.diagonal() / float(max(1, N_tok))).clamp_min(1e-8)
        raw_lm_chunks = []
        for r0 in range(0, cfg.vocab_size, 8192):
            r1 = min(cfg.vocab_size, r0 + 8192)
            Wc = W_lm[r0:r1].to(dev, dtype=torch.float32) * s_lm[None, :]
            rc, _ = eng_q32.quantize_imatrix("Q8_0", Wc, hd_lm, n_iter=2)
            raw_lm_chunks.append(rc.cpu())
        writer.write_bytes("output.weight", torch.cat(raw_lm_chunks, dim=0))
    else:
        H_lm_reg, H_lm_d, H_lm_eff = v9.qronos_regularize_hessian_pair(
            H_lm, H_lm_fq, norm2_lm_fp, N_tok, alpha_off=0.02, percdamp=0.01, qronos_beta_max=0.45,
        )
        h_lm_cache = eng.prepare_projection_cache(H_lm_reg, (lm_head_fmt,))
        raw_lm_chunks = []
        for r0 in range(0, cfg.vocab_size, 4096):
            r1 = min(cfg.vocab_size, r0 + 4096)
            Wc = W_lm[r0:r1].to(dev, dtype=torch.float32) * s_lm[None, :]
            C_t = Wc @ (H_lm_eff if H_lm_eff is not None else H_lm_reg)
            rc, qc = v9.qronos_refine_projection(eng, lm_head_fmt, Wc, H_lm_reg, H_lm_d, C_t, h_cache=h_lm_cache, refine_passes=1)
            rc, _, _ = v9.refit_superblock_d_inplace(lm_head_fmt, rc, qc, H_lm_reg, C_t, scale_passes=2, code_passes=1)
            raw_lm_chunks.append(rc.cpu())
        writer.write_bytes("output.weight", torch.cat(raw_lm_chunks, dim=0))

    writer.close()
    mgr.close()
    dt = time.perf_counter() - t0
    print(f"[MTP Stage 1 DONE] Wrote {out_gguf} ({out_gguf.stat().st_size / (1024 ** 3):.2f} GiB) in {dt:.1f}s!", flush=True)
    return writer.paths


@torch.no_grad()
def evaluate_mtp_blind_kl(
    repo_id: str,
    gguf_path: Path,
    cache_root: Path,
    n_per_domain: int = 8,
    seq_len: int = 512,
    local_model_dir: Path | None = None,
    ple_bf16_gguf: Path | None = None,
) -> dict[str, Any]:
    """
    Strictly disjoint Blind MTP KL, PPL, Top-1 & Top-3 Draft Agreement Evaluator.
    Compares quantized MTP sidecar GGUF against exact BF16 MTP teacher on `blind_eval_tokens.pt`.
    """
    from huggingface_hub import hf_hub_download
    import nvrtc_qk32 as qk32
    import sm120_deltanet as dn
    import sm120_gguf_qwen4_formats as q4f

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    dn._SM120DeltaNetKernels.get(dev)
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng_q32 = qk32.NVRTCQK32Engine.get(dev)
    cache_root.mkdir(parents=True, exist_ok=True)

    if local_model_dir is not None and (local_model_dir / "config.json").exists():
        cfg_path = str(local_model_dir / "config.json")
        idx_path = str(local_model_dir / "model.safetensors.index.json")
        tok_src = str(local_model_dir)
    else:
        cfg_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache_root / "meta"))
        idx_path = hf_hub_download(repo_id, "model.safetensors.index.json", cache_dir=str(cache_root / "meta"))
        tok_src = repo_id
    cfg = Agnes31Config(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    wm: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    tok, _ = _load_tokenizer_metadata(tok_src, cache_root / "meta")
    il = cfg.num_hidden_layers
    D, hc = cfg.hidden_size, cfg.hc_count

    eval_tok_pt = cache_root / "blind_eval_tokens.pt"
    if eval_tok_pt.exists():
        eval_splits: dict[str, torch.Tensor] = torch.load(eval_tok_pt, map_location="cpu", weights_only=True)
    else:
        eval_splits = build_blind_eval_tokens(tok, n_per_domain=n_per_domain, seq_len=seq_len)
        torch.save(eval_splits, eval_tok_pt)

    domain_names = sorted(eval_splits.keys())
    all_ids = torch.cat([eval_splits[k] for k in domain_names], dim=0)
    dom_slices: dict[str, tuple[int, int]] = {}
    cur = 0
    for k in domain_names:
        n_k = int(eval_splits[k].shape[0])
        dom_slices[k] = (cur, cur + n_k)
        cur += n_k
    N_tot, T = all_ids.shape
    T_m = T - 1
    mb = min(4, N_tot)
    cos_rope, sin_rope = _yarn_rope_cos_sin(T_m, cfg, dev)

    # 1. Exact BF16 trunk final `res_hc` on blind_eval_tokens (cached once!)
    mtp_blind_res_pt = cache_root / f"mtp_blind_res_fp_{N_tot}x{T}.pt"
    if mtp_blind_res_pt.exists():
        res_trunk_blind = torch.load(mtp_blind_res_pt, map_location="cpu", weights_only=True)
    else:
        eval_ple_pt = cache_root / "blind_eval_ple.pt"
        if eval_ple_pt.exists():
            ple_eval = torch.load(eval_ple_pt, map_location="cpu", weights_only=False)["ple_emb"]
        elif ple_bf16_gguf is not None and ple_bf16_gguf.exists() and (cache_root / "ple_calib_cache.pt").exists():
            ple_meta = torch.load(cache_root / "ple_calib_cache.pt", map_location="cpu", weights_only=False)["ple_meta"]
            ple_eval = _gather_ple_for_ids_from_local_gguf(ple_bf16_gguf, all_ids, ple_meta, cfg)
        else:
            ple_eval, _ = stream_gather_ple_calib(
                repo_id, wm, all_ids, cfg, cache_root / "_eval_ple_tmp", keep_shards=False, local_model_dir=local_model_dir,
            )
        print(f"[MTP EvalKL] Computing BF16 trunk final hidden states for blind eval ({N_tot}x{T})...", flush=True)
        res_trunk_blind = _compute_trunk_final_res_fp(
            repo_id, wm, cfg, all_ids, ple_eval, cache_root / "_mtp_eval_trunk_tmp", dev, local_model_dir=local_model_dir, mb=mb,
        )
        torch.save(res_trunk_blind, mtp_blind_res_pt)

    h_in_cpu = res_trunk_blind[:, :-1, :].contiguous()
    ids_next = all_ids[:, 1:].contiguous()       # MTP token input x_{p+1}
    targets_mtp = all_ids[:, 2:].contiguous()    # MTP predicts x_{p+2} from pos p=0..T-3

    # 2. Compute or load exact BF16 MTP Teacher top-256 + exact NLL (cached once!)
    mtp_teacher_pt = cache_root / f"mtp_blind_teacher_{N_tot}x{T}.pt"
    if mtp_teacher_pt.exists():
        t_cache = torch.load(mtp_teacher_pt, map_location="cpu", weights_only=True)
    else:
        print(f"[MTP EvalKL] Computing BF16 MTP teacher reference ({N_tot}x{T_m})...", flush=True)
        mgr = ShardStreamManager(repo_id, wm, cache_root / "_mtp_eval_tmp", keep_shards=False, local_model_dir=local_model_dir)
        W_emb = mgr.get_tensor("model.language_model.embed_tokens.weight", "cpu", torch.bfloat16)
        e_fp = F.embedding(ids_next, W_emb)
        del W_emb
        w_enorm = mgr.get_tensor("mtp.pre_fc_norm_embedding.weight", dev, torch.float32)
        w_hnorm = mgr.get_tensor("mtp.pre_fc_norm_hidden.weight", dev, torch.float32)
        w_eh = torch.cat([
            mgr.get_tensor("mtp.fc_embedding.weight", dev, torch.bfloat16),
            mgr.get_tensor("mtp.fc_hidden.weight", dev, torch.bfloat16),
        ], dim=1).contiguous()
        pm = "mtp.layers.0."
        hc_an = mgr.get_tensor(pm + "attn_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_ad = mgr.get_tensor(pm + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_au = mgr.get_tensor(pm + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_ai = mgr.get_tensor(pm + "attn_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        aw = {
            "q_proj": mgr.get_tensor(pm + "self_attn.q_proj.weight", dev, torch.bfloat16),
            "k_proj": mgr.get_tensor(pm + "self_attn.k_proj.weight", dev, torch.bfloat16),
            "v_proj": mgr.get_tensor(pm + "self_attn.v_proj.weight", dev, torch.bfloat16),
            "o_proj": mgr.get_tensor(pm + "self_attn.o_proj.weight", dev, torch.bfloat16),
            "q_norm": mgr.get_tensor(pm + "self_attn.q_norm.weight", dev, torch.float32),
            "k_norm": mgr.get_tensor(pm + "self_attn.k_norm.weight", dev, torch.float32),
        }
        hc_fn = mgr.get_tensor(pm + "mlp_hyper_connection.hc_norm.weight", dev, torch.float32)
        hc_fd = mgr.get_tensor(pm + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.bfloat16)
        hc_fu = mgr.get_tensor(pm + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
        hc_fi = mgr.get_tensor(pm + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.bfloat16)
        w_r = mgr.get_tensor(pm + "mlp.gate.weight", dev, torch.bfloat16)
        w_gu = mgr.get_tensor(pm + "mlp.experts.gate_up_proj", dev, torch.bfloat16)
        w_dn = mgr.get_tensor(pm + "mlp.experts.down_proj", dev, torch.bfloat16)
        w_sg = mgr.get_tensor(pm + "mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16)
        w_su = mgr.get_tensor(pm + "mlp.shared_expert.up_proj.weight", dev, torch.bfloat16)
        w_sd = mgr.get_tensor(pm + "mlp.shared_expert.down_proj.weight", dev, torch.bfloat16)
        w_sgi = mgr.get_tensor(pm + "mlp.shared_expert_gate.weight", dev, torch.bfloat16)
        ohc_n = mgr.get_tensor("mtp.hyper_connection_mixer.hc_norm.weight", dev, torch.float32)
        ohc_d = mgr.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight", dev, torch.bfloat16)
        ohc_u = mgr.get_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight", dev, torch.bfloat16)
        W_lm = mgr.get_tensor("lm_head.weight", dev, torch.bfloat16)

        K = 256
        top_idx = torch.empty((N_tot, T_m - 1, K), dtype=torch.int32)
        top_lp = torch.empty((N_tot, T_m - 1, K), dtype=torch.float16)
        tail_m = torch.empty((N_tot, T_m - 1), dtype=torch.float16)
        t_nll = torch.empty((N_tot, T_m - 1), dtype=torch.float32)
        for s0 in range(0, N_tot, mb):
            s1 = min(N_tot, s0 + mb)
            r, _ = _mtp_eh_proj_forward(h_in_cpu[s0:s1].to(dev), e_fp[s0:s1].to(dev), w_enorm, w_hnorm, w_eh, cfg)
            mx, inj, _ = _hc_mix(r, hc_an, hc_ad, hc_au, hc_ai, cfg)
            r = _hc_combine(r, _qsa_forward(mx, aw, cos_rope, sin_rope, cfg), inj, cfg)
            mx, inj, _ = _hc_mix(r, hc_fn, hc_fd, hc_fu, hc_fi, cfg)
            mo, _, _ = _moe_forward_batched(mx.reshape(-1, D), w_r, w_gu, w_dn, w_sg, w_su, w_sd, w_sgi, cfg)
            r = _hc_combine(r, mo.view(s1 - s0, T_m, D), inj, cfg)
            h_out, _, _ = _hc_mix(r, ohc_n, ohc_d, ohc_u, None, cfg)
            logits = F.linear(h_out[:, :-1, :], W_lm).float()
            lp = F.log_softmax(logits, dim=-1)
            tv, ti = torch.topk(lp, K, dim=-1)
            top_idx[s0:s1].copy_(ti.to(torch.int32).cpu())
            top_lp[s0:s1].copy_(tv.to(torch.float16).cpu())
            tail_m[s0:s1].copy_((1.0 - tv.exp().sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu())
            tgt = targets_mtp[s0:s1].to(dev)
            t_nll[s0:s1].copy_(-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu())
        mgr.close()
        t_cache = {"top_idx": top_idx, "top_lp": top_lp, "tail_m": tail_m, "teacher_nll": t_nll}
        torch.save(t_cache, mtp_teacher_pt)
        del w_enorm, w_hnorm, w_eh, hc_an, hc_ad, hc_au, hc_ai, aw, hc_fn, hc_fd, hc_fu, hc_fi, w_r, w_gu, w_dn, w_sg, w_su, w_sd, w_sgi, ohc_n, ohc_d, ohc_u, W_lm
        torch.cuda.empty_cache()

    # 3. Evaluate Quantized MTP Sidecar GGUF!
    rdr = SplitGGUFReader(gguf_path)
    W_emb_q = rdr.read_tensor("token_embd.weight", dev, eng, eng_q32, torch.bfloat16).cpu()
    e_q = F.embedding(ids_next, W_emb_q)
    del W_emb_q

    w_enorm_q = rdr.read_tensor(f"blk.{il}.nextn.enorm.weight", dev, eng, eng_q32, torch.float32)
    w_hnorm_q = rdr.read_tensor(f"blk.{il}.nextn.hnorm.weight", dev, eng, eng_q32, torch.float32)
    w_eh_q = rdr.read_tensor(f"blk.{il}.nextn.eh_proj.weight", dev, eng, eng_q32, torch.bfloat16)

    hc_an_q = rdr.read_tensor(f"blk.{il}.hc_attn_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
    hc_adi_q = rdr.read_tensor(f"blk.{il}.hc_attn_down_inject.weight", dev, eng, eng_q32, torch.bfloat16)
    hc_ad_q, hc_ai_q = hc_adi_q[:cfg.hc_lowrank], hc_adi_q[cfg.hc_lowrank:]
    hc_au_q = rdr.read_tensor(f"blk.{il}.hc_attn_up.weight", dev, eng, eng_q32, torch.bfloat16)
    aw_q = {
        "q_proj": rdr.read_tensor(f"blk.{il}.attn_q.weight", dev, eng, eng_q32, torch.bfloat16),
        "k_proj": rdr.read_tensor(f"blk.{il}.attn_k.weight", dev, eng, eng_q32, torch.bfloat16),
        "v_proj": rdr.read_tensor(f"blk.{il}.attn_v.weight", dev, eng, eng_q32, torch.bfloat16),
        "o_proj": rdr.read_tensor(f"blk.{il}.attn_output.weight", dev, eng, eng_q32, torch.bfloat16),
        "q_norm": rdr.read_tensor(f"blk.{il}.attn_q_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0,
        "k_norm": rdr.read_tensor(f"blk.{il}.attn_k_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0,
    }
    hc_fn_q = rdr.read_tensor(f"blk.{il}.hc_ffn_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
    hc_fdi_q = rdr.read_tensor(f"blk.{il}.hc_ffn_down_inject.weight", dev, eng, eng_q32, torch.bfloat16)
    hc_fd_q, hc_fi_q = hc_fdi_q[:cfg.hc_lowrank], hc_fdi_q[cfg.hc_lowrank:]
    hc_fu_q = rdr.read_tensor(f"blk.{il}.hc_ffn_up.weight", dev, eng, eng_q32, torch.bfloat16)
    w_rq = rdr.read_tensor(f"blk.{il}.ffn_gate_inp.weight", dev, eng, eng_q32, torch.bfloat16)
    w_gu_q = rdr.read_gate_up_bf16(
        f"blk.{il}.ffn_gate_exps.weight", f"blk.{il}.ffn_up_exps.weight",
        dev, eng, eng_q32, cfg.num_experts, cfg.moe_intermediate_size, D,
    )
    w_dn_q = rdr.read_tensor(f"blk.{il}.ffn_down_exps.weight", dev, eng, eng_q32, torch.bfloat16)
    w_sg_q = rdr.read_tensor(f"blk.{il}.ffn_gate_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
    w_su_q = rdr.read_tensor(f"blk.{il}.ffn_up_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
    w_sd_q = rdr.read_tensor(f"blk.{il}.ffn_down_shexp.weight", dev, eng, eng_q32, torch.bfloat16)
    w_sgi_q = rdr.read_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", dev, eng, eng_q32, torch.bfloat16).view(1, D)
    ohc_nq = rdr.read_tensor(f"blk.{il}.nextn.hc_head_norm.weight", dev, eng, eng_q32, torch.float32) - 1.0
    ohc_dq = rdr.read_tensor(f"blk.{il}.nextn.hc_head_down.weight", dev, eng, eng_q32, torch.bfloat16)
    ohc_uq = rdr.read_tensor(f"blk.{il}.nextn.hc_head_up.weight", dev, eng, eng_q32, torch.bfloat16)
    W_lm_q = rdr.read_tensor("output.weight", dev, eng, eng_q32, torch.bfloat16)
    rdr.close()

    top_idx_t = t_cache["top_idx"]
    top_lp_t = t_cache["top_lp"]
    tail_m_t = t_cache["tail_m"]
    t_nll_all = t_cache["teacher_nll"]

    kl_tok = torch.empty((N_tot, T_m - 1), dtype=torch.float32)
    q_nll = torch.empty((N_tot, T_m - 1), dtype=torch.float32)
    top1_ok = torch.empty((N_tot, T_m - 1), dtype=torch.float32)
    top3_ok = torch.empty((N_tot, T_m - 1), dtype=torch.float32)

    for s0 in range(0, N_tot, mb):
        s1 = min(N_tot, s0 + mb)
        r, _ = _mtp_eh_proj_forward(h_in_cpu[s0:s1].to(dev), e_q[s0:s1].to(dev), w_enorm_q, w_hnorm_q, w_eh_q, cfg, already_1p=True)
        mx, inj, _ = _hc_mix(r, hc_an_q, hc_ad_q, hc_au_q, hc_ai_q, cfg)
        r = _hc_combine(r, _qsa_forward(mx, aw_q, cos_rope, sin_rope, cfg), inj, cfg)
        mx, inj, _ = _hc_mix(r, hc_fn_q, hc_fd_q, hc_fu_q, hc_fi_q, cfg)
        mo, _, _ = _moe_forward_batched(mx.reshape(-1, D), w_rq, w_gu_q, w_dn_q, w_sg_q, w_su_q, w_sd_q, w_sgi_q, cfg)
        r = _hc_combine(r, mo.view(s1 - s0, T_m, D), inj, cfg)
        h_out, _, _ = _hc_mix(r, ohc_nq, ohc_dq, ohc_uq, None, cfg)
        logits_q = F.linear(h_out[:, :-1, :], W_lm_q).float()
        lp_q = F.log_softmax(logits_q, dim=-1)

        ti = top_idx_t[s0:s1].to(dev, dtype=torch.long)
        tlp = top_lp_t[s0:s1].to(dev, dtype=torch.float32)
        tm = tail_m_t[s0:s1].to(dev, dtype=torch.float32)
        qlp_k = lp_q.gather(-1, ti)
        q_tail = (1.0 - qlp_k.exp().sum(dim=-1)).clamp_min(1e-7)
        kl_b = (tlp.exp() * (tlp - qlp_k)).sum(dim=-1) + tm * (tm.clamp_min(1e-7).log() - q_tail.log())
        kl_tok[s0:s1].copy_(kl_b.clamp_min(0.0).cpu())

        tgt = targets_mtp[s0:s1].to(dev)
        q_nll[s0:s1].copy_(-lp_q.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu())
        q_top1 = logits_q.argmax(dim=-1)
        t_top1 = ti[:, :, 0]
        t_top3 = ti[:, :, :3]
        top1_ok[s0:s1].copy_((q_top1 == t_top1).float().cpu())
        top3_ok[s0:s1].copy_((q_top1.unsqueeze(-1) == t_top3).any(dim=-1).float().cpu())

    report: dict[str, Any] = {"gguf": str(gguf_path), "type": "mtp_sidecar", "domains": {}}
    kls = []
    print("\n================ BLIND MTP KL EVALUATION ================", flush=True)
    for dom in domain_names:
        a, b = dom_slices[dom]
        kl_d = float(kl_tok[a:b].mean().item())
        ppl_t = float(math.exp(float(t_nll_all[a:b].mean().item())))
        ppl_q = float(math.exp(float(q_nll[a:b].mean().item())))
        t1 = float(top1_ok[a:b].mean().item()) * 100.0
        t3 = float(top3_ok[a:b].mean().item()) * 100.0
        kls.append(kl_d)
        report["domains"][dom] = {
            "kl": round(kl_d, 6), "ppl_quant": round(ppl_q, 4), "ppl_bf16": round(ppl_t, 4),
            "delta_ppl": round(ppl_q - ppl_t, 4), "top1_agree_pct": round(t1, 3), "top3_agree_pct": round(t3, 3),
        }
        print(
            f"  {dom:15s} | MTP KL={kl_d:.5f} | PPL={ppl_q:.3f} (ref {ppl_t:.3f}, dPPL={ppl_q - ppl_t:+.3f}) | "
            f"Top1={t1:.2f}% | Top3={t3:.2f}%",
            flush=True,
        )
    mean_kl = float(sum(kls) / max(1, len(kls)))
    report["mean_kl"] = round(mean_kl, 6)
    report["eval_sec"] = round(time.perf_counter() - t0, 1)
    print(f"  MEAN MTP KL     | {mean_kl:.5f} ({report['eval_sec']:.1f}s)", flush=True)
    print("=========================================================\n", flush=True)
    rep_path = gguf_path.with_suffix(".eval_kl.json")
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[MTP EvalKL] Wrote report -> {rep_path}", flush=True)
    return report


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

    # 1b. Verify GDN grouped -> stock llama.cpp tiled -> grouped round-trip (tensors + Stage 2 row scales!)
    kdim_t, vdim_t = nk * dk, nv * dk
    perm_t = _gdn_vhead_perm(nk, nv, dev)
    inv_perm_t = _gdn_vhead_inv_perm(nk, nv, dev)
    assert torch.equal(perm_t.index_select(0, inv_perm_t), torch.arange(nv, device=dev))
    assert not torch.equal(perm_t, torch.arange(nv, device=dev))
    qkvz_grp = torch.cat([gdn_w["in_proj_qkv"], gdn_w["in_proj_z"]], dim=0)
    qkvz_rt = _gdn_permute_v_rows(_gdn_permute_v_rows(qkvz_grp, kdim_t, nv, dk, perm_t), kdim_t, nv, dk, inv_perm_t)
    assert torch.equal(qkvz_rt, qkvz_grp), "GDN QKVZ tiled round-trip mismatch!"
    s_qkvz_grp = torch.linspace(0.9, 1.1, conv_dim + vdim_t, device=dev)
    s_qkvz_rt = _gdn_permute_v_rows(_gdn_permute_v_rows(s_qkvz_grp, kdim_t, nv, dk, perm_t), kdim_t, nv, dk, inv_perm_t)
    assert torch.equal(s_qkvz_rt, s_qkvz_grp), "GDN Stage 2 scale tiled round-trip mismatch!"
    out_rt = gdn_w["out_proj"].view(D, nv, dk).index_select(1, perm_t).index_select(1, inv_perm_t).reshape(D, vdim_t)
    assert torch.equal(out_rt, gdn_w["out_proj"]), "GDN ssm_out tiled round-trip mismatch!"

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

    # 2. Test ResumableSplitGGUFWriter + SplitGGUFReader roundtrip across ALL 7 presets!
    for pname in PRESET_CONFIG:
        p_plan = build_agnes31_tensor_plan(cfg, pname)
        assert len(p_plan) > 20, f"Empty plan for preset {pname}"

    plan = build_agnes31_tensor_plan(cfg, "near-lossless")
    ple_meta = {
        "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
        "head_offsets": [i * 1000 for i in range(16)],
        "head_vocab_sizes": [1000] * 16,
    }
    kvs = build_agnes31_kv_list(cfg, ple_meta, {}, "NearLossless", 30)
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
        # Verify SplitGGUFReader reads ALL tensors across both splits & unpacks on GPU
        rdr = SplitGGUFReader(out_p)
        assert len(rdr.tensors) == len(plan), f"Reader tensor count mismatch: {len(rdr.tensors)} vs {len(plan)}"
        t_emb = rdr.read_rows("token_embd.weight", 0, 16, dev, eng, eng_q32, torch.bfloat16)
        assert t_emb.shape == (16, cfg.hidden_size)
        t_g = rdr.read_tensor("blk.0.ffn_gate_exps.weight", dev, eng, eng_q32, torch.bfloat16)
        assert t_g.shape == (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
        t_d = rdr.read_tensor("blk.0.ffn_down_exps.weight", dev, eng, eng_q32, torch.bfloat16)
        assert t_d.shape == (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
        rdr.close()

        # Verify byte-exact lossless fix_gguf_gdn_to_tiled() against PyTorch tiled permutation on real Q8_0 GDN tensors!
        hd_in_t = torch.ones((D,), device=dev, dtype=torch.float32)
        hd_out_t = torch.ones((vdim_t,), device=dev, dtype=torch.float32)
        raw_qkvz, wq_qkvz_grp = eng_q32.quantize_imatrix("Q8_0", qkvz_grp.float(), hd_in_t, n_iter=1)
        raw_out, wq_out_grp = eng_q32.quantize_imatrix("Q8_0", gdn_w["out_proj"].float(), hd_out_t, n_iter=1)
        ba_grp = torch.cat([gdn_w["in_proj_b"], gdn_w["in_proj_a"]], dim=0)
        conv_grp = gdn_w["conv1d"].squeeze(1).contiguous()
        dt_grp = torch.linspace(-0.5, 0.5, nv, device=dev)
        ssma_grp = -torch.linspace(0.1, 0.6, nv, device=dev)
        wr_fix = ResumableSplitGGUFWriter(out_p, plan, kvs, split_count=2, resume=True)
        wr_fix.write_bytes("blk.0.attn_qkv_gate.weight", raw_qkvz.cpu().numpy().tobytes())
        wr_fix.write_bytes("blk.0.ssm_out.weight", raw_out.cpu().numpy().tobytes())
        wr_fix.write_unquantized("blk.0.ssm_beta_alpha.weight", ba_grp)
        wr_fix.write_unquantized("blk.0.ssm_conv1d.weight", conv_grp)
        wr_fix.write_unquantized("blk.0.ssm_dt.bias", dt_grp)
        wr_fix.write_unquantized("blk.0.ssm_a", ssma_grp)
        wr_fix.close()
        fix_gguf_gdn_to_tiled(out_p, force=True)
        rdr_fix = SplitGGUFReader(out_p)
        qkvz_fixed = _gdn_permute_v_rows(rdr_fix.read_tensor("blk.0.attn_qkv_gate.weight", dev, eng, eng_q32, torch.float32), kdim_t, nv, dk, inv_perm_t)
        out_fixed = rdr_fix.read_tensor("blk.0.ssm_out.weight", dev, eng, eng_q32, torch.float32).view(D, nv, dk).index_select(1, inv_perm_t).reshape(D, vdim_t)
        ba_fixed = rdr_fix.read_tensor("blk.0.ssm_beta_alpha.weight", dev, eng, eng_q32, torch.bfloat16)
        conv_fixed = _gdn_permute_v_rows(rdr_fix.read_tensor("blk.0.ssm_conv1d.weight", dev, eng, eng_q32, torch.float32), kdim_t, nv, dk, inv_perm_t)
        dt_fixed = rdr_fix.read_tensor("blk.0.ssm_dt.bias", dev, eng, eng_q32, torch.float32).index_select(0, inv_perm_t)
        ssma_fixed = rdr_fix.read_tensor("blk.0.ssm_a", dev, eng, eng_q32, torch.float32).index_select(0, inv_perm_t)
        rdr_fix.close()
        assert torch.allclose(qkvz_fixed, wq_qkvz_grp.float(), atol=1e-6), "fix_gguf_gdn_to_tiled QKVZ mismatch!"
        assert torch.allclose(out_fixed, wq_out_grp.float(), atol=1e-6), "fix_gguf_gdn_to_tiled ssm_out mismatch!"
        assert torch.equal(torch.cat([ba_fixed[:nv].index_select(0, inv_perm_t), ba_fixed[nv:].index_select(0, inv_perm_t)], dim=0), ba_grp)
        assert torch.equal(conv_fixed, conv_grp)
        assert torch.equal(dt_fixed, dt_grp) and torch.equal(ssma_fixed, ssma_grp)

    # 3. Verify bit-exact FP16 per-row AND per-superblock scale fold-back across ALL formats!
    W_t = torch.randn((32, 512), device=dev, dtype=torch.float32, generator=g) * 0.05
    hd_t = torch.ones((512,), device=dev, dtype=torch.float32)
    s_row_t = torch.linspace(0.85, 1.20, 32, device=dev, dtype=torch.float32)
    s_sb32_t = 0.85 + 0.35 * torch.rand((32, 16), device=dev, dtype=torch.float32, generator=g)
    s_sb256_t = 0.85 + 0.35 * torch.rand((32, 2), device=dev, dtype=torch.float32, generator=g)
    for fmt32 in ("Q8_0", "IQ4_NL", "Q5_0"):
        raw0, wq0 = eng_q32.quantize_imatrix(fmt32, W_t, hd_t, n_iter=1)
        folded_r = fold_scales_into_gguf_bytes(raw0.cpu().reshape(-1), (512, 32), FMT_TO_GGML[fmt32], s_row_t)
        wq1_r = eng_q32.unpack_fp32(fmt32, folded_r.to(dev), (32, 512))
        rel_r = float((wq1_r - wq0.float() * s_row_t[:, None]).abs().mean() / wq0.float().abs().mean().clamp_min(1e-6))
        assert rel_r < 0.005, f"Row fold-back mismatch for {fmt32}: rel={rel_r}"
        folded_sb = fold_scales_into_gguf_bytes(raw0.cpu().reshape(-1), (512, 32), FMT_TO_GGML[fmt32], s_sb32_t)
        wq1_sb = eng_q32.unpack_fp32(fmt32, folded_sb.to(dev), (32, 512))
        wq_exp_sb = (wq0.float().view(32, 16, 32) * s_sb32_t.unsqueeze(-1)).reshape(32, 512)
        rel_sb = float((wq1_sb - wq_exp_sb).abs().mean() / wq_exp_sb.abs().mean().clamp_min(1e-6))
        assert rel_sb < 0.005, f"SB fold-back mismatch for {fmt32}: rel={rel_sb}"
        # Verify STE CUDA unpack matches folded bytes bit-for-bit!
        wq_ste = eng_q32.unpack_bf16(fmt32, raw0, (32, 512), s_d=s_sb32_t)
        wq_fld_bf = eng_q32.unpack_bf16(fmt32, folded_sb.to(dev), (32, 512))
        assert torch.equal(wq_ste, wq_fld_bf), f"STE vs Folded BF16 mismatch for {fmt32}!"
    for fmt256 in ("IQ4_XS", "IQ3_S", "IQ2_S", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_M"):
        raw0, wq0 = eng.quantize_imatrix_fast(fmt256, W_t, hd_t)
        gt256 = FMT_TO_GGML[fmt256]
        bpb = GGML_SPEC[gt256][1]
        folded_sb = fold_scales_into_gguf_bytes(raw0.cpu().reshape(-1), (512, 32), gt256, s_sb256_t)
        wq1_sb = eng.unpack(fmt256, folded_sb.view(32, 2, bpb).to(dev))
        wq_exp_sb = (wq0.float().view(32, 2, 256) * s_sb256_t.unsqueeze(-1)).reshape(32, 512)
        rel_sb = float((wq1_sb - wq_exp_sb).abs().mean() / wq_exp_sb.abs().mean().clamp_min(1e-6))
        assert rel_sb < 0.008, f"SB fold-back mismatch for {fmt256}: rel={rel_sb}"
        s_dm_t = s_sb256_t if gt256 in (GGML_Q2_K, GGML_Q4_K, GGML_Q5_K) else None
        wq_ste, _, _ = eng.unpack_scaled_bf16_cuda(fmt256, raw0, s_d=s_sb256_t, s_dm=s_dm_t, want_hf=True)
        wq_fld_bf, _, _ = eng.unpack_scaled_bf16_cuda(fmt256, folded_sb.view(32, 2, bpb).to(dev), want_hf=True)
        assert torch.equal(wq_ste, wq_fld_bf), f"STE vs Folded BF16 mismatch for {fmt256}!"

    # 4. Verify Blackwell Per-Superblock Autograd Parity (_BlackwellDenseSBLinear & _BlackwellGroupedSBLinear)!
    with torch.enable_grad():
        # 4a. Dense SB (QK=256 and QK=32)
        x_d = (torch.randn((32, 512), device=dev, dtype=torch.bfloat16, generator=g) * 0.2).requires_grad_(True)
        w_base_d = torch.randn((64, 512), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
        s_d0 = (0.85 + 0.30 * torch.rand((64, 2), device=dev, dtype=torch.float32, generator=g)).requires_grad_(True)
        w_sc_d = (w_base_d.float().view(64, 2, 256) * s_d0.detach().unsqueeze(-1)).reshape(64, 512).to(torch.bfloat16)
        y_cu = _BlackwellDenseSBLinear.apply(x_d, w_sc_d, s_d0, eng, 256)
        dy_d = torch.randn_like(y_cu)
        y_cu.backward(dy_d)
        gx_cu, gs_cu = x_d.grad.clone(), s_d0.grad.clone()

        x_ref = x_d.detach().float().requires_grad_(True)
        s_ref = s_d0.detach().float().requires_grad_(True)
        y_ref = F.linear(x_ref, (w_base_d.float().view(64, 2, 256) * s_ref.unsqueeze(-1)).reshape(64, 512))
        y_ref.backward(dy_d.float())
        rel_gx = float((gx_cu.float() - x_ref.grad).norm() / x_ref.grad.norm().clamp_min(1e-6))
        rel_gs = float((gs_cu.float() - s_ref.grad).norm() / s_ref.grad.norm().clamp_min(1e-6))
        assert rel_gx < 0.01 and rel_gs < 0.01, f"DenseSB grad parity failed: rel_gx={rel_gx}, rel_gs={rel_gs}"

        # 4b. Grouped MoE SB (incl. an empty 0-token expert!)
        E_g, R_g, C_g = 4, 64, 512
        counts_g = torch.tensor([12, 0, 20, 8], device=dev, dtype=torch.int32)
        offs_g = counts_g.cumsum(0, dtype=torch.int32)
        xe_g = (torch.randn((40, C_g), device=dev, dtype=torch.bfloat16, generator=g) * 0.2).requires_grad_(True)
        w_base_g = torch.randn((E_g, R_g, C_g), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
        s_g0 = (0.85 + 0.30 * torch.rand((E_g, R_g, 2), device=dev, dtype=torch.float32, generator=g)).requires_grad_(True)
        w_sc_g = (w_base_g.float().view(E_g, R_g, 2, 256) * s_g0.detach().unsqueeze(-1)).reshape(E_g, R_g, C_g).to(torch.bfloat16)
        yg_cu = _BlackwellGroupedSBLinear.apply(xe_g, w_sc_g, offs_g, s_g0, eng, 256)
        dy_g = torch.randn_like(yg_cu)
        yg_cu.backward(dy_g)
        gxe_cu, gsg_cu = xe_g.grad.clone(), s_g0.grad.clone()

        xe_ref = xe_g.detach().float().requires_grad_(True)
        sg_ref = s_g0.detach().float().requires_grad_(True)
        y_parts = []
        p0 = 0
        for ei, cnt in enumerate(counts_g.tolist()):
            if cnt > 0:
                we = (w_base_g[ei].float().view(R_g, 2, 256) * sg_ref[ei].unsqueeze(-1)).reshape(R_g, C_g)
                y_parts.append(F.linear(xe_ref[p0:p0 + cnt], we))
                p0 += cnt
        yg_ref = torch.cat(y_parts, dim=0)
        yg_ref.backward(dy_g.float())
        rel_gxe = float((gxe_cu.float() - xe_ref.grad).norm() / xe_ref.grad.norm().clamp_min(1e-6))
        rel_gsg = float((gsg_cu.float() - sg_ref.grad).norm() / sg_ref.grad.norm().clamp_min(1e-6))
        assert float(gsg_cu[1].abs().max().item()) == 0.0, "Empty expert grad must be exact 0.0!"
        assert rel_gxe < 0.01 and rel_gsg < 0.01, f"GroupedSB grad parity failed: rel_gxe={rel_gxe}, rel_gsg={rel_gsg}"

    # Verify standalone MTP tensor plan + KV metadata
    mtp_plan = build_agnes31_mtp_tensor_plan(cfg, "max-quality")
    assert any(n == f"blk.{cfg.num_hidden_layers}.nextn.eh_proj.weight" for n, _, _ in mtp_plan)
    mtp_kvs = dict((k, v) for k, _, v, _ in build_agnes31_kv_list(cfg, {}, {}, "MaxQuality", 15, mtp_only=True))
    assert mtp_kvs["qwen4exp.block_count"] == cfg.num_hidden_layers + 1
    assert mtp_kvs["qwen4exp.nextn_predict_layers"] == 1
    assert "qwen4exp.ple.layers" not in mtp_kvs

    print("[PASS] Agnes-3.1 forward + 7 presets + MTP plan/KV + 2-split Writer/Reader + ALL-format SB fold-back + Blackwell GroupedSB autograd verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="FiskQ V22.6 Streaming Quantizer, Stage 2 RCO & Blind KL Evaluator for Agnes-3.1-Pro & Agnes-3.1-Flash")
    ap.add_argument("--repo-id", default="Agnes-AI/Agnes-3.1-Flash")
    ap.add_argument("--local-model-dir", default="", help="Optional local HF snapshot directory (reads directly from NVMe without re-downloading)")
    ap.add_argument("--out-gguf", default="Agnes-3.1-Flash-FiskQ-NearLossless.gguf")
    ap.add_argument("--export-mtp", action="store_true", help="Export a standalone FiskQ-quantized stock llama.cpp MTP sidecar GGUF (`mtp-*.gguf`)")
    ap.add_argument("--export-ple-bf16", default="", help="Optional path to export lossless BF16 PLE GGUF (per_layer_token_embd.weight)")
    ap.add_argument("--ple-bf16-gguf", default="", help="Optional existing local lossless BF16 PLE GGUF (speeds up Stage 2 & --eval-kl PLE gather to <2s)")
    ap.add_argument("--work-dir", default="work_agnes31")
    ap.add_argument("--shared-cache-dir", default="", help="Shared cache dir for calib_tokens, ple_calib_cache, stage2_teacher, and blind_eval_teacher across tiers")
    ap.add_argument("--preset", choices=tuple(PRESET_CONFIG.keys()), default="near-lossless")
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--split-count", type=int, default=0, help="0=auto (1 if <42 GiB, else <=40 GiB shards)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--stage2", action="store_true", help="Run Stage 2 End-to-End KL Recovery (Blackwell per-superblock FP16 canonical fold-back) after Stage 1")
    ap.add_argument("--stage2-only", action="store_true", help="Skip Stage 1 and run Stage 2 End-to-End KL Recovery on existing --out-gguf")
    ap.add_argument("--stage2-steps", type=int, default=24)
    ap.add_argument("--stage2-mb", type=int, default=8)
    ap.add_argument("--stage2-accum", type=int, default=1)
    ap.add_argument("--stage2-lr-scale", type=float, default=5.5e-4)
    ap.add_argument("--stage2-lr-norm", type=float, default=6.0e-4)
    ap.add_argument("--stage2-granularity", choices=("auto", "superblock", "hybrid", "row"), default="auto", help="Stage 2 scale granularity (auto=hybrid_sb on big models, superblock on all, or row)")
    ap.add_argument("--eval-kl", action="store_true", help="Run strictly disjoint post-build Blind KL & PPL evaluation after quantizing/Stage 2")
    ap.add_argument("--eval-only", action="store_true", help="Skip quantization and run Blind KL & PPL evaluation on an existing --out-gguf")
    ap.add_argument("--eval-seqs", type=int, default=8, help="Blind eval sequences per domain (FineWeb + WikiText-2)")
    ap.add_argument("--hf-upload-repo", default="", help="Optional private HF repo id (e.g. 0xref/Agnes-3.1-Pro-FiskQ-GGUF) to upload finished GGUF shards")
    ap.add_argument("--hf-public", action="store_true", help="Make auto-created HF repo public (default: private)")
    ap.add_argument("--fix-gdn-tiled", action="store_true", help="Losslessly permute an existing Agnes-3.1 GGUF (--out-gguf) from HF grouped to stock llama.cpp tiled GDN order and exit")
    ap.add_argument("--force-fix-gdn", action="store_true", help="Ignore .gdn_tiled_done marker when running --fix-gdn-tiled")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    out_p = Path(args.out_gguf)
    if args.fix_gdn_tiled:
        fix_gguf_gdn_to_tiled(out_p, force=args.force_fix_gdn)
        return
    work_p = Path(args.work_dir)
    cache_p = Path(args.shared_cache_dir) if args.shared_cache_dir else work_p
    local_dir = Path(args.local_model_dir) if args.local_model_dir else None
    ple_out = Path(args.export_ple_bf16) if args.export_ple_bf16 else None
    ple_eval = Path(args.ple_bf16_gguf) if args.ple_bf16_gguf else ple_out

    if args.export_mtp:
        if not args.eval_only:
            paths = quantize_mtp_stage1(
                repo_id=args.repo_id,
                out_gguf=out_p,
                work_dir=work_p,
                preset=args.preset,
                n_calib=args.n_calib,
                seq_len=args.seq_len,
                local_model_dir=local_dir,
                shared_cache_dir=cache_p,
                ple_bf16_gguf=ple_eval,
            )
        else:
            paths = _resolve_split_gguf_paths(out_p)
        if args.eval_kl or args.eval_only:
            evaluate_mtp_blind_kl(
                repo_id=args.repo_id,
                gguf_path=out_p,
                cache_root=cache_p,
                n_per_domain=args.eval_seqs,
                seq_len=args.seq_len,
                local_model_dir=local_dir,
                ple_bf16_gguf=ple_eval,
            )
        if args.hf_upload_repo and not args.eval_only:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(args.hf_upload_repo, exist_ok=True, private=(not args.hf_public), repo_type="model")
            for p in paths:
                print(f"[Upload] Uploading {p.name} -> {args.hf_upload_repo}...", flush=True)
                api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=args.hf_upload_repo, repo_type="model")
            rep_p = out_p.with_suffix(".eval_kl.json")
            if rep_p.exists():
                api.upload_file(path_or_fileobj=str(rep_p), path_in_repo=rep_p.name, repo_id=args.hf_upload_repo, repo_type="model")
        return

    if args.eval_only or args.stage2_only:
        paths = _resolve_split_gguf_paths(out_p)
    else:
        paths = quantize_stage1_streaming(
            repo_id=args.repo_id,
            out_gguf=out_p,
            work_dir=work_p,
            preset=args.preset,
            n_calib=args.n_calib,
            seq_len=args.seq_len,
            split_count=args.split_count,
            resume=(not args.no_resume),
            keep_shards=args.keep_shards,
            local_model_dir=local_dir,
            export_ple_bf16=ple_out,
            shared_cache_dir=cache_p,
            ple_bf16_gguf=ple_eval,
        )

    if args.stage2 or args.stage2_only:
        stage2_kl_recovery(
            repo_id=args.repo_id,
            gguf_path=out_p,
            cache_root=cache_p,
            steps=args.stage2_steps,
            mb=args.stage2_mb,
            grad_accum=args.stage2_accum,
            lr_scale=args.stage2_lr_scale,
            lr_norm=args.stage2_lr_norm,
            local_model_dir=local_dir,
            ple_bf16_gguf=ple_eval,
            n_calib=args.n_calib,
            seq_len=args.seq_len,
            granularity=args.stage2_granularity,
        )

    if args.eval_kl or args.eval_only:
        evaluate_gguf_blind_kl(
            repo_id=args.repo_id,
            gguf_path=out_p,
            cache_root=cache_p,
            n_per_domain=args.eval_seqs,
            seq_len=args.seq_len,
            local_model_dir=local_dir,
            ple_bf16_gguf=ple_eval,
        )

    if args.hf_upload_repo and not args.eval_only:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_upload_repo, exist_ok=True, private=(not args.hf_public), repo_type="model")
        for p in paths:
            print(f"[Upload] Uploading {p.name} -> {args.hf_upload_repo}...", flush=True)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=args.hf_upload_repo, repo_type="model")
        rep_p = out_p.with_suffix(".eval_kl.json")
        if rep_p.exists():
            api.upload_file(path_or_fileobj=str(rep_p), path_in_repo=rep_p.name, repo_id=args.hf_upload_repo, repo_type="model")
        print(f"[Upload] All {len(paths)} GGUF file(s) uploaded to https://huggingface.co/{args.hf_upload_repo}", flush=True)


if __name__ == "__main__":
    main()
