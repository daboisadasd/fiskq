"""
FiskQ V22.5 (Fisher-Knapsack Quantization) End-to-End Pipeline for `qwen35moe` models
(e.g. openbmb/MiniCPM-o-5_5, Qwen/Qwen3.5-35B-A3B).

Runs standalone on a single consumer GPU (16 GB+ VRAM, e.g. RTX 5080 Laptop / RTX 5070 Ti /
RTX 4090 / 5090) or high-VRAM datacenter GPUs (A100 / H100 / B200 / RTX PRO 6000).

Exact 1-to-1 match to ggml-org/llama.cpp src/models/qwen35moe.cpp:
  - 40 layers: 30 Gated DeltaNet (`linear_attention`, tiled V-head layout)
               + 10 Gated Full Attention (`full_attention`, every 4th layer: 3, 7, ..., 39)
  - Full-attention interleaved [Q, gate] projection + per-head QK RMSNorm + Partial NeoX MRoPE
    (rope_dim=64, theta=10_000_000) + sigmoid output gate
  - MoE FFN on every layer: 256 routed SwiGLU experts (top-8 softmax-normalized, inter=512)
    accelerated via `torch._grouped_mm` + 1 sigmoid-gated shared expert (inter=512)
  - Decoupled multimodal encoders (Vision / Audio / TTS) stay at lossless F16 in separate GGUFs
  - Full FiskQ V22.5 Quality-First stack:
      * Strict 3-way split (train / internal_dev / blind_eval — zero eval leakage!)
      * Leak-free F07 FP32 teacher caches + 16-bucket tail + V12 4-layer hidden taps + UD3.5 calib
      * Exact 40-layer reverse-mode MC KL-Fisher + exact all-256-expert format dKL + MCKP
        + V22 Tiny-GQA Q8_0 KV floor
      * Stage 1: Offline RMSNorm smoothing + SplitHessian EB + GPTAQ + Sigma-Delta noise shaping
        + per-expert lossless SwiGLU equalization + V22.5 2D-batched `qronos_iq_alt_refine_batch`
        + V15 superblock `d` refit + untied LM-head Softmax-Shift Nullspace
      * Stage 2: GPU-resident/pinned KL recovery (Zero-VRAM `partitioned_kl_fwd_bwd_k`,
        V12 hidden distillation, Proximal Scale Anchor, Scale Soup EMA, frozen `ssm_norm`,
        dev-gated discrete polish on internal_dev ONLY) + GGUF metadata sanitizer
      * Blind 5-domain KL & Top-1 evaluation (FineWeb, WikiText-2, Code+Math, LongCtx 4096, Chat)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import shutil
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from datasets import load_dataset
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parents[1] / "code" if len(BASE_DIR.parents) >= 2 else BASE_DIR
_SIBLING_LLAMA = BASE_DIR.parents[2] / "llama.cpp" / "gguf-py" if len(BASE_DIR.parents) >= 3 else None
for p in (
    str(BASE_DIR),
    str(CODE_DIR),
    str(CODE_DIR / "fiskq" / "engine"),
    str(_SIBLING_LLAMA) if _SIBLING_LLAMA is not None else "",
    os.environ.get("LLAMA_CPP_GGUF_PY", ""),
):
    if p and p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from fiskq import gguf_sanitize as san
from fiskq import v11_upgrades as v11
from fiskq import v22_gsq_rco as v22
from fiskq.engine import grouped_moe as gmoe

if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability(0)
    _vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Qwen35MoE] GPU={torch.cuda.get_device_name(0)} (sm_{_cap[0]}{_cap[1]}, {_vram:.1f} GiB)", flush=True)

import gguf
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_deltanet as dn
import sm120_gguf_qwen4_formats as q4f

torch.set_float32_matmul_precision("high")
QK_K = 256

# Bottom-up tiers calibrated for 35B-A3B `qwen35moe` (~34.7B LLM params, ~69.4 GB BF16):
# Built smallest/hardest first so worst-case KL is verified immediately.
QWEN35MOE_TIERS = {
    "IQ2_XS":  {"target_gb": 11.50, "k_only": False},  # Fits 16 GB VRAM + F16 Vision/Audio/TTS + large context!
    "IQ2_S":   {"target_gb": 12.60, "k_only": False},  # Compact 16 GB multimodal tier
    "IQ3_XXS": {"target_gb": 14.50, "k_only": False},  # 16 GB VRAM single-GPU LLM sweet spot (30/40 GDN -> tiny KV!)
    "IQ3_S":   {"target_gb": 16.10, "k_only": False},  # High-precision 3.4 bpw tier
    "IQ4_XS":  {"target_gb": 19.50, "k_only": False},  # 24 GB GPU tier
    "Q4_K":    {"target_gb": 20.60, "k_only": True},   # Pure K-quant (smaller than stock Q4_K_M 21.7 GB!)
}

EXPERT_IQ_FORMATS = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]
EXPERT_K_FORMATS  = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
NONEXP_IQ_FORMATS = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
NONEXP_K_FORMATS  = ["Q4_K", "Q5_K", "Q6_K", "Q8_0"]
ATTN_KV_FORMATS   = ["Q6_K", "Q8_0"]
SHEXP_FORMATS     = ["Q5_K", "Q6_K", "Q8_0"]
EMBD_FORMATS      = ["Q5_K", "Q6_K", "Q8_0"]

QUANT_NONEXP_SFX = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
)
QUANT_EXP_SFX = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
QUANT_ALL_SFX = QUANT_NONEXP_SFX + QUANT_EXP_SFX

NORM_TRAINABLE_SFX = (
    "attn_norm.weight", "post_attention_norm.weight",
    "attn_q_norm.weight", "attn_k_norm.weight",
)
SSM_TRAINABLE_SFX = ("ssm_dt.bias", "ssm_a")
FROZEN_LAYER_SFX = (
    "ssm_norm.weight", "ssm_conv1d.weight",
    "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
)

SB_SCALE_LAYOUT = {
    "IQ1_S":   (0, None),
    "IQ1_M":   (-1, None),
    "IQ2_XXS": (0, None),
    "IQ2_XS":  (0, None),
    "IQ2_S":   (0, None),
    "IQ3_XXS": (0, None),
    "IQ3_S":   (0, None),
    "IQ4_XS":  (0, None),
    "Q2_K":    (80, 82),
    "Q3_K":    (108, None),
    "Q4_K":    (0, 2),
    "Q5_K":    (0, 2),
    "Q6_K":    (208, None),
    "Q8_0":    (0, None),
}


# ---------------------------------------------------------------------------
# 1. Zero-Copy MMAP GGUF Reader for `qwen35moe`
# ---------------------------------------------------------------------------

@dataclass
class TensorEntry:
    name: str
    shape_pt: tuple[int, ...]
    qtype: int
    offset: int
    nbytes: int


def tensor_nbytes(shape_pt: tuple[int, ...], fmt: str) -> int:
    numel = 1
    for d in shape_pt:
        numel *= int(d)
    qt = getattr(gguf.GGMLQuantizationType, fmt)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    assert numel % bs == 0, f"{shape_pt} not divisible by {bs} for {fmt}"
    return (numel // bs) * ts


class Qwen35MoEGGUF:
    def __init__(self, path: str | Path, eng: q4f.SM120Qwen4FormatEngine | None = None):
        self.path = Path(path)
        self.eng = eng
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        p = str(self.kv.get("general.architecture", "qwen35moe"))
        self.arch = p
        n_block_all = int(self.kv[f"{p}.block_count"])
        n_nextn = int(self.kv.get(f"{p}.nextn_predict_layers", 0))
        self.n_layers = max(1, n_block_all - n_nextn)
        while self.n_layers > 0 and f"blk.{self.n_layers - 1}.attn_norm.weight" not in self.tensors:
            self.n_layers -= 1
        self.n_embd = int(self.kv[f"{p}.embedding_length"])
        self.n_heads = int(self.kv[f"{p}.attention.head_count"])
        self.n_kv_heads = int(self.kv[f"{p}.attention.head_count_kv"])
        self.head_dim = int(self.kv.get(f"{p}.attention.key_length", 256))
        self.rms_eps = float(self.kv.get(f"{p}.attention.layer_norm_rms_epsilon", 1e-6))
        self.rope_theta = float(self.kv.get(f"{p}.rope.freq_base", 10_000_000.0))
        self.rope_dim = int(self.kv.get(f"{p}.rope.dimension_count", self.head_dim // 4))

        # Gated DeltaNet hyperparameters
        self.ssm_d_conv = int(self.kv.get(f"{p}.ssm.conv_kernel", 4))
        self.ssm_d_state = int(self.kv.get(f"{p}.ssm.state_size", 128))
        self.ssm_n_group = int(self.kv.get(f"{p}.ssm.group_count", 16))
        self.ssm_dt_rank = int(self.kv.get(f"{p}.ssm.time_step_rank", 32))
        self.ssm_d_inner = int(self.kv.get(f"{p}.ssm.inner_size", self.ssm_d_state * self.ssm_dt_rank))
        self.full_attn_interval = int(self.kv.get(f"{p}.full_attention_interval", 4))

        # MoE hyperparameters
        self.n_expert = int(self.kv[f"{p}.expert_count"])
        self.n_expert_used = int(self.kv[f"{p}.expert_used_count"])
        self.moe_inter = int(self.kv.get(f"{p}.expert_feed_forward_length", self.kv.get(f"{p}.feed_forward_length", 512)))
        self.shexp_inter = int(self.kv.get(f"{p}.expert_shared_feed_forward_length", self.moe_inter))
        ew_scale = float(self.kv.get(f"{p}.expert_weights_scale", 0.0))
        self.expert_weights_scale = ew_scale if ew_scale > 0.0 else 1.0

        # Exact layer type map matching qwen35moe.cpp
        recr_arr = self.kv.get(f"{p}.attention.recurrent_layers")
        if isinstance(recr_arr, list) and len(recr_arr) >= self.n_layers:
            self.is_recr = [bool(recr_arr[i]) for i in range(self.n_layers)]
        else:
            self.is_recr = []
            for i in range(self.n_layers):
                if f"blk.{i}.ssm_out.weight" in self.tensors:
                    self.is_recr.append(True)
                elif f"blk.{i}.attn_output.weight" in self.tensors:
                    self.is_recr.append(False)
                else:
                    self.is_recr.append(((i + 1) % self.full_attn_interval) != 0)

        self.has_output = ("output.weight" in self.tensors)
        self.output_name = "output.weight" if self.has_output else "token_embd.weight"

    def close(self):
        if self._mm is not None:
            self._mm.close(); self._mm = None
        if self._f is not None:
            self._f.close(); self._f = None

    def _parse_header(self):
        mm = self._mm
        off = 0
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, off)
        assert magic == b"GGUF", f"Not a GGUF file: {self.path}"
        off += 24

        def r_str(o: int):
            n = struct.unpack_from("<Q", mm, o)[0]; o += 8
            return bytes(mm[o : o + n]).decode("utf-8", errors="replace"), o + n

        def r_val(o: int, vt: int, store: bool):
            if vt == 0: return mm[o], o + 1
            if vt == 1: return struct.unpack_from("<b", mm, o)[0], o + 1
            if vt == 2: return struct.unpack_from("<H", mm, o)[0], o + 2
            if vt == 3: return struct.unpack_from("<h", mm, o)[0], o + 2
            if vt == 4: return struct.unpack_from("<I", mm, o)[0], o + 4
            if vt == 5: return struct.unpack_from("<i", mm, o)[0], o + 4
            if vt == 6: return struct.unpack_from("<f", mm, o)[0], o + 4
            if vt == 7: return bool(mm[o]), o + 1
            if vt == 8:
                n = struct.unpack_from("<Q", mm, o)[0]; o += 8
                return (bytes(mm[o : o + n]).decode("utf-8", errors="replace") if store else None), o + n
            if vt == 9:
                et, n = struct.unpack_from("<IQ", mm, o); o += 12
                arr = [] if store else None
                for _ in range(n):
                    v, o = r_val(o, et, store)
                    if store:
                        arr.append(v)
                return arr, o
            if vt == 10: return struct.unpack_from("<Q", mm, o)[0], o + 8
            if vt == 11: return struct.unpack_from("<q", mm, o)[0], o + 8
            if vt == 12: return struct.unpack_from("<d", mm, o)[0], o + 8
            raise ValueError(f"Unknown GGUF kv type {vt}")

        for _ in range(n_kv):
            k, off = r_str(off)
            vt = struct.unpack_from("<I", mm, off)[0]; off += 4
            store = not k.startswith("tokenizer.")
            v, off = r_val(off, vt, store)
            if store:
                self.kv[k] = v

        alignment = int(self.kv.get("general.alignment", 32))
        raw_entries = []
        for _ in range(n_tensors):
            name, off = r_str(off)
            nd = struct.unpack_from("<I", mm, off)[0]; off += 4
            dims = struct.unpack_from(f"<{nd}Q", mm, off); off += 8 * nd
            qtype, rel_off = struct.unpack_from("<IQ", mm, off); off += 12
            # Strip GGML 4D trailing singleton padding (e.g. from llama-gguf-split --merge)
            dims_clean = list(dims)
            while len(dims_clean) > 1 and dims_clean[-1] == 1:
                dims_clean.pop()
            shape_pt = tuple(reversed(dims_clean))
            qt = gguf.GGMLQuantizationType(qtype)
            bs, ts = gguf.GGML_QUANT_SIZES[qt]
            numel = 1
            for d in shape_pt:
                numel *= d
            nbytes = (numel // bs) * ts
            raw_entries.append((name, shape_pt, qtype, rel_off, nbytes))

        self.data_offset = (off + alignment - 1) // alignment * alignment
        for name, shape_pt, qtype, rel_off, nbytes in raw_entries:
            self.tensors[name] = TensorEntry(name, shape_pt, qtype, self.data_offset + rel_off, nbytes)

    def load_raw_u8(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        e = self.tensors[name]
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)
        t = torch.from_numpy(arr.copy())
        return t if str(device) == "cpu" else t.to(device=device, non_blocking=True)

    @torch.no_grad()
    def load_tensor(self, name: str, device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        e = self.tensors[name]
        qt = gguf.GGMLQuantizationType(e.qtype)
        if qt == gguf.GGMLQuantizationType.F32:
            arr = np.frombuffer(self._mm, dtype=np.float32, count=e.nbytes // 4, offset=e.offset).reshape(e.shape_pt)
            return torch.from_numpy(arr.copy()).to(device=device, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.BF16:
            arr = np.frombuffer(self._mm, dtype=np.uint16, count=e.nbytes // 2, offset=e.offset).reshape(e.shape_pt)
            return torch.from_numpy(arr.copy()).view(torch.bfloat16).to(device=device, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.F16:
            arr = np.frombuffer(self._mm, dtype=np.float16, count=e.nbytes // 2, offset=e.offset).reshape(e.shape_pt)
            return torch.from_numpy(arr.copy()).to(device=device, dtype=dtype)
        if self.eng is None:
            self.eng = q4f.SM120Qwen4FormatEngine(torch.device("cuda"))
        n_rows = 1
        for d in e.shape_pt[:-1]:
            n_rows *= d
        cols = e.shape_pt[-1]
        qk = 32 if qt == gguf.GGMLQuantizationType.Q8_0 else QK_K
        raw_cpu = self.load_raw_u8(name, device="cpu").view(n_rows, cols // qk, -1)
        chunk = 32768
        dev_out = self.eng.device if str(device) != "cpu" else self.eng.device
        if n_rows <= chunk:
            rg = raw_cpu.to(dev_out, non_blocking=True)
            w = q4f.unpack_q8_0(rg).to(torch.bfloat16) if qt == gguf.GGMLQuantizationType.Q8_0 else self.eng.unpack_scaled_bf16_any(qt.name, rg)[0]
        else:
            w = torch.empty((n_rows, cols), device=dev_out, dtype=torch.bfloat16)
            for r0 in range(0, n_rows, chunk):
                r1 = min(r0 + chunk, n_rows)
                rg = raw_cpu[r0:r1].to(dev_out, non_blocking=True)
                if qt == gguf.GGMLQuantizationType.Q8_0:
                    w[r0:r1] = q4f.unpack_q8_0(rg).to(torch.bfloat16)
                else:
                    w[r0:r1] = self.eng.unpack_scaled_bf16_any(qt.name, rg)[0]
        return w.view(*e.shape_pt).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Exact Qwen3.5 MoE Forward Pass (1-to-1 Match to llama.cpp qwen35moe.cpp)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


_ROPE_CACHE: dict[tuple[int, int, float, str], tuple[torch.Tensor, torch.Tensor]] = {}


def apply_partial_neox_rope(x: torch.Tensor, rope_dim: int, theta: float) -> torch.Tensor:
    """Exact 1D IMROPE (= NeoX half-split partial RoPE on first `rope_dim` channels)."""
    B, T, H, D = x.shape
    key = (T, rope_dim, float(theta), str(x.device))
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim))
        ang = torch.outer(pos, freqs)  # [T, rope_dim // 2]
        cos = torch.cos(ang)[None, :, None, :]
        sin = torch.sin(ang)[None, :, None, :]
        _ROPE_CACHE[key] = (cos, sin)
    else:
        cos, sin = cached
    xr = x[..., :rope_dim].float()
    half = rope_dim // 2
    x1, x2 = xr[..., :half], xr[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if rope_dim == D:
        return torch.cat([y1, y2], dim=-1).to(x.dtype)
    return torch.cat([y1.to(x.dtype), y2.to(x.dtype), x[..., rope_dim:]], dim=-1)


def load_layer_weights(gg: Qwen35MoEGGUF, il: int, device="cuda", dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    w: dict[str, torch.Tensor] = {}
    pfx = f"blk.{il}."
    for tname in gg.tensors:
        if not tname.startswith(pfx):
            continue
        sub = tname[len(pfx):]
        is_fp32 = (
            sub in NORM_TRAINABLE_SFX
            or sub in SSM_TRAINABLE_SFX
            or sub in ("ssm_norm.weight", "ssm_conv1d.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
        )
        w[sub] = gg.load_tensor(tname, device=device, dtype=(torch.float32 if is_fp32 else dtype))
    return w


def forward_linear_attn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35MoEGGUF) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 Gated DeltaNet matching llama.cpp qwen35moe.cpp:399-533."""
    B, T, _ = h.shape
    head_k = gg.ssm_d_state
    n_k = gg.ssm_n_group
    n_v = gg.ssm_dt_rank
    head_v = gg.ssm_d_inner // n_v
    key_dim = head_k * n_k
    val_dim = head_v * n_v
    conv_dim = key_dim * 2 + val_dim

    if "attn_qkv_gate.weight" in w:
        qkvz = F.linear(h, w["attn_qkv_gate.weight"])
        qkv_mixed = qkvz[..., :conv_dim]
        z = qkvz[..., conv_dim:]
    else:
        qkv_mixed = F.linear(h, w["attn_qkv.weight"])
        z = F.linear(h, w["attn_gate.weight"])

    if "ssm_beta_alpha.weight" in w:
        ba = F.linear(h, w["ssm_beta_alpha.weight"])
        beta_raw = ba[..., :n_v]
        alpha_raw = ba[..., n_v:]
    else:
        beta_raw = F.linear(h, w["ssm_beta.weight"])
        alpha_raw = F.linear(h, w["ssm_alpha.weight"])

    beta = torch.sigmoid(beta_raw.float())
    gate = F.softplus(alpha_raw.float() + w["ssm_dt.bias"].float()) * w["ssm_a"].float()

    # Causal depthwise conv1d + SiLU (exact match to ggml_ssm_conv)
    conv_w = w["ssm_conv1d.weight"]  # [conv_dim, d_conv]
    k_conv = conv_w.shape[-1]
    qkv_t = qkv_mixed.transpose(1, 2).float()
    conv_out = F.conv1d(F.pad(qkv_t, (k_conv - 1, 0)), conv_w.float().unsqueeze(1), groups=conv_dim)
    conv_out = F.silu(conv_out).transpose(1, 2)

    q = l2_norm(conv_out[..., :key_dim].view(B, T, n_k, head_k), gg.rms_eps)
    k = l2_norm(conv_out[..., key_dim : 2 * key_dim].view(B, T, n_k, head_k), gg.rms_eps)
    v = conv_out[..., 2 * key_dim :].view(B, T, n_v, head_v)

    # CRITICAL: llama.cpp converter stores V/Z/alpha/beta in TILED order -> `.repeat` (NOT repeat_interleave!)
    if n_k != n_v:
        rep = n_v // n_k
        q = q.repeat(1, 1, rep, 1)
        k = k.repeat(1, 1, rep, 1)

    core_out, _ = dn.fast_chunk_gated_delta_rule(
        q, k, v, gate, beta,
        chunk_size=64,
        use_qk_l2norm_in_kernel=False,
    )
    z_4d = z.view(B, T, n_v, head_v)
    normed = rms_norm(core_out, w["ssm_norm.weight"], gg.rms_eps).float()
    gated = (normed * F.silu(z_4d.float())).to(w["ssm_out.weight"].dtype)
    ssm_in_2d = gated.reshape(B, T, val_dim)
    out = F.linear(ssm_in_2d, w["ssm_out.weight"])
    return out, ssm_in_2d


def forward_full_attn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35MoEGGUF) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 Gated Full Attention matching llama.cpp qwen35moe.cpp:324-397."""
    B, T, _ = h.shape
    nh, nkv, hd = gg.n_heads, gg.n_kv_heads, gg.head_dim

    q_full = F.linear(h, w["attn_q.weight"]).view(B, T, nh, hd * 2)
    q = rms_norm(q_full[..., :hd], w["attn_q_norm.weight"], gg.rms_eps)
    gate = q_full[..., hd:].reshape(B, T, nh * hd)

    k = rms_norm(F.linear(h, w["attn_k.weight"]).view(B, T, nkv, hd), w["attn_k_norm.weight"], gg.rms_eps)
    v = F.linear(h, w["attn_v.weight"]).view(B, T, nkv, hd)

    q = apply_partial_neox_rope(q, gg.rope_dim, gg.rope_theta)
    k = apply_partial_neox_rope(k, gg.rope_dim, gg.rope_theta)

    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        is_causal=True,
        enable_gqa=(nh != nkv),
        scale=hd ** -0.5,
    ).transpose(1, 2).reshape(B, T, nh * hd)

    gated = (out.float() * torch.sigmoid(gate.float())).to(w["attn_output.weight"].dtype)
    return F.linear(gated, w["attn_output.weight"]), gated


def forward_moe_ffn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35MoEGGUF) -> torch.Tensor:
    """Exact Qwen3.5 MoE FFN matching llama.cpp qwen35moe.cpp:535-580 (256-expert top-8 softmax + gated shared expert)."""
    B, T, D = h.shape
    hf = h.reshape(B * T, D)

    logits = F.linear(hf.float(), w["ffn_gate_inp.weight"].float())
    probs = F.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=gg.n_expert_used, dim=-1, largest=True, sorted=False)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    if gg.expert_weights_scale != 1.0:
        top_w = top_w * gg.expert_weights_scale

    moe_out = gmoe.grouped_moe_ffn(
        hf,
        top_idx,
        top_w,
        w["ffn_up_exps.weight"],
        w["ffn_down_exps.weight"],
        w_gate=w["ffn_gate_exps.weight"],
        act="swiglu",
    )

    if "ffn_up_shexp.weight" in w:
        sh = F.linear(
            F.silu(F.linear(hf, w["ffn_gate_shexp.weight"])) * F.linear(hf, w["ffn_up_shexp.weight"]),
            w["ffn_down_shexp.weight"],
        )
        sh_g = torch.sigmoid(F.linear(hf.float(), w["ffn_gate_inp_shexp.weight"].float().view(1, -1)))
        moe_out = moe_out + (sh.float() * sh_g).to(hf.dtype)

    return moe_out.view(B, T, D)


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35MoEGGUF, il: int) -> torch.Tensor:
    h = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    if gg.is_recr[il]:
        a_out, _ = forward_linear_attn(h, w, gg)
    else:
        a_out, _ = forward_full_attn(h, w, gg)
    x = x + a_out
    h2 = rms_norm(x, w["post_attention_norm.weight"], gg.rms_eps)
    ffn = forward_moe_ffn(h2, w, gg)
    return x + ffn


@torch.no_grad()
def sanity_check_parity(bf16_gguf: Path, tok_dir: Path, prompt: str = "The capital of France is") -> list[tuple[str, float]]:
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    gg = Qwen35MoEGGUF(bf16_gguf)
    ids = tok.encode(prompt, add_special_tokens=False)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x = emb[torch.tensor([ids], dtype=torch.long)].to(dev, dtype=torch.bfloat16)
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        x = forward_layer(x, w, gg, il)
        del w
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    h = rms_norm(x[0, -1:], out_norm, gg.rms_eps)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    logits = F.linear(h, lm_w).float()[0]
    probs = F.softmax(logits, dim=-1)
    topv, topi = probs.topk(5)
    top5 = [(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(topv, topi)]
    print(f"[Qwen35MoE Parity] {prompt!r} -> top5={top5}", flush=True)
    gg.close()
    del emb, lm_w, out_norm
    torch.cuda.empty_cache()
    assert "paris" in top5[0][0].lower(), f"Parity sanity check FAILED: {top5}"
    return top5


# ---------------------------------------------------------------------------
# 3. Leak-Free F07 FP32 Teacher Caches + Diverse Calibration (Strict 3-Way)
# ---------------------------------------------------------------------------

def _stream_chunks(ds_iter, tok, extract_fn, seq_len: int, n_seqs: int, skip_docs: int = 0) -> tuple[torch.Tensor, int]:
    seqs: list[list[int]] = []
    docs_seen = 0
    for row in ds_iter:
        if docs_seen < skip_docs:
            docs_seen += 1
            continue
        docs_seen += 1
        txt = extract_fn(row)
        if not txt or len(txt) < 120:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        for s0 in range(0, len(ids) - seq_len, seq_len):
            seqs.append(ids[s0 : s0 + seq_len])
            if len(seqs) >= n_seqs:
                return torch.tensor(seqs, dtype=torch.long), docs_seen
    raise RuntimeError(f"Only got {len(seqs)}/{n_seqs} chunks")


@torch.no_grad()
def build_teacher_caches(bf16_gguf: Path, tok_dir: Path, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_p = cache_dir / "teacher_qwen35moe_f07_train.pt"
    va_p = cache_dir / "teacher_qwen35moe_f07_val.pt"
    cal_p = cache_dir / "calib_qwen35moe_multidomain_512x512.pt"

    if tr_p.exists() and va_p.exists() and cal_p.exists():
        tr_chk = torch.load(tr_p, map_location="cpu", weights_only=False)
        n_fw_cached = int(tr_chk.get("fineweb", {}).get("ids", torch.empty(0)).shape[0])
        if "hid_taps" in tr_chk.get("fineweb", {}) and n_fw_cached >= 160:
            print(f"[Qwen35MoE Teacher] Reusing existing V22 caches in {cache_dir}", flush=True)
            return

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    print("[Qwen35MoE Teacher] Streaming leak-free Parquet corpora (Strict 3-way split + UD3.5 calib)...", flush=True)

    fw_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    fw_cal, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 224)
    fw_tr1, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 64, skip_docs=250)
    fw_va, _  = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 16, skip_docs=250)
    fw_tr2, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 96, skip_docs=250)
    fw_tr = torch.cat([fw_tr1, fw_tr2], dim=0)  # 160 unique FineWeb train seqs

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_txt = "\n\n".join([x for x in wt_ds["text"] if len(x.strip()) > 30])
    wt_ids = tok.encode(wt_txt, add_special_tokens=False)
    wt_va = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)

    cm_it = iter(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True))
    cm_cal, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 192)
    cm_tr1, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 64, skip_docs=250)
    cm_va, _  = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 16, skip_docs=250)
    cm_tr2, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 32, skip_docs=250)
    cm_tr = torch.cat([cm_tr1, cm_tr2], dim=0)  # 96 unique Code+Math train seqs

    lc_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    lc_tr, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=3000)
    lc_va, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=100)
    lc_cal = lc_tr[:4].reshape(-1, 512)  # 32 chunks

    # Diverse UD3.5-grade Agentic Tool-Calling + JSON + Non-Thinking + 10-Lang calibration slices
    div_cal = v11.stream_diverse_calib_chunks(tok, seq_len=512, n_tool=32, n_multi=32, n_chat_direct=16)
    if div_cal is not None and div_cal.shape[0] > 0:
        calib = torch.cat([fw_cal, cm_cal, lc_cal, div_cal], dim=0)
    else:
        calib = torch.cat([fw_cal, cm_cal, lc_cal], dim=0)
    torch.save(calib, cal_p)

    chat_splits = v11.build_reasoning_chat_splits(tok, n_train=32, n_val=16, max_len=512, boundary_weight=3.0)

    # Stream all 40 BF16 layers ONCE across ALL train + blind_eval domains!
    dev = torch.device("cuda")
    gg = Qwen35MoEGGUF(bf16_gguf)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    tr_doms: dict[str, torch.Tensor] = {"fineweb": fw_tr, "code_math": cm_tr, "longctx": lc_tr}
    va_doms: dict[str, torch.Tensor] = {"fineweb": fw_va, "wikitext2": wt_va, "code_math": cm_va, "longctx": lc_va}
    if chat_splits is not None:
        tr_doms["chat"] = chat_splits["train"]["ids"]
        va_doms["chat"] = chat_splits["val"]["ids"]

    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    bs_t = 16 if vram_gb >= 22.0 else 8

    tap_layers = sorted(set([
        max(0, gg.n_layers // 4 - 1),
        max(0, gg.n_layers // 2 - 1),
        max(0, (3 * gg.n_layers) // 4 - 1),
        gg.n_layers - 1,
    ]))
    tap_set = set(tap_layers)
    tr_states = {k: emb[v].to(torch.bfloat16) for k, v in tr_doms.items()}
    va_states = {k: emb[v].to(torch.bfloat16) for k, v in va_doms.items()}
    tr_taps: dict[str, dict[int, torch.Tensor]] = {"fineweb": {}, "code_math": {}}

    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        for k, x in tr_states.items():
            bs_cur = 1 if k == "longctx" else bs_t
            for s0 in range(0, x.shape[0], bs_cur):
                s1 = min(s0 + bs_cur, x.shape[0])
                x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
            if il in tap_set and k in tr_taps:
                tr_taps[k][il] = x.clone()
        for k, x in va_states.items():
            bs_cur = 1 if k == "longctx" else bs_t
            for s0 in range(0, x.shape[0], bs_cur):
                s1 = min(s0 + bs_cur, x.shape[0])
                x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
        del w
        if (il + 1) % 8 == 0 or il == gg.n_layers - 1:
            print(f"  [Qwen35MoE Teacher] layer {il+1:02d}/{gg.n_layers} ({time.time()-t0:.1f}s)", flush=True)

    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)

    def project_f07(ids_cpu: torch.Tensor, h_cpu: torch.Tensor, with_tail16: bool) -> dict[str, Any]:
        B, T, _ = h_cpu.shape
        top_idx = torch.empty((B, T, 64), dtype=torch.int32)
        top_lp = torch.empty((B, T, 64), dtype=torch.float16)
        tail16 = torch.empty((B, T, 16), dtype=torch.float16) if (with_tail16 and lm_w.shape[0] % v11.TAIL_BUCKETS == 0) else None
        for b in range(B):
            hb = rms_norm(h_cpu[b].to(dev), out_norm, gg.rms_eps)
            for c0 in range(0, T, 256):
                c1 = min(c0 + 256, T)
                logits = F.linear(hb[c0:c1], lm_w).float()
                lp = F.log_softmax(logits, dim=-1)
                tv, ti = lp.topk(64, dim=-1)
                top_idx[b, c0:c1] = ti.to(torch.int32).cpu()
                top_lp[b, c0:c1] = tv.to(torch.float16).cpu()
                if tail16 is not None:
                    t16_c = v11.compute_tail16(lp, ti)
                    if t16_c is not None:
                        tail16[b, c0:c1] = t16_c.to(torch.float16).cpu()
        d: dict[str, Any] = {"ids": ids_cpu, "top_idx": top_idx, "top_lp": top_lp}
        if tail16 is not None:
            d["tail16"] = tail16
        return d

    tr_out = {k: project_f07(tr_doms[k], tr_states[k], with_tail16=(k != "longctx")) for k in tr_doms}
    tr_out["tap_layers"] = tap_layers
    for k in ("fineweb", "code_math"):
        tr_out[k]["hid_taps"] = {il: tr_taps[k][il] for il in tap_layers}
    va_out = {k: project_f07(va_doms[k], va_states[k], with_tail16=False) for k in va_doms}
    if chat_splits is not None:
        for kk in ("mask", "weights", "lens", "close_pos", "end_pos"):
            tr_out["chat"][kk] = chat_splits["train"][kk]
            va_out["chat"][kk] = chat_splits["val"][kk]
        tr_out["chat"]["close_tok"] = chat_splits["close_id"]
        tr_out["chat"]["end_tok"] = chat_splits["eos_id"]
        va_out["chat"]["close_tok"] = chat_splits["close_id"]
        va_out["chat"]["end_tok"] = chat_splits["eos_id"]

    torch.save(tr_out, tr_p)
    torch.save(va_out, va_p)
    gg.close()
    del emb, lm_w, out_norm, tr_states, va_states, tr_taps
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen35MoE Teacher] Built V22 F07 caches (calib={calib.shape[0]}x512, tail16={'tail16' in tr_out['fineweb']}, chat={'chat' in tr_out}) in {(time.time()-t0)/60:.2f} min!", flush=True)


# ---------------------------------------------------------------------------
# 4. Exact 40-Layer Reverse-Mode KL-Fisher Sensitivity Table + MCKP Allocator
# ---------------------------------------------------------------------------

def build_sensitivity_table(bf16_gguf: Path, cache_dir: Path, out_path: Path) -> Path:
    if out_path.exists():
        tbl = json.loads(out_path.read_text(encoding="utf-8"))
        if tbl.get("exact_measured_dkl") and tbl.get("fisher_mc_v3") and len(tbl.get("tensors", {})) >= 200:
            print(f"[Qwen35MoE Alloc] Reusing exact MC-Fisher v3 sensitivity table ({len(tbl['tensors'])} tensors)", flush=True)
            return out_path

    t0 = time.time()
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = Qwen35MoEGGUF(bf16_gguf, eng=eng)
    tr_c = torch.load(cache_dir / "teacher_qwen35moe_f07_train.pt", map_location="cpu", weights_only=False)
    ids_parts = [tr_c["fineweb"]["ids"][:12], tr_c["code_math"]["ids"][:12]]
    if "chat" in tr_c:
        ids_parts.append(tr_c["chat"]["ids"][:8])
    ids = torch.cat(ids_parts, dim=0)
    del tr_c, ids_parts

    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x_in = emb[ids].to(torch.bfloat16)

    # Forward pass saving layer inputs on CPU
    xs_cpu = [x_in.clone()]
    with torch.no_grad():
        x_cur = x_in
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            x_next = torch.empty_like(x_cur)
            for s0 in range(0, x_cur.shape[0], 4):
                s1 = min(s0 + 4, x_cur.shape[0])
                x_next[s0:s1].copy_(forward_layer(x_cur[s0:s1].to(dev), w, gg, il).cpu())
            del w
            x_cur = x_next
            xs_cpu.append(x_cur.clone())
    del x_in, x_cur

    # Exact closed-form analytical lm_head Fisher P*(1-P) + K=4 Monte-Carlo KL-Fisher score probes
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    n_probes = 4
    n_tok_tot = int(ids.shape[0] * ids.shape[1])
    scale_probe = 1.0 / math.sqrt(float(n_probes * n_tok_tot))
    rng = torch.Generator(device=dev).manual_seed(202901)
    n_sb32_emb = gg.n_embd // 32
    f_lm_sb32 = torch.zeros((lm_w.shape[0], n_sb32_emb), device=dev, dtype=torch.float32)
    grad_x_probes = [torch.zeros_like(xs_cpu[-1], dtype=torch.float32) for _ in range(n_probes)]

    for b in range(ids.shape[0]):
        xb = xs_cpu[-1][b].to(dev, dtype=torch.bfloat16).detach().requires_grad_(True)
        hb = rms_norm(xb, out_norm, gg.rms_eps)
        gh_probes = [torch.empty_like(hb) for _ in range(n_probes)]
        with torch.no_grad():
            hb_det = hb.detach()
            for c0 in range(0, hb_det.shape[0], 256):
                c1 = min(c0 + 256, hb_det.shape[0])
                logits = F.linear(hb_det[c0:c1], lm_w).float()
                probs = F.softmax(logits, dim=-1)
                p_var = probs * (1.0 - probs)
                h_sb = hb_det[c0:c1].float().pow(2).view(-1, n_sb32_emb, 32).sum(dim=-1)
                f_lm_sb32.addmm_(p_var.T, h_sb, alpha=1.0 / float(n_tok_tot))
                for kp in range(n_probes):
                    y_k = torch.multinomial(probs, 1, generator=rng)
                    gz = (-probs) * scale_probe
                    gz.scatter_add_(1, y_k, torch.full_like(y_k, scale_probe, dtype=torch.float32))
                    gh_probes[kp][c0:c1] = torch.matmul(gz.to(torch.bfloat16), lm_w)
        for kp in range(n_probes):
            if xb.grad is not None:
                xb.grad.zero_()
            (hb * gh_probes[kp]).sum().backward(retain_graph=(kp + 1 < n_probes))
            grad_x_probes[kp][b].copy_(xb.grad.float().cpu())
        del gh_probes

    tensors_info: dict[str, Any] = {}
    with torch.no_grad():
        if gg.has_output:
            e_lm = gg.tensors["output.weight"]
            fmts_lm = [f for f in EMBD_FORMATS if e_lm.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
            dkl_lm = v11.measure_format_dkl_exact(eng, lm_w, f_lm_sb32, fmts_lm)
            tensors_info["output.weight"] = {
                "shape": list(e_lm.shape_pt),
                "group": "embd",
                "dkl": dkl_lm,
                "bytes": {f: tensor_nbytes(e_lm.shape_pt, f) for f in fmts_lm},
            }
    del lm_w, out_norm, f_lm_sb32
    torch.cuda.empty_cache()

    # Exact reverse-mode MC KL-Fisher across all 40 layers + exact all-256-expert measured dKL!
    for il in range(gg.n_layers - 1, -1, -1):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        q_subs = [s for s in QUANT_ALL_SFX if s in w]
        w_params = {s: nn.Parameter(w[s].detach().clone()) for s in q_subs}
        w_run = dict(w)
        w_run.update(w_params)

        grad_prev_probes = [torch.zeros_like(grad_x_probes[0]) for _ in range(n_probes)]
        f_sb32_map = {}
        for s in q_subs:
            sh = w[s].shape
            n_r = 1
            for d_i in sh[:-1]:
                n_r *= d_i
            f_sb32_map[s] = torch.zeros((n_r, sh[-1] // 32), device=dev, dtype=torch.float32)

        for s0 in range(0, ids.shape[0], 2):
            s1 = min(s0 + 2, ids.shape[0])
            xb = xs_cpu[il][s0:s1].to(dev, dtype=torch.bfloat16).detach().requires_grad_(True)
            yb = forward_layer(xb, w_run, gg, il)
            for kp in range(n_probes):
                if xb.grad is not None:
                    xb.grad.zero_()
                for p in w_params.values():
                    p.grad = None
                gy = grad_x_probes[kp][s0:s1].to(dev, dtype=torch.bfloat16)
                (yb * gy).sum().backward(retain_graph=(kp + 1 < n_probes))
                grad_prev_probes[kp][s0:s1].copy_(xb.grad.float().cpu())
                with torch.no_grad():
                    for s in q_subs:
                        gw = w_params[s].grad
                        if gw is not None:
                            n_r = f_sb32_map[s].shape[0]
                            f_sb32_map[s].add_(gw.float().pow(2).reshape(n_r, -1, 32).sum(dim=-1))

        xs_cpu[il] = None
        with torch.no_grad():
            for s in q_subs:
                tname = f"blk.{il}.{s}"
                e = gg.tensors[tname]
                if s in QUANT_EXP_SFX:
                    grp, cands = "expert", EXPERT_IQ_FORMATS
                elif s in ("attn_k.weight", "attn_v.weight"):
                    grp, cands = "attn_kv", ATTN_KV_FORMATS
                elif s.endswith("_shexp.weight"):
                    grp, cands = "shexp", SHEXP_FORMATS
                else:
                    grp, cands = "nonexp", NONEXP_IQ_FORMATS
                cands = [f for f in cands if e.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
                w_2d = w[s].reshape(-1, e.shape_pt[-1])
                dkl_map = v11.measure_format_dkl_exact(eng, w_2d, f_sb32_map[s], cands, row_chunk=16384)
                tensors_info[tname] = {
                    "shape": list(e.shape_pt),
                    "group": grp,
                    "fisher_g2": float(f_sb32_map[s].sum().item()),
                    "dkl": dkl_map,
                    "bytes": {f: tensor_nbytes(e.shape_pt, f) for f in cands},
                }

        grad_x_probes = grad_prev_probes
        del w, w_params, w_run, f_sb32_map
        torch.cuda.empty_cache()
        if il % 8 == 0 or il == gg.n_layers - 1:
            print(f"  [Qwen35MoE Alloc] blk.{il:02d} done ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Exact reverse-mode per-subblock Fisher for token_embd.weight with Good-Turing 5% unseen-token mass
    with torch.no_grad():
        e_emb = gg.tensors["token_embd.weight"]
        fmts_emb = [f for f in EMBD_FORMATS if e_emb.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
        f_emb_sb32 = torch.zeros((e_emb.shape_pt[0], n_sb32_emb), dtype=torch.float32)
        flat_ids = ids.reshape(-1)
        for kp in range(n_probes):
            gx_sb = grad_x_probes[kp].pow(2).view(-1, n_sb32_emb, 32).sum(dim=-1)
            f_emb_sb32.index_add_(0, flat_ids, gx_sb)
        active_mask = f_emb_sb32.sum(dim=-1) > 0
        if active_mask.any() and (~active_mask).any():
            med_row = f_emb_sb32[active_mask].median(dim=0).values
            med_sum = float(med_row.sum().item())
            seen_mass = float(f_emb_sb32[active_mask].sum().item())
            n_unseen = int((~active_mask).sum().item())
            if med_sum > 0.0 and seen_mass > 0.0:
                f_emb_sb32[~active_mask] = med_row * ((0.05 * seen_mass) / (float(n_unseen) * med_sum))
        dkl_emb = v11.measure_format_dkl_exact(eng, emb, f_emb_sb32, fmts_emb, row_chunk=16384)
        tensors_info["token_embd.weight"] = {
            "shape": list(e_emb.shape_pt),
            "group": "embd",
            "dkl": dkl_emb,
            "bytes": {f: tensor_nbytes(e_emb.shape_pt, f) for f in fmts_emb},
        }

    q_names = set(tensors_info.keys())
    fixed_bytes = gg.data_offset + sum(e.nbytes for n, e in gg.tensors.items() if n not in q_names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "exact_measured_dkl": True,
        "fisher_mc_v3": True,
        "fixed_bytes": int(fixed_bytes),
        "tensors": tensors_info,
    }, indent=2), encoding="utf-8")
    gg.close()
    del emb, xs_cpu, grad_x_probes
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen35MoE Alloc] Profiled {len(tensors_info)} tensors (exact all-256-expert dKL) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_path


def solve_mckp_tier(sens_path: Path, tier_name: str, cfg: dict[str, Any], out_dir: Path) -> Path:
    tbl = json.loads(sens_path.read_text(encoding="utf-8"))
    fixed_bytes = int(tbl["fixed_bytes"])
    tensors = tbl["tensors"]
    target_gb = float(cfg["target_gb"])
    k_only = bool(cfg.get("k_only", False))
    budget_bytes = int(target_gb * 1e9) - fixed_bytes
    assert budget_bytes > 0, f"Target {target_gb} GB smaller than fixed overhead {fixed_bytes/1e9:.2f} GB"

    # V22 Tiny-GQA Q8_0 KV floor (pins tiny attn_k/attn_v to Q8_0 when <= 1.0% of budget)
    _kv_meta = {k: {"shape": tensors[k]["shape"], "dkl": tensors[k]["dkl"]} for k in tensors if tensors[k].get("group") == "attn_kv"}
    _kv_q8_locked, _ = v22.apply_tiny_kv_q8_floor(
        _kv_meta, int(target_gb * 1e9), tensor_nbytes, max_budget_frac=0.010,
    )

    names = sorted(tensors.keys())
    opts: dict[str, list[tuple[str, int, float]]] = {}
    for k in names:
        info = tensors[k]
        grp = info["group"]
        dkl_m = info["dkl"]
        byt_m = info["bytes"]
        if k in _kv_q8_locked and "Q8_0" in dkl_m and "Q8_0" in byt_m:
            opts[k] = [("Q8_0", int(byt_m["Q8_0"]), float(dkl_m["Q8_0"]))]
            continue
        if grp == "embd":
            allowed = EMBD_FORMATS
        elif grp == "attn_kv":
            allowed = ATTN_KV_FORMATS
        elif grp == "shexp":
            allowed = SHEXP_FORMATS
        elif grp == "nonexp":
            allowed = NONEXP_K_FORMATS if k_only else NONEXP_IQ_FORMATS
        else:
            allowed = EXPERT_K_FORMATS if k_only else EXPERT_IQ_FORMATS
        cand = [(f, int(byt_m[f]), float(dkl_m[f])) for f in allowed if f in dkl_m and f in byt_m]
        cand.sort(key=lambda x: x[1])
        pareto = []
        for c in cand:
            if not pareto or c[2] < pareto[-1][2]:
                pareto.append(c)
        opts[k] = pareto

    # Exact Lagrangian relaxation + greedy marginal top-up
    def pick(lam: float):
        sel = {}
        tot_b = 0
        tot_d = 0.0
        for k in names:
            best = min(opts[k], key=lambda c: c[2] + lam * c[1])
            sel[k] = best[0]
            tot_b += best[1]
            tot_d += best[2]
        return sel, tot_b, tot_d

    lo, hi = 0.0, 1e-3
    while pick(hi)[1] > budget_bytes and hi < 1e6:
        hi *= 4.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if pick(mid)[1] > budget_bytes:
            lo = mid
        else:
            hi = mid
    alloc, used_b, pred_d = pick(hi)

    rem = budget_bytes - used_b
    while rem > 0:
        best_gain = 0.0
        best_mv = None
        for k in names:
            ci = next(i for i, c in enumerate(opts[k]) if c[0] == alloc[k])
            if ci + 1 >= len(opts[k]):
                continue
            cur = opts[k][ci]
            nxt = opts[k][ci + 1]
            db = nxt[1] - cur[1]
            dd = cur[2] - nxt[2]
            if 0 < db <= rem and dd > 0.0 and (dd / db) > best_gain:
                best_gain = dd / db
                best_mv = (k, nxt[0], db, dd)
        if best_mv is None:
            break
        k, nf, db, dd = best_mv
        alloc[k] = nf
        used_b += db
        rem -= db
        pred_d -= dd

    tot_gb = (fixed_bytes + used_b) / 1e9
    exp_counts = dict(Counter(alloc[k] for k in names if tensors[k]["group"] == "expert"))
    nonexp_counts = dict(Counter(alloc[k] for k in names if tensors[k]["group"] != "expert"))
    print(
        f"  [Qwen35MoE Alloc:{tier_name:7s}] {tot_gb:.3f} GB (target {target_gb:.2f}) | pred_dKL={pred_d:.5f} "
        f"| exps={exp_counts} | nonexp={nonexp_counts}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ap = out_dir / f"alloc_qwen35moe_{tier_name}.json"
    ap.write_text(json.dumps({
        "tier": tier_name,
        "target_gb": target_gb,
        "pred_gb": round(tot_gb, 4),
        "pred_dkl": pred_d,
        "exp_counts": exp_counts,
        "nonexp_counts": nonexp_counts,
        "alloc": alloc,
    }, indent=2), encoding="utf-8")
    return ap


# ---------------------------------------------------------------------------
# 5. Stage 1 Sequential Hessian CD-VP + V22.5 2D-Batched MoE + Qronos + H11
# ---------------------------------------------------------------------------

def _sweeps_for(fmt: str) -> int:
    if fmt in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"):
        return 6
    if fmt in ("IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K"):
        return 5
    if fmt in ("IQ4_XS", "Q4_K"):
        return 4
    return 3


def _reg_hessian_pair(
    H_qq: torch.Tensor,
    H_fq: torch.Tensor | None,
    tr_ff: float,
    alpha_off: float = 0.10,
    percdamp: float = 0.12,
    beta: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Hr, Hd, Heff = v9.qronos_regularize_hessian_pair(
        H_qq, H_fq, tr_ff, 1, alpha_off, percdamp, beta,
    )
    return Hr, Hd, (Heff if Heff is not None else Hr)


@torch.no_grad()
def run_stage1_tier(
    tier_name: str,
    alloc_path: Path,
    bf16_gguf: Path,
    cache_dir: Path,
    out_dir: Path,
    model_prefix: str = "MiniCPM-o-5_5-FiskQ",
    expert_batch: int = 32,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"{model_prefix}-{tier_name}-S1.gguf"
    if out_gguf.exists() and out_gguf.stat().st_size > 5_000_000_000:
        print(f"[Qwen35MoE S1:{tier_name}] Reusing existing {out_gguf.name}", flush=True)
        return out_gguf

    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))["alloc"]
    calib = torch.load(cache_dir / "calib_qwen35moe_multidomain_512x512.pt", map_location="cpu", weights_only=True)
    n_seq, seq_len = calib.shape
    N_tok = n_seq * seq_len

    dev = torch.device("cuda")
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    bs = 16 if vram_gb >= 22.0 else 8
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = Qwen35MoEGGUF(bf16_gguf, eng=eng)

    replace_types = {k: int(getattr(gguf.GGMLQuantizationType, fmt).value) for k, fmt in alloc.items()}
    staging = out_gguf.with_suffix(".gguf.partial")
    if staging.exists():
        staging.unlink()
    writer = b3.AsyncGGUFWriter(str(bf16_gguf), str(staging), replace_types)

    def _quant_dense(fmt: str, W_f: torch.Tensor, Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None):
        HW_t = torch.matmul(W_f, Heff)
        if hw_shift is not None:
            HW_t = HW_t + hw_shift
        if fmt == "Q8_0":
            return eng.quantize_imatrix_fast("Q8_0", W_f, Hd)
        if fmt in ("Q5_K", "Q6_K"):
            r, wq = v9.qronos_refine_projection(eng, fmt, W_f, Hr, Hd, HW_t, h_cache=h_cache, refine_passes=2)
        elif fmt in v9.QRONOS_IQ_FORMATS:
            r, wq = v9.qronos_iq_alt_refine(eng, fmt, W_f, Hr, Hd, HW_t, sweeps=_sweeps_for(fmt), refine_passes=2, h_cache=h_cache)
        else:
            r, wq = eng.quantize_cd_vp(fmt, W_f, Hr, Hd, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache)
        if fmt in v9.V15_SUPPORTED_FORMATS:
            r, wq, _ = v9.refit_superblock_d_inplace(fmt, r, wq, Hr, HW_t, ridge=1e-2)
        return r, wq

    # 1. Quantize token_embd.weight
    emb_fp = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    fmt_emb = alloc["token_embd.weight"]
    print(f"[Qwen35MoE S1:{tier_name}] Packing token_embd.weight -> {fmt_emb} (calib={n_seq}x{seq_len}, exp_batch={expert_batch})...", flush=True)
    emb_raw_chunks = []
    emb_q_cpu = torch.empty_like(emb_fp)
    h_eye = torch.ones(gg.n_embd, device=dev, dtype=torch.float32)
    for r0 in range(0, emb_fp.shape[0], 16384):
        r1 = min(r0 + 16384, emb_fp.shape[0])
        rc, wqc = eng.quantize_imatrix_fast(fmt_emb, emb_fp[r0:r1].to(dev, dtype=torch.float32), h_eye)
        emb_raw_chunks.append(rc.cpu())
        emb_q_cpu[r0:r1].copy_(wqc.to(torch.bfloat16).cpu())
    writer.write_tensor("token_embd.weight", torch.cat(emb_raw_chunks, dim=0))

    X_fp = emb_fp[calib].to(torch.bfloat16)
    X_q = emb_q_cpu[calib].to(torch.bfloat16)
    del emb_fp, emb_q_cpu, emb_raw_chunks
    gc.collect()
    torch.cuda.empty_cache()

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_fut = prefetch_pool.submit(load_layer_weights, gg, 0, torch.device("cpu"), torch.bfloat16)

    D = gg.n_embd
    inter = gg.moe_inter
    n_exp = gg.n_expert

    for il in range(gg.n_layers):
        t_l = time.time()
        w_fp_cpu = next_fut.result()
        if il + 1 < gg.n_layers:
            next_fut = prefetch_pool.submit(load_layer_weights, gg, il + 1, torch.device("cpu"), torch.bfloat16)
        w_fp = {k: v.to(device=dev, non_blocking=True) for k, v in w_fp_cpu.items()}
        del w_fp_cpu
        w_q = {k: v.clone() for k, v in w_fp.items()}

        # --- Sub-block A: Pre-Attention RMSNorm + Channel Smoothing + QKV/Gate/GDN ---
        acc_a = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(X_fp[s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            hq = rms_norm(X_q[s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            acc_a.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
        if gg.is_recr[il]:
            in_projs = [s for s in ("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight") if s in w_fp]
            ba_projs = [s for s in ("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight") if s in w_fp]
        else:
            in_projs = [s for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight") if s in w_fp]
            ba_projs = []

        all_in_projs = in_projs + ba_projs
        s_a, alpha_a, _ = v11.select_rmsnorm_smooth_scale(
            acc_a.act_var(), [w_fp[s] for s in in_projs], power_of_2=bool(ba_projs),
        )
        if alpha_a > 0.0:
            an_new, w_sm_list = v11.apply_smooth_to_weights_and_norm(
                w_fp["attn_norm.weight"], s_a, [w_fp[s] for s in all_in_projs],
            )
            w_fp["attn_norm.weight"] = an_new
            w_q["attn_norm.weight"] = an_new
            writer.write_tensor(
                f"blk.{il}.attn_norm.weight",
                v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype),
            )
            for s, wm in zip(all_in_projs, w_sm_list):
                w_fp[s] = wm
                if s in ba_projs:
                    w_q[s] = wm
                    writer.write_tensor(
                        f"blk.{il}.{s}",
                        v11.pack_unquantized_u8(wm, gg.tensors[f"blk.{il}.{s}"].qtype),
                    )
            acc_a.apply_channel_scale(s_a)

        Hr_a, Hd_a, Heff_a, _ = acc_a.finalize(gptaq_beta=0.25)
        hc_a = eng.prepare_projection_cache(Hr_a, tuple(alloc[f"blk.{il}.{s}"] for s in in_projs if alloc[f"blk.{il}.{s}"] != "Q8_0"))
        for s in in_projs:
            gn = f"blk.{il}.{s}"
            r, wq = _quant_dense(alloc[gn], w_fp[s].float(), Hr_a, Hd_a, Heff_a, h_cache=hc_a)
            writer.write_tensor(gn, r.cpu())
            w_q[s] = wq.to(torch.bfloat16)
        del acc_a, Hr_a, Hd_a, Heff_a, hc_a

        # --- Sub-block B: Attention / DeltaNet Output Projection (+ Sigma-Delta Residual Shaping!) ---
        out_s = "ssm_out.weight" if gg.is_recr[il] else "attn_output.weight"
        d_out_in = w_fp[out_s].shape[1]
        acc_o = v11.SplitHessianAccumulator(d_out_in, dev)
        sd_o = v11.SigmaDeltaAccumulator(D, d_out_in, dev)
        F_fp = torch.empty_like(X_fp)
        F_q = torch.empty_like(X_q)
        in_q_buf = torch.empty((n_seq, seq_len, d_out_in), dtype=torch.bfloat16)

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf = X_fp[s0:s1].to(dev)
            xq = X_q[s0:s1].to(dev)
            hf = rms_norm(xf, w_fp["attn_norm.weight"], gg.rms_eps)
            hq = rms_norm(xq, w_q["attn_norm.weight"], gg.rms_eps)
            if gg.is_recr[il]:
                a_f, in_f = forward_linear_attn(hf, w_fp, gg)
                _, in_q = forward_linear_attn(hq, w_q, gg)
            else:
                a_f, in_f = forward_full_attn(hf, w_fp, gg)
                _, in_q = forward_full_attn(hq, w_q, gg)
            is_sec = ((s0 // bs) % 2 == 1)
            acc_o.update(in_q.reshape(-1, d_out_in), in_f.reshape(-1, d_out_in), is_second_half=is_sec)
            sd_o.update(xq - xf, in_q, is_second_half=is_sec)
            F_fp[s0:s1].copy_((xf + a_f).cpu())
            in_q_buf[s0:s1].copy_(in_q.to(torch.bfloat16).cpu())

        sd_o_shift = sd_o.hw_shift(beta=0.25)
        del sd_o
        Hr_o, Hd_o, Heff_o, _ = acc_o.finalize(gptaq_beta=0.25)
        del acc_o
        gn_o = f"blk.{il}.{out_s}"
        r_o, wq_o = _quant_dense(alloc[gn_o], w_fp[out_s].float(), Hr_o, Hd_o, Heff_o, hw_shift=sd_o_shift)
        writer.write_tensor(gn_o, r_o.cpu())
        w_q[out_s] = wq_o.to(torch.bfloat16)
        del Hr_o, Hd_o, Heff_o, sd_o_shift

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            a_q = F.linear(in_q_buf[s0:s1].to(dev), w_q[out_s])
            F_q[s0:s1].copy_((X_q[s0:s1].to(dev) + a_q).cpu())
        del in_q_buf

        # --- Sub-block C: Post-Attention RMSNorm + Channel Smoothing + Shared Expert + 256 MoE Experts ---
        acc_f = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(F_fp[s0:s1].to(dev), w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
            hq = rms_norm(F_q[s0:s1].to(dev), w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
            acc_f.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))

        # Exact lossless RMSNorm smoothing across ALL post_attention_norm consumers
        # (router, shared gate, shared expert gate/up, and all 256 routed experts gate/up!)
        s_f, alpha_f, _ = v11.select_rmsnorm_smooth_scale(
            acc_f.act_var(),
            [w_fp["ffn_gate_exps.weight"].reshape(-1, D), w_fp["ffn_up_exps.weight"].reshape(-1, D)],
        )
        if alpha_f > 0.0:
            s_f_f32 = s_f.to(device=dev, dtype=torch.float32)
            pn_new = (w_fp["post_attention_norm.weight"].float() / s_f_f32).to(w_fp["post_attention_norm.weight"].dtype)
            w_fp["post_attention_norm.weight"] = pn_new
            w_q["post_attention_norm.weight"] = pn_new
            writer.write_tensor(
                f"blk.{il}.post_attention_norm.weight",
                v11.pack_unquantized_u8(pn_new, gg.tensors[f"blk.{il}.post_attention_norm.weight"].qtype),
            )
            # Update F32 router & F32 shared-expert gate bit-exactly
            for r_sfx in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"):
                if r_sfx in w_fp:
                    rm_new = (w_fp[r_sfx].float() * s_f_f32).to(w_fp[r_sfx].dtype)
                    w_fp[r_sfx] = rm_new
                    w_q[r_sfx] = rm_new
                    writer.write_tensor(
                        f"blk.{il}.{r_sfx}",
                        v11.pack_unquantized_u8(rm_new, gg.tensors[f"blk.{il}.{r_sfx}"].qtype),
                    )
            for m_sfx in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"):
                if m_sfx in w_fp:
                    w_fp[m_sfx] = (w_fp[m_sfx].float() * s_f_f32).to(w_fp[m_sfx].dtype)
            acc_f.apply_channel_scale(s_f)

        # Snapshot unshrunk shared MoE prior BEFORE acc_f.finalize() mutates H_a / H_fq in-place!
        n_tot_f = max(1, acc_f.n_a + acc_f.n_b)
        H_shared_qq = (acc_f.H_a + acc_f.H_b) * (1.0 / float(n_tot_f))
        H_shared_fq = acc_f.H_fq * (1.0 / float(n_tot_f))
        tr_ff_shared = float(acc_f.fp_diag.sum().item()) / float(n_tot_f)
        Hr_f, Hd_f, Heff_f, _ = acc_f.finalize(gptaq_beta=0.25)
        del acc_f

        # --- Sub-block C1: Shared Expert (Lossless SwiGLU Eq + Qronos + H11) ---
        if "ffn_up_shexp.weight" in w_fp:
            sh_i = w_fp["ffn_down_shexp.weight"].shape[1]
            act_sq = torch.zeros(sh_i, device=dev, dtype=torch.float32)
            n_act = 0
            for s0 in range(0, min(n_seq, 64), bs):
                s1 = min(s0 + bs, min(n_seq, 64))
                hq = rms_norm(F_q[s0:s1].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
                a_pre = (F.silu(F.linear(hq, w_fp["ffn_gate_shexp.weight"])) * F.linear(hq, w_fp["ffn_up_shexp.weight"])).float()
                act_sq.add_(a_pre.pow(2).sum(dim=0))
                n_act += a_pre.shape[0]
            _, wu_eq, wd_eq = v11.equalize_swiglu_up_down((act_sq / max(1, n_act)).sqrt(), w_fp["ffn_up_shexp.weight"], w_fp["ffn_down_shexp.weight"])
            w_fp["ffn_up_shexp.weight"] = wu_eq
            w_fp["ffn_down_shexp.weight"] = wd_eq
            sh_fmts = tuple(alloc[f"blk.{il}.{s}"] for s in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight") if alloc[f"blk.{il}.{s}"] != "Q8_0")
            hc_sh = eng.prepare_projection_cache(Hr_f, sh_fmts) if sh_fmts else None
            for sfx in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
                gn = f"blk.{il}.{sfx}"
                r, wq = _quant_dense(alloc[gn], w_fp[sfx].float(), Hr_f, Hd_f, Heff_f, h_cache=hc_sh)
                writer.write_tensor(gn, r.cpu())
                w_q[sfx] = wq.to(torch.bfloat16)
            del hc_sh

            acc_sd = v11.SplitHessianAccumulator(sh_i, dev)
            sd_sh = v11.SigmaDeltaAccumulator(D, sh_i, dev)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                ff_b = F_fp[s0:s1].to(dev)
                fq_b = F_q[s0:s1].to(dev)
                hf = rms_norm(ff_b, w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq = rms_norm(fq_b, w_q["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
                af = (F.silu(F.linear(hf, w_fp["ffn_gate_shexp.weight"])) * F.linear(hf, w_fp["ffn_up_shexp.weight"])).float()
                aq = (F.silu(F.linear(hq, w_q["ffn_gate_shexp.weight"])) * F.linear(hq, w_q["ffn_up_shexp.weight"])).float()
                is_sec = ((s0 // bs) % 2 == 1)
                acc_sd.update(aq, af, is_second_half=is_sec)
                sd_sh.update(fq_b - ff_b, aq, is_second_half=is_sec)
            sd_sh_shift = sd_sh.hw_shift(beta=0.25)
            del sd_sh
            Hr_sd, Hd_sd, Heff_sd, _ = acc_sd.finalize(gptaq_beta=0.25)
            del acc_sd
            gn_sd = f"blk.{il}.ffn_down_shexp.weight"
            r_sd, wq_sd = _quant_dense(alloc[gn_sd], w_fp["ffn_down_shexp.weight"].float(), Hr_sd, Hd_sd, Heff_sd, hw_shift=sd_sh_shift)
            writer.write_tensor(gn_sd, r_sd.cpu())
            w_q["ffn_down_shexp.weight"] = wq_sd.to(torch.bfloat16)
            del Hr_sd, Hd_sd, Heff_sd, sd_sh_shift

        # --- Sub-block C2: 256 Routed MoE Experts (V22.5 2D-Batched Qronos + Affinity EB + Per-Expert SwiGLU Eq!) ---
        fmt_g = alloc[f"blk.{il}.ffn_gate_exps.weight"]
        fmt_u = alloc[f"blk.{il}.ffn_up_exps.weight"]
        fmt_d = alloc[f"blk.{il}.ffn_down_exps.weight"]
        raw_g_3d = torch.empty((n_exp, inter, D // QK_K, q4f.FORMAT_META_QWEN4[fmt_g]["bytes"]), dtype=torch.uint8)
        raw_u_3d = torch.empty((n_exp, inter, D // QK_K, q4f.FORMAT_META_QWEN4[fmt_u]["bytes"]), dtype=torch.uint8)
        raw_d_3d = torch.empty((n_exp, D, inter // QK_K, q4f.FORMAT_META_QWEN4[fmt_d]["bytes"]), dtype=torch.uint8)

        # Gather normalized FFN inputs & exact softmax top-8 routing indices + weights
        hq_all = torch.empty((N_tok, D), dtype=torch.bfloat16)
        hf_all = torch.empty((N_tok, D), dtype=torch.bfloat16)
        top_idx_all = torch.empty((N_tok, gg.n_expert_used), dtype=torch.int16)
        top_w_all = torch.empty((N_tok, gg.n_expert_used), dtype=torch.float16)
        gate_w = w_q["ffn_gate_inp.weight"].float()

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            t0_i, t1_i = s0 * seq_len, s1 * seq_len
            hf = rms_norm(F_fp[s0:s1].to(dev), w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
            hq = rms_norm(F_q[s0:s1].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps).reshape(-1, D)
            hf_all[t0_i:t1_i].copy_(hf.cpu())
            hq_all[t0_i:t1_i].copy_(hq.cpu())
            probs = F.softmax(F.linear(hq.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=gg.n_expert_used, dim=-1, largest=True, sorted=False)
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            top_idx_all[t0_i:t1_i].copy_(ti.to(torch.int16).cpu())
            top_w_all[t0_i:t1_i].copy_(tw.to(torch.float16).cpu())

        flat_e = top_idx_all.reshape(-1).long()
        flat_t = torch.arange(N_tok, dtype=torch.long).unsqueeze(1).expand(N_tok, gg.n_expert_used).reshape(-1)
        order = torch.argsort(flat_e)
        e_sorted = flat_e[order]
        t_sorted = flat_t[order]
        w_sorted = top_w_all.reshape(-1)[order].contiguous()
        counts = torch.bincount(e_sorted, minlength=n_exp).tolist()
        offsets = [0]
        for c in counts:
            offsets.append(offsets[-1] + c)

        tau_eb = 512.0
        sw_g, sw_u, sw_d = _sweeps_for(fmt_g), _sweeps_for(fmt_u), _sweeps_for(fmt_d)

        def _project_batch(fmt_b: str, mats: list[torch.Tensor], stats: list[tuple], caches: list[dict], sw_b: int, refine_p: int):
            H_l = [st[0] for st in stats]
            Hd_l = [st[1] for st in stats]
            HW_l = [torch.matmul(m, st[2]) for m, st in zip(mats, stats)]
            if fmt_b in ("Q5_K", "Q6_K"):
                r_l, q_l = [], []
                for m, Hr_i, Hd_i, HW_i, hc_i in zip(mats, H_l, Hd_l, HW_l, caches):
                    ri, qi = v9.qronos_refine_projection(eng, fmt_b, m, Hr_i, Hd_i, HW_i, h_cache=hc_i, refine_passes=2)
                    r_l.append(ri); q_l.append(qi)
                rb, qb = torch.stack(r_l, dim=0), torch.stack(q_l, dim=0)
            elif fmt_b in v9.QRONOS_IQ_FORMATS and len(mats) > 1:
                rb, qb = v9.qronos_iq_alt_refine_batch(
                    eng, fmt_b, mats, H_l, Hd_l, HW_l, caches, sweeps=sw_b, refine_passes=refine_p,
                )
            elif fmt_b in v9.QRONOS_IQ_FORMATS:
                ri, qi = v9.qronos_iq_alt_refine(
                    eng, fmt_b, mats[0], H_l[0], Hd_l[0], HW_l[0], sweeps=sw_b, refine_passes=refine_p, h_cache=caches[0],
                )
                rb, qb = ri.unsqueeze(0), qi.unsqueeze(0)
            else:
                rb, qb = eng.quantize_expert_batch(fmt_b, mats, H_l, Hd_l, HW_l, caches, sw_b)
            if fmt_b in v9.V15_SUPPORTED_FORMATS:
                for bi_r in range(len(mats)):
                    r_ref, q_ref, _ = v9.refit_superblock_d_inplace(fmt_b, rb[bi_r], qb[bi_r], H_l[bi_r], HW_l[bi_r], ridge=1e-2)
                    rb[bi_r].copy_(r_ref)
                    qb[bi_r].copy_(q_ref)
            return rb, qb

        # Process 256 experts in V22.5 2D-batched groups of `expert_batch` (default 32 -> 8 batches/layer!)
        for e0 in range(0, n_exp, expert_batch):
            e1 = min(e0 + expert_batch, n_exp)
            exps = list(range(e0, e1))
            groups, stats_gu, caches_gu = [], [], []
            wg_list = []

            for ei in exps:
                p0, p1 = offsets[ei], offsets[ei + 1]
                n_e = p1 - p0
                if n_e >= 8:
                    toks = t_sorted[p0:p1]
                    zq = hq_all.index_select(0, toks).to(dev)
                    zf = hf_all.index_select(0, toks).to(dev)
                    aff = w_sorted[p0:p1].to(dev, dtype=torch.float32)
                    pw = aff.pow(2)
                    pw_sum = pw.sum().clamp_min(1e-12)
                    pw = pw / pw_sum
                    ess = min(float(n_e), float(pw.square().sum().reciprocal().clamp_max(float(n_e)).item()))
                    rt = pw.sqrt().unsqueeze(1)
                    q_w = zq.float() * rt
                    f_w = zf.float() * rt
                    qq = torch.matmul(q_w.T, q_w)
                    fq = torch.matmul(f_w.T, q_w)
                    ff = float(f_w.square().sum().item())
                    mix = tau_eb / (tau_eb + ess)
                    qq.lerp_(H_shared_qq, mix)
                    fq.lerp_(H_shared_fq, mix)
                    ff = (1.0 - mix) * ff + mix * tr_ff_shared
                else:
                    zq, zf, pw, ess = None, None, None, 0.0
                    qq, fq, ff = H_shared_qq, H_shared_fq, tr_ff_shared
                st = _reg_hessian_pair(qq, fq, ff, alpha_off=0.15, percdamp=0.15, beta=0.35)
                groups.append((zq, zf, pw, ess))
                stats_gu.append(st)
                caches_gu.append(eng.prepare_projection_cache(st[0], (fmt_g, fmt_u)))
                wg_list.append(w_fp["ffn_gate_exps.weight"][ei].float())

            # 1) Batched ffn_gate_exps
            rg_b, gq_b = _project_batch(fmt_g, wg_list, stats_gu, caches_gu, sw_g, refine_p=1)
            gq_bf16 = gq_b.to(torch.bfloat16)

            # 2) Per-expert lossless SwiGLU up <-> down equalization + batched ffn_up_exps
            wu_list, eq_list = [], []
            for pos, ei in enumerate(exps):
                zq, zf, pw, ess = groups[pos]
                wu_f = w_fp["ffn_up_exps.weight"][ei].float()
                sc = None
                if ess >= 8.0 and zq is not None:
                    a_pre = (F.silu(F.linear(zq, gq_bf16[pos])) * F.linear(zq, wu_f.to(torch.bfloat16))).float()
                    rms_e = (a_pre.square().T @ pw).sqrt().clamp_min(1e-6)
                    sc = (rms_e / rms_e.median().clamp_min(1e-6)).pow(-0.25).clamp(0.35, 3.0)
                eq_list.append(sc)
                wu_list.append(wu_f if sc is None else (wu_f * sc[:, None]))

            ru_b, uq_b = _project_batch(fmt_u, wu_list, stats_gu, caches_gu, sw_u, refine_p=1)
            uq_bf16 = uq_b.to(torch.bfloat16)
            del stats_gu, caches_gu, wg_list, wu_list

            # 3) Exact H37 post-SwiGLU Hessian + batched ffn_down_exps
            wd_list, stats_dn, caches_dn = [], [], []
            for pos, ei in enumerate(exps):
                zq, zf, pw, ess = groups[pos]
                sc = eq_list[pos]
                wd_f = w_fp["ffn_down_exps.weight"][ei].float()
                wd_list.append(wd_f if sc is None else (wd_f / sc[None, :]))
                if ess >= 8.0 and zq is not None:
                    aq = (F.silu(F.linear(zq, gq_bf16[pos])) * F.linear(zq, uq_bf16[pos])).float()
                    gf = F.silu(F.linear(zf, w_fp["ffn_gate_exps.weight"][ei]))
                    uf = F.linear(zf, w_fp["ffn_up_exps.weight"][ei])
                    af = (gf * uf).float()
                    if sc is not None:
                        af = af * sc[None, :]
                    rt = pw.sqrt().unsqueeze(1)
                    aq_w = aq * rt
                    af_w = af * rt
                    qq_d = torch.matmul(aq_w.T, aq_w)
                    fq_d = torch.matmul(af_w.T, aq_w)
                    ff_d = float(af_w.square().sum().item())
                    shrink_d = max(0.15, 256.0 / (256.0 + ess))
                    st_d = _reg_hessian_pair(qq_d, fq_d, ff_d, alpha_off=shrink_d, percdamp=0.25, beta=0.35)
                else:
                    eye_i = torch.eye(inter, device=dev, dtype=torch.float32)
                    st_d = (eye_i, torch.ones(inter, device=dev, dtype=torch.float32), eye_i)
                stats_dn.append(st_d)
                caches_dn.append(eng.prepare_projection_cache(st_d[0], (fmt_d,)))

            rd_b, dq_b = _project_batch(fmt_d, wd_list, stats_dn, caches_dn, sw_d, refine_p=2)
            raw_g_3d[e0:e1].copy_(rg_b.cpu())
            raw_u_3d[e0:e1].copy_(ru_b.cpu())
            raw_d_3d[e0:e1].copy_(rd_b.cpu())
            w_q["ffn_gate_exps.weight"][e0:e1].copy_(gq_bf16)
            w_q["ffn_up_exps.weight"][e0:e1].copy_(uq_bf16)
            w_q["ffn_down_exps.weight"][e0:e1].copy_(dq_b.to(torch.bfloat16))
            del groups, eq_list, wd_list, stats_dn, caches_dn, rg_b, ru_b, rd_b, gq_b, uq_b, dq_b, gq_bf16, uq_bf16

        writer.write_tensor(f"blk.{il}.ffn_gate_exps.weight", raw_g_3d)
        writer.write_tensor(f"blk.{il}.ffn_up_exps.weight", raw_u_3d)
        writer.write_tensor(f"blk.{il}.ffn_down_exps.weight", raw_d_3d)
        del raw_g_3d, raw_u_3d, raw_d_3d, hq_all, hf_all, top_idx_all, top_w_all

        # Advance X_fp and X_q through exact MoE FFN!
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            ff_b = F_fp[s0:s1].to(dev)
            fq_b = F_q[s0:s1].to(dev)
            hf2 = rms_norm(ff_b, w_fp["post_attention_norm.weight"], gg.rms_eps)
            hq2 = rms_norm(fq_b, w_q["post_attention_norm.weight"], gg.rms_eps)
            X_fp[s0:s1].copy_((ff_b + forward_moe_ffn(hf2, w_fp, gg)).cpu())
            X_q[s0:s1].copy_((fq_b + forward_moe_ffn(hq2, w_q, gg)).cpu())

        del w_fp, w_q, F_fp, F_q, Hr_f, Hd_f, Heff_f, H_shared_qq, H_shared_fq
        torch.cuda.empty_cache()
        print(
            f"  [Qwen35MoE S1:{tier_name}] L{il:02d}/{gg.n_layers-1} ({'DN' if gg.is_recr[il] else 'FA'}) "
            f"in {time.time()-t_l:.1f}s (elapsed {(time.time()-t0)/60:.1f}m)",
            flush=True,
        )

    prefetch_pool.shutdown(wait=True)

    # 2. Quantize output.weight (with Softmax-Shift Nullspace + Correlated H_lm + Qronos + H11!)
    if gg.has_output and "output.weight" in alloc:
        out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
        acc_lm = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf_l = rms_norm(X_fp[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, D)
            hq_l = rms_norm(X_q[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, D)
            acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs) % 2 == 1))
        Hr_lm, Hd_lm, Heff_lm, _ = acc_lm.finalize(gptaq_beta=0.25)
        lm_fp = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
        fmt_lm = alloc["output.weight"]
        if fmt_lm not in ("Q8_0", "BF16", "F16", "F32"):
            h_lm_tr = rms_norm(X_fp[:2].to(dev), out_norm, gg.rms_eps).reshape(-1, D)
            lm_chosen, lm_shifted, lm_pct = v11.select_softmax_nullspace_shift(
                lm_fp,
                h_lm_tr,
                lambda wc: eng.quantize_imatrix_fast(fmt_lm, wc, Hd_lm)[1],
                train_cache_path=cache_dir / "teacher_qwen35moe_f07_train.pt",
            )
            if lm_shifted:
                lm_fp = lm_chosen
                print(f"[Qwen35MoE S1:{tier_name}] Softmax-Shift Nullspace (-u_pi) ACCEPTED on output.weight ({fmt_lm}, {lm_pct:+.2f}% train LM KL)", flush=True)
            del h_lm_tr
        hc_lm = eng.prepare_projection_cache(Hr_lm, (fmt_lm,)) if fmt_lm != "Q8_0" else None
        lm_chunks = []
        for r0 in range(0, lm_fp.shape[0], 16384):
            r1 = min(r0 + 16384, lm_fp.shape[0])
            rc, _ = _quant_dense(fmt_lm, lm_fp[r0:r1].to(dev, dtype=torch.float32), Hr_lm, Hd_lm, Heff_lm, h_cache=hc_lm)
            lm_chunks.append(rc.cpu())
        writer.write_tensor("output.weight", torch.cat(lm_chunks, dim=0))
        del acc_lm, Hr_lm, Hd_lm, Heff_lm, lm_fp, lm_chunks, out_norm

    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    del X_fp, X_q
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen35MoE S1:{tier_name}] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 6. Stage 2 End-to-End KL Recovery (Strict 3-Way + Zero-VRAM KL + Scale Soup)
# ---------------------------------------------------------------------------

def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm: torch.Tensor | None = None) -> torch.Tensor:
    orig_sh = raw_u8.shape
    n_sb, b_sb = orig_sh[-2], orig_sh[-1]
    n_rows = raw_u8.numel() // (n_sb * b_sb)
    r3 = raw_u8.reshape(n_rows, n_sb, b_sb)
    sd2 = s_d.reshape(n_rows, n_sb)
    sm2 = s_dm.reshape(n_rows, n_sb) if s_dm is not None else None
    out = v11.fold_scales_into_raw_v18(r3, fmt, sd2, sm2)
    return out.reshape(orig_sh)


class _ApplyScale1Fn(torch.autograd.Function):
    """Memory-exact 1-scale FP32-multiply -> BF16 forward + chunked FP32 backward (works for 2D & 3D MoE!)."""
    @staticmethod
    def forward(ctx, w_blk: torch.Tensor, s_d: torch.Tensor, shape_pt: tuple[int, ...]):
        sd_c = s_d.clamp(0.5, 2.0)
        n_rows = w_blk.shape[0]
        n_sb, qk = w_blk.shape[1], w_blk.shape[2]
        out = torch.empty((n_rows, n_sb, qk), device=w_blk.device, dtype=torch.bfloat16)
        sd_2d = sd_c.reshape(n_rows, n_sb, 1)
        for r0 in range(0, n_rows, 32768):
            r1 = min(r0 + 32768, n_rows)
            out[r0:r1] = (w_blk[r0:r1].float() * sd_2d[r0:r1]).to(torch.bfloat16)
        ctx.save_for_backward(w_blk, s_d)
        return out.view(*shape_pt)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_blk, s_d = ctx.saved_tensors
        n_rows, n_sb, qk = w_blk.shape
        g_2d = grad_out.reshape(n_rows, n_sb, qk)
        g_sd = torch.empty((n_rows, n_sb), device=s_d.device, dtype=torch.float32)
        for r0 in range(0, n_rows, 8192):
            r1 = min(r0 + 8192, n_rows)
            g_sd[r0:r1] = (g_2d[r0:r1].float() * w_blk[r0:r1].float()).sum(dim=-1)
        g_sd = g_sd.view_as(s_d)
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        return None, g_sd, None


class _ApplyScale2Fn(torch.autograd.Function):
    """Memory-exact 2-scale (d, dmin) FP32-multiply -> BF16 forward + chunked FP32 backward (works for 2D & 3D MoE!)."""
    @staticmethod
    def forward(ctx, wp_blk: torch.Tensor, wn_blk: torch.Tensor, s_d: torch.Tensor, s_dm: torch.Tensor, shape_pt: tuple[int, ...]):
        n_rows, n_sb, qk = wp_blk.shape
        sd_2d = s_d.clamp(0.5, 2.0).reshape(n_rows, n_sb, 1)
        sm_2d = s_dm.clamp(0.5, 2.0).reshape(n_rows, n_sb, 1)
        out = torch.empty((n_rows, n_sb, qk), device=wp_blk.device, dtype=torch.bfloat16)
        for r0 in range(0, n_rows, 32768):
            r1 = min(r0 + 32768, n_rows)
            out[r0:r1] = (wp_blk[r0:r1].float() * sd_2d[r0:r1] + wn_blk[r0:r1].float() * sm_2d[r0:r1]).to(torch.bfloat16)
        ctx.save_for_backward(wp_blk, wn_blk, s_d, s_dm)
        return out.view(*shape_pt)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        wp_blk, wn_blk, s_d, s_dm = ctx.saved_tensors
        n_rows, n_sb, qk = wp_blk.shape
        g_2d = grad_out.reshape(n_rows, n_sb, qk)
        g_sd = torch.empty((n_rows, n_sb), device=s_d.device, dtype=torch.float32)
        g_sm = torch.empty((n_rows, n_sb), device=s_dm.device, dtype=torch.float32)
        for r0 in range(0, n_rows, 8192):
            r1 = min(r0 + 8192, n_rows)
            gf = g_2d[r0:r1].float()
            g_sd[r0:r1] = (gf * wp_blk[r0:r1].float()).sum(dim=-1)
            g_sm[r0:r1] = (gf * wn_blk[r0:r1].float()).sum(dim=-1)
        g_sd = g_sd.view_as(s_d)
        g_sm = g_sm.view_as(s_dm)
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        g_sm.mul_((s_dm >= 0.5) & (s_dm <= 2.0))
        return None, None, g_sd, g_sm, None


class QuantWeightWrapper:
    def __init__(
        self,
        name: str,
        fmt: str,
        raw_cpu: torch.Tensor,
        shape_pt: tuple[int, ...],
        device: torch.device,
        eng: q4f.SM120Qwen4FormatEngine,
        keep_on_gpu: bool,
    ):
        self.name = name
        self.fmt = fmt
        self.device = device
        self.eng = eng
        self.shape_pt = shape_pt
        self.qk = 32 if fmt == "Q8_0" else QK_K
        self.n_rows = 1
        for d in shape_pt[:-1]:
            self.n_rows *= d
        self.cols = shape_pt[-1]
        self.n_sb = self.cols // self.qk
        self.raw_cpu = raw_cpu.reshape(self.n_rows, self.n_sb, -1)
        if keep_on_gpu:
            self.raw_fast = self.raw_cpu.to(device=device, non_blocking=True)
            self.on_gpu = True
        else:
            self.raw_fast = self.raw_cpu.pin_memory()
            self.on_gpu = False
        layout = SB_SCALE_LAYOUT.get(fmt)
        self.trainable = (layout is not None)
        self.has_dm = (layout is not None and layout[1] is not None)
        sb_shape = (*shape_pt[:-1], self.n_sb)
        self.s_d = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.trainable else None
        self.s_dm = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.has_dm else None

    @torch.no_grad()
    def materialize_detached(self, device: torch.device) -> torch.Tensor:
        use_split = (self.s_dm is not None and self.s_d is not None)
        out = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
        chunk = 32768
        sd_flat = self.s_d.clamp(0.5, 2.0).reshape(self.n_rows, self.n_sb, 1) if self.s_d is not None else None
        sm_flat = self.s_dm.clamp(0.5, 2.0).reshape(self.n_rows, self.n_sb, 1) if use_split else None
        for r0 in range(0, self.n_rows, chunk):
            r1 = min(r0 + chunk, self.n_rows)
            raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                out[r0:r1] = (
                    wp.view(r1 - r0, self.n_sb, self.qk).float() * sd_flat[r0:r1]
                    + wn.view(r1 - r0, self.n_sb, self.qk).float() * sm_flat[r0:r1]
                ).to(torch.bfloat16).view(r1 - r0, self.cols)
            else:
                w = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                if sd_flat is not None:
                    out[r0:r1] = (w.view(r1 - r0, self.n_sb, self.qk).float() * sd_flat[r0:r1]).to(torch.bfloat16).view(r1 - r0, self.cols)
                else:
                    out[r0:r1] = w
        return out.view(*self.shape_pt)

    @torch.no_grad()
    def backward_from_dw(self, dw_buf: torch.Tensor, device: torch.device) -> None:
        if self.s_d is None:
            return
        use_split = (self.s_dm is not None)
        dw_2d = dw_buf.reshape(self.n_rows, self.cols)
        g_sd = torch.empty((self.n_rows, self.n_sb), device=device, dtype=torch.float32)
        g_sm = torch.empty((self.n_rows, self.n_sb), device=device, dtype=torch.float32) if use_split else None
        chunk = 16384
        for r0 in range(0, self.n_rows, chunk):
            r1 = min(r0 + chunk, self.n_rows)
            raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
            gf = dw_2d[r0:r1].view(r1 - r0, self.n_sb, self.qk).float()
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                g_sd[r0:r1] = (gf * wp.view(r1 - r0, self.n_sb, self.qk).float()).sum(dim=-1)
                g_sm[r0:r1] = (gf * wn.view(r1 - r0, self.n_sb, self.qk).float()).sum(dim=-1)
            else:
                w = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                g_sd[r0:r1] = (gf * w.view(r1 - r0, self.n_sb, self.qk).float()).sum(dim=-1)
        g_sd = g_sd.view_as(self.s_d)
        g_sd.mul_((self.s_d >= 0.5) & (self.s_d <= 2.0))
        self.s_d.grad = g_sd if self.s_d.grad is None else (self.s_d.grad + g_sd)
        if use_split and g_sm is not None:
            g_sm = g_sm.view_as(self.s_dm)
            g_sm.mul_((self.s_dm >= 0.5) & (self.s_dm <= 2.0))
            self.s_dm.grad = g_sm if self.s_dm.grad is None else (self.s_dm.grad + g_sm)

    def materialize(self, device: torch.device) -> torch.Tensor:
        use_split = (self.s_dm is not None and self.s_d is not None)
        with torch.no_grad():
            chunk = 32768
            if use_split:
                wp = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                wn = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                for r0 in range(0, self.n_rows, chunk):
                    r1 = min(r0 + chunk, self.n_rows)
                    raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
                    _, wp[r0:r1], wn[r0:r1] = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                wp_blk = wp.view(self.n_rows, self.n_sb, self.qk)
                wn_blk = wn.view(self.n_rows, self.n_sb, self.qk)
            else:
                w = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                for r0 in range(0, self.n_rows, chunk):
                    r1 = min(r0 + chunk, self.n_rows)
                    raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
                    if self.fmt == "Q8_0":
                        w[r0:r1] = q4f.unpack_q8_0(raw_c).to(torch.bfloat16)
                    else:
                        w[r0:r1] = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                w_blk = w.view(self.n_rows, self.n_sb, self.qk)
        if use_split:
            return _ApplyScale2Fn.apply(wp_blk, wn_blk, self.s_d, self.s_dm, self.shape_pt)
        if self.s_d is None:
            return w.view(*self.shape_pt)
        return _ApplyScale1Fn.apply(w_blk, self.s_d, self.shape_pt)


def run_stage2_tier(
    s1_gguf: Path,
    cache_dir: Path,
    out_gguf: Path | None = None,
    *,
    tier_name: str = "IQ3_XXS",
    model_name: str = "MiniCPM-o-5_5",
    steps: int = 36,
    lr_scale: float = 5e-4,
    lr_norm: float = 1e-3,
    lr_ssm: float = 4e-4,
    micro_bs: int = 2,
    grad_accum: int = 8,
    code_flips: bool = True,
    s1_kl: float | None = None,
    prox_l2: float = 0.05,
    hid_w: float | None = None,
) -> Path:
    t0 = time.time()
    if out_gguf is None:
        out_gguf = s1_gguf.with_name(s1_gguf.name.replace("-S1.gguf", ".gguf"))

    # V12 Adaptive Hidden-State Distillation Gate
    if hid_w is None:
        hid_w_eff = 0.35 if (s1_kl is None or s1_kl >= 0.05) else 0.0
    else:
        hid_w_eff = float(hid_w)

    if s1_kl is not None and s1_kl < 0.015:
        lr_scale = min(lr_scale, 1.5e-4)
        lr_norm = min(lr_norm, 3e-4)
        lr_ssm = min(lr_ssm, 1.5e-4)

    dev = torch.device("cuda")
    free_init_b, vram_b = torch.cuda.mem_get_info(dev)
    vram_gb = vram_b / (1024 ** 3)
    free_gb = free_init_b / (1024 ** 3)
    if vram_gb >= 32.0 and free_gb >= 28.0:
        micro_bs, grad_accum = 4, 4
    elif free_gb < 11.5:
        micro_bs, grad_accum = 1, 16

    print(
        f"[Qwen35MoE S2] Starting V22.5 KL Recovery: {s1_gguf.name} -> {out_gguf.name} "
        f"({steps} steps, bs={micro_bs}x{grad_accum}, VRAM={free_gb:.1f}/{vram_gb:.1f} GiB free, hid_w={hid_w_eff:.2f}, flips={code_flips})",
        flush=True,
    )

    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = Qwen35MoEGGUF(s1_gguf, eng=eng)

    # STRICT 3-WAY INTEGRITY SPLIT: carve internal dev_gate rows from train cache ONLY!
    # Reported eval cache is NEVER loaded or referenced in Stage 2.
    tc = torch.load(cache_dir / "teacher_qwen35moe_f07_train.pt", map_location="cpu", weights_only=False)
    n_fw_tot, n_cm_tot = int(tc["fineweb"]["ids"].shape[0]), int(tc["code_math"]["ids"].shape[0])
    n_dev_fw = min(8, max(2, n_fw_tot // 6))
    n_dev_cm = min(8, max(2, n_cm_tot // 6))
    fw_cut, cm_cut = n_fw_tot - n_dev_fw, n_cm_tot - n_dev_cm
    dev_gate: dict[str, dict[str, torch.Tensor]] = {
        "fineweb": {k: tc["fineweb"][k][fw_cut:] for k in ("ids", "top_idx", "top_lp")},
        "code_math": {k: tc["code_math"][k][cm_cut:] for k in ("ids", "top_idx", "top_lp")},
    }
    tr_ids = torch.cat([tc["fineweb"]["ids"][:fw_cut], tc["code_math"]["ids"][:cm_cut]], dim=0)
    tr_ti = torch.cat([tc["fineweb"]["top_idx"][:fw_cut], tc["code_math"]["top_idx"][:cm_cut]], dim=0)
    tr_tlp = torch.cat([tc["fineweb"]["top_lp"][:fw_cut], tc["code_math"]["top_lp"][:cm_cut]], dim=0)
    has_t16 = ("tail16" in tc["fineweb"]) and ("tail16" in tc["code_math"])
    tr_t16 = torch.cat([tc["fineweb"]["tail16"][:fw_cut], tc["code_math"]["tail16"][:cm_cut]], dim=0) if has_t16 else None
    tap_layers: list[int] = list(tc.get("tap_layers", []))
    tr_hid_taps: dict[int, torch.Tensor] | None = None
    if hid_w_eff > 0.0 and tap_layers and ("hid_taps" in tc["fineweb"]) and ("hid_taps" in tc["code_math"]):
        tr_hid_taps = {
            il: torch.cat([tc["fineweb"]["hid_taps"][il][:fw_cut], tc["code_math"]["hid_taps"][il][:cm_cut]], dim=0)
            for il in tap_layers
            if il in tc["fineweb"]["hid_taps"] and il in tc["code_math"]["hid_taps"]
        }
        if not tr_hid_taps:
            tr_hid_taps = None
    chat_tr = tc.get("chat")
    lc_raw = tc.get("longctx")
    if lc_raw is not None and int(lc_raw["ids"].shape[0]) >= 4:
        lc_cut = int(lc_raw["ids"].shape[0]) - 2
        dev_gate["longctx"] = {k: lc_raw[k][lc_cut:] for k in ("ids", "top_idx", "top_lp")}
        lc_tr = {k: (v[:lc_cut] if torch.is_tensor(v) else v) for k, v in lc_raw.items()}
    else:
        lc_tr = lc_raw
    del tc

    # Adaptive GPU-resident raw byte budget based on ACTUAL free VRAM (avoids Windows WDDM thrashing
    # on 256-expert MoE + LongCtx T=4096 backward!).
    free_now_b, _ = torch.cuda.mem_get_info(dev)
    res_gb = 11.2 if vram_gb < 20.0 else (12.0 if vram_gb < 40.0 else 15.0)
    gpu_raw_budget = max(0, free_now_b - int(res_gb * (1024 ** 3)))
    gpu_raw_used = 0

    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32))

    lm_e = gg.tensors[gg.output_name]
    lm_fmt = gguf.GGMLQuantizationType(lm_e.qtype).name
    lm_qk = 32 if lm_fmt == "Q8_0" else QK_K
    lm_raw = gg.load_raw_u8(gg.output_name, device="cpu").view(lm_e.shape_pt[0], lm_e.shape_pt[1] // lm_qk, -1)
    lm_on_gpu = (gpu_raw_used + lm_raw.numel() <= gpu_raw_budget)
    if lm_on_gpu:
        gpu_raw_used += lm_raw.numel()
    lm_wrap = QuantWeightWrapper(gg.output_name, lm_fmt, lm_raw, lm_e.shape_pt, dev, eng, keep_on_gpu=lm_on_gpu)

    layers_meta: list[dict[str, Any]] = []
    scale_params: list[nn.Parameter] = [p for p in (lm_wrap.s_d, lm_wrap.s_dm) if p is not None]
    norm_params: list[nn.Parameter] = [out_norm_p]
    ssm_params: list[nn.Parameter] = []

    for il in range(gg.n_layers):
        pfx = f"blk.{il}."
        ld: dict[str, Any] = {"quant": {}, "norms": {}, "ssm": {}, "frozen": {}}
        for tname, entry in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            fmt_name = gguf.GGMLQuantizationType(entry.qtype).name
            if sub in NORM_TRAINABLE_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                ld["norms"][sub] = p
                norm_params.append(p)
            elif sub in SSM_TRAINABLE_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                ld["ssm"][sub] = p
                ssm_params.append(p)
            elif sub in FROZEN_LAYER_SFX:
                is_f32 = sub in ("ssm_norm.weight", "ssm_conv1d.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
                ld["frozen"][sub] = gg.load_tensor(tname, device=dev, dtype=(torch.float32 if is_f32 else torch.bfloat16))
            elif sub in QUANT_ALL_SFX and fmt_name in SB_SCALE_LAYOUT:
                raw = gg.load_raw_u8(tname, device="cpu")
                # Prioritize keeping small non-expert tensors GPU-resident before filling budget with 256-expert tensors
                is_exp = (sub in QUANT_EXP_SFX)
                eff_budget = max(0, gpu_raw_budget - (1_300_000_000 if is_exp else 0))
                on_gpu = (gpu_raw_used + raw.numel() <= eff_budget)
                if on_gpu:
                    gpu_raw_used += raw.numel()
                wrap = QuantWeightWrapper(tname, fmt_name, raw, entry.shape_pt, dev, eng, keep_on_gpu=on_gpu)
                ld["quant"][sub] = wrap
                if wrap.s_d is not None:
                    scale_params.append(wrap.s_d)
                if wrap.s_dm is not None:
                    scale_params.append(wrap.s_dm)
        layers_meta.append(ld)

    n_gpu = sum(1 for ld in layers_meta for w in ld["quant"].values() if w.on_gpu) + (1 if lm_wrap.on_gpu else 0)
    n_tot_q = sum(len(ld["quant"]) for ld in layers_meta) + 1
    print(
        f"[Qwen35MoE S2] Ready in {time.time()-t0:.1f}s | GPU-resident={n_gpu}/{n_tot_q} ({gpu_raw_used/1e9:.2f} GB) | "
        f"scales(d+dm)={sum(p.numel() for p in scale_params)/1e6:.2f}M | VRAM={torch.cuda.memory_allocated(dev)/1e9:.2f} GB",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
            {"params": ssm_params, "lr": lr_ssm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    warmup = max(1, min(5, steps // 8))

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    ema_start = int(steps * 0.55)
    ema_decay = 0.82
    ema_scales: list[torch.Tensor] | None = None
    ema_norms: list[torch.Tensor] | None = None
    ema_ssm: list[torch.Tensor] | None = None

    def make_layer_fn(il: int):
        ld = layers_meta[il]
        def fn(x_in: torch.Tensor) -> torch.Tensor:
            w = dict(ld["frozen"])
            for k, p in ld["norms"].items():
                w[k] = p
            for k, p in ld["ssm"].items():
                w[k] = p
            for k, wrap in ld["quant"].items():
                w[k] = wrap.materialize(x_in.device)
            return forward_layer(x_in, w, gg, il)
        return fn

    layer_fns = [make_layer_fn(il) for il in range(gg.n_layers)]
    rng = torch.Generator().manual_seed(2026)

    # Step-cached LM head (248k x 2048 BF16 = 1.02 GB): only enable when >= 24 GB GPU has ample spare VRAM
    # so 16 GB cards never hold an extra 2.04 GB (lm_w_step + lm_grad_acc) across 40-layer backward!
    lm_req_step = (lm_wrap.s_d is not None)
    free_b, _ = torch.cuda.mem_get_info(dev)
    lm_bytes_bf16 = lm_wrap.n_rows * lm_wrap.cols * 2
    use_step_cached_lm = (not lm_req_step) or (vram_gb >= 22.0 and free_b > int(lm_bytes_bf16 * 2.2) + 6 * (1024 ** 3))

    def _fwd_bwd_mb(
        ids_mb, ti_mb, tlp_mb, inv_ga: float, t16_mb=None, w_mb=None, hid_targets=None,
        lm_w_cached: torch.Tensor | None = None, lm_grad_acc: torch.Tensor | None = None,
    ) -> float:
        x = emb_cpu[ids_mb].to(device=dev, dtype=torch.bfloat16).requires_grad_(True)
        hid_loss = None
        n_taps_hit = 0
        for il in range(gg.n_layers):
            x = checkpoint(layer_fns[il], x, use_reentrant=False)
            if hid_targets is not None and il in hid_targets:
                ht = hid_targets[il].to(device=dev, dtype=torch.float32)
                xs_f = x.float()
                xs_n = xs_f * torch.rsqrt(xs_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ht_n = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                t_mse = (xs_n - ht_n).pow(2).mean()
                hid_loss = t_mse if hid_loss is None else (hid_loss + t_mse)
                n_taps_hit += 1
        h = rms_norm(x, out_norm_p, gg.rms_eps)

        B0, T0, D0 = h.shape
        h_flat = h.reshape(B0 * T0, D0)
        ti_flat = ti_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.long)
        tlp_flat = tlp_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32)
        t16_flat = t16_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32) if t16_mb is not None else None
        wt_flat = w_mb.reshape(B0 * T0).to(dev, dtype=torch.float32) if w_mb is not None else None
        wt_tot = wt_flat.sum().clamp_min(1e-6) if wt_flat is not None else float(B0 * T0)

        h_leaf = h_flat.detach().requires_grad_(True)
        if lm_w_cached is not None:
            lm_w = None
            lm_req = (lm_grad_acc is not None)
            lm_leaf = lm_w_cached.detach().requires_grad_(lm_req)
            if lm_req:
                lm_leaf.grad = lm_grad_acc
        else:
            lm_w = lm_wrap.materialize(dev)
            lm_req = lm_w.requires_grad
            lm_leaf = lm_w.detach().requires_grad_(True) if lm_req else lm_w

        mb_loss_val = 0.0
        # Zero-VRAM V22.4 `partitioned_kl_fwd_bwd_k` lets us use 1024-token chunks even for 248k vocab!
        tok_chunk = 512 if vram_gb < 20.0 else 1024
        for c0 in range(0, B0 * T0, tok_chunk):
            c1 = min(c0 + tok_chunk, B0 * T0)
            wc = wt_flat[c0:c1] if wt_flat is not None else None
            if wc is not None and wc.sum().item() == 0.0:
                continue
            logits = F.linear(h_leaf[c0:c1], lm_leaf)
            t16_c = t16_flat[c0:c1] if t16_flat is not None else None
            ckl = v11.partitioned_kl_loss(logits, ti_flat[c0:c1], tlp_flat[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
            frac = (wc.sum() / wt_tot) if wc is not None else (float(c1 - c0) / float(B0 * T0))
            chunk_loss = ckl * frac
            mb_loss_val += float(chunk_loss.item())
            (chunk_loss * inv_ga).backward()
            del logits, ckl, chunk_loss

        if lm_w is not None:
            if lm_req and lm_leaf.grad is not None:
                lm_w.backward(lm_leaf.grad)
            del lm_leaf, lm_w
        else:
            del lm_leaf

        if hid_loss is not None and n_taps_hit > 0 and hid_w_eff > 0.0:
            hid_scale = hid_w_eff / float(n_taps_hit)
            mb_loss_val += float(hid_loss.item()) * hid_scale
            if h_leaf.grad is not None:
                torch.autograd.backward(
                    [h_flat, hid_loss],
                    [h_leaf.grad, torch.full_like(hid_loss, hid_scale * inv_ga)],
                )
            else:
                (hid_loss * (hid_scale * inv_ga)).backward()
        elif h_leaf.grad is not None:
            h_flat.backward(h_leaf.grad)
        return mb_loss_val

    for step in range(1, steps + 1):
        t_s = time.time()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(tr_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_tr["ids"].shape[0], generator=rng) if chat_tr is not None else None
        loss_val = 0.0
        inv_ga = 1.0 / float(grad_accum)
        n_chat_ga = max(1, grad_accum // 4) if chat_tr is not None else 0
        n_ord_ga = grad_accum - n_chat_ga

        lm_w_step = lm_wrap.materialize_detached(dev) if use_step_cached_lm else None
        lm_grad_acc = torch.zeros_like(lm_w_step) if (lm_w_step is not None and lm_req_step) else None

        for ga in range(grad_accum):
            if lc_tr is not None and (step % 4 == 0) and ga == 0:
                li = (step // 4) % lc_tr["ids"].shape[0]
                mb_val = _fwd_bwd_mb(
                    lc_tr["ids"][li : li + 1], lc_tr["top_idx"][li : li + 1], lc_tr["top_lp"][li : li + 1], inv_ga,
                    lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            elif ga < n_ord_ga:
                offs = (torch.arange(micro_bs) + ga * micro_bs) % tr_ids.shape[0]
                idx_b = perm[offs]
                ht_mb = ({il_t: t_buf[idx_b] for il_t, t_buf in tr_hid_taps.items()} if tr_hid_taps is not None else None)
                mb_val = _fwd_bwd_mb(
                    tr_ids[idx_b], tr_ti[idx_b], tr_tlp[idx_b], inv_ga,
                    t16_mb=(tr_t16[idx_b] if tr_t16 is not None else None),
                    hid_targets=ht_mb,
                    lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            else:
                cb = min(2, micro_bs)
                coffs = (torch.arange(cb) + (ga - n_ord_ga) * cb) % chat_tr["ids"].shape[0]
                ci = chat_perm[coffs]
                t_len = min(chat_tr["ids"].shape[1], max(64, ((max(int(chat_tr["lens"][int(j)]) for j in ci) + 63) // 64) * 64))
                mb_val = _fwd_bwd_mb(
                    chat_tr["ids"][ci, :t_len], chat_tr["top_idx"][ci, :t_len], chat_tr["top_lp"][ci, :t_len], inv_ga,
                    t16_mb=(chat_tr["tail16"][ci, :t_len] if "tail16" in chat_tr else None),
                    w_mb=chat_tr["weights"][ci, :t_len],
                    lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            loss_val += mb_val * inv_ga

        if lm_grad_acc is not None:
            del lm_w_step
            lm_wrap.backward_from_dw(lm_grad_acc, dev)
            del lm_grad_acc
        elif lm_w_step is not None:
            del lm_w_step

        if not math.isfinite(loss_val) or loss_val > 10.0:
            print(f"  [Qwen35MoE S2] step {step:02d}/{steps} | SPIKE GUARD: train_KL={loss_val:.5f} -> skip", flush=True)
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params + ssm_params, 1.0)
        opt.step()
        if prox_l2 > 0.0:
            lr_sc_cur = opt.param_groups[0]["lr"]
            with torch.no_grad():
                for p in scale_params:
                    p.add_(1.0 - p, alpha=lr_sc_cur * prox_l2)
        with torch.no_grad():
            for ld in layers_meta:
                if "ssm_a" in ld["ssm"]:
                    ld["ssm"]["ssm_a"].clamp_(max=-1e-5)
        sched.step()

        if step >= ema_start:
            with torch.no_grad():
                if ema_scales is None:
                    ema_scales = [p.detach().cpu().clone() for p in scale_params]
                    ema_norms = [p.detach().cpu().clone() for p in norm_params]
                    ema_ssm = [p.detach().cpu().clone() for p in ssm_params]
                else:
                    for e, p in zip(ema_scales, scale_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_norms, norm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_ssm, ssm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)

        if step <= 4 or step % 4 == 0 or step == steps:
            print(f"  [Qwen35MoE S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s", flush=True)

    # Restore Scale Soup EMA
    if ema_scales is not None:
        with torch.no_grad():
            for p, e in zip(scale_params, ema_scales):
                p.copy_(e.to(dev))
            for p, e in zip(norm_params, ema_norms):
                p.copy_(e.to(dev))
            for p, e in zip(ssm_params, ema_ssm):
                p.copy_(e.to(dev))

    # Fold learned superblock scales (d, dmin) bit-exactly into stock GGML bytes
    with torch.no_grad():
        if lm_wrap.s_d is not None:
            lm_wrap.raw_cpu = fold_scales_into_raw(
                lm_wrap.raw_cpu, lm_wrap.fmt,
                lm_wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                (lm_wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if lm_wrap.s_dm is not None else None),
            )
            lm_wrap.raw_fast = lm_wrap.raw_cpu.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
            lm_wrap.s_d = None
            lm_wrap.s_dm = None
        for ld in layers_meta:
            for wrap in ld["quant"].values():
                if wrap.s_d is not None:
                    wrap.raw_cpu = fold_scales_into_raw(
                        wrap.raw_cpu, wrap.fmt,
                        wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                        (wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if wrap.s_dm is not None else None),
                    )
                    wrap.raw_fast = wrap.raw_cpu.to(dev) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                    wrap.s_d = None
                    wrap.s_dm = None

    del opt, ema_scales, ema_norms, ema_ssm
    gc.collect()
    torch.cuda.empty_cache()

    # Dev-Gated 2-Fold Consensus LM-Head & Non-Expert Discrete Polish (internal_dev ONLY!)
    if code_flips:
        t_cf = time.time()
        supported_cf = {"Q3_K", "Q4_K", "Q5_K", "Q6_K"}

        @torch.no_grad()
        def _quick_dev_kl() -> float:
            tot_kl, n_dom = 0.0, 0
            lm_w_v = lm_wrap.materialize(dev)
            for dom in ("fineweb", "code_math", "longctx"):
                if dom not in dev_gate:
                    continue
                ids_v = dev_gate[dom]["ids"]
                bs_v = 1 if dom == "longctx" else 4
                d_kl = 0.0
                for s0 in range(0, ids_v.shape[0], bs_v):
                    s1 = min(s0 + bs_v, ids_v.shape[0])
                    x = emb_cpu[ids_v[s0:s1]].to(dev, dtype=torch.bfloat16)
                    for il in range(gg.n_layers):
                        x = layer_fns[il](x)
                    h = rms_norm(x, out_norm_p, gg.rms_eps).reshape(-1, gg.n_embd)
                    ti_v = dev_gate[dom]["top_idx"][s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                    tlp_v = dev_gate[dom]["top_lp"][s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                    for c0 in range(0, h.shape[0], 512):
                        c1 = min(c0 + 512, h.shape[0])
                        logits = F.linear(h[c0:c1], lm_w_v)
                        d_kl += float(v11.partitioned_kl_loss(logits, ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / (ids_v.shape[0] * ids_v.shape[1])
                tot_kl += d_kl
                n_dom += 1
            return tot_kl / max(1, n_dom)

        if gg.has_output and lm_wrap.fmt in supported_cf:
            val_before = _quick_dev_kl()
            lm_p = nn.Parameter(lm_wrap.materialize(dev).detach())
            g_lm_folds = []
            for fsl in (slice(0, 12), slice(12, 24)):
                lm_p.grad = None
                n_chunks = math.ceil((fsl.stop - fsl.start) / 2)
                for s0 in range(fsl.start, fsl.stop, 2):
                    s1 = min(s0 + 2, fsl.stop)
                    with torch.no_grad():
                        x = emb_cpu[tr_ids[s0:s1]].to(dev, dtype=torch.bfloat16)
                        for il in range(gg.n_layers):
                            x = layer_fns[il](x)
                        h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                    ti_f = tr_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                    tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                    for c0 in range(0, h.shape[0], 512):
                        c1 = min(c0 + 512, h.shape[0])
                        logits = F.linear(h[c0:c1], lm_p)
                        ckl = v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * ((c1 - c0) / float(h.shape[0] * n_chunks))
                        ckl.backward()
                g_lm_folds.append(lm_p.grad.detach().cpu().clone() if lm_p.grad is not None else None)
            del lm_p
            torch.cuda.empty_cache()

            if g_lm_folds[0] is not None and g_lm_folds[1] is not None:
                backup_lm = lm_wrap.raw_cpu.clone()
                r_lm_new = lm_wrap.raw_cpu.clone()
                nf_lm = 0
                for r0 in range(0, r_lm_new.shape[0], 32768):
                    r1 = min(r0 + 32768, r_lm_new.shape[0])
                    rc = r_lm_new[r0:r1].to(dev)
                    ga_c = g_lm_folds[0][r0:r1].to(dev)
                    gb_c = g_lm_folds[1][r0:r1].to(dev)
                    if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                        rc, n_sb = v11.proximal_subblock_updates_k(lm_wrap.fmt, rc, ga_c, gb_c, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                        nf_lm += n_sb
                    if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K"):
                        rc, nf = v11.proximal_code_flips_any(lm_wrap.fmt, rc, ga_c, gb_c, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                        nf_lm += nf
                    r_lm_new[r0:r1].copy_(rc.cpu())
                if nf_lm > 0:
                    lm_wrap.raw_cpu = r_lm_new
                    lm_wrap.raw_fast = r_lm_new.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                    val_after = _quick_dev_kl()
                    if val_after < val_before:
                        print(f"  [Qwen35MoE S2 Flips] ACCEPTED {nf_lm:,} LM-head updates | dev_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
                    else:
                        lm_wrap.raw_cpu = backup_lm
                        lm_wrap.raw_fast = backup_lm.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                        print(f"  [Qwen35MoE S2 Flips] ROLLED BACK {nf_lm:,} LM-head updates ({val_before:.5f} -> {val_after:.5f})", flush=True)
                del backup_lm, g_lm_folds

    # Write Stage 2 GGUF & sanitize metadata cleanly
    tmp_raw = out_gguf.with_suffix(".gguf.rawtmp")
    tmp_san = out_gguf.with_suffix(".gguf.santmp")
    shutil.copy2(s1_gguf, tmp_raw)
    with open(tmp_raw, "r+b") as fp:
        def write_at(name: str, data_bytes: bytes):
            e = gg.tensors[name]
            assert len(data_bytes) == e.nbytes, f"{name}: {len(data_bytes)} != {e.nbytes}"
            fp.seek(e.offset)
            fp.write(data_bytes)

        write_at("output_norm.weight", out_norm_p.detach().cpu().float().numpy().tobytes())
        if gg.has_output:
            write_at("output.weight", lm_wrap.raw_cpu.numpy().tobytes())
        for il, ld in enumerate(layers_meta):
            for sub, p in ld["norms"].items():
                write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
            for sub, p in ld["ssm"].items():
                write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
            for wrap in ld["quant"].values():
                write_at(wrap.name, wrap.raw_cpu.numpy().tobytes())

    gg.close()
    san.sanitize_gguf(tmp_raw, tmp_san, tier_name=tier_name, model_name=model_name)
    tmp_raw.unlink(missing_ok=True)
    os.replace(tmp_san, out_gguf)
    del layers_meta, lm_wrap, scale_params, norm_params, ssm_params
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen35MoE S2] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 7. Blind 5-Domain Held-Out KL Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path) -> dict[str, Any]:
    val_d = torch.load(cache_dir / "teacher_qwen35moe_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = Qwen35MoEGGUF(gguf_path, eng=eng)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    doms = ("fineweb", "wikitext2", "code_math", "longctx")
    eval_doms = list(doms) + (["chat"] if "chat" in val_d else [])
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    bs_e = 16 if vram_gb >= 22.0 else 8

    # Single-pass layer streaming across all 5 blind domains
    hs = {k: emb[val_d[k]["ids"]].to(torch.bfloat16) for k in eval_doms}
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        for k, x in hs.items():
            bs_cur = 1 if k == "longctx" else bs_e
            for s0 in range(0, x.shape[0], bs_cur):
                s1 = min(s0 + bs_cur, x.shape[0])
                x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
        del w
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)

    res: dict[str, Any] = {"file": gguf_path.name, "size_gb": round(gguf_path.stat().st_size / 1e9, 3)}
    kls = []
    for k in doms:
        h_all = hs[k]
        ti = val_d[k]["top_idx"]
        tlp = val_d[k]["top_lp"]
        tot_kl = 0.0; tot_top1 = 0; tot_n = 0
        for b in range(h_all.shape[0]):
            hb = rms_norm(h_all[b].to(dev), out_norm, gg.rms_eps)
            for c0 in range(0, hb.shape[0], 256):
                c1 = min(c0 + 256, hb.shape[0])
                logits = F.linear(hb[c0:c1], lm_w).float()
                lp_q = F.log_softmax(logits, dim=-1)
                idx_c = ti[b, c0:c1].to(dev, dtype=torch.long)
                lp_p = tlp[b, c0:c1].to(dev, dtype=torch.float32)
                p = lp_p.exp()
                lq_sel = lp_q.gather(1, idx_c)
                p_tail = (1.0 - p.sum(dim=-1)).clamp(min=1e-12)
                q_tail = (1.0 - lq_sel.exp().sum(dim=-1)).clamp(min=1e-12)
                kl = (p * (lp_p - lq_sel)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())
                tot_kl += float(kl.clamp(min=0.0).sum().item())
                tot_top1 += int((logits.argmax(dim=-1) == idx_c[:, 0]).sum().item())
                tot_n += (c1 - c0)
        res[f"{k}_kl"] = round(tot_kl / tot_n, 5)
        res[f"{k}_top1"] = round(100.0 * tot_top1 / tot_n, 2)
        kls.append(tot_kl / tot_n)

    if "chat" in hs:
        cd = val_d["chat"]
        h_all = hs["chat"]
        ti, tlp, wt = cd["top_idx"], cd["top_lp"], cd["weights"]
        tot_kl = 0.0; tot_top1 = 0.0; tot_w = 0.0
        for b in range(h_all.shape[0]):
            hb = rms_norm(h_all[b].to(dev), out_norm, gg.rms_eps)
            for c0 in range(0, hb.shape[0], 256):
                c1 = min(c0 + 256, hb.shape[0])
                w_c = wt[b, c0:c1].to(dev)
                if w_c.sum().item() == 0.0:
                    continue
                logits = F.linear(hb[c0:c1], lm_w).float()
                lp_q = F.log_softmax(logits, dim=-1)
                idx_c = ti[b, c0:c1].to(dev, dtype=torch.long)
                lp_p = tlp[b, c0:c1].to(dev, dtype=torch.float32)
                p = lp_p.exp()
                lq_sel = lp_q.gather(1, idx_c)
                p_tail = (1.0 - p.sum(dim=-1)).clamp(min=1e-12)
                q_tail = (1.0 - lq_sel.exp().sum(dim=-1)).clamp(min=1e-12)
                kl = (p * (lp_p - lq_sel)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())
                mask = (w_c > 0).float()
                tot_kl += float((kl.clamp(min=0.0) * mask).sum().item())
                tot_top1 += float(((logits.argmax(dim=-1) == idx_c[:, 0]).float() * mask).sum().item())
                tot_w += float(mask.sum().item())
        res["chat_kl"] = round(tot_kl / max(1.0, tot_w), 5)
        res["chat_top1"] = round(100.0 * tot_top1 / max(1.0, tot_w), 2)
        res["mean_kl_5dom"] = round((sum(kls) + res["chat_kl"]) / 5.0, 5)

    res["mean_kl"] = round(sum(kls) / len(kls), 5)
    gg.close()
    del emb, hs, lm_w, out_norm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen35MoE Eval] {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="FiskQ V22.5 End-to-End Pipeline for qwen35moe (MiniCPM-o-5_5)")
    ap.add_argument("--bf16-gguf", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--alloc-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="MiniCPM-o-5_5")
    ap.add_argument("--model-prefix", type=str, default="MiniCPM-o-5_5-FiskQ")
    ap.add_argument("--tiers", nargs="+", default=["IQ2_XS", "IQ3_XXS", "IQ3_S"])
    ap.add_argument("--stage2-steps", type=int, default=36)
    ap.add_argument("--expert-batch", type=int, default=32)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--stage0-only", action="store_true")
    ap.add_argument("--eval-only", type=Path, default=None)
    args = ap.parse_args()

    if args.eval_only is not None:
        evaluate_gguf_kl(args.eval_only, args.cache_dir)
        return

    if not args.skip_parity:
        sanity_check_parity(args.bf16_gguf, args.tokenizer_dir)

    build_teacher_caches(args.bf16_gguf, args.tokenizer_dir, args.cache_dir)
    sens_path = build_sensitivity_table(args.bf16_gguf, args.cache_dir, args.alloc_dir / "qwen35moe_sensitivity_table.json")
    alloc_paths = {t: solve_mckp_tier(sens_path, t, QWEN35MOE_TIERS[t], args.alloc_dir) for t in args.tiers}

    if args.stage0_only:
        print("[Qwen35MoE] Stage 0 complete!", flush=True)
        return

    summary = []
    summary_path = args.out_dir / "qwen35moe_eval_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = []

    for tname in args.tiers:
        s1_gguf = run_stage1_tier(
            tname, alloc_paths[tname], args.bf16_gguf, args.cache_dir, args.out_dir,
            model_prefix=args.model_prefix, expert_batch=args.expert_batch,
        )
        ev_s1 = evaluate_gguf_kl(s1_gguf, args.cache_dir)
        ev_s1["stage"] = "S1"
        ev_s1["tier"] = tname
        summary.append(ev_s1)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        s2_gguf = run_stage2_tier(
            s1_gguf, args.cache_dir,
            tier_name=tname, model_name=args.model_name,
            steps=args.stage2_steps, s1_kl=ev_s1["mean_kl"],
        )
        ev_s2 = evaluate_gguf_kl(s2_gguf, args.cache_dir)
        ev_s2["stage"] = "S2"
        ev_s2["tier"] = tname
        summary.append(ev_s2)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Keep S2 winner and remove intermediate S1 file only if S2 strictly improved!
        if ev_s2["mean_kl"] < ev_s1["mean_kl"]:
            s1_gguf.unlink(missing_ok=True)
            print(
                f"[Qwen35MoE {tname}] S2 WON: mean_kl {ev_s1['mean_kl']:.5f} -> {ev_s2['mean_kl']:.5f} "
                f"(saved {s2_gguf.name})",
                flush=True,
            )
        else:
            print(
                f"[Qwen35MoE {tname}] S1 retained alongside S2 ({ev_s1['mean_kl']:.5f} vs {ev_s2['mean_kl']:.5f})",
                flush=True,
            )

    print("[Qwen35MoE] ALL REQUESTED TIERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
