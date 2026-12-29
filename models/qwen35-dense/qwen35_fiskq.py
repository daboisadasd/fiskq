"""
FiskQ (Fisher-Knapsack Quantization) End-to-End Pipeline for Qwen3.5 Dense + Vision (`qwen35`) models
(e.g. Sandflow/dust-research-v1-9b, Qwen/Qwen3.5-9B, Qwen/Qwen3.5-4B, Qwen/Qwen3.5-27B).

Runs cleanly on BOTH consumer GPUs (12–24 GB VRAM, e.g. RTX 3080 Ti / 3090 / 4090 / 5090)
and high-VRAM Linux/Colab GPUs (A100 / H100 / RTX PRO 6000).

Exact 1-to-1 match to ggml-org/llama.cpp src/models/qwen35.cpp & conversion/qwen.py:
  - Hybrid 3:1 Gated DeltaNet (`linear_attention`, tiled V-head layout) + Gated Full Attention (`full_attention`)
  - Full-attention interleaved [Q, gate] projection + per-head QK RMSNorm + Partial NeoX MRoPE + sigmoid output gate
  - Linear-attention fused or split (attn_qkv_gate / attn_qkv+attn_gate, ssm_beta_alpha / ssm_beta+ssm_alpha),
    depthwise causal Conv1D + SiLU, L2 QK norm, fused DeltaNet TRSM kernel, and per-head gated RMSNorm
  - Dense SwiGLU FFN with exact lossless up<->down channel equalization
  - All 12 mandatory V11+ FiskQ levers:
      F07 16-bucket tail KL + hybrid RKL + diverse calibration (incl. Tool-Calling JSON & Multilingual)
      + 5-domain held-out eval (FineWeb, WikiText-2, Code+Math, LongCtx 4096, Chat w/ boundary tracking)
      + exact reverse-mode KL-Fisher & measured format dKL + MCKP allocator
      + Stage 1 SplitHessian EB + GPTAQ + Channel Smoothing + SwiGLU Equalization
      + Stage 2 GPU-resident KL recovery (frozen ssm_norm for 4K stability) + Scale Soup EMA
        + zero-VRAM sub-block (sc, m) refinement + val-gated 2-fold discrete code flips.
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
    "/content/llama.cpp/gguf-py",
):
    if p and p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from fiskq import multi_gpu as mgpu
from fiskq import v11_upgrades as v11
from fiskq import v22_gsq_rco as v22
from fiskq.engine import nvrtc_nvfp4 as nv4

if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability(0)
    _vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Qwen3.5] GPU={torch.cuda.get_device_name(0)} (sm_{_cap[0]}{_cap[1]}, {_vram:.1f} GiB)", flush=True)

import gguf
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_deltanet as dn
import sm120_gguf_qwen4_formats as q4f

torch.set_float32_matmul_precision("high")
QK_K = 256

# Default descending tier targets calibrated for 9B Qwen3.5 (~17.92 GB BF16 text trunk).
# Automatically scaled proportionally for other sizes (4B / 27B) via `resolve_tier_targets`.
QWEN35_9B_TIERS = {
    "Q6_K_XL": {"target_gb": 7.50, "k_only": True},   # Ultra-lossless ~6.7 bpw
    "Q5_K_XL": {"target_gb": 6.70, "k_only": True},   # Near-lossless ~6.0 bpw
    "Q5_K_M":  {"target_gb": 6.20, "k_only": True},   # Compact Q5 ~5.5 bpw (smaller than stock Q5_K_M 6.50 GB)
    "Q4_K_XL": {"target_gb": 5.65, "k_only": True},   # Pure K-quant sweet spot (matches stock Q4_K_M 5.69 GB)
    "NVFP4":   {"target_gb": 5.15, "k_only": False, "nvfp4": True},  # Native Blackwell FP4 Tensor Core tier (~80% NVFP4 dense + MCKP outlier rescue @ IQ4_XS size!)
    "IQ4_XS":  {"target_gb": 5.15, "k_only": False},  # IQ4 sweet spot (smaller than stock IQ4_XS 5.30 GB)
    "IQ3_S":   {"target_gb": 4.45, "k_only": False},  # 6–8 GB VRAM workhorse
    "IQ3_XXS": {"target_gb": 4.00, "k_only": False},  # Ultra-compact 4 GB tier
}
REF_BF16_GB = 17.92

DENSE_IQ_FORMATS = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
DENSE_K_FORMATS  = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
ATTN_KV_FORMATS  = ["Q5_K", "Q6_K", "Q8_0"]  # tiny KV projections — protect at high precision!
EMBD_FORMATS     = ["IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
EMBD_K_FORMATS   = ["Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]

_RATE_DIST = {
    "IQ1_S": 0.1350, "IQ1_M": 0.1050,
    "IQ2_XXS": 0.0680, "IQ2_XS": 0.0495, "IQ2_S": 0.0365, "Q2_K": 0.0410,
    "IQ3_XXS": 0.0195, "Q3_K": 0.0155, "IQ3_S": 0.0128,
    "IQ4_XS": 0.0046, "Q4_K": 0.0038, "Q5_K": 0.00105, "Q6_K": 0.00027, "Q8_0": 0.000032,
}

# Quantizable projection suffixes (ssm_beta_alpha / ssm_beta / ssm_alpha are <0.5 MB and kept lossless BF16/F16!)
QUANT_SFX = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)
# Small FP32/BF16 state & norm parameters
NORM_TRAINABLE_SFX = (
    "attn_norm.weight", "post_attention_norm.weight",
    "attn_q_norm.weight", "attn_k_norm.weight",
)
# Frozen in Stage 2 to prevent 4K DeltaNet state-norm drift; ssm_a & ssm_dt.bias ARE tuned at lr_ssm!
SSM_TRAINABLE_SFX = ("ssm_dt.bias", "ssm_a")
SSM_FROZEN_SFX = (
    "ssm_norm.weight", "ssm_conv1d.weight",
    "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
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


def resolve_tier_targets(bf16_gguf: Path) -> dict[str, dict[str, Any]]:
    bf16_gb = bf16_gguf.stat().st_size / 1e9
    ratio = bf16_gb / REF_BF16_GB
    if 0.90 <= ratio <= 1.10:
        return dict(QWEN35_9B_TIERS)
    return {
        k: {"target_gb": round(v["target_gb"] * ratio, 2), "k_only": v["k_only"], "nvfp4": bool(v.get("nvfp4", False))}
        for k, v in QWEN35_9B_TIERS.items()
    }


# ---------------------------------------------------------------------------
# 1. Zero-Copy MMAP GGUF Reader for Qwen3.5 Dense (`qwen35`)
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
        numel *= d
    if fmt == "NVFP4":
        assert numel % nv4.QK_NVFP4 == 0, f"{shape_pt} not divisible by {nv4.QK_NVFP4} for NVFP4"
        return (numel // nv4.QK_NVFP4) * nv4.NVFP4_BLOCK_BYTES
    qt = getattr(gguf.GGMLQuantizationType, fmt)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    assert numel % bs == 0, f"{shape_pt} not divisible by {bs} for {fmt}"
    return (numel // bs) * ts


class Qwen35GGUF:
    def __init__(self, path: str | Path, eng: q4f.SM120Qwen4FormatEngine | None = None):
        self.path = Path(path)
        self.eng = eng
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        p = str(self.kv.get("general.architecture", "qwen35"))
        self.arch = p
        n_block_all = int(self.kv[f"{p}.block_count"])
        n_nextn = int(self.kv.get(f"{p}.nextn_predict_layers", 0))
        self.n_layers = max(1, n_block_all - n_nextn)
        while self.n_layers > 0 and f"blk.{self.n_layers - 1}.attn_norm.weight" not in self.tensors:
            self.n_layers -= 1
        self.n_embd = int(self.kv[f"{p}.embedding_length"])
        self.n_ff = int(self.kv[f"{p}.feed_forward_length"])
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

        # Exact layer type map matching qwen35.cpp:17-23
        recr_arr = self.kv.get(f"{p}.attention.recurrent_layers")
        if isinstance(recr_arr, list) and len(recr_arr) >= self.n_layers:
            self.is_recr = [bool(recr_arr[i]) for i in range(self.n_layers)]
        else:
            # Verify against actual tensor presence if available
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
            shape_pt = tuple(reversed(dims))
            if qtype == nv4.GGML_TYPE_NVFP4:
                bs, ts = nv4.QK_NVFP4, nv4.NVFP4_BLOCK_BYTES
            else:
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
        if e.qtype == nv4.GGML_TYPE_NVFP4:
            raw = self.load_raw_u8(name, device="cuda" if str(device) != "cpu" else "cpu")
            n_rows = 1
            for d in e.shape_pt[:-1]:
                n_rows *= d
            cols = e.shape_pt[-1]
            raw = raw.view(n_rows, cols // nv4.QK_NVFP4, nv4.NVFP4_BLOCK_BYTES)
            sname = nv4.scale_name_for(name)
            s2 = float(self.load_tensor(sname, device="cpu", dtype=torch.float32).item()) if sname in self.tensors else 1.0
            nv_dev = torch.device(device) if str(device) != "cpu" else torch.device("cuda:0")
            nv_eng = nv4.NVRTCNVFP4Engine.get(nv_dev)
            w = nv_eng.unpack(raw, s2, dtype=dtype)
            return w.view(*e.shape_pt).to(device=device, dtype=dtype)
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
        if qt == gguf.GGMLQuantizationType.Q8_0:
            raw = self.load_raw_u8(name, device="cuda" if str(device) != "cpu" else "cpu")
            n_rows = 1
            for d in e.shape_pt[:-1]:
                n_rows *= d
            cols = e.shape_pt[-1]
            raw = raw.view(n_rows, cols // 32, 34)
            chunk = 32768
            if n_rows <= chunk:
                w = q4f.unpack_q8_0(raw)
            else:
                w = torch.empty((n_rows, cols), device=raw.device, dtype=torch.bfloat16)
                for r0 in range(0, n_rows, chunk):
                    r1 = min(r0 + chunk, n_rows)
                    w[r0:r1] = q4f.unpack_q8_0(raw[r0:r1]).to(torch.bfloat16)
            return w.view(*e.shape_pt).to(device=device, dtype=dtype)
        assert self.eng is not None, f"Need format engine to unpack {name} ({qt.name})"
        n_rows = 1
        for d in e.shape_pt[:-1]:
            n_rows *= d
        cols = e.shape_pt[-1]
        raw = self.load_raw_u8(name, device="cuda").view(n_rows, cols // QK_K, -1)
        chunk = 32768
        if n_rows <= chunk:
            w = self.eng.unpack_scaled_bf16_any(qt.name, raw)[0]
        else:
            w = torch.empty((n_rows, cols), device="cuda", dtype=torch.bfloat16)
            for r0 in range(0, n_rows, chunk):
                r1 = min(r0 + chunk, n_rows)
                w[r0:r1] = self.eng.unpack_scaled_bf16_any(qt.name, raw[r0:r1])[0]
        return w.view(*e.shape_pt).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Exact Qwen3.5 Forward Pass (1-to-1 Match to llama.cpp qwen35.cpp)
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


def load_layer_weights(gg: Qwen35GGUF, il: int, device="cuda", dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    w: dict[str, torch.Tensor] = {}
    pfx = f"blk.{il}."
    for tname in gg.tensors:
        if not tname.startswith(pfx):
            continue
        sub = tname[len(pfx):]
        if sub.endswith(".scale") or sub.endswith(".input_scale"):
            continue
        is_fp32 = (sub in NORM_TRAINABLE_SFX) or (sub in ("ssm_norm.weight", "ssm_dt.bias", "ssm_a"))
        w[sub] = gg.load_tensor(tname, device=device, dtype=(torch.float32 if is_fp32 else dtype))
    return w


def forward_linear_attn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35GGUF) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 Gated DeltaNet matching llama.cpp qwen35.cpp:390-525.
    Returns (attn_out, ssm_out_input_2d) so Stage 1 captures the exact H37 ssm_out Hessian."""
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

    beta = torch.sigmoid(beta_raw.float())  # [B, T, n_v]
    gate = F.softplus(alpha_raw.float() + w["ssm_dt.bias"].float()) * w["ssm_a"].float()  # [B, T, n_v]

    # Causal depthwise conv1d + SiLU (exact match to ggml_ssm_conv)
    conv_w = w["ssm_conv1d.weight"]  # [conv_dim, d_conv]
    k_conv = conv_w.shape[-1]
    qkv_t = qkv_mixed.transpose(1, 2).float()  # [B, conv_dim, T]
    conv_out = F.conv1d(F.pad(qkv_t, (k_conv - 1, 0)), conv_w.float().unsqueeze(1), groups=conv_dim)
    conv_out = F.silu(conv_out).transpose(1, 2)  # [B, T, conv_dim]

    q = l2_norm(conv_out[..., :key_dim].view(B, T, n_k, head_k), gg.rms_eps)
    k = l2_norm(conv_out[..., key_dim : 2 * key_dim].view(B, T, n_k, head_k), gg.rms_eps)
    v = conv_out[..., 2 * key_dim :].view(B, T, n_v, head_v)

    # CRITICAL: llama.cpp conversion/qwen.py `_reorder_v_heads` stores V/Z/alpha/beta in TILED order
    # (num_v_per_k, num_k_heads), so broadcast Q/K by `.repeat` (NOT repeat_interleave)!
    if n_k != n_v:
        rep = n_v // n_k
        q = q.repeat(1, 1, rep, 1)
        k = k.repeat(1, 1, rep, 1)

    core_out, _ = dn.fast_chunk_gated_delta_rule(
        q, k, v, gate, beta,
        chunk_size=64,
        use_qk_l2norm_in_kernel=False,
    )
    # Per-head gated RMSNorm: rms_norm(core_out, ssm_norm) * silu(z)
    z_4d = z.view(B, T, n_v, head_v)
    normed = rms_norm(core_out, w["ssm_norm.weight"], gg.rms_eps).float()
    gated = (normed * F.silu(z_4d.float())).to(w["ssm_out.weight"].dtype)
    ssm_in_2d = gated.reshape(B, T, val_dim)
    out = F.linear(ssm_in_2d, w["ssm_out.weight"])
    return out, ssm_in_2d


def forward_full_attn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35GGUF) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 Gated Full Attention matching llama.cpp qwen35.cpp:313-388."""
    B, T, _ = h.shape
    nh, nkv, hd = gg.n_heads, gg.n_kv_heads, gg.head_dim

    # attn_q outputs interleaved [Q_h, gate_h] per head (qwen35.cpp:334-352)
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


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: Qwen35GGUF, il: int) -> torch.Tensor:
    h = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    if gg.is_recr[il]:
        a_out, _ = forward_linear_attn(h, w, gg)
    else:
        a_out, _ = forward_full_attn(h, w, gg)
    x = x + a_out
    h2 = rms_norm(x, w["post_attention_norm.weight"], gg.rms_eps)
    ffn = F.linear(F.silu(F.linear(h2, w["ffn_gate.weight"])) * F.linear(h2, w["ffn_up.weight"]), w["ffn_down.weight"])
    return x + ffn


@torch.no_grad()
def sanity_check_parity(bf16_gguf: Path, hf_dir: Path, prompt: str = "The capital of France is") -> list[tuple[str, float]]:
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    gg = Qwen35GGUF(bf16_gguf)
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
    print(f"[Qwen3.5 Parity] {prompt!r} -> top5={top5}", flush=True)
    gg.close()
    del emb, lm_w, out_norm
    torch.cuda.empty_cache()
    return top5


# ---------------------------------------------------------------------------
# 3. Leak-Free F07 FP32 Teacher Caches + Diverse Calibration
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


def _stream_chat_chunks(tok, seq_len: int, n_tr: int, n_va: int) -> tuple[dict, dict]:
    """Build leak-free OpenThoughts reasoning chat train & val tensors with boundary masks."""
    ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
    end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    close_ids = tok.encode("</think>", add_special_tokens=False)
    end_tok = end_ids[0] if end_ids else (tok.eos_token_id or 248046)
    close_tok = close_ids[0] if close_ids else None

    rows = []
    for r in ds:
        conv = r.get("conversations") or []
        if len(conv) < 2:
            continue
        u = str(conv[0].get("value", "")).strip()
        a = str(conv[1].get("value", "")).strip()
        if not u or not a or len(a) < 80:
            continue
        a_norm = a.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
        a_norm = a_norm.replace("<|begin_of_solution|>", "\n").replace("<|end_of_solution|>", "")
        prefix = f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
        full = prefix + a_norm + "<|im_end|>\n"
        p_ids = tok.encode(prefix, add_special_tokens=False)
        f_ids = tok.encode(full, add_special_tokens=False)
        if len(p_ids) >= seq_len - 32 or len(f_ids) < len(p_ids) + 32:
            continue
        f_ids = f_ids[:seq_len]
        ln = len(f_ids)
        pad = [end_tok] * (seq_len - ln)
        wt = [0.0] * seq_len
        for pos in range(max(0, len(p_ids) - 1), ln - 1):
            w = 1.0
            nxt = f_ids[pos + 1]
            if close_tok is not None and nxt == close_tok:
                w = 4.0
            elif nxt == end_tok:
                w = 4.0
            wt[pos] = w
        rows.append((f_ids + pad, wt, ln))
        if len(rows) >= n_tr + n_va:
            break

    def pack(sl):
        return {
            "ids": torch.tensor([x[0] for x in sl], dtype=torch.long),
            "weights": torch.tensor([x[1] for x in sl], dtype=torch.float32),
            "lens": torch.tensor([x[2] for x in sl], dtype=torch.long),
            "close_tok": close_tok,
            "end_tok": end_tok,
        }

    return pack(rows[:n_tr]), pack(rows[n_tr : n_tr + n_va])


@torch.no_grad()
def build_teacher_caches(bf16_gguf: Path, hf_dir: Path, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_p = cache_dir / "teacher_qwen35_f07_train.pt"
    va_p = cache_dir / "teacher_qwen35_f07_val.pt"
    cal_p = cache_dir / "calib_qwen35_multidomain_512x512.pt"

    if tr_p.exists() and va_p.exists() and cal_p.exists():
        tr_chk = torch.load(tr_p, map_location="cpu", weights_only=False)
        n_fw_cached = int(tr_chk.get("fineweb", {}).get("ids", torch.empty(0)).shape[0])
        if "tail16" in tr_chk.get("fineweb", {}) and "chat" in tr_chk and n_fw_cached >= 160:
            print(f"[Qwen3.5 Teacher] Reusing existing V18 caches (256 unique S2 seqs + tail16 + chat) in {cache_dir}", flush=True)
            return

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    print("[Qwen3.5 Teacher] Streaming leak-free Parquet corpora (V18 256-seq S2 teacher cache)...", flush=True)

    fw_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    fw_cal, d_fw1 = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 224)
    fw_tr1, d_fw2 = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 64, skip_docs=250)
    fw_va, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 16, skip_docs=250)
    # Extra 96 disjoint FineWeb train seqs AFTER val (total 160 unique FW train seqs, exact blind fw_va preserved!)
    fw_tr2, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 96, skip_docs=250)
    fw_tr = torch.cat([fw_tr1, fw_tr2], dim=0)

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_txt = "\n\n".join([x for x in wt_ds["text"] if len(x.strip()) > 30])
    wt_ids = tok.encode(wt_txt, add_special_tokens=False)
    wt_va = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)

    cm_it = iter(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True))
    cm_cal, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 192)
    cm_tr1, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 64, skip_docs=250)
    cm_va, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 16, skip_docs=250)
    # Extra 32 disjoint Code+Math train seqs AFTER val (total 96 -> 160+96=256 unique S2 seqs, exact cm_va preserved!)
    cm_tr2, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 32, skip_docs=250)
    cm_tr = torch.cat([cm_tr1, cm_tr2], dim=0)

    lc_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    lc_tr, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=3000)
    lc_va, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=100)
    lc_cal = lc_tr[:4].reshape(-1, 512)  # 32 chunks

    # Public diverse UD3.5-grade Agentic Tool-Calling + JSON + Non-Thinking + 10-Lang calibration slices
    div_cal = v11.stream_diverse_calib_chunks(tok, seq_len=512, n_tool=32, n_multi=32, n_chat_direct=16)
    if div_cal is not None and div_cal.shape[0] > 0:
        calib = torch.cat([fw_cal, cm_cal, lc_cal, div_cal], dim=0)
    else:
        calib = torch.cat([fw_cal, cm_cal, lc_cal], dim=0)
    torch.save(calib, cal_p)
    # Compact leak-free long-context agentic + reasoning + JSON calibration (~49K tokens: 16x2048 + 4x4096)
    lr_cal_p = cache_dir / "calib_qwen35_long_reason.pt"
    if not lr_cal_p.exists():
        lr_cal = v22.stream_long_reasoning_calib(tok, n_2k=16, n_4k=4)
        if lr_cal:
            torch.save(lr_cal, lr_cal_p)

    chat_tr_meta, chat_va_meta = _stream_chat_chunks(tok, seq_len=512, n_tr=32, n_va=16)

    # Stream all BF16 layers ONCE across ALL 9 train+val domains (9x less disk/PCIe I/O!)
    # Also captures 4 lightweight V12 BF16 hidden-state taps for sub-4-bit dense distillation.
    dev = torch.device("cuda")
    gg = Qwen35GGUF(bf16_gguf)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    tr_doms = {"fineweb": fw_tr, "code_math": cm_tr, "longctx": lc_tr, "chat": chat_tr_meta["ids"]}
    va_doms = {"fineweb": fw_va, "wikitext2": wt_va, "code_math": cm_va, "longctx": lc_va, "chat": chat_va_meta["ids"]}
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 16.0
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
            print(f"  [Qwen3.5 Teacher] layer {il+1:02d}/{gg.n_layers} ({time.time()-t0:.1f}s)", flush=True)

    tr_h = tr_states
    va_h = va_states

    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)

    def project_f07(ids_cpu: torch.Tensor, h_cpu: torch.Tensor, with_tail16: bool) -> dict[str, Any]:
        B, T, D = h_cpu.shape
        top_idx = torch.empty((B, T, 64), dtype=torch.int32)
        top_lp = torch.empty((B, T, 64), dtype=torch.float16)
        tail16 = torch.empty((B, T, 16), dtype=torch.float16) if with_tail16 else None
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

    tr_out = {k: project_f07(tr_doms[k], tr_h[k], with_tail16=(k != "longctx")) for k in tr_doms}
    tr_out["chat"].update({k: chat_tr_meta[k] for k in ("weights", "lens", "close_tok", "end_tok")})
    tr_out["tap_layers"] = tap_layers
    for k in ("fineweb", "code_math"):
        tr_out[k]["hid_taps"] = {il: tr_taps[k][il] for il in tap_layers}
    del tr_taps
    va_out = {k: project_f07(va_doms[k], va_h[k], with_tail16=False) for k in va_doms}
    va_out["chat"].update({k: chat_va_meta[k] for k in ("weights", "lens", "close_tok", "end_tok")})

    torch.save(tr_out, tr_p)
    torch.save(va_out, va_p)
    gg.close()
    del emb, lm_w, out_norm, tr_h, va_h
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.5 Teacher] Built V11+ F07 FP32 caches (tail16=True, chat=True, calib={calib.shape[0]}x512) in {(time.time()-t0)/60:.2f} min!", flush=True)


# ---------------------------------------------------------------------------
# 4. Exact 32-Layer Reverse-Mode KL-Fisher Sensitivity Table + MCKP Allocator
# ---------------------------------------------------------------------------

def build_sensitivity_table(bf16_gguf: Path, cache_dir: Path, out_path: Path) -> Path:
    if out_path.exists():
        tbl = json.loads(out_path.read_text(encoding="utf-8"))
        if tbl.get("exact_measured_dkl") and tbl.get("fisher_mc_v3") and len(tbl.get("tensors", {})) >= 100:
            print(f"[Qwen3.5 Alloc] Reusing exact MC-Fisher v3 sensitivity table ({len(tbl['tensors'])} tensors)", flush=True)
            return out_path

    t0 = time.time()
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = Qwen35GGUF(bf16_gguf, eng=eng)
    tr_c = torch.load(cache_dir / "teacher_qwen35_f07_train.pt", map_location="cpu", weights_only=False)
    ids_parts = [tr_c["fineweb"]["ids"][:16], tr_c["code_math"]["ids"][:16]]
    if "chat" in tr_c:
        ids_parts.append(tr_c["chat"]["ids"][:8])
    ids = torch.cat(ids_parts, dim=0)
    del tr_c, ids_parts

    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x_in = emb[ids].to(torch.bfloat16)

    # Forward pass saving layer inputs on CPU (zero VRAM bloat!)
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

    # Exact closed-form analytical lm_head Fisher P*(1-P) + exact K=4 Monte-Carlo KL-Fisher score probes!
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
                # Exact analytical diagonal Fisher for lm_head: E[(e_y - P)^2] = P * (1 - P)
                p_var = probs * (1.0 - probs)
                h_sb = hb_det[c0:c1].float().pow(2).view(-1, n_sb32_emb, 32).sum(dim=-1)  # [C, n_sb32]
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
    f_lm_sb32_cpu = f_lm_sb32.cpu() if not gg.has_output else None
    del lm_w, out_norm, f_lm_sb32
    torch.cuda.empty_cache()

    # Exact reverse-mode MC KL-Fisher across all layers (1 forward + retain_graph across K=4 probes -> <4 GB VRAM!)
    for il in range(gg.n_layers - 1, -1, -1):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        q_subs = [s for s in QUANT_SFX if s in w]
        w_params = {s: nn.Parameter(w[s].detach().clone()) for s in q_subs}
        w_run = dict(w)
        w_run.update(w_params)

        grad_prev_probes = [torch.zeros_like(grad_x_probes[0]) for _ in range(n_probes)]
        f_sb32_map = {s: torch.zeros((w[s].shape[0], w[s].shape[1] // 32), device=dev, dtype=torch.float32) for s in q_subs}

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
                            f_sb32_map[s].add_(gw.float().pow(2).view(w[s].shape[0], -1, 32).sum(dim=-1))

        with torch.no_grad():
            for s in q_subs:
                tname = f"blk.{il}.{s}"
                e = gg.tensors[tname]
                if s in ("attn_k.weight", "attn_v.weight"):
                    grp, cands = "attn_kv", ATTN_KV_FORMATS
                else:
                    grp, cands = "dense", DENSE_IQ_FORMATS
                cands = [f for f in cands if e.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
                dkl_map = v11.measure_format_dkl_exact(eng, w[s], f_sb32_map[s], cands)
                b_map = {f: tensor_nbytes(e.shape_pt, f) for f in cands}
                if grp == "dense" and e.shape_pt[-1] % nv4.QK_NVFP4 == 0:
                    nv_eng_p = nv4.NVRTCNVFP4Engine.get(dev)
                    _, _, wq_nv = nv_eng_p.pack_imatrix(w[s].float())
                    err_sb32 = (w[s].float() - wq_nv).pow(2).view(w[s].shape[0], -1, 32).mean(dim=-1)
                    dkl_map["NVFP4"] = float(0.5 * (f_sb32_map[s] * err_sb32).sum().item())
                    b_map["NVFP4"] = tensor_nbytes(e.shape_pt, "NVFP4") + 32
                tensors_info[tname] = {
                    "shape": list(e.shape_pt),
                    "group": grp,
                    "fisher_g2": float(f_sb32_map[s].sum().item()),
                    "dkl": dkl_map,
                    "bytes": b_map,
                }

        grad_x_probes = grad_prev_probes
        del w, w_params, w_run, f_sb32_map
        torch.cuda.empty_cache()
        if il % 8 == 0 or il == gg.n_layers - 1:
            print(f"  [Qwen3.5 Alloc] blk.{il:02d} done ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Exact reverse-mode per-subblock Fisher for token_embd.weight (+ exact tied lm_head Fisher if untied output absent!)
    with torch.no_grad():
        e_emb = gg.tensors["token_embd.weight"]
        fmts_emb = [f for f in EMBD_FORMATS if e_emb.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
        f_emb_sb32 = torch.zeros((e_emb.shape_pt[0], n_sb32_emb), dtype=torch.float32)
        flat_ids = ids.reshape(-1)
        for kp in range(n_probes):
            gx_sb = grad_x_probes[kp].pow(2).view(-1, n_sb32_emb, 32).sum(dim=-1)  # [N_tok, n_sb32]
            f_emb_sb32.index_add_(0, flat_ids, gx_sb)
        # Good-Turing 5% unseen-token probability mass (prevents 13x unseen-row Fisher inflation!)
        active_mask = f_emb_sb32.sum(dim=-1) > 0
        if active_mask.any() and (~active_mask).any():
            med_row = f_emb_sb32[active_mask].median(dim=0).values
            med_sum = float(med_row.sum().item())
            seen_mass = float(f_emb_sb32[active_mask].sum().item())
            n_unseen = int((~active_mask).sum().item())
            if med_sum > 0.0 and seen_mass > 0.0:
                f_emb_sb32[~active_mask] = med_row * ((0.05 * seen_mass) / (float(n_unseen) * med_sum))
        if f_lm_sb32_cpu is not None:
            f_emb_sb32.add_(f_lm_sb32_cpu)
        dkl_emb = v11.measure_format_dkl_exact(eng, emb, f_emb_sb32, fmts_emb)
        tensors_info["token_embd.weight"] = {
            "shape": list(e_emb.shape_pt),
            "group": "embd",
            "dkl": dkl_emb,
            "bytes": {f: tensor_nbytes(e_emb.shape_pt, f) for f in fmts_emb},
        }
        del f_emb_sb32, f_lm_sb32_cpu

    # Fixed overhead = header + untouched norms/ssm_conv/ssm_a/ssm_ba/MTP
    quant_orig_bytes = sum(gg.tensors[k].nbytes for k in tensors_info)
    fixed_bytes = bf16_gguf.stat().st_size - quant_orig_bytes
    tbl = {
        "model": bf16_gguf.name,
        "bf16_bytes": bf16_gguf.stat().st_size,
        "fixed_bytes": fixed_bytes,
        "exact_measured_dkl": True,
        "fisher_mc_v3": True,
        "tensors": tensors_info,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tbl, indent=2), encoding="utf-8")
    gg.close()
    del xs_cpu, grad_x_probes, emb
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.5 Alloc] Profiled {len(tensors_info)} tensors (exact MC-Fisher v3) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_path


def solve_mckp_tier(sens_path: Path, tier_name: str, target_gb: float, k_only: bool, out_dir: Path, nvfp4: bool = False) -> Path:
    tbl = json.loads(sens_path.read_text(encoding="utf-8"))
    tensors = tbl["tensors"]
    fixed_bytes = int(tbl["fixed_bytes"])
    if nvfp4 or tier_name == "NVFP4":
        # Exact MCKP Lagrange allocation over NVFP4 + higher-precision K formats (Q5_K/Q6_K/Q8_0)
        # while letting embd/head use optimal K-quants (zero wasted bytes on hardcoded Q6_K embeddings!).
        budget_bytes = int(target_gb * 1e9) - fixed_bytes
        assert budget_bytes > 0, f"Target {target_gb} GB smaller than fixed overhead {fixed_bytes/1e9:.2f} GB"
        names = sorted(tensors.keys())
        opts: dict[str, list[tuple[str, int, float]]] = {}
        for k in names:
            info = tensors[k]
            grp = info["group"]
            shp = tuple(int(x) for x in info["shape"])
            dkl_m = info["dkl"]
            byt_m = info["bytes"]
            cand: list[tuple[str, int, float]] = []
            if grp == "embd":
                for f in EMBD_K_FORMATS:
                    if f in dkl_m and f in byt_m:
                        cand.append((f, int(byt_m[f]), float(dkl_m[f])))
            elif grp == "attn_kv":
                for f in ATTN_KV_FORMATS:
                    if f in dkl_m and f in byt_m:
                        cand.append((f, int(byt_m[f]), float(dkl_m[f])))
            else:
                if shp[-1] % nv4.QK_NVFP4 == 0:
                    nb_nv = int(byt_m.get("NVFP4", tensor_nbytes(shp, "NVFP4") + 32))
                    # Use exact measured NVFP4 dKL when present; else calibrated 1.55x Q4_K fallback for older tables
                    dk_nv = float(dkl_m["NVFP4"]) if "NVFP4" in dkl_m else float(dkl_m.get("Q4_K", dkl_m.get("IQ4_XS", 0.0))) * 1.55
                    cand.append(("NVFP4", nb_nv, dk_nv))
                for f in ("Q5_K", "Q6_K", "Q8_0"):
                    if f in dkl_m and f in byt_m:
                        cand.append((f, int(byt_m[f]), float(dkl_m[f])))
            cand.sort(key=lambda x: x[1])
            pareto = []
            for c in cand:
                if not pareto or c[2] < pareto[-1][2]:
                    pareto.append(c)
            opts[k] = pareto

        def _pick_nv(lam: float):
            sel, tb, td = {}, 0, 0.0
            for k in names:
                best = min(opts[k], key=lambda c: c[2] + lam * c[1])
                sel[k] = best[0]
                tb += best[1]
                td += best[2]
            return sel, tb, td

        lo, hi = 0.0, 1e-3
        while _pick_nv(hi)[1] > budget_bytes and hi < 1e6:
            hi *= 4.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _pick_nv(mid)[1] > budget_bytes:
                lo = mid
            else:
                hi = mid
        alloc, used_b, pred_dkl = _pick_nv(hi)

        # Greedy residual fill up to budget_bytes
        rem = budget_bytes - used_b
        while rem > 0:
            best_gain, best_mv = 0.0, None
            for k in names:
                cur_f = alloc[k]
                ci = next(i for i, c in enumerate(opts[k]) if c[0] == cur_f)
                if ci + 1 >= len(opts[k]):
                    continue
                _, b0, d0 = opts[k][ci]
                fn, bn, dn = opts[k][ci + 1]
                db = bn - b0
                dd = d0 - dn
                if 0 < db <= rem and dd > 0.0 and (dd / db) > best_gain:
                    best_gain = dd / db
                    best_mv = (k, fn, db, dd)
            if best_mv is None:
                break
            k, fn, db, dd = best_mv
            alloc[k] = fn
            used_b += db
            pred_dkl -= dd
            rem -= db

        tot_gb = (fixed_bytes + used_b) / 1e9
        counts = dict(Counter(alloc.values()))
        dense_keys = [k for k in names if tensors[k]["group"] == "dense"]
        nv_elems = sum(math.prod(int(x) for x in tensors[k]["shape"]) for k in dense_keys if alloc[k] == "NVFP4")
        tot_lin_elems = max(1, sum(math.prod(int(x) for x in tensors[k]["shape"]) for k in dense_keys))
        nv_pct = 100.0 * nv_elems / tot_lin_elems
        print(
            f"  [Qwen3.5 Alloc:{tier_name:7s}] {tot_gb:.3f} GB (target {target_gb:.2f}) | pred_dKL={pred_dkl:.5f} | "
            f"MCKP Blackwell NVFP4: {nv_pct:.1f}% dense params in NVFP4 | {counts}",
            flush=True,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        ap = out_dir / f"alloc_qwen35_{tier_name}.json"
        ap.write_text(json.dumps({
            "tier": tier_name,
            "target_gb": round(float(target_gb), 3),
            "pred_gb": round(tot_gb, 4),
            "pred_dkl": round(pred_dkl, 12),
            "nvfp4_linear_param_pct": round(nv_pct, 2),
            "counts": counts,
            "alloc": alloc,
        }, indent=2), encoding="utf-8")
        return ap

    budget_bytes = int(target_gb * 1e9) - fixed_bytes
    assert budget_bytes > 0, f"Target {target_gb} GB smaller than fixed overhead {fixed_bytes/1e9:.2f} GB"

    # V22 Model-Agnostic Tiny-GQA Q8_0 KV Floor (pins tiny attn_k/attn_v to Q8_0 when <= 1.0% of budget)
    _kv_meta = {k: {"shape": tensors[k]["shape"], "dkl": tensors[k]["dkl"]} for k in tensors if tensors[k].get("group") == "attn_kv"}
    _kv_q8_locked, _ = v22.apply_tiny_kv_q8_floor(
        _kv_meta, int(target_gb * 1e9),
        lambda sh, f: int(sh[0] * sh[1] * (34 if f == "Q8_0" else q4f.FORMAT_META_QWEN4[f]["bytes"]) // (32 if f == "Q8_0" else QK_K)),
        max_budget_frac=0.010,
    )
    # Build convex-hull marginal efficiency items per tensor (exact MCKP Lagrange relaxation)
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
            allowed = EMBD_K_FORMATS if k_only else EMBD_FORMATS
        elif grp == "attn_kv":
            allowed = ATTN_KV_FORMATS
        else:
            allowed = DENSE_K_FORMATS if k_only else DENSE_IQ_FORMATS
        cand = [(f, int(byt_m[f]), float(dkl_m[f])) for f in allowed if f in dkl_m and f in byt_m]
        cand.sort(key=lambda x: x[1])
        # Keep Pareto-optimal strictly decreasing dKL points
        pareto = []
        for c in cand:
            if not pareto or c[2] < pareto[-1][2]:
                pareto.append(c)
        opts[k] = pareto

    # Binary search Lagrange multiplier lambda > 0: minimize sum(dkl + lam * bytes)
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
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if pick(mid)[1] > budget_bytes:
            lo = mid
        else:
            hi = mid
    alloc, used_b, pred_d = pick(hi)
    # Greedy top-up with remaining budget
    rem = budget_bytes - used_b
    improved = True
    while improved and rem > 0:
        improved = False
        best_gain = 0.0
        best_move = None
        for k in names:
            cur_f = alloc[k]
            cur_i = next(i for i, c in enumerate(opts[k]) if c[0] == cur_f)
            if cur_i + 1 < len(opts[k]):
                nxt = opts[k][cur_i + 1]
                cur = opts[k][cur_i]
                db = nxt[1] - cur[1]
                dd = cur[2] - nxt[2]
                if db <= rem and dd > 0 and (dd / max(1, db)) > best_gain:
                    best_gain = dd / max(1, db)
                    best_move = (k, nxt[0], db, dd)
        if best_move is not None:
            k, nf, db, dd = best_move
            alloc[k] = nf
            used_b += db
            rem -= db
            pred_d -= dd
            improved = True

    tot_gb = (fixed_bytes + used_b) / 1e9
    counts = dict(Counter(alloc.values()))
    print(f"  [Qwen3.5 Alloc:{tier_name:7s}] {tot_gb:.3f} GB (target {target_gb:.2f}) | pred_dKL={pred_d:.5f} | {counts}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ap = out_dir / f"alloc_qwen35_{tier_name}.json"
    ap.write_text(json.dumps({"tier": tier_name, "target_gb": target_gb, "pred_gb": round(tot_gb, 4), "pred_dkl": pred_d, "counts": counts, "alloc": alloc}, indent=2), encoding="utf-8")
    return ap


# ---------------------------------------------------------------------------
# 5. Stage 1 Sequential Hessian CD-VP + GPTAQ + Channel Smoothing + SwiGLU Eq
# ---------------------------------------------------------------------------

def _sweeps_for(fmt: str) -> int:
    if fmt in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        return 6
    if fmt in ("IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K"):
        return 5
    if fmt in ("IQ4_XS", "Q4_K"):
        return 4
    return 3


@torch.no_grad()
def run_stage1_tier(
    tier_name: str,
    alloc_path: Path,
    bf16_gguf: Path,
    cache_dir: Path,
    out_dir: Path,
    model_prefix: str = "Qwen3.5-FiskQ",
    devices: list[torch.device] | None = None,
    scale_mul_map: dict[str, torch.Tensor] | None = None,
    out_gguf_override: Path | None = None,
    brecq_window: int = 2,
    brecq_steps: int = 24,
    use_gsq: bool = True,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_gguf_override if out_gguf_override is not None else (out_dir / f"{model_prefix}-{tier_name}-S1.gguf")
    if scale_mul_map is None and out_gguf.exists() and out_gguf.stat().st_size > 1_000_000_000:
        print(f"[Qwen3.5 S1:{tier_name}] Reusing existing {out_gguf.name}", flush=True)
        return out_gguf

    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))["alloc"]
    calib = torch.load(cache_dir / "calib_qwen35_multidomain_512x512.pt", map_location="cpu", weights_only=True)
    n_seq = calib.shape[0]

    devs = list(devices) if devices else [torch.device("cuda:0")]
    dev = devs[0]
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 16.0
    bs = 16 if vram_gb >= 22.0 else 8
    has_nvfp4 = any(fmt == "NVFP4" for fmt in alloc.values())
    pool = mgpu.EnginePool(devs, correction_passes=3, need_nvfp4=has_nvfp4)
    eng = pool.fmt_engine(dev)
    gg = Qwen35GGUF(bf16_gguf, eng=eng)

    replace_types = {
        k: (nv4.GGML_TYPE_NVFP4 if fmt == "NVFP4" else int(getattr(gguf.GGMLQuantizationType, fmt).value))
        for k, fmt in alloc.items()
    }
    staging = out_gguf.with_suffix(".gguf.partial")
    if has_nvfp4:
        extra_scales = [nv4.scale_name_for(k) for k, fmt in alloc.items() if fmt == "NVFP4"]
        writer = nv4.NVFP4GGUFWriter(str(bf16_gguf), str(staging), replace_types, extra_scales)
        nv_eng = pool.nv4_engine(dev)
    else:
        writer = b3.AsyncGGUFWriter(str(bf16_gguf), str(staging), replace_types)
        nv_eng = None

    def _apply_boomerang_mul(tname: str, W_f: torch.Tensor, fmt: str) -> torch.Tensor:
        if scale_mul_map is None or tname not in scale_mul_map:
            return W_f
        mul = scale_mul_map[tname].to(device=W_f.device, dtype=torch.float32)
        qk_m = nv4.QK_NVFP4 if fmt == "NVFP4" else (32 if fmt == "Q8_0" else QK_K)
        if mul.shape == (W_f.shape[0], W_f.shape[1] // qk_m):
            return (W_f.view(W_f.shape[0], -1, qk_m) * mul.unsqueeze(-1)).view_as(W_f).contiguous()
        return W_f

    def _quant_one_tensor(
        f_eng, fmt: str, W_eff: torch.Tensor, Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        HW_t = torch.matmul(W_eff, Heff)
        if hw_shift is not None:
            HW_t = HW_t + hw_shift
        if fmt in ("Q5_K", "Q6_K"):
            r, wq = v9.qronos_refine_projection(
                f_eng, fmt, W_eff, Hr, Hd, HW_t, h_cache=h_cache, refine_passes=2
            )
        elif fmt in v9.QRONOS_IQ_FORMATS:
            r, wq = v9.qronos_iq_alt_refine(
                f_eng, fmt, W_eff, Hr, Hd, HW_t, sweeps=_sweeps_for(fmt), refine_passes=2, h_cache=h_cache
            )
        else:
            r, wq = f_eng.quantize_cd_vp(
                fmt, W_eff, Hr, Hd, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache
            )
        if fmt in v9.V15_SUPPORTED_FORMATS:
            r, wq, _ = v9.refit_superblock_d_inplace(fmt, r, wq, Hr, HW_t, ridge=1e-2)
        return r, wq

    # V18 BRECQ-S1 state (enabled for all stock GGML formats; skipped on NVFP4 since NVFP4 uses custom FP8 block scales)
    eff_brecq_win = 0 if has_nvfp4 else int(brecq_window)
    if eff_brecq_win >= 2 and vram_gb < 11.5:
        eff_brecq_win = 1
    brecq_fit_n = min(32, max(8, n_seq - 16))
    brecq_chk_n = min(16, max(4, n_seq - brecq_fit_n))
    brecq_mb = 2 if vram_gb < 20.0 else 8
    cur_layer_raw_cpu: dict[str, torch.Tensor] = {}
    cur_layer_fmt_map: dict[str, str] = {}
    cur_layer_w_fp_cpu: dict[str, torch.Tensor] = {}
    cur_layer_h_diag_cpu: dict[str, torch.Tensor] = {}
    prev_brecq: dict[str, Any] | None = None
    brecq_wins = 0

    def _quant_write(tname: str, fmt: str, W_f: torch.Tensor, Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None) -> torch.Tensor:
        W_eff = _apply_boomerang_mul(tname, W_f, fmt)
        if fmt == "NVFP4":
            assert nv_eng is not None
            HW_nv = torch.matmul(W_eff, Heff)
            if hw_shift is not None:
                HW_nv = HW_nv + hw_shift
            r, s2, wq = nv_eng.quantize_hessian_cdvp(W_eff, Hr, HW_target=HW_nv, sweeps=5)
            writer.write_tensor(tname, r.cpu())
            writer.write_f32_scalar(nv4.scale_name_for(tname), s2)
            return wq
        r, wq = _quant_one_tensor(eng, fmt, W_eff, Hr, Hd, Heff, h_cache=h_cache, hw_shift=hw_shift)
        r_cpu = r.cpu()
        writer.write_tensor(tname, r_cpu)
        if eff_brecq_win >= 1 and tname.startswith("blk."):
            sub = ".".join(tname.split(".")[2:])
            cur_layer_raw_cpu[sub] = r_cpu
            cur_layer_fmt_map[sub] = fmt
            if use_gsq:
                cur_layer_w_fp_cpu[sub] = W_eff.to(torch.bfloat16).cpu()
                cur_layer_h_diag_cpu[sub] = Hd.detach().cpu()
        return wq

    def _quant_proj_group(il_g: int, projs: list[str], w_fp_map: dict[str, torch.Tensor], w_q_map: dict[str, torch.Tensor], Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor) -> None:
        if len(devs) == 1 or len(projs) <= 1:
            non_nv4 = tuple(alloc[f"blk.{il_g}.{s}"] for s in projs if alloc[f"blk.{il_g}.{s}"] != "NVFP4")
            hc = eng.prepare_projection_cache(Hr, non_nv4) if non_nv4 else None
            for s in projs:
                fmt = alloc[f"blk.{il_g}.{s}"]
                W_f = w_fp_map[s].float()
                wq = _quant_write(f"blk.{il_g}.{s}", fmt, W_f, Hr, Hd, Heff, h_cache=hc)
                w_q_map[s] = wq.to(torch.bfloat16)
            return

        # Experimental multi-GPU parallel projection quantization (writes stay strictly sequential on main thread!)
        Hr_cpu, Hd_cpu, Heff_cpu = Hr.cpu(), Hd.cpu(), Heff.cpu()
        items = [
            (s, f"blk.{il_g}.{s}", alloc[f"blk.{il_g}.{s}"], _apply_boomerang_mul(f"blk.{il_g}.{s}", w_fp_map[s].float(), alloc[f"blk.{il_g}.{s}"]).cpu())
            for s in projs
        ]

        def _worker(d: torch.device, item):
            s_k, tname_k, fmt_k, W_cpu = item
            W_d = W_cpu.to(d)
            Hr_d = Hr_cpu.to(d)
            Hd_d = Hd_cpu.to(d)
            Heff_d = Heff_cpu.to(d)
            if fmt_k == "NVFP4":
                r, s2, wq = pool.nv4_engine(d).quantize_hessian_cdvp(W_d, Hr_d, HW_target=torch.matmul(W_d, Heff_d), sweeps=5)
                return (s_k, tname_k, fmt_k, r.cpu(), float(s2), wq.to(torch.bfloat16).cpu())
            f_eng_d = pool.fmt_engine(d)
            hc_d = f_eng_d.prepare_projection_cache(Hr_d, (fmt_k,))
            r, wq = _quant_one_tensor(f_eng_d, fmt_k, W_d, Hr_d, Hd_d, Heff_d, h_cache=hc_d)
            return (s_k, tname_k, fmt_k, r.cpu(), None, wq.to(torch.bfloat16).cpu())

        for s_k, tname_k, fmt_k, r_cpu, s2_val, wq_cpu in mgpu.parallel_device_map(devs, _worker, items):
            writer.write_tensor(tname_k, r_cpu)
            if eff_brecq_win >= 1 and tname_k.startswith("blk."):
                cur_layer_raw_cpu[s_k] = r_cpu
                cur_layer_fmt_map[s_k] = fmt_k
            if s2_val is not None:
                writer.write_f32_scalar(nv4.scale_name_for(tname_k), s2_val)
            w_q_map[s_k] = wq_cpu.to(dev)

    # Quantize token_embd.weight
    emb_fp = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    fmt_emb = alloc["token_embd.weight"]
    print(f"[Qwen3.5 S1:{tier_name}] Packing token_embd.weight -> {fmt_emb}...", flush=True)
    emb_raw_chunks = []
    emb_q_cpu = torch.empty_like(emb_fp)
    h_eye = torch.ones(gg.n_embd, device=dev, dtype=torch.float32)
    for r0 in range(0, emb_fp.shape[0], 16384):
        r1 = min(r0 + 16384, emb_fp.shape[0])
        wc = emb_fp[r0:r1].to(dev, dtype=torch.float32)
        rc, wqc = eng.quantize_imatrix_fast(fmt_emb, wc, h_eye)
        emb_raw_chunks.append(rc.cpu())
        emb_q_cpu[r0:r1].copy_(wqc.to(torch.bfloat16).cpu())
    writer.write_tensor("token_embd.weight", torch.cat(emb_raw_chunks, dim=0))

    X_fp = emb_fp[calib].to(torch.bfloat16)
    X_q = emb_q_cpu[calib].to(torch.bfloat16)
    del emb_fp, emb_q_cpu, emb_raw_chunks
    gc.collect()
    torch.cuda.empty_cache()

    from concurrent.futures import ThreadPoolExecutor
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_layer_fut = prefetch_pool.submit(load_layer_weights, gg, 0, torch.device("cpu"), torch.bfloat16)

    for il in range(gg.n_layers):
        t_l = time.time()
        cur_layer_raw_cpu = {}
        cur_layer_fmt_map = {}
        cur_layer_w_fp_cpu = {}
        cur_layer_h_diag_cpu = {}
        x_q_in_full = X_q.clone() if eff_brecq_win >= 2 else None
        x_q_in_sub = X_q[: brecq_fit_n + brecq_chk_n].clone() if eff_brecq_win >= 1 else None
        w_fp_cpu = next_layer_fut.result()
        if il + 1 < gg.n_layers:
            next_layer_fut = prefetch_pool.submit(load_layer_weights, gg, il + 1, torch.device("cpu"), torch.bfloat16)
        w_fp = {k: v.to(device=dev, non_blocking=True) for k, v in w_fp_cpu.items()}
        del w_fp_cpu
        w_q = dict(w_fp)

        # --- Sub-block A: Pre-Attention RMSNorm + Channel Smoothing + QKV/Gate/DeltaNet ---
        acc_a = v11.SplitHessianAccumulator(gg.n_embd, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(X_fp[s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
            hq = rms_norm(X_q[s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
            acc_a.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
        if gg.is_recr[il]:
            in_projs = [s for s in ("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight") if s in w_fp]
            ba_projs = [s for s in ("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight") if s in w_fp]
        else:
            in_projs = [s for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight") if s in w_fp]
            ba_projs = []

        # Search optimal smoothing exponent alpha on primary input projection(s).
        # Use exact power_of_2=True when unquantized BF16 DeltaNet ba_projs share attn_norm (0-ULP invariance!).
        all_in_projs = in_projs + ba_projs
        s_a, alpha_a, _ = v11.select_rmsnorm_smooth_scale(
            acc_a.act_var(), [w_fp[s] for s in in_projs], power_of_2=bool(ba_projs)
        )
        if alpha_a > 0.0:
            an_new, w_sm_list = v11.apply_smooth_to_weights_and_norm(
                w_fp["attn_norm.weight"], s_a, [w_fp[s] for s in all_in_projs]
            )
            w_q["attn_norm.weight"] = an_new
            writer.write_tensor(
                f"blk.{il}.attn_norm.weight",
                v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype),
            )
            for s, wm in zip(all_in_projs, w_sm_list):
                w_fp[s] = wm
                if s in ba_projs:
                    # Keep lossless BF16/F16/F32 ba projection synced with smoothed attn_norm!
                    w_q[s] = wm
                    writer.write_tensor(
                        f"blk.{il}.{s}",
                        v11.pack_unquantized_u8(wm, gg.tensors[f"blk.{il}.{s}"].qtype),
                    )
            acc_a.apply_channel_scale(s_a)
        Hr_a, Hd_a, Heff_a, _ = acc_a.finalize(gptaq_beta=0.25)

        _quant_proj_group(il, in_projs, w_fp, w_q, Hr_a, Hd_a, Heff_a)
        del acc_a, Hr_a, Hd_a, Heff_a

        # --- Sub-block B: Attention / DeltaNet Output Projection (Exact H37 Post-Op Hessian + V17 Sigma-Delta!) ---
        out_s = "ssm_out.weight" if gg.is_recr[il] else "attn_output.weight"
        d_out_in = w_fp[out_s].shape[1]
        acc_o = v11.SplitHessianAccumulator(d_out_in, dev)
        sd_o = v11.SigmaDeltaAccumulator(gg.n_embd, d_out_in, dev)
        F_fp = torch.empty_like(X_fp)
        F_q = torch.empty_like(X_q)

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf = X_fp[s0:s1].to(dev)
            xq = X_q[s0:s1].to(dev)
            hf = rms_norm(xf, w_q["attn_norm.weight"], gg.rms_eps)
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
            F_q[s0:s1].copy_(in_q.to(torch.bfloat16).cpu())

        sd_o_shift = sd_o.hw_shift(beta=0.25)
        del sd_o
        Hr_o, Hd_o, Heff_o, _ = acc_o.finalize(gptaq_beta=0.25)
        del acc_o
        fmt_o = alloc[f"blk.{il}.{out_s}"]
        Wo_f = w_fp[out_s].float()
        woq = _quant_write(f"blk.{il}.{out_s}", fmt_o, Wo_f, Hr_o, Hd_o, Heff_o, hw_shift=sd_o_shift)
        w_q[out_s] = woq.to(torch.bfloat16)
        del Hr_o, Hd_o, Heff_o, sd_o_shift

        # Compute quantized residual entering FFN
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            a_q = F.linear(F_q[s0:s1].to(dev), w_q[out_s])
            F_q[s0:s1].copy_((X_q[s0:s1].to(dev) + a_q).cpu())

        # --- Sub-block C: Dense SwiGLU FFN (Channel Smoothing + SwiGLU Up<->Down Equalization + H37 Down!) ---
        acc_f1 = v11.SplitHessianAccumulator(gg.n_embd, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(F_fp[s0:s1].to(dev), w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
            hq = rms_norm(F_q[s0:s1].to(dev), w_fp["post_attention_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
            acc_f1.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
        s_f, alpha_f, _ = v11.select_rmsnorm_smooth_scale(acc_f1.act_var(), [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]])
        if alpha_f > 0.0:
            pn_new, [wg_sm, wu_sm] = v11.apply_smooth_to_weights_and_norm(
                w_fp["post_attention_norm.weight"], s_f, [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]]
            )
            w_q["post_attention_norm.weight"] = pn_new
            writer.write_tensor(
                f"blk.{il}.post_attention_norm.weight",
                v11.pack_unquantized_u8(pn_new, gg.tensors[f"blk.{il}.post_attention_norm.weight"].qtype),
            )
            w_fp["ffn_gate.weight"] = wg_sm
            w_fp["ffn_up.weight"] = wu_sm
            acc_f1.apply_channel_scale(s_f)
        Hr_f1, Hd_f1, Heff_f1, _ = acc_f1.finalize(gptaq_beta=0.25)

        # Lossless SwiGLU up <-> down channel equalization (0-ULP invariant!)
        act_sq = torch.zeros(gg.n_ff, device=dev, dtype=torch.float32)
        n_act = 0
        for s0 in range(0, min(n_seq, 64), bs):
            s1 = min(s0 + bs, min(n_seq, 64))
            hq = rms_norm(F_q[s0:s1].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps)
            a_pre = (F.silu(F.linear(hq, w_fp["ffn_gate.weight"])) * F.linear(hq, w_fp["ffn_up.weight"])).float()
            act_sq.add_(a_pre.pow(2).sum(dim=(0, 1)))
            n_act += a_pre.shape[0] * a_pre.shape[1]
        act_rms = (act_sq / max(1, n_act)).sqrt()
        _, wu_eq, wd_eq = v11.equalize_swiglu_up_down(act_rms, w_fp["ffn_up.weight"], w_fp["ffn_down.weight"])
        w_fp["ffn_up.weight"] = wu_eq
        w_fp["ffn_down.weight"] = wd_eq

        # Quantize ffn_gate first, then run train-MSE-gated SwiGLU Multiplicative Anti-Phase Co-Quantization on ffn_up!
        _quant_proj_group(il, ["ffn_gate.weight"], w_fp, w_q, Hr_f1, Hd_f1, Heff_f1)
        fmt_fg = alloc[f"blk.{il}.ffn_gate.weight"]
        fmt_fu = alloc[f"blk.{il}.ffn_up.weight"]
        if fmt_fg in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "NVFP4"):
            hq_ap_all = [
                rms_norm(F_q[s0:min(s0 + bs, min(n_seq, 16))].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps)
                for s0 in range(0, min(n_seq, 16), bs)
            ]
            mid_ap = max(1, len(hq_ap_all) // 2)
            hq_fit = hq_ap_all[:mid_ap]
            hq_chk = hq_ap_all[mid_ap:] if len(hq_ap_all) > mid_ap else hq_ap_all
            alpha_ap = v11.compute_swiglu_antiphase_scales(
                w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], hq_fit
            )
            tname_u = f"blk.{il}.ffn_up.weight"
            W_u_base = _apply_boomerang_mul(tname_u, w_fp["ffn_up.weight"].float(), fmt_fu)
            W_u_anti = _apply_boomerang_mul(tname_u, w_fp["ffn_up.weight"].float() * alpha_ap.unsqueeze(1), fmt_fu)
            if fmt_fu == "NVFP4":
                assert nv_eng is not None
                r_b, s2_b, wq_b = nv_eng.quantize_hessian_cdvp(W_u_base, Hr_f1, HW_target=torch.matmul(W_u_base, Heff_f1), sweeps=5)
                r_a, s2_a, wq_a = nv_eng.quantize_hessian_cdvp(W_u_anti, Hr_f1, HW_target=torch.matmul(W_u_anti, Heff_f1), sweeps=5)
                mse_b = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_b, hq_chk)
                mse_a = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_a, hq_chk)
                if mse_a < mse_b:
                    writer.write_tensor(tname_u, r_a.cpu())
                    writer.write_f32_scalar(nv4.scale_name_for(tname_u), s2_a)
                    w_q["ffn_up.weight"] = wq_a.to(torch.bfloat16)
                else:
                    writer.write_tensor(tname_u, r_b.cpu())
                    writer.write_f32_scalar(nv4.scale_name_for(tname_u), s2_b)
                    w_q["ffn_up.weight"] = wq_b.to(torch.bfloat16)
            else:
                hc_u = eng.prepare_projection_cache(Hr_f1, (fmt_fu,))
                r_b, wq_b = _quant_one_tensor(eng, fmt_fu, W_u_base, Hr_f1, Hd_f1, Heff_f1, h_cache=hc_u)
                r_a, wq_a = _quant_one_tensor(eng, fmt_fu, W_u_anti, Hr_f1, Hd_f1, Heff_f1, h_cache=hc_u)
                mse_b = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_b, hq_chk)
                mse_a = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_a, hq_chk)
                if mse_a < mse_b:
                    r_u_c = r_a.cpu()
                    writer.write_tensor(tname_u, r_u_c)
                    w_q["ffn_up.weight"] = wq_a.to(torch.bfloat16)
                else:
                    r_u_c = r_b.cpu()
                    writer.write_tensor(tname_u, r_u_c)
                    w_q["ffn_up.weight"] = wq_b.to(torch.bfloat16)
                if eff_brecq_win >= 1:
                    cur_layer_raw_cpu["ffn_up.weight"] = r_u_c
                    cur_layer_fmt_map["ffn_up.weight"] = fmt_fu
            del hq_ap_all, hq_fit, hq_chk, alpha_ap, W_u_base, W_u_anti
        else:
            _quant_proj_group(il, ["ffn_up.weight"], w_fp, w_q, Hr_f1, Hd_f1, Heff_f1)
        del acc_f1, Hr_f1, Hd_f1, Heff_f1

        # Exact H37 post-SwiGLU Hessian for ffn_down + V17 Sigma-Delta Depth Residual Noise Shaping!
        acc_fd = v11.SplitHessianAccumulator(gg.n_ff, dev)
        sd_fd = v11.SigmaDeltaAccumulator(gg.n_embd, gg.n_ff, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            ff_b = F_fp[s0:s1].to(dev)
            fq_b = F_q[s0:s1].to(dev)
            hf = rms_norm(ff_b, w_q["post_attention_norm.weight"], gg.rms_eps)
            hq = rms_norm(fq_b, w_q["post_attention_norm.weight"], gg.rms_eps)
            af = (F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"])).reshape(-1, gg.n_ff)
            aq = (F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"])).reshape(-1, gg.n_ff)
            is_sec = ((s0 // bs) % 2 == 1)
            acc_fd.update(aq, af, is_second_half=is_sec)
            sd_fd.update(fq_b - ff_b, aq, is_second_half=is_sec)
        sd_fd_shift = sd_fd.hw_shift(beta=0.25)
        del sd_fd
        Hr_fd, Hd_fd, Heff_fd, _ = acc_fd.finalize(gptaq_beta=0.25)
        del acc_fd
        fmt_fd = alloc[f"blk.{il}.ffn_down.weight"]
        Wd_f = w_fp["ffn_down.weight"].float()
        wdq = _quant_write(f"blk.{il}.ffn_down.weight", fmt_fd, Wd_f, Hr_fd, Hd_fd, Heff_fd, hw_shift=sd_fd_shift)
        w_q["ffn_down.weight"] = wdq.to(torch.bfloat16)
        del Hr_fd, Hd_fd, Heff_fd, sd_fd_shift

        # Advance exact FP target X_fp first (needed as target for V18 BRECQ-S1!)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(F_fp[s0:s1].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps)
            ff_f = F.linear(F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"]), w_fp["ffn_down.weight"])
            X_fp[s0:s1].copy_((F_fp[s0:s1].to(dev) + ff_f).cpu())

        # V18 BRECQ-S1 Nonlinear Per-Layer / 2-Layer Window Reconstruction (strictly holdout-gated on calib!)
        if eff_brecq_win >= 1 and x_q_in_sub is not None and cur_layer_raw_cpu:
            cur_fixed_cpu = {k: v.detach().cpu().clone() for k, v in w_q.items() if k not in cur_layer_raw_cpu}
            cur_norm_keys = tuple(k for k in NORM_TRAINABLE_SFX if k in cur_fixed_cpu)
            del w_fp, w_q, F_fp, F_q
            torch.cuda.empty_cache()

            def _fwd_q35_cur(xin: torch.Tensor, wd: dict[str, torch.Tensor]) -> torch.Tensor:
                return forward_layer(xin, wd, gg, il)

            x_fit_b = x_q_in_sub[:brecq_fit_n]
            y_fit_b = X_fp[:brecq_fit_n]
            x_chk_b = x_q_in_sub[brecq_fit_n : brecq_fit_n + brecq_chk_n]
            y_chk_b = X_fp[brecq_fit_n : brecq_fit_n + brecq_chk_n]
            st_1l = brecq_steps if (eff_brecq_win == 1 or il == 0 or use_gsq) else max(8, brecq_steps // 2)
            if use_gsq:
                cur_raw_u, _, cur_norms_dev, acc_1l, _, _ = v22.gsq_reconstruct_block_s1(
                    eng, _fwd_q35_cur, cur_layer_raw_cpu, cur_layer_fmt_map, cur_fixed_cpu, cur_norm_keys,
                    x_fit_b, y_fit_b, x_chk_b, y_chk_b,
                    w_fp_map=cur_layer_w_fp_cpu, h_diag_map=cur_layer_h_diag_cpu,
                    device=dev, steps=st_1l, micro_bs=brecq_mb,
                )
            else:
                cur_raw_u, _, cur_norms_dev, acc_1l, _, _ = v11.brecq_reconstruct_block_s1(
                    eng, _fwd_q35_cur, cur_layer_raw_cpu, cur_layer_fmt_map, cur_fixed_cpu, cur_norm_keys,
                    x_fit_b, y_fit_b, x_chk_b, y_chk_b,
                    device=dev, steps=st_1l, micro_bs=brecq_mb,
                )
            cur_layer_w_fp_cpu = {}
            cur_layer_h_diag_cpu = {}
            brecq_did_upd = False
            brecq_upd_prev = False
            if acc_1l:
                cur_layer_raw_cpu = cur_raw_u
                for nk, nv in cur_norms_dev.items():
                    cur_fixed_cpu[nk] = nv.detach().cpu().clone()
                brecq_did_upd = True
            del cur_norms_dev

            if eff_brecq_win >= 2 and il > 0 and prev_brecq is not None:
                prev_il = il - 1
                def _fwd_q35_prev(xin: torch.Tensor, wd: dict[str, torch.Tensor]) -> torch.Tensor:
                    return forward_layer(xin, wd, gg, prev_il)

                px_sub = prev_brecq["x_in_full"][: brecq_fit_n + brecq_chk_n]
                rp_u, _, np_u, rc_u, _, nc_u, acc_2l, _, _ = v11.brecq_reconstruct_2layer_s1(
                    eng, _fwd_q35_prev, _fwd_q35_cur,
                    prev_brecq["raw_cpu"], prev_brecq["fmt_map"], prev_brecq["fixed_cpu"], prev_brecq["norm_keys"],
                    cur_layer_raw_cpu, cur_layer_fmt_map, cur_fixed_cpu, cur_norm_keys,
                    px_sub[:brecq_fit_n], y_fit_b, px_sub[brecq_fit_n : brecq_fit_n + brecq_chk_n], y_chk_b,
                    device=dev, steps=max(12, int(brecq_steps * 0.8)), micro_bs=brecq_mb,
                )
                if acc_2l:
                    prev_brecq["raw_cpu"] = rp_u
                    for nk, nv in np_u.items():
                        prev_brecq["fixed_cpu"][nk] = nv.detach().cpu().clone()
                    cur_layer_raw_cpu = rc_u
                    for nk, nv in nc_u.items():
                        cur_fixed_cpu[nk] = nv.detach().cpu().clone()
                    brecq_did_upd = True
                    brecq_upd_prev = True
                    for sub_p, rc_p in rp_u.items():
                        writer.write_tensor(f"blk.{prev_il}.{sub_p}", rc_p)
                    for nk_p in prev_brecq["norm_keys"]:
                        gn_p = f"blk.{prev_il}.{nk_p}"
                        writer.write_tensor(gn_p, v11.pack_unquantized_u8(prev_brecq["fixed_cpu"][nk_p], gg.tensors[gn_p].qtype))
                del np_u, nc_u

            if brecq_did_upd:
                brecq_wins += 1
                for sub_c, rc_c in cur_layer_raw_cpu.items():
                    writer.write_tensor(f"blk.{il}.{sub_c}", rc_c)
                for nk_c in cur_norm_keys:
                    gn_c = f"blk.{il}.{nk_c}"
                    writer.write_tensor(gn_c, v11.pack_unquantized_u8(cur_fixed_cpu[nk_c], gg.tensors[gn_c].qtype))

            w_cur_ev = {k: v.to(dev) for k, v in cur_fixed_cpu.items()}
            for sub_c, rc_c in cur_layer_raw_cpu.items():
                w_cur_ev[sub_c] = v11._unpack_any_v18(eng, cur_layer_fmt_map[sub_c], rc_c.to(dev)).to(torch.bfloat16)
            if brecq_upd_prev and prev_brecq is not None:
                w_prev_ev = {k: v.to(dev) for k, v in prev_brecq["fixed_cpu"].items()}
                for sub_p, rc_p in prev_brecq["raw_cpu"].items():
                    w_prev_ev[sub_p] = v11._unpack_any_v18(eng, prev_brecq["fmt_map"][sub_p], rc_p.to(dev)).to(torch.bfloat16)
                px_all = prev_brecq["x_in_full"]
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    mid = forward_layer(px_all[s0:s1].to(dev), w_prev_ev, gg, il - 1)
                    X_q[s0:s1].copy_(forward_layer(mid, w_cur_ev, gg, il).cpu())
                del w_prev_ev
            else:
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    X_q[s0:s1].copy_(forward_layer(X_q[s0:s1].to(dev), w_cur_ev, gg, il).cpu())
            del w_cur_ev
            if eff_brecq_win >= 2:
                prev_brecq = {
                    "raw_cpu": cur_layer_raw_cpu,
                    "fmt_map": cur_layer_fmt_map,
                    "fixed_cpu": cur_fixed_cpu,
                    "norm_keys": cur_norm_keys,
                    "x_in_full": x_q_in_full,
                }
            del x_q_in_sub
        else:
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                hq = rms_norm(F_q[s0:s1].to(dev), w_q["post_attention_norm.weight"], gg.rms_eps)
                ff_q = F.linear(F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"]), w_q["ffn_down.weight"])
                X_q[s0:s1].copy_((F_q[s0:s1].to(dev) + ff_q).cpu())
            del w_fp, w_q, F_fp, F_q
        if il % 4 == 0 or il == gg.n_layers - 1:
            print(f"  [Qwen3.5 S1:{tier_name}] L{il:02d}/{gg.n_layers-1} ({'DN' if gg.is_recr[il] else 'FA'}, brecq_wins={brecq_wins}/{il+1}) in {time.time()-t_l:.1f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)
    prev_brecq = None
    prefetch_pool.shutdown(wait=True)

    # Quantize output.weight (if untied) OR V14-A re-pack tied token_embd.weight with exact correlated H_lm + GPTAQ + Qronos + H11!
    if (gg.has_output and "output.weight" in alloc) or (not gg.has_output and "token_embd.weight" in alloc):
        out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
        acc_lm = v11.SplitHessianAccumulator(gg.n_embd, dev)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf_l = rms_norm(X_fp[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            hq_l = rms_norm(X_q[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs) % 2 == 1))
        Hr_lm, Hd_lm, Heff_lm, _ = acc_lm.finalize(gptaq_beta=0.25)
        if gg.has_output:
            tname_lm = "output.weight"
            Hr_u, Hd_u, Heff_u = Hr_lm, Hd_lm, Heff_lm
        else:
            # Tied embedding: blend 65% correlated GPTAQ H_lm + 35% isotropic Layer-0 ridge (verified optimal on 1.13G & 1.41G!)
            tname_lm = "token_embd.weight"
            iso_w = 0.35
            md = float(Hr_lm.diagonal().mean().clamp_min(1e-8).item())
            eye_d = torch.eye(gg.n_embd, device=dev, dtype=torch.float32)
            Hr_u = 0.5 * ((1.0 - iso_w) * Hr_lm + (iso_w * md) * eye_d)
            Hr_u = Hr_u + Hr_u.T
            Hd_u = Hr_u.diagonal().contiguous()
            Heff_u = (1.0 - iso_w) * Heff_lm + (iso_w * md) * eye_d
            print(f"[Qwen3.5 S1:{tier_name}] V14-A re-packing tied token_embd.weight ({alloc[tname_lm]}) with correlated H_lm + GPTAQ + Qronos + H11...", flush=True)
        lm_fp = gg.load_tensor(tname_lm, device="cpu", dtype=torch.bfloat16)
        fmt_lm = alloc[tname_lm]
        # Train-gated Softmax-Shift Nullspace Centering (-u_pi) on untied output.weight (exact softmax invariance!)
        if gg.has_output and fmt_lm not in ("Q8_0", "BF16", "F16", "F32"):
            h_lm_tr = rms_norm(X_fp[:2].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            lm_chosen, lm_shifted, lm_pct = v11.select_softmax_nullspace_shift(
                lm_fp,
                h_lm_tr,
                lambda wc: eng.quantize_imatrix_fast(fmt_lm, wc, Hd_u)[1],
                train_cache_path=cache_dir / "teacher_qwen35_f07_train.pt",
            )
            if lm_shifted:
                lm_fp = lm_chosen
                print(f"[Qwen3.5 S1:{tier_name}] Softmax-Shift Nullspace (-u_pi) ACCEPTED on output.weight ({fmt_lm}, {lm_pct:+.2f}% train LM-head KL)", flush=True)
            del h_lm_tr
        lm_chunks = []
        h_cache_lm = eng.prepare_projection_cache(Hr_u, (fmt_lm,))
        for r0 in range(0, lm_fp.shape[0], 16384):
            r1 = min(r0 + 16384, lm_fp.shape[0])
            W_c = lm_fp[r0:r1].to(dev, dtype=torch.float32)
            rc, _ = _quant_one_tensor(eng, fmt_lm, W_c, Hr_u, Hd_u, Heff_u, h_cache=h_cache_lm)
            lm_chunks.append(rc.cpu())
        writer.write_tensor(tname_lm, torch.cat(lm_chunks, dim=0))
        del acc_lm, Hr_lm, Hd_lm, Heff_lm, Hr_u, Hd_u, Heff_u, lm_fp, lm_chunks, out_norm

    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    del X_fp, X_q
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.5 S1:{tier_name}] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 6. Stage 2 End-to-End KL Recovery (Consumer-GPU Friendly + Scale Soup + Flips)
# ---------------------------------------------------------------------------

def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm: torch.Tensor | None = None) -> torch.Tensor:
    return v11.fold_scales_into_raw_v18(raw_u8, fmt, s_d, s_dm)


class _ApplyScale1Fn(torch.autograd.Function):
    """Memory-exact 1-scale FP32-multiply -> BF16 forward (zero BF16 scale deadzone!) + chunked FP32 backward."""
    @staticmethod
    def forward(ctx, w_blk: torch.Tensor, s_d: torch.Tensor, shape_pt: tuple[int, ...]):
        sd_c = s_d.clamp(0.5, 2.0)
        out = (w_blk.float() * sd_c.unsqueeze(-1)).to(torch.bfloat16).view(*shape_pt)
        ctx.save_for_backward(w_blk, s_d)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_blk, s_d = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, w_blk.shape[-2], w_blk.shape[-1])
        w_2d = w_blk.reshape(-1, w_blk.shape[-2], w_blk.shape[-1])
        n_r = g_2d.shape[0]
        g_sd = torch.empty((n_r, w_blk.shape[-2]), device=s_d.device, dtype=torch.float32)
        for r0 in range(0, n_r, 4096):
            r1 = min(r0 + 4096, n_r)
            g_sd[r0:r1] = (g_2d[r0:r1].float() * w_2d[r0:r1].float()).sum(dim=-1)
        g_sd = g_sd.view_as(s_d)
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        return None, g_sd, None


class _ApplyScale2Fn(torch.autograd.Function):
    """Memory-exact 2-scale (d, dmin) FP32-multiply -> BF16 forward (zero BF16 scale deadzone!) + chunked FP32 backward."""
    @staticmethod
    def forward(ctx, wp_blk: torch.Tensor, wn_blk: torch.Tensor, s_d: torch.Tensor, s_dm: torch.Tensor, shape_pt: tuple[int, ...]):
        sd_c = s_d.clamp(0.5, 2.0).unsqueeze(-1)
        sm_c = s_dm.clamp(0.5, 2.0).unsqueeze(-1)
        out = (wp_blk.float() * sd_c + wn_blk.float() * sm_c).to(torch.bfloat16).view(*shape_pt)
        ctx.save_for_backward(wp_blk, wn_blk, s_d, s_dm)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        wp_blk, wn_blk, s_d, s_dm = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, wp_blk.shape[-2], wp_blk.shape[-1])
        wp_2d = wp_blk.reshape(-1, wp_blk.shape[-2], wp_blk.shape[-1])
        wn_2d = wn_blk.reshape(-1, wn_blk.shape[-2], wn_blk.shape[-1])
        n_r = g_2d.shape[0]
        g_sd = torch.empty((n_r, wp_blk.shape[-2]), device=s_d.device, dtype=torch.float32)
        g_sm = torch.empty((n_r, wn_blk.shape[-2]), device=s_dm.device, dtype=torch.float32)
        for r0 in range(0, n_r, 4096):
            r1 = min(r0 + 4096, n_r)
            gf = g_2d[r0:r1].float()
            g_sd[r0:r1] = (gf * wp_2d[r0:r1].float()).sum(dim=-1)
            g_sm[r0:r1] = (gf * wn_2d[r0:r1].float()).sum(dim=-1)
        g_sd = g_sd.view_as(s_d)
        g_sm = g_sm.view_as(s_dm)
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        g_sm.mul_((s_dm >= 0.5) & (s_dm <= 2.0))
        return None, None, g_sd, g_sm, None


class _ApplySubblockSTEFn(torch.autograd.Function):
    """Memory-lean V19 STE forward/backward for combined super-block (s_d, s_dm) + sub-block (ls, ms)."""
    @staticmethod
    def forward(ctx, wp_or_w: torch.Tensor, wn: torch.Tensor | None, s_d: torch.Tensor, s_dm: torch.Tensor | None, sub_ste: v11.SubblockSTEState, shape_pt: tuple[int, ...], eng=None):
        n_rows = 1
        for d in shape_pt[:-1]:
            n_rows *= d
        cols = shape_pt[-1]
        out = torch.empty((n_rows, cols), device=wp_or_w.device, dtype=torch.bfloat16)
        chunk = 8192
        w_2d = wp_or_w.reshape(n_rows, cols)
        wn_2d = wn.reshape(n_rows, cols) if wn is not None else None
        sd_2d = s_d.reshape(n_rows, -1)
        sm_2d = s_dm.reshape(n_rows, -1) if s_dm is not None else None
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            out[r0:r1] = sub_ste.apply_chunk(
                w_2d[r0:r1], (wn_2d[r0:r1] if wn_2d is not None else None),
                sd_2d[r0:r1], (sm_2d[r0:r1] if sm_2d is not None else None),
                r0, r1, detached=True, eng=eng,
            )
        ctx.save_for_backward(w_2d, (wn_2d if wn_2d is not None else torch.empty(0, device=wp_or_w.device)), s_d, (s_dm if s_dm is not None else torch.empty(0, device=wp_or_w.device)))
        ctx.has_wn = (wn_2d is not None and s_dm is not None)
        ctx.sub_ste = sub_ste
        ctx.n_rows = n_rows
        ctx.cols = cols
        ctx.eng = eng
        return out.view(*shape_pt)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_2d, wn_2d, s_d, s_dm = ctx.saved_tensors
        has_wn = ctx.has_wn
        sub_ste = ctx.sub_ste
        n_rows, cols = ctx.n_rows, ctx.cols
        n_sb = cols // QK_K
        g_2d = grad_out.reshape(n_rows, cols)
        g_sd = torch.empty((n_rows, n_sb), device=s_d.device, dtype=torch.float32)
        g_sm = torch.empty((n_rows, n_sb), device=s_dm.device, dtype=torch.float32) if has_wn else None
        chunk = 8192
        for r0 in range(0, n_rows, chunk):
            r1 = min(r0 + chunk, n_rows)
            sub_ste.accumulate_grads_chunk(
                g_2d[r0:r1], w_2d[r0:r1], (wn_2d[r0:r1] if has_wn else None),
                s_d, (s_dm if has_wn else None), r0, r1, g_sd, g_sm, eng=ctx.eng,
            )
        g_sd = g_sd.view_as(s_d)
        g_sd.mul_((s_d >= 0.5) & (s_d <= 2.0))
        if has_wn and g_sm is not None:
            g_sm = g_sm.view_as(s_dm)
            g_sm.mul_((s_dm >= 0.5) & (s_dm <= 2.0))
        return None, None, g_sd, g_sm, None, None, None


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
        scale2: float = 1.0,
        nvfp4_sub_granularity: int = 16,
        enable_subblock_ste: bool = False,
        sub_ste_device: torch.device | str = "cpu",
    ):
        self.name = name
        self.fmt = fmt
        self.device = device
        self.eng = eng
        self.shape_pt = shape_pt
        self.qk = nv4.QK_NVFP4 if fmt == "NVFP4" else (32 if fmt == "Q8_0" else QK_K)
        self.n_rows = 1
        for d in shape_pt[:-1]:
            self.n_rows *= d
        self.cols = shape_pt[-1]
        self.raw_cpu = raw_cpu
        if keep_on_gpu:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).to(device=device, non_blocking=True)
            self.on_gpu = True
        else:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).pin_memory()
            self.on_gpu = False
        self.scale2 = float(scale2)
        self.nv_eng = nv4.NVRTCNVFP4Engine.get(device) if fmt == "NVFP4" else None
        self.nv_gran = int(nvfp4_sub_granularity) if fmt == "NVFP4" else self.qk
        self.sub_ste: v11.SubblockSTEState | None = None
        if fmt == "NVFP4":
            self.trainable = True
            self.has_dm = False
            sb_shape = (*shape_pt[:-1], shape_pt[-1] // self.nv_gran)
            self.s_d = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32))
            self.s_dm = None
            self.s_t = nn.Parameter(torch.ones((1,), device=device, dtype=torch.float32))
        else:
            layout = SB_SCALE_LAYOUT.get(fmt)
            self.trainable = (layout is not None)
            self.has_dm = (layout is not None and layout[1] is not None)
            sb_shape = (*shape_pt[:-1], shape_pt[-1] // self.qk)
            self.s_d = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.trainable else None
            self.s_dm = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.has_dm else None
            self.s_t = None
            if enable_subblock_ste and self.trainable and fmt in v11.SUBBLOCK_SCALE_SPECS_V19:
                st = v11.SubblockSTEState(fmt, raw_cpu.view(self.n_rows, self.cols // self.qk, -1), param_device=sub_ste_device)
                if st.enabled:
                    self.sub_ste = st

    @torch.no_grad()
    def materialize_detached(self, device: torch.device) -> torch.Tensor:
        """Unpacks & applies current clamped scales into ONE detached BF16 tensor (zero autograd graph!)."""
        if self.fmt == "NVFP4":
            raw_g = self.raw_fast if self.on_gpu else self.raw_fast.to(device=device, non_blocking=True)
            w = self.nv_eng.unpack(raw_g, self.scale2, dtype=torch.bfloat16)
            if self.s_d is None:
                return w.view(*self.shape_pt)
            s = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
            st = self.s_t.clamp(0.5, 2.0) if self.s_t is not None else 1.0
            return (w.view(*self.shape_pt[:-1], -1, self.nv_gran).float() * s * st).to(torch.bfloat16).view(*self.shape_pt)
        use_split = (self.s_dm is not None and self.s_d is not None)
        out = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
        chunk = 16384
        sd_flat = self.s_d.clamp(0.5, 2.0).reshape(self.n_rows, -1, 1) if self.s_d is not None else None
        sm_flat = self.s_dm.clamp(0.5, 2.0).reshape(self.n_rows, -1, 1) if use_split else None
        for r0 in range(0, self.n_rows, chunk):
            r1 = min(r0 + chunk, self.n_rows)
            raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                out[r0:r1] = (wp.view(r1 - r0, -1, self.qk).float() * sd_flat[r0:r1] + wn.view(r1 - r0, -1, self.qk).float() * sm_flat[r0:r1]).to(torch.bfloat16).view(r1 - r0, self.cols)
            else:
                w = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                if sd_flat is not None:
                    out[r0:r1] = (w.view(r1 - r0, -1, self.qk).float() * sd_flat[r0:r1]).to(torch.bfloat16).view(r1 - r0, self.cols)
                else:
                    out[r0:r1] = w
        return out.view(*self.shape_pt)

    @torch.no_grad()
    def backward_from_dw(self, dw_buf: torch.Tensor, device: torch.device) -> None:
        """Exact chunked FP32 scale gradient accumulation from accumulated dW (zero full-vocab autograd graph!)."""
        if self.s_d is None:
            return
        use_split = (self.s_dm is not None)
        dw_2d = dw_buf.reshape(self.n_rows, self.cols)
        n_sb = self.cols // self.qk
        g_sd = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32)
        g_sm = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32) if use_split else None
        chunk = 16384
        for r0 in range(0, self.n_rows, chunk):
            r1 = min(r0 + chunk, self.n_rows)
            raw_c = self.raw_fast[r0:r1] if self.on_gpu else self.raw_fast[r0:r1].to(device=device, non_blocking=True)
            gf = dw_2d[r0:r1].view(r1 - r0, n_sb, self.qk).float()
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                g_sd[r0:r1] = (gf * wp.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
                g_sm[r0:r1] = (gf * wn.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
            else:
                w = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                g_sd[r0:r1] = (gf * w.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
        g_sd = g_sd.view_as(self.s_d)
        g_sd.mul_((self.s_d >= 0.5) & (self.s_d <= 2.0))
        if self.s_d.grad is None:
            self.s_d.grad = g_sd
        else:
            self.s_d.grad.add_(g_sd)
        if use_split and g_sm is not None:
            g_sm = g_sm.view_as(self.s_dm)
            g_sm.mul_((self.s_dm >= 0.5) & (self.s_dm <= 2.0))
            if self.s_dm.grad is None:
                self.s_dm.grad = g_sm
            else:
                self.s_dm.grad.add_(g_sm)

    def materialize(self, device: torch.device) -> torch.Tensor:
        if self.fmt == "NVFP4":
            with torch.no_grad():
                raw_g = self.raw_fast if self.on_gpu else self.raw_fast.to(device=device, non_blocking=True)
                w = self.nv_eng.unpack(raw_g, self.scale2, dtype=torch.bfloat16)
            if self.s_d is None:
                return w.view(*self.shape_pt)
            return nv4.apply_ue4m3_ste(w, raw_g, self.s_d, self.s_t, self.shape_pt, nv_gran=self.nv_gran)
        use_split = (self.s_dm is not None and self.s_d is not None)
        with torch.no_grad():
            raw_g = self.raw_fast if self.on_gpu else self.raw_fast.to(device=device, non_blocking=True)
            chunk = 32768
            if use_split:
                if self.n_rows <= chunk:
                    _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g, want_components=True)
                else:
                    wp = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                    wn = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                    for r0 in range(0, self.n_rows, chunk):
                        r1 = min(r0 + chunk, self.n_rows)
                        _, wp[r0:r1], wn[r0:r1] = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g[r0:r1], want_components=True)
                wp = wp.view(*self.shape_pt[:-1], -1, self.qk)
                wn = wn.view(*self.shape_pt[:-1], -1, self.qk)
            else:
                if self.n_rows <= chunk:
                    w = q4f.unpack_q8_0(raw_g).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_g)[0]
                else:
                    w = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
                    for r0 in range(0, self.n_rows, chunk):
                        r1 = min(r0 + chunk, self.n_rows)
                        if self.fmt == "Q8_0":
                            w[r0:r1] = q4f.unpack_q8_0(raw_g[r0:r1]).to(torch.bfloat16)
                        else:
                            w[r0:r1] = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g[r0:r1])[0]
                w = w.view(*self.shape_pt)
        if self.sub_ste is not None and self.sub_ste.enabled and self.s_d is not None:
            return _ApplySubblockSTEFn.apply((wp if use_split else w), (wn if use_split else None), self.s_d, (self.s_dm if use_split else None), self.sub_ste, self.shape_pt, self.eng)
        if use_split:
            return _ApplyScale2Fn.apply(wp, wn, self.s_d, self.s_dm, self.shape_pt)
        if self.s_d is None:
            return w
        return _ApplyScale1Fn.apply(w.view(*self.shape_pt[:-1], -1, self.qk), self.s_d, self.shape_pt)


def run_stage2_tier(
    s1_gguf: Path,
    cache_dir: Path,
    out_gguf: Path | None = None,
    steps: int = 40,
    lr_scale: float = 5e-4,
    lr_norm: float = 1e-3,
    lr_ssm: float = 4e-4,
    micro_bs: int | None = None,
    grad_accum: int | None = None,
    code_flips: bool = True,
    devices: list[torch.device] | None = None,
    s1_kl: float | None = None,
    flip_min_kl: float = 0.01,
    prox_l2: float = 0.05,
    hid_w: float | None = None,
) -> Path:
    t0 = time.time()
    if out_gguf is None:
        out_gguf = s1_gguf.with_name(s1_gguf.name.replace("-S1.gguf", ".gguf"))

    # V12 Adaptive Hidden-State Distillation Gate:
    # Sub-4-bit (s1_kl >= 0.05) gets 4-layer unit-RMS hidden supervision (-3.9% to -8.3% KL);
    # 4-bit+ (s1_kl < 0.05) disables it so BF16 tap rounding never interferes with near-lossless tiers!
    if hid_w is None:
        hid_w_eff = 0.35 if (s1_kl is not None and s1_kl >= 0.05) else 0.0
    else:
        hid_w_eff = float(hid_w)

    if s1_kl is not None and s1_kl < 0.015:
        lr_scale = min(lr_scale, 1.5e-4)
        lr_norm = min(lr_norm, 3e-4)
        lr_ssm = min(lr_ssm, 1.5e-4)
        print(
            f"[Qwen3.5 S2] Low-KL Stage 1 ({s1_kl:.5f} < 0.015) -> gentle polish LRs "
            f"(scale={lr_scale:.1e}, norm={lr_norm:.1e}, ssm={lr_ssm:.1e})",
            flush=True,
        )

    devs = list(devices) if devices else [torch.device("cuda:0")]
    dev = devs[0]
    head_dev = devs[-1]
    head_vram = torch.cuda.get_device_properties(head_dev).total_memory
    head_gb = head_vram / (1024 ** 3)
    min_gb = min(torch.cuda.get_device_properties(d).total_memory / (1024 ** 3) for d in devs)
    tot_vram_gb = sum(torch.cuda.get_device_properties(d).total_memory / (1024 ** 3) for d in devs)
    gg_probe = Qwen35GGUF(s1_gguf)
    has_nvfp4 = any(e.qtype == nv4.GGML_TYPE_NVFP4 for e in gg_probe.tensors.values())
    n_layers_probe = gg_probe.n_layers
    n_embd_probe = gg_probe.n_embd
    gg_probe.close()

    if micro_bs is None or grad_accum is None:
        if min_gb >= 32.0:
            micro_bs, grad_accum = 4, 4
        elif min_gb >= 20.0:
            micro_bs, grad_accum = 2, 8
        elif min_gb >= 15.0 and n_embd_probe <= 2560:
            micro_bs, grad_accum = 4, 4
        elif min_gb >= 15.0 and n_embd_probe <= 4096 and not has_nvfp4:
            micro_bs, grad_accum = 2, 8
        else:
            micro_bs, grad_accum = 1, 16

    print(
        f"[Qwen3.5 S2] Starting V11+ KL Recovery: {s1_gguf.name} -> {out_gguf.name} "
        f"({steps} steps, bs={micro_bs}x{grad_accum}, GPUs={len(devs)}, VRAM={tot_vram_gb:.1f} GiB, flips={code_flips})",
        flush=True,
    )

    pool = mgpu.EnginePool(devs, correction_passes=3, need_nvfp4=has_nvfp4)
    gg = Qwen35GGUF(s1_gguf, eng=pool.fmt_engine(dev))
    layer_devs = mgpu.split_layer_devices(n_layers_probe, devs)
    if len(devs) > 1:
        dist_str = ", ".join(f"cuda:{d.index}={sum(1 for ld in layer_devs if ld == d)}L" for d in devs)
        print(f"[Qwen3.5 S2 Multi-GPU] Pipeline layer split: {dist_str} (+ LM head on cuda:{head_dev.index})", flush=True)

    tc = torch.load(cache_dir / "teacher_qwen35_f07_train.pt", map_location="cpu", weights_only=False)
    # Strict 3-way integrity split: carve internal dev_gate rows from train cache so reported
    # teacher_qwen35_f07_val.pt (incl. blind WikiText-2) is NEVER loaded or touched during Stage 2!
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

    nv_gran = 16 if min_gb >= 24.0 else 64
    # Per-GPU adaptive GPU-resident byte budget (reserve extra headroom on head_dev for 248k LM head + logits)
    gpu_raw_budget: dict[int, int] = {}
    gpu_raw_used: dict[int, int] = {}
    for d in devs:
        d_idx = d.index if d.index is not None else 0
        d_vram = torch.cuda.get_device_properties(d).total_memory
        d_gb = d_vram / (1024 ** 3)
        if d == head_dev:
            res_gb = (13.5 if has_nvfp4 else 8.5) if d_gb < 20.0 else (10.0 if (has_nvfp4 and d_gb < 40.0) else (8.0 if d_gb < 40.0 else 16.0))
        else:
            res_gb = (5.5 if has_nvfp4 else 4.5) if d_gb < 20.0 else (6.0 if d_gb < 40.0 else 10.0)
        gpu_raw_budget[d_idx] = max(0, d_vram - int(res_gb * (1024 ** 3)))
        gpu_raw_used[d_idx] = 0

    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=head_dev, dtype=torch.float32))

    head_idx = head_dev.index if head_dev.index is not None else 0
    lm_e = gg.tensors[gg.output_name]
    lm_fmt = gguf.GGMLQuantizationType(lm_e.qtype).name
    lm_qk = 32 if lm_fmt == "Q8_0" else QK_K
    lm_raw = gg.load_raw_u8(gg.output_name, device="cpu").view(lm_e.shape_pt[0], lm_e.shape_pt[1] // lm_qk, -1)
    lm_on_gpu = (gpu_raw_used[head_idx] + lm_raw.numel() <= gpu_raw_budget[head_idx])
    if lm_on_gpu:
        gpu_raw_used[head_idx] += lm_raw.numel()
    lm_wrap = QuantWeightWrapper(gg.output_name, lm_fmt, lm_raw, lm_e.shape_pt, head_dev, pool.fmt_engine(head_dev), keep_on_gpu=lm_on_gpu)
    # V14-B: For tied single-d embeddings (IQ3_S/Q3_K/IQ4_XS/Q6_K/Q8_0), keep s_d trainable
    # and couple it differentiably across BOTH Layer-0 input lookup AND final lm_head!
    tied_embd_coupled = (not gg.has_output) and (lm_fmt in v9.SINGLE_D_OFFSET or lm_fmt == "Q8_0")
    if not gg.has_output:
        lm_wrap.s_dm = None
        if not tied_embd_coupled:
            lm_wrap.s_d = None

    layers_meta: list[dict] = []
    scale_params: list[nn.Parameter] = [p for p in (lm_wrap.s_d, lm_wrap.s_dm) if p is not None]
    norm_params: list[nn.Parameter] = [out_norm_p]
    ssm_params: list[nn.Parameter] = []
    sub_params: list[nn.Parameter] = []

    # V19 Memory-Lean STE Sub-Block Scale Placement: GPU when >=24 GB VRAM (9B) or >=48 GB (27B), else CPU-offloaded!
    s2_min_vram_gb = min(torch.cuda.get_device_properties(d).total_memory / (1024 ** 3) for d in devs)
    sub_ste_use_gpu = (len(devs) == 1) and ((s2_min_vram_gb >= 22.0 and gg.n_layers <= 36) or (s2_min_vram_gb >= 46.0))

    for il in range(gg.n_layers):
        ldev = layer_devs[il]
        lidx = ldev.index if ldev.index is not None else 0
        leng = pool.fmt_engine(ldev)
        pfx = f"blk.{il}."
        ld: dict[str, Any] = {"device": ldev, "quant": {}, "norms": {}, "ssm": {}, "frozen": {}}
        for tname, entry in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            if sub.endswith(".scale") or sub.endswith(".input_scale"):
                continue
            fmt_name = "NVFP4" if entry.qtype == nv4.GGML_TYPE_NVFP4 else gguf.GGMLQuantizationType(entry.qtype).name
            if sub in NORM_TRAINABLE_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=ldev, dtype=torch.float32))
                ld["norms"][sub] = p
                norm_params.append(p)
            elif sub in SSM_TRAINABLE_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=ldev, dtype=torch.float32))
                ld["ssm"][sub] = p
                ssm_params.append(p)
            elif sub in SSM_FROZEN_SFX:
                is_f32 = sub == "ssm_norm.weight"
                ld["frozen"][sub] = gg.load_tensor(tname, device=ldev, dtype=(torch.float32 if is_f32 else torch.bfloat16))
            elif sub in QUANT_SFX and (fmt_name == "NVFP4" or fmt_name in SB_SCALE_LAYOUT):
                qk = nv4.QK_NVFP4 if fmt_name == "NVFP4" else (32 if fmt_name == "Q8_0" else QK_K)
                raw = gg.load_raw_u8(tname, device="cpu").view(*entry.shape_pt[:-1], entry.shape_pt[-1] // qk, -1)
                on_gpu = (gpu_raw_used[lidx] + raw.numel() <= gpu_raw_budget[lidx])
                if on_gpu:
                    gpu_raw_used[lidx] += raw.numel()
                s2_val = 1.0
                if fmt_name == "NVFP4":
                    sn = nv4.scale_name_for(tname)
                    if sn in gg.tensors:
                        s2_val = float(gg.load_tensor(sn, device="cpu", dtype=torch.float32).item())
                wrap = QuantWeightWrapper(
                    tname, fmt_name, raw, entry.shape_pt, ldev, leng,
                    keep_on_gpu=on_gpu, scale2=s2_val, nvfp4_sub_granularity=nv_gran,
                    enable_subblock_ste=(fmt_name != "NVFP4"),
                    sub_ste_device=(ldev if sub_ste_use_gpu else torch.device("cpu")),
                )
                ld["quant"][sub] = wrap
                if wrap.s_d is not None:
                    scale_params.append(wrap.s_d)
                if wrap.s_dm is not None:
                    scale_params.append(wrap.s_dm)
                if wrap.s_t is not None:
                    scale_params.append(wrap.s_t)
                if wrap.sub_ste is not None:
                    sub_params.extend(wrap.sub_ste.parameters())
        layers_meta.append(ld)

    n_gpu = sum(1 for ld in layers_meta for w in ld["quant"].values() if w.on_gpu) + (1 if lm_wrap.on_gpu else 0)
    n_tot_q = sum(len(ld["quant"]) for ld in layers_meta) + 1
    tot_raw_used = sum(gpu_raw_used.values())
    vram_alloc_str = "+".join(f"{torch.cuda.memory_allocated(d)/1e9:.2f}" for d in devs)
    print(
        f"[Qwen3.5 S2] V19 Ready in {time.time()-t0:.1f}s | GPU-resident={n_gpu}/{n_tot_q} ({tot_raw_used/1e9:.2f} GB) | "
        f"scales(d+dm)={sum(p.numel() for p in scale_params)/1e6:.2f}M | sub_ste={sum(p.numel() for p in sub_params)/1e6:.1f}M ({'gpu' if sub_ste_use_gpu else 'cpu'}) | ssm={sum(p.numel() for p in ssm_params)} | "
        f"VRAM={vram_alloc_str} GB",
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
        fused=(len(devs) == 1 and dev.type == "cuda"),
    )
    opt_sub = torch.optim.AdamW(sub_params, lr=0.04, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0) if sub_params else None
    warmup = max(1, min(5, steps // 8))
    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    sched_sub = torch.optim.lr_scheduler.LambdaLR(opt_sub, lr_lambda=lr_lambda) if opt_sub is not None else None

    ema_start = int(steps * 0.55)
    ema_decay = 0.82
    ema_scales: list[torch.Tensor] | None = None
    ema_norms: list[torch.Tensor] | None = None
    ema_ssm: list[torch.Tensor] | None = None
    ema_sub: list[torch.Tensor] | None = None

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

    # Step-cached LM head: unpack once per step (instead of grad_accum times!) and accumulate dW
    # into a single persistent buffer before running chunked FP32 scale backward once at step end.
    lm_req_step = (lm_wrap.s_d is not None)
    lm_bytes_bf16 = lm_wrap.n_rows * lm_wrap.cols * 2
    free_head_b, _ = torch.cuda.mem_get_info(head_dev)
    use_step_cached_lm = (not lm_req_step) or (free_head_b > int(lm_bytes_bf16 * 2.2) + 2 * (1024 ** 3))

    def _forward_and_backward_mb(
        ids_mb, ti_mb, tlp_mb, inv_ga: float, t16_mb=None, w_mb=None, hid_targets=None,
        lm_w_cached: torch.Tensor | None = None, lm_grad_acc: torch.Tensor | None = None,
    ) -> float:
        x = emb_cpu[ids_mb].to(device=layer_devs[0], dtype=torch.bfloat16)
        if tied_embd_coupled and lm_wrap.s_d is not None:
            sd_mb = lm_wrap.s_d.to(layer_devs[0])[ids_mb.to(layer_devs[0])]
            x = (x.view(*x.shape[:-1], gg.n_embd // lm_qk, lm_qk) * sd_mb.to(torch.bfloat16).unsqueeze(-1)).view_as(x)
        else:
            x.requires_grad_(True)
        hid_loss = None
        n_taps_hit = 0
        for il in range(gg.n_layers):
            x = mgpu.move_tensor(x, layer_devs[il])
            x = checkpoint(layer_fns[il], x, use_reentrant=False)
            if hid_targets is not None and il in hid_targets:
                ht = hid_targets[il].to(device=x.device, dtype=torch.float32)
                xs_f = x.float()
                xs_n = xs_f * torch.rsqrt(xs_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ht_n = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                t_mse = (xs_n - ht_n).pow(2).mean()
                t_mse_head = t_mse.to(head_dev)
                hid_loss = t_mse_head if hid_loss is None else (hid_loss + t_mse_head)
                n_taps_hit += 1
        x = mgpu.move_tensor(x, head_dev)
        h = rms_norm(x, out_norm_p, gg.rms_eps)

        B0, T0, D0 = h.shape
        h_flat = h.reshape(B0 * T0, D0)
        ti_flat = ti_mb.reshape(B0 * T0, -1).to(head_dev, dtype=torch.long)
        tlp_flat = tlp_mb.reshape(B0 * T0, -1).to(head_dev, dtype=torch.float32)
        t16_flat = t16_mb.reshape(B0 * T0, -1).to(head_dev, dtype=torch.float32) if t16_mb is not None else None
        wt_flat = w_mb.reshape(B0 * T0).to(head_dev, dtype=torch.float32) if w_mb is not None else None
        wt_tot = wt_flat.sum().clamp_min(1e-6) if wt_flat is not None else float(B0 * T0)

        h_leaf = h_flat.detach().requires_grad_(True)
        if lm_w_cached is not None:
            lm_w = None
            lm_req = (lm_grad_acc is not None)
            lm_leaf = lm_w_cached.detach().requires_grad_(lm_req)
            if lm_req:
                lm_leaf.grad = lm_grad_acc
        else:
            lm_w = lm_wrap.materialize(head_dev)
            lm_req = lm_w.requires_grad
            lm_leaf = lm_w.detach().requires_grad_(True) if lm_req else lm_w

        mb_loss_val = 0.0
        tok_chunk = 256 if head_gb < 20.0 else 512
        for c0 in range(0, B0 * T0, tok_chunk):
            c1 = min(c0 + tok_chunk, B0 * T0)
            wc = wt_flat[c0:c1] if wt_flat is not None else None
            if wc is not None and wc.sum().item() == 0.0:
                continue
            logits = F.linear(h_leaf[c0:c1], lm_leaf).float()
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
        if opt_sub is not None:
            opt_sub.zero_grad(set_to_none=True)
        perm = torch.randperm(tr_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_tr["ids"].shape[0], generator=rng) if chat_tr is not None else None
        loss_val = 0.0
        inv_ga = 1.0 / float(grad_accum)
        n_chat_ga = max(1, grad_accum // 4) if chat_tr is not None else 0
        n_ord_ga = grad_accum - n_chat_ga

        lm_w_step = lm_wrap.materialize_detached(head_dev) if use_step_cached_lm else None
        lm_grad_acc = torch.zeros_like(lm_w_step) if (lm_w_step is not None and lm_req_step) else None

        for ga in range(grad_accum):
            if lc_tr is not None and (step % 4 == 0) and ga == 0:
                li = (step // 4) % lc_tr["ids"].shape[0]
                mb_val = _forward_and_backward_mb(
                    lc_tr["ids"][li : li + 1], lc_tr["top_idx"][li : li + 1], lc_tr["top_lp"][li : li + 1], inv_ga,
                    lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            elif ga < n_ord_ga:
                offs = (torch.arange(micro_bs) + ga * micro_bs) % tr_ids.shape[0]
                idx_b = perm[offs]
                ht_mb = ({il_t: t_buf[idx_b] for il_t, t_buf in tr_hid_taps.items()} if tr_hid_taps is not None else None)
                mb_val = _forward_and_backward_mb(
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
                mb_val = _forward_and_backward_mb(
                    chat_tr["ids"][ci, :t_len], chat_tr["top_idx"][ci, :t_len], chat_tr["top_lp"][ci, :t_len], inv_ga,
                    t16_mb=(chat_tr["tail16"][ci, :t_len] if "tail16" in chat_tr else None),
                    w_mb=chat_tr["weights"][ci, :t_len],
                    lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            loss_val += mb_val * inv_ga

        if lm_grad_acc is not None:
            del lm_w_step
            lm_wrap.backward_from_dw(lm_grad_acc, head_dev)
            del lm_grad_acc
        elif lm_w_step is not None:
            del lm_w_step

        if not math.isfinite(loss_val) or loss_val > 10.0:
            print(f"  [Qwen3.5 S2] step {step:02d}/{steps} | SPIKE GUARD: train_KL={loss_val:.5f} -> skipping optimizer step!", flush=True)
            opt.zero_grad(set_to_none=True)
            if opt_sub is not None:
                opt_sub.zero_grad(set_to_none=True)
            sched.step()
            if sched_sub is not None:
                sched_sub.step()
            continue
        mgpu.clip_grad_norm_multi_device(scale_params + norm_params + ssm_params, 1.0)
        opt.step()
        if opt_sub is not None:
            torch.nn.utils.clip_grad_norm_(sub_params, 1.0)
            opt_sub.step()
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
        if sched_sub is not None:
            sched_sub.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_scales is None:
                    ema_scales = [p.detach().cpu().clone() for p in scale_params]
                    ema_norms = [p.detach().cpu().clone() for p in norm_params]
                    ema_ssm = [p.detach().cpu().clone() for p in ssm_params]
                    ema_sub = [p.detach().cpu().clone() for p in sub_params] if sub_params else None
                else:
                    for e, p in zip(ema_scales, scale_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_norms, norm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_ssm, ssm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    if ema_sub is not None:
                        for e, p in zip(ema_sub, sub_params):
                            e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"  [Qwen3.5 S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s", flush=True)

    if ema_scales is not None:
        with torch.no_grad():
            for p, e in zip(scale_params, ema_scales):
                p.copy_(e.to(p.device))
            for p, e in zip(norm_params, ema_norms):
                p.copy_(e.to(p.device))
            for p, e in zip(ssm_params, ema_ssm):
                p.copy_(e.to(p.device))
            if ema_sub is not None:
                for p, e in zip(sub_params, ema_sub):
                    p.copy_(e.to(p.device))

    # Fold learned V19 sub-block scales (ls, ms) + super-block scales (d, dmin) bit-exactly BEFORE discrete updates!
    with torch.no_grad():
        if lm_wrap.s_d is not None:
            sd_lm_c = lm_wrap.s_d.detach().clamp(0.5, 2.0).cpu()
            lm_wrap.raw_cpu = fold_scales_into_raw(
                lm_wrap.raw_cpu, lm_wrap.fmt,
                sd_lm_c,
                (lm_wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if lm_wrap.s_dm is not None else None),
            )
            lm_wrap.raw_fast = lm_wrap.raw_cpu.to(lm_wrap.device) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
            if tied_embd_coupled:
                emb_cpu.view(emb_cpu.shape[0], gg.n_embd // lm_qk, lm_qk).mul_(sd_lm_c.to(torch.bfloat16).unsqueeze(-1))
            lm_wrap.s_d = None
            lm_wrap.s_dm = None
        for ld in layers_meta:
            for wrap in ld["quant"].values():
                if wrap.s_d is not None:
                    if wrap.fmt == "NVFP4":
                        s_sub = wrap.s_d.detach().clamp(0.5, 2.0).cpu()
                        if s_sub.shape[-1] == wrap.cols // nv4.QK_NVFP4:
                            s_sub = s_sub.repeat_interleave(4, dim=-1)
                        s_ten = float(wrap.s_t.detach().clamp(0.5, 2.0).item()) if wrap.s_t is not None else 1.0
                        wrap.raw_cpu, wrap.scale2 = nv4.fold_nvfp4_scales(wrap.raw_cpu, wrap.scale2, s_sub, s_ten)
                        wrap.raw_fast = wrap.raw_cpu.to(wrap.device) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                        wrap.s_d = None
                        wrap.s_t = None
                    elif wrap.sub_ste is not None and wrap.sub_ste.enabled:
                        wrap.raw_cpu = wrap.sub_ste.fold_into_raw(
                            wrap.raw_cpu.view(wrap.n_rows, wrap.cols // wrap.qk, -1),
                            wrap.s_d.detach().cpu(),
                            (wrap.s_dm.detach().cpu() if wrap.s_dm is not None else None),
                        ).view_as(wrap.raw_cpu)
                        wrap.sub_ste = None
                        wrap.raw_fast = wrap.raw_cpu.to(wrap.device) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                        wrap.s_d = None
                        wrap.s_dm = None
                    else:
                        wrap.raw_cpu = fold_scales_into_raw(
                            wrap.raw_cpu, wrap.fmt,
                            wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                            (wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if wrap.s_dm is not None else None),
                        )
                        wrap.raw_fast = wrap.raw_cpu.to(wrap.device) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                        wrap.s_d = None
                        wrap.s_dm = None

    del opt, opt_sub, ema_scales, ema_norms, ema_ssm, ema_sub
    gc.collect()
    for d in devs:
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    # Dev-Gated 2-Fold Consensus Sub-Block (sc, m) Refinement + Discrete Integer Code Flips (trunk + lm_head)!
    # Strictly gated on internal disjoint dev_gate (NEVER loads reported val/WikiText-2 cache!).
    if code_flips:
        t_cf = time.time()
        supported_cf = {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "NVFP4"}
        flip_wraps = [wrap for ld in layers_meta for wrap in ld["quant"].values() if wrap.fmt in supported_cf]

        @torch.no_grad()
        def _quick_dev_kl() -> float:
            tot_kl, n_dom = 0.0, 0
            lm_w_v = lm_wrap.materialize(head_dev)
            for dom in ("fineweb", "code_math", "longctx"):
                if dom not in dev_gate:
                    continue
                ids_v = dev_gate[dom]["ids"]
                bs_v = 1 if dom == "longctx" else 4
                d_kl = 0.0
                for s0 in range(0, ids_v.shape[0], bs_v):
                    s1 = min(s0 + bs_v, ids_v.shape[0])
                    x = emb_cpu[ids_v[s0:s1]].to(layer_devs[0], dtype=torch.bfloat16)
                    for il in range(gg.n_layers):
                        x = mgpu.move_tensor(x, layer_devs[il])
                        x = layer_fns[il](x)
                    x = mgpu.move_tensor(x, head_dev)
                    h = rms_norm(x, out_norm_p, gg.rms_eps).reshape(-1, gg.n_embd)
                    ti_v = dev_gate[dom]["top_idx"][s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.long)
                    tlp_v = dev_gate[dom]["top_lp"][s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.float32)
                    for c0 in range(0, h.shape[0], 256):
                        c1 = min(c0 + 256, h.shape[0])
                        logits = F.linear(h[c0:c1], lm_w_v).float()
                        d_kl += float(v11.partitioned_kl_loss(logits, ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / (ids_v.shape[0] * ids_v.shape[1])
                tot_kl += d_kl
                n_dom += 1
            return tot_kl / max(1, n_dom)

        if flip_wraps or (gg.has_output and lm_wrap.fmt in supported_cf):
            val_before = _quick_dev_kl()
            if flip_min_kl > 0.0 and val_before < flip_min_kl:
                print(
                    f"  [Qwen3.5 S2 Flips] val_KL={val_before:.5f} < {flip_min_kl:.3f} "
                    f"(already near-lossless) -> skipping discrete flips! ({time.time()-t_cf:.1f}s)",
                    flush=True,
                )
            else:
                backup_cpu: dict[str, torch.Tensor] = {}
                tot_flips = 0
                blk_step = 2 if min_gb < 20.0 else 8
                cf_bs = 1 if min_gb < 20.0 else 4
                for blk0 in range(0, gg.n_layers, blk_step):
                    blk1 = min(blk0 + blk_step, gg.n_layers)
                    w_params: dict[str, nn.Parameter] = {}
                    for il in range(blk0, blk1):
                        for wrap in layers_meta[il]["quant"].values():
                            if wrap.fmt in supported_cf:
                                w_params[wrap.name] = nn.Parameter(wrap.materialize(wrap.device).detach())
                    if not w_params:
                        continue

                    def _make_cf_fn(il_c: int):
                        ld = layers_meta[il_c]
                        def fn(x_in: torch.Tensor) -> torch.Tensor:
                            w = dict(ld["frozen"])
                            for k, p in ld["norms"].items():
                                w[k] = p.detach()
                            for k, p in ld["ssm"].items():
                                w[k] = p.detach()
                            for k, wrap in ld["quant"].items():
                                w[k] = w_params[wrap.name] if wrap.name in w_params else wrap.materialize(x_in.device)
                            return forward_layer(x_in, w, gg, il_c)
                        return fn

                    cf_fns = [_make_cf_fn(il) for il in range(gg.n_layers)]
                    g_folds = []
                    for fsl in (slice(0, 12), slice(12, 24)):
                        for p in w_params.values():
                            p.grad = None
                        n_chunks = math.ceil((fsl.stop - fsl.start) / cf_bs)
                        for s0 in range(fsl.start, fsl.stop, cf_bs):
                            s1 = min(s0 + cf_bs, fsl.stop)
                            x = emb_cpu[tr_ids[s0:s1]].to(layer_devs[0], dtype=torch.bfloat16).requires_grad_(True)
                            for il in range(gg.n_layers):
                                x = mgpu.move_tensor(x, layer_devs[il])
                                x = checkpoint(cf_fns[il], x, use_reentrant=False)
                            x = mgpu.move_tensor(x, head_dev)
                            h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                            lm_w_c = lm_wrap.materialize(head_dev).detach()
                            ti_f = tr_ti[s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.long)
                            tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.float32)
                            mb = torch.zeros((), device=head_dev, dtype=torch.float32)
                            for c0 in range(0, h.shape[0], 256):
                                c1 = min(c0 + 256, h.shape[0])
                                logits = F.linear(h[c0:c1], lm_w_c).float()
                                mb = mb + v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                            (mb / float(n_chunks)).backward()
                        g_folds.append({k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in w_params.items()})
                    del w_params, cf_fns
                    for d in devs:
                        with torch.cuda.device(d):
                            torch.cuda.empty_cache()

                    for il in range(blk0, blk1):
                        for wrap in layers_meta[il]["quant"].values():
                            if wrap.name not in g_folds[0]:
                                continue
                            ga, gb = g_folds[0][wrap.name], g_folds[1][wrap.name]
                            if ga is None or gb is None:
                                continue
                            backup_cpu[wrap.name] = wrap.raw_cpu.clone()
                            r_dev = wrap.raw_fast if wrap.on_gpu else wrap.raw_cpu.to(wrap.device)
                            nf_tot = 0
                            if wrap.fmt == "NVFP4":
                                r_dev, nf = nv4.proximal_code_flips_nvfp4(r_dev, wrap.scale2, ga, gb, mu_scale=6.0, min_rel_gain=1e-2, max_frac=0.005)
                                nf_tot += nf
                            if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                                r_dev, n_sb = v11.proximal_subblock_updates_k(wrap.fmt, r_dev, ga, gb, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                                nf_tot += n_sb
                            if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K"):
                                r_dev, nf = v11.proximal_code_flips_any(wrap.fmt, r_dev, ga, gb, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                                nf_tot += nf
                            if nf_tot > 0:
                                wrap.raw_cpu = r_dev.cpu()
                                wrap.raw_fast = r_dev if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                                tot_flips += nf_tot
                    del g_folds

                # Also run Win-5 LM head (output.weight) sub-block & discrete polish (chunked, low VRAM!)
                if gg.has_output and lm_wrap.fmt in supported_cf:
                    lm_p = nn.Parameter(lm_wrap.materialize(head_dev).detach())
                    g_lm_folds = []
                    for fsl in (slice(0, 12), slice(12, 24)):
                        lm_p.grad = None
                        n_chunks = math.ceil((fsl.stop - fsl.start) / cf_bs)
                        for s0 in range(fsl.start, fsl.stop, cf_bs):
                            s1 = min(s0 + cf_bs, fsl.stop)
                            with torch.no_grad():
                                x = emb_cpu[tr_ids[s0:s1]].to(layer_devs[0], dtype=torch.bfloat16)
                                for il in range(gg.n_layers):
                                    x = mgpu.move_tensor(x, layer_devs[il])
                                    x = layer_fns[il](x)
                                x = mgpu.move_tensor(x, head_dev)
                                h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                            ti_f = tr_ti[s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.long)
                            tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(head_dev, dtype=torch.float32)
                            for c0 in range(0, h.shape[0], 256):
                                c1 = min(c0 + 256, h.shape[0])
                                logits = F.linear(h[c0:c1], lm_p).float()
                                ckl = v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * ((c1 - c0) / float(h.shape[0] * n_chunks))
                                ckl.backward()
                        g_lm_folds.append(lm_p.grad.detach().cpu().clone() if lm_p.grad is not None else None)
                    del lm_p
                    with torch.cuda.device(head_dev):
                        torch.cuda.empty_cache()
                    if g_lm_folds[0] is not None and g_lm_folds[1] is not None:
                        backup_cpu["output.weight"] = lm_wrap.raw_cpu.clone()
                        r_lm_new = lm_wrap.raw_cpu.clone()
                        nf_lm = 0
                        for r0 in range(0, r_lm_new.shape[0], 32768):
                            r1 = min(r0 + 32768, r_lm_new.shape[0])
                            rc = r_lm_new[r0:r1].to(head_dev)
                            ga_c = g_lm_folds[0][r0:r1].to(head_dev)
                            gb_c = g_lm_folds[1][r0:r1].to(head_dev)
                            if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                                rc, n_sb = v11.proximal_subblock_updates_k(lm_wrap.fmt, rc, ga_c, gb_c, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                                nf_lm += n_sb
                            if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K"):
                                rc, nf = v11.proximal_code_flips_any(lm_wrap.fmt, rc, ga_c, gb_c, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                                nf_lm += nf
                            r_lm_new[r0:r1].copy_(rc.cpu())
                        if nf_lm > 0:
                            lm_wrap.raw_cpu = r_lm_new
                            lm_wrap.raw_fast = r_lm_new.to(head_dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                            tot_flips += nf_lm
                    del g_lm_folds

                val_after = _quick_dev_kl()
                if val_after < val_before:
                    print(f"  [Qwen3.5 S2 Flips] ACCEPTED {tot_flips:,} discrete updates | val_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
                else:
                    if "output.weight" in backup_cpu:
                        lm_wrap.raw_cpu = backup_cpu["output.weight"]
                        lm_wrap.raw_fast = lm_wrap.raw_cpu.to(lm_wrap.device) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                    for ld in layers_meta:
                        for wrap in ld["quant"].values():
                            if wrap.name in backup_cpu:
                                wrap.raw_cpu = backup_cpu[wrap.name]
                                wrap.raw_fast = wrap.raw_cpu.to(wrap.device) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                    print(f"  [Qwen3.5 S2 Flips] ROLLED BACK {tot_flips:,} updates (val_KL {val_before:.5f} -> {val_after:.5f}, {time.time()-t_cf:.1f}s)", flush=True)
                del backup_cpu

    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    shutil.copy2(s1_gguf, tmp_out)
    with open(tmp_out, "r+b") as fp:
        def write_at(name: str, data_bytes: bytes):
            e = gg.tensors[name]
            assert len(data_bytes) == e.nbytes, f"{name}: {len(data_bytes)} != {e.nbytes}"
            fp.seek(e.offset)
            fp.write(data_bytes)

        write_at("output_norm.weight", out_norm_p.detach().cpu().float().numpy().tobytes())
        if gg.has_output:
            write_at("output.weight", lm_wrap.raw_cpu.numpy().tobytes())
        elif tied_embd_coupled:
            write_at("token_embd.weight", lm_wrap.raw_cpu.numpy().tobytes())
        for il, ld in enumerate(layers_meta):
            for sub, p in ld["norms"].items():
                write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
            for sub, p in ld["ssm"].items():
                write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
            for wrap in ld["quant"].values():
                write_at(wrap.name, wrap.raw_cpu.numpy().tobytes())
                if wrap.fmt == "NVFP4":
                    sn = nv4.scale_name_for(wrap.name)
                    if sn in gg.tensors:
                        write_at(sn, struct.pack("<f", float(wrap.scale2)))

    os.replace(tmp_out, out_gguf)
    gg.close()
    del layers_meta, lm_wrap, scale_params, norm_params
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.5 S2] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 7. 5-Domain Held-Out KL Evaluator (FineWeb, WikiText-2, Code+Math, LongCtx 4096, Chat)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_boomerang_scale_ratios(s1_gguf: Path, s2_gguf: Path, clamp_range: tuple[float, float] = (0.75, 1.35)) -> dict[str, torch.Tensor]:
    """
    FiskQ-Boomerang (V12): Extracts exact per-superblock learned scale ratios `d_s2 / d_s1`
    from a completed Stage 2 GGUF so Stage 1 can re-quantize `W_fp * ratio` with fresh Hessian
    CD-VP integer codes aligned to the end-to-end KL scale field!
    """
    g1 = Qwen35GGUF(s1_gguf)
    g2 = Qwen35GGUF(s2_gguf)
    ratios: dict[str, torch.Tensor] = {}
    try:
        for tname, e1 in g1.tensors.items():
            if tname not in g2.tensors or not tname.startswith("blk."):
                continue
            if e1.qtype == nv4.GGML_TYPE_NVFP4:
                continue
            fmt = gguf.GGMLQuantizationType(e1.qtype).name
            layout = SB_SCALE_LAYOUT.get(fmt)
            if layout is None:
                continue
            off_d = layout[0]
            qk = 32 if fmt == "Q8_0" else QK_K
            n_rows = 1
            for d_i in e1.shape_pt[:-1]:
                n_rows *= d_i
            n_sb = e1.shape_pt[-1] // qk
            r1 = g1.load_raw_u8(tname, "cpu").view(n_rows, n_sb, -1)
            r2 = g2.load_raw_u8(tname, "cpu").view(n_rows, n_sb, -1)
            d1 = r1[..., off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
            d2 = r2[..., off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
            nz = d1.abs() > 1e-7
            rat = torch.where(nz, d2 / torch.where(nz, d1, torch.ones_like(d1)), torch.ones_like(d1))
            rat = torch.nan_to_num(rat, nan=1.0, posinf=1.0, neginf=1.0).clamp(clamp_range[0], clamp_range[1])
            ratios[tname] = rat.contiguous()
    finally:
        g1.close()
        g2.close()
    return ratios


@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path) -> dict[str, Any]:
    val_d = torch.load(cache_dir / "teacher_qwen35_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = Qwen35GGUF(gguf_path, eng=eng)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    doms = ("fineweb", "wikitext2", "code_math", "longctx")
    eval_doms = list(doms) + (["chat"] if "chat" in val_d else [])
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 16.0
    bs_e = 16 if vram_gb >= 22.0 else 8

    # Single-pass layer streaming across all 5 validation domains (5x less unpack/disk I/O!)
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
                tot_kl += float(kl.sum().item())
                tot_top1 += int((logits.argmax(dim=-1) == idx_c[:, 0]).sum().item())
                tot_n += (c1 - c0)
        res[f"{k}_kl"] = round(tot_kl / tot_n, 5)
        res[f"{k}_top1"] = round(100.0 * tot_top1 / tot_n, 2)
        kls.append(tot_kl / tot_n)

    if "chat" in hs:
        cd = val_d["chat"]
        h_all = hs["chat"]
        ti, tlp, wt = cd["top_idx"], cd["top_lp"], cd["weights"]
        close_tok, end_tok = cd.get("close_tok"), cd.get("end_tok")
        tot_kl = 0.0; tot_top1 = 0.0; tot_w = 0.0
        c_kl = 0.0; c_n = 0; e_kl = 0.0; e_n = 0
        for b in range(h_all.shape[0]):
            hb = rms_norm(h_all[b].to(dev), out_norm, gg.rms_eps)
            ids_b = cd["ids"][b]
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
                tot_kl += float((kl * mask).sum().item())
                tot_top1 += float(((logits.argmax(dim=-1) == idx_c[:, 0]).float() * mask).sum().item())
                tot_w += float(mask.sum().item())
                if c1 < hb.shape[0]:
                    nxt = ids_b[c0 + 1 : c1 + 1].to(dev)
                    if close_tok is not None:
                        cm = (nxt == close_tok) & (w_c > 0)
                        if cm.any():
                            c_kl += float(kl[cm].sum().item()); c_n += int(cm.sum().item())
                    if end_tok is not None:
                        em = (nxt == end_tok) & (w_c > 0)
                        if em.any():
                            e_kl += float(kl[em].sum().item()); e_n += int(em.sum().item())
        res["chat_kl"] = round(tot_kl / max(1.0, tot_w), 5)
        res["chat_top1"] = round(100.0 * tot_top1 / max(1.0, tot_w), 2)
        if c_n > 0:
            res["chat_close_kl"] = round(c_kl / c_n, 5)
        if e_n > 0:
            res["chat_end_kl"] = round(e_kl / e_n, 5)
        res["mean_kl_5dom"] = round((sum(kls) + res["chat_kl"]) / 5.0, 5)

    res["mean_kl"] = round(sum(kls) / len(kls), 5)
    gg.close()
    del emb, hs, lm_w, out_norm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Qwen3.5 Eval] {res}", flush=True)
    return res
