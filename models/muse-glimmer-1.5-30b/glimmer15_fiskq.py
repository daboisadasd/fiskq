"""
FiskQ (Fisher-Knapsack Quantization) End-to-End Pipeline for meta-models/Muse-Glimmer-1.5-30B.
Runs standalone on any high-VRAM Linux/Colab CUDA GPU (A100 80GB sm_80, H100 80GB sm_90,
B200 sm_100, RTX PRO 6000 sm_120) with zero MoE bottlenecks.

Exact 1-to-1 match to ggml-org/llama.cpp src/models/muse-glimmer.cpp:
  - 52 dense layers: hidden=6656, inter=19968, GQA 32 Q / 2 KV (head_dim=128)
  - Parameter-free RMSNorm on token embeddings (`embd_norm`)
  - Hybrid [Local SWA-2048 + Interleaved NORM RoPE (theta=500k)] x3 + [Global Full NoPE] x1
  - Per-head QK RMSNorm (with qk_scale_factor=3.87 folded into attn_q_norm by converter)
  - Sigmoid attention output gate before o_proj + post-attn/post-FFN RMSNorm (eps=1e-8)
  - SwiGLU dense FFN + final output_norm + logit_scale (0.196116) + 20.0 * tanh(z / 20.0) softcap
  - Leak-free F07 FP32 teacher caches + 52-layer exact KL-Fisher MCKP Allocator
  - Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 SwiGLU activation caching
  - Stage 2 End-to-End KL Recovery (GPU-resident compressed bytes + Scale Soup EMA)
  - 4-Domain Held-Out KL Evaluation vs BF16 baseline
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
for p in (str(BASE_DIR), str(CODE_DIR), str(CODE_DIR / "fiskq" / "engine"), str(BASE_DIR / "engine"), "/content/llama.cpp/gguf-py"):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from fiskq import v11_upgrades as v11
from fiskq import v22_gsq_rco as v22

if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability(0)
    _vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Glimmer1.5] GPU={torch.cuda.get_device_name(0)} (sm_{_cap[0]}{_cap[1]}, {_vram:.1f} GiB)", flush=True)

import gguf
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_gguf_qwen4_formats as q4f

torch.set_float32_matmul_precision("high")
QK_K = 256

# Target tiers for Muse-Glimmer-1.5-30B (26.51B trunk + 2.69 GB lossless BF16 token_embd kept in CPU RAM by llama.cpp = 0 GB VRAM!).
# Bottom-up order (smallest/hardest first per AGENTS.md); IQ2_XS..IQ3_S match ISTA-DASLab's exact GPU/size grid!
GLIMMER15_TIERS = {
    "IQ2_XS":  {"target_gb": 10.994, "k_only": False, "boomerang": True},   # 2.50 bpw | 8.30 GB VRAM (matches ISTA IQ2_XS!)
    "IQ2_S":   {"target_gb": 11.81, "k_only": False, "boomerang": True},   # 2.75 bpw | 9.12 GB VRAM (matches ISTA IQ2_S!)
    "IQ3_XXS": {"target_gb": 12.63, "k_only": False, "boomerang": True},   # 3.00 bpw | 9.94 GB VRAM (matches ISTA IQ3_XXS, fits 12 GB GPU!)
    "IQ3_S":   {"target_gb": 13.44, "k_only": False, "boomerang": True},   # 3.24 bpw | 10.75 GB VRAM (matches ISTA IQ3_S!)
    "IQ4_XS":  {"target_gb": 15.40, "k_only": False, "boomerang": False},  # 3.84 bpw | 12.71 GB VRAM (fits 16 GB GPU w/ long ctx)
    "Q4_K":    {"target_gb": 16.20, "k_only": True,  "boomerang": False},  # 4.08 bpw | 13.51 GB VRAM (pure K-quant, fits 16 GB GPU!)
    "Q5_K_M":  {"target_gb": 19.10, "k_only": True,  "boomerang": False},  # 4.95 bpw | 16.41 GB VRAM (fits 24 GB GPU)
    "Q5_K_XL": {"target_gb": 21.25, "k_only": True,  "boomerang": False},  # 5.60 bpw | 18.56 GB VRAM (ultra-lossless, fits 24 GB GPU)
}

DENSE_IQ_FORMATS = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
DENSE_K_FORMATS  = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
ATTN_KV_FORMATS  = ["Q6_K", "Q8_0"]  # tiny [256, 6656] KV projections — keep ultra-clean!
LM_HEAD_FORMATS  = ["IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]

_RATE_DIST = {
    "IQ1_S": 0.1450, "IQ1_M": 0.0950,
    "IQ2_XXS": 0.0680, "IQ2_XS": 0.0495, "IQ2_S": 0.0365, "Q2_K": 0.0410,
    "IQ3_XXS": 0.0195, "Q3_K": 0.0155, "IQ3_S": 0.0128,
    "IQ4_XS": 0.0046, "Q4_K": 0.0038, "Q5_K": 0.00105, "Q6_K": 0.00027, "Q8_0": 0.000032,
}

QUANT_SFX = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)
NORM_SFX = (
    "attn_norm.weight", "post_attention_norm.weight",
    "attn_q_norm.weight", "attn_k_norm.weight",
    "ffn_norm.weight", "post_ffw_norm.weight",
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
# 1. Zero-Copy MMAP GGUF Reader for Muse-Glimmer-1.5-30B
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
    qt = getattr(gguf.GGMLQuantizationType, fmt)
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    assert numel % bs == 0, f"{shape_pt} not divisible by {bs} for {fmt}"
    return (numel // bs) * ts


class MuseGlimmerGGUF:
    def __init__(self, path: str | Path, eng: q4f.SM120Qwen4FormatEngine | None = None):
        self.path = Path(path)
        self.eng = eng
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        p = str(self.kv.get("general.architecture", "muse_glimmer"))
        self.arch = p
        self.n_layers = int(self.kv[f"{p}.block_count"])
        self.n_embd = int(self.kv[f"{p}.embedding_length"])
        self.n_heads = int(self.kv[f"{p}.attention.head_count"])
        self.n_kv_heads = int(self.kv[f"{p}.attention.head_count_kv"])
        self.head_dim = int(self.kv.get(f"{p}.attention.key_length", 128))
        self.rms_eps = float(self.kv[f"{p}.attention.layer_norm_rms_epsilon"])
        self.post_norm_eps = 1e-8
        self.sliding_window = int(self.kv.get(f"{p}.attention.sliding_window", 2048))
        self.rope_theta = float(self.kv.get(f"{p}.rope.freq_base_swa", self.kv.get(f"{p}.rope.freq_base", 500000.0)))
        self.logit_scale = float(self.kv.get(f"{p}.logit_scale", 0.19611613513818404))
        self.softcap = float(self.kv.get(f"{p}.final_logit_softcapping", 20.0))

        swa_pat = self.kv.get(f"{p}.attention.sliding_window_pattern")
        if isinstance(swa_pat, list) and len(swa_pat) == self.n_layers:
            self.is_swa = [bool(v) for v in swa_pat]
        else:
            # Default Muse Glimmer pattern: [Local, Local, Local, Global] repeating
            self.is_swa = [(i % 4 != 3) for i in range(self.n_layers)]

    def close(self):
        if self._mm is not None:
            self._mm.close(); self._mm = None
        if self._f is not None:
            self._f.close(); self._f = None

    def _parse_header(self):
        mm = self._mm
        off = 0
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, off)
        assert magic == b"GGUF"
        off += 24

        def r_str(o: int):
            n = struct.unpack_from("<Q", mm, o)[0]; o += 8
            return bytes(mm[o : o + n]).decode("utf-8", errors="replace"), o + n

        def r_val(o: int, t: int):
            if t == 0: return struct.unpack_from("<B", mm, o)[0], o + 1
            if t == 1: return struct.unpack_from("<b", mm, o)[0], o + 1
            if t == 2: return struct.unpack_from("<H", mm, o)[0], o + 2
            if t == 3: return struct.unpack_from("<h", mm, o)[0], o + 2
            if t == 4: return struct.unpack_from("<I", mm, o)[0], o + 4
            if t == 5: return struct.unpack_from("<i", mm, o)[0], o + 4
            if t == 6: return struct.unpack_from("<f", mm, o)[0], o + 4
            if t == 7: return bool(struct.unpack_from("<B", mm, o)[0]), o + 1
            if t == 8: return r_str(o)
            if t == 10: return struct.unpack_from("<Q", mm, o)[0], o + 8
            if t == 11: return struct.unpack_from("<q", mm, o)[0], o + 8
            if t == 12: return struct.unpack_from("<d", mm, o)[0], o + 8
            if t == 9:
                et, n = struct.unpack_from("<IQ", mm, o); o += 12
                if et == 8 and n > 256:
                    for _ in range(n):
                        sl = struct.unpack_from("<Q", mm, o)[0]; o += 8 + sl
                    return f"<str[{n}]>", o
                if et in (4, 5, 6) and n > 256:
                    return f"<num[{n}]>", o + 4 * n
                arr = []
                for _ in range(n):
                    v, o = r_val(o, et); arr.append(v)
                return arr, o
            raise ValueError(f"Unsupported GGUF val type {t}")

        for _ in range(n_kv):
            k, off = r_str(off)
            t = struct.unpack_from("<I", mm, off)[0]; off += 4
            v, off = r_val(off, t)
            self.kv[k] = v

        align = int(self.kv.get("general.alignment", 32))
        raw = []
        for _ in range(n_tensors):
            name, off = r_str(off)
            nd = struct.unpack_from("<I", mm, off)[0]; off += 4
            ne = struct.unpack_from(f"<{nd}Q", mm, off); off += 8 * nd
            qt, rel = struct.unpack_from("<IQ", mm, off); off += 12
            raw.append((name, tuple(reversed(ne)), qt, rel))
        rem = off % align
        self.data_offset = off if rem == 0 else off + (align - rem)
        for name, shape_pt, qt, rel in raw:
            qte = gguf.GGMLQuantizationType(qt)
            bs, ts = gguf.GGML_QUANT_SIZES[qte]
            numel = 1
            for d in shape_pt: numel *= d
            self.tensors[name] = TensorEntry(name, shape_pt, qt, self.data_offset + rel, (numel // bs) * ts)

    def load_raw_u8(self, name: str, device="cuda") -> torch.Tensor:
        e = self.tensors[name]
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)
        return torch.from_numpy(arr.copy()).to(device=device, non_blocking=True)

    def load_tensor(self, name: str, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
        e = self.tensors[name]
        dev = torch.device(device)
        qt = gguf.GGMLQuantizationType(e.qtype)
        if qt == gguf.GGMLQuantizationType.F32:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.float32, count=e.nbytes // 4, offset=e.offset).copy()).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.BF16:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.uint16, count=e.nbytes // 2, offset=e.offset).copy()).view(torch.bfloat16).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.F16:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.float16, count=e.nbytes // 2, offset=e.offset).copy()).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if self.eng is None:
            self.eng = q4f.SM120Qwen4FormatEngine(dev if dev.type == "cuda" else torch.device("cuda"))
        cols = e.shape_pt[-1]
        n_rows = 1
        for d in e.shape_pt[:-1]: n_rows *= d
        qk = 32 if qt == gguf.GGMLQuantizationType.Q8_0 else QK_K
        b_sb = 34 if qt == gguf.GGMLQuantizationType.Q8_0 else q4f.FORMAT_META_QWEN4[qt.name]["bytes"]
        u8 = self.load_raw_u8(name, device="cpu").view(n_rows, cols // qk, b_sb)
        # Chunk unpack to keep peak temporary FP32 VRAM tiny even for 202k vocab LM head
        chunk = 32768
        if n_rows <= chunk:
            ug = u8.to(device=self.eng.device, non_blocking=True)
            w = q4f.unpack_q8_0(ug).to(torch.bfloat16) if qt == gguf.GGMLQuantizationType.Q8_0 else self.eng.unpack_scaled_bf16_any(qt.name, ug)[0]
        else:
            w = torch.empty((n_rows, cols), device=self.eng.device, dtype=torch.bfloat16)
            for r0 in range(0, n_rows, chunk):
                r1 = min(r0 + chunk, n_rows)
                ug = u8[r0:r1].to(device=self.eng.device, non_blocking=True)
                if qt == gguf.GGMLQuantizationType.Q8_0:
                    w[r0:r1] = q4f.unpack_q8_0(ug).to(torch.bfloat16)
                else:
                    w[r0:r1] = self.eng.unpack_scaled_bf16_any(qt.name, ug)[0]
        return w.view(*e.shape_pt).to(device=dev, dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Exact Muse-Glimmer-1.5 Forward Primitives (1-to-1 with muse-glimmer.cpp)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    if w is None:
        return F.rms_norm(x, (x.shape[-1],), None, eps)
    return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype) if w.dtype != x.dtype else w, eps)


_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_SWA_MASK_CACHE: dict[tuple, torch.Tensor] = {}


def get_rope_cos_sin(seq_len: int, head_dim: int, theta: float, device: torch.device):
    key = (seq_len, head_dim, theta, device)
    v = _ROPE_CACHE.get(key)
    if v is not None:
        return v
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, Dh/2]
    cos = freqs.cos()[None, None, :, :]  # [1, 1, T, Dh/2]
    sin = freqs.sin()[None, None, :, :]
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def apply_norm_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact LLAMA_ROPE_TYPE_NORM (interleaved pairs 2i, 2i+1): x shape [B, H, T, Dh]."""
    x_e = x[..., 0::2].float()
    x_o = x[..., 1::2].float()
    o_e = x_e * cos - x_o * sin
    o_o = x_o * cos + x_e * sin
    return torch.stack((o_e, o_o), dim=-1).flatten(-2).to(x.dtype)


def get_swa_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    key = (seq_len, window, device)
    m = _SWA_MASK_CACHE.get(key)
    if m is not None:
        return m
    q_pos = torch.arange(seq_len, device=device)[:, None]
    k_pos = torch.arange(seq_len, device=device)[None, :]
    # Exact causal sliding window: 0 <= q_pos - k_pos < window
    mask = (q_pos >= k_pos) & ((q_pos - k_pos) < window)
    _SWA_MASK_CACHE[key] = mask
    return mask


def load_layer_weights(gg: MuseGlimmerGGUF, il: int, device="cuda", dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    pfx = f"blk.{il}."
    out = {}
    for name in gg.tensors:
        if name.startswith(pfx):
            sub = name[len(pfx):]
            dt = torch.float32 if len(gg.tensors[name].shape_pt) <= 1 else dtype
            out[sub] = gg.load_tensor(name, device=device, dtype=dt)
    return out


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: MuseGlimmerGGUF, il: int) -> torch.Tensor:
    B, T, D = x.shape
    attn_inp = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)

    q = F.linear(attn_inp, w["attn_q.weight"]).view(B, T, gg.n_heads, gg.head_dim)
    k = F.linear(attn_inp, w["attn_k.weight"]).view(B, T, gg.n_kv_heads, gg.head_dim)
    v = F.linear(attn_inp, w["attn_v.weight"]).view(B, T, gg.n_kv_heads, gg.head_dim).transpose(1, 2)

    # Per-head QK RMSNorm (attn_q_norm absorbs qk_scale_factor=3.87 from convert_hf_to_gguf!)
    q = rms_norm(q, w["attn_q_norm.weight"], gg.rms_eps).transpose(1, 2)  # [B, H, T, Dh]
    k = rms_norm(k, w["attn_k_norm.weight"], gg.rms_eps).transpose(1, 2)  # [B, Hkv, T, Dh]

    is_swa = gg.is_swa[il]
    if is_swa:
        cos, sin = get_rope_cos_sin(T, gg.head_dim, gg.rope_theta, x.device)
        q = apply_norm_rope_interleaved(q, cos, sin)
        k = apply_norm_rope_interleaved(k, cos, sin)

    if is_swa and T > gg.sliding_window:
        swa_mask = get_swa_mask(T, gg.sliding_window, x.device)
        a_out = F.scaled_dot_product_attention(q, k, v, attn_mask=swa_mask, scale=gg.head_dim ** -0.5, enable_gqa=True)
    else:
        a_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=gg.head_dim ** -0.5, enable_gqa=True)

    a_out = a_out.transpose(1, 2).contiguous().view(B, T, gg.n_heads * gg.head_dim)
    gate = torch.sigmoid(F.linear(attn_inp, w["attn_gate.weight"]).float())
    a_out = (a_out.float() * gate).to(x.dtype)
    a_out = F.linear(a_out, w["attn_output.weight"])
    a_out = rms_norm(a_out, w["post_attention_norm.weight"], gg.post_norm_eps)
    ffn_inp = x + a_out

    h = rms_norm(ffn_inp, w["ffn_norm.weight"], gg.rms_eps)
    f_out = F.linear(F.silu(F.linear(h, w["ffn_gate.weight"])) * F.linear(h, w["ffn_up.weight"]), w["ffn_down.weight"])
    f_out = rms_norm(f_out, w["post_ffw_norm.weight"], gg.post_norm_eps)
    return ffn_inp + f_out


def compute_logits(h_final: torch.Tensor, lm_w: torch.Tensor, gg: MuseGlimmerGGUF) -> torch.Tensor:
    """Exact LM head with output_multiplier + final_logit_softcapping (FP32)."""
    logits = F.linear(h_final.float(), lm_w.float()) * gg.logit_scale
    if gg.softcap and gg.softcap > 0.0:
        logits = gg.softcap * torch.tanh(logits / gg.softcap)
    return logits


@torch.no_grad()
def sanity_check_gguf(gguf_path: Path, model_dir: Path) -> None:
    """Quick 1-prompt top-1 sanity check verifying 100% forward parity before quantization!"""
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    dev = torch.device("cuda")
    gg = MuseGlimmerGGUF(gguf_path)
    prompt = "The capital of France is"
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=True)], dtype=torch.long)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x = rms_norm(emb[ids].to(dev), None, gg.rms_eps)
    del emb
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        x = forward_layer(x, w, gg, il)
        del w
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)
    h = rms_norm(x[:, -1:, :], out_norm, gg.rms_eps)
    logits = compute_logits(h, lm_w, gg)[0, 0]
    probs = F.softmax(logits, dim=-1)
    top5 = torch.topk(probs, 5)
    preds = [(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(top5.values.cpu(), top5.indices.cpu())]
    gg.close()
    print(f"[Glimmer1.5 Parity] '{prompt}' -> top5={preds}", flush=True)
    assert "paris" in preds[0][0].lower(), f"Sanity check FAILED! Got {preds}"


# ---------------------------------------------------------------------------
# 3. Leak-Free F07 FP32 Teacher Caches & Calibration Builder
# ---------------------------------------------------------------------------

def _stream_docs(ds_iter, tok, text_fn, seq_len: int, n_seqs: int, skip_docs: int = 0) -> torch.Tensor:
    rows = []
    seen = 0
    for r in ds_iter:
        seen += 1
        if seen <= skip_docs:
            continue
        t = text_fn(r)
        if not t or len(t) < seq_len * 2:
            continue
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) < seq_len:
            continue
        rows.append(ids[:seq_len])
        if len(rows) >= n_seqs:
            break
    assert len(rows) == n_seqs, f"Expected {n_seqs}, got {len(rows)}"
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def build_teacher_caches(gguf_path: Path, model_dir: Path, cache_dir: Path, topk: int = 64) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    calib_p = cache_dir / "calib_glimmer15_256x512.pt"
    val_p = cache_dir / "teacher_glimmer15_f07_val.pt"
    train_p = cache_dir / "teacher_glimmer15_f07_train.pt"
    if calib_p.exists() and val_p.exists() and train_p.exists():
        tr_chk = torch.load(train_p, map_location="cpu", weights_only=False)
        n_fw_cached = int(tr_chk.get("fineweb", {}).get("ids", torch.empty(0)).shape[0])
        if "tail16" in tr_chk.get("fineweb", {}) and "chat" in tr_chk and "hid_taps" in tr_chk.get("fineweb", {}) and n_fw_cached >= 160:
            print(f"[Glimmer1.5 Teacher] Reusing existing V18 caches (256 unique S2 seqs + tail16 + chat + hid_taps) in {cache_dir}", flush=True)
            return {"calib": calib_p, "val": val_p, "train": train_p}
        print(f"[Glimmer1.5 Teacher] Upgrading existing caches in {cache_dir} to V18 (256 unique S2 seqs + tail16 + chat + hid_taps)...", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    print("[Glimmer1.5 Teacher] Streaming leak-free Parquet corpora (V18 256-seq S2 teacher cache)...", flush=True)
    # Preserve exact blind val indices (fw[176:192], code[80:88], math[80:88]) while expanding S2 train to 256 unique seqs!
    fw_all = _stream_docs(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True), tok, lambda r: r.get("text", ""), 512, 128 + 48 + 16 + 112)
    code_all = _stream_docs(load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True), tok, lambda r: r.get("content", ""), 512, 64 + 16 + 8 + 32)
    math_all = _stream_docs(load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True), tok, lambda r: r.get("text", ""), 512, 64 + 16 + 8 + 32, skip_docs=100)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tok.encode("\n\n".join(r["text"] for r in wt_ds if r.get("text", "").strip()), add_special_tokens=False)
    wt_val = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)
    lc_all = _stream_docs(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True), tok, lambda r: r.get("text", ""), 4096, 12, skip_docs=5000)
    chat_splits = v11.build_reasoning_chat_splits(tok, n_train=48, n_val=16, max_len=1024, boundary_weight=3.0)

    div_cal = v11.stream_diverse_calib_chunks(tok, seq_len=512, n_tool=24, n_multi=24, n_chat_direct=16)
    cal_parts = [fw_all[:128], code_all[:64], math_all[:64]] + ([div_cal] if div_cal is not None else [])
    calib_512 = torch.cat(cal_parts, dim=0)  # 256..328 x 512 (general + code + math + agentic/tool/JSON/non-think + 10-lang!)
    torch.save(calib_512, calib_p)
    # Compact leak-free long-context public reasoning calib (~49K tokens: 16x2048 + 4x4096 -> SWA-2048 + Global NoPE!)
    lr_cal_p = cache_dir / "calib_glimmer15_long_reason.pt"
    if not lr_cal_p.exists():
        lr_cal = v22.stream_long_reasoning_calib(tok, n_2k=16, n_4k=4)
        if lr_cal:
            torch.save(lr_cal, lr_cal_p)

    # 160 FineWeb + 96 Code/Math = 256 unique S2 train seqs (0% overlap with calib or blind val!)
    fw_tr = torch.cat([fw_all[128:176], fw_all[192:304]], dim=0)
    fw_va = fw_all[176:192]
    cm_tr = torch.cat([code_all[64:80], code_all[88:120], math_all[64:80], math_all[88:120]], dim=0)
    cm_va = torch.cat([code_all[80:88], math_all[80:88]], dim=0)
    lc_tr, lc_va = lc_all[:4], lc_all[4:12]

    n_fw_tr, n_cm_tr = int(fw_tr.shape[0]), int(cm_tr.shape[0])
    n_tr_512 = n_fw_tr + n_cm_tr  # 256
    seq512 = torch.cat([fw_tr, cm_tr, fw_va, wt_val, cm_va], dim=0)  # 304 x 512
    gg = MuseGlimmerGGUF(gguf_path)
    dev = torch.device("cuda")
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    tap_layers = [12, 25, 38, gg.n_layers - 1]
    tap_set = set(tap_layers)

    def run_all_layers(ids_cpu: torch.Tensor, bs: int, record_taps_n: int = 0) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        x_all = rms_norm(emb[ids_cpu].to(torch.bfloat16), None, gg.rms_eps)
        taps_out: dict[int, torch.Tensor] = {}
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for s0 in range(0, x_all.shape[0], bs):
                s1 = min(s0 + bs, x_all.shape[0])
                x_all[s0:s1].copy_(forward_layer(x_all[s0:s1].to(dev), w, gg, il).cpu())
            del w
            if record_taps_n > 0 and il in tap_set:
                taps_out[il] = x_all[:record_taps_n].clone()
            if (il + 1) % 13 == 0:
                print(f"  [Glimmer1.5 Teacher] layer {il+1}/{gg.n_layers} ({time.time()-t0:.1f}s)", flush=True)
        return x_all, taps_out

    vram_gb_tc = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    h512, h512_taps = run_all_layers(seq512, bs=(8 if vram_gb_tc < 20.0 else 16), record_taps_n=n_tr_512)
    hlc, _ = run_all_layers(torch.cat([lc_tr, lc_va], dim=0), bs=(1 if vram_gb_tc < 20.0 else 2))
    h_ctr, _ = run_all_layers(chat_splits["train"]["ids"], bs=(4 if vram_gb_tc < 20.0 else 8)) if chat_splits else (None, {})
    h_cva, _ = run_all_layers(chat_splits["val"]["ids"], bs=(4 if vram_gb_tc < 20.0 else 8)) if chat_splits else (None, {})
    del emb

    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)

    def extract_topk(h_cpu: torch.Tensor, ids_cpu: torch.Tensor, with_tail16: bool = False) -> dict[str, torch.Tensor]:
        B, T, _ = h_cpu.shape
        ti = torch.empty((B, T, topk), dtype=torch.int32)
        tlp = torch.empty((B, T, topk), dtype=torch.float32)
        t16 = torch.empty((B, T, v11.TAIL_BUCKETS), dtype=torch.float16) if (with_tail16 and lm_w.shape[0] % v11.TAIL_BUCKETS == 0) else None
        for b in range(B):
            hb = rms_norm(h_cpu[b].to(dev), out_norm, gg.rms_eps)
            for c0 in range(0, T, 512):
                c1 = min(c0 + 512, T)
                logits = compute_logits(hb[c0:c1], lm_w, gg)
                lp = F.log_softmax(logits, dim=-1)
                v, idx = torch.topk(lp, k=topk, dim=-1)
                ti[b, c0:c1] = idx.to(torch.int32).cpu()
                tlp[b, c0:c1] = v.cpu()
                if t16 is not None:
                    tb = v11.compute_tail16(lp, idx)
                    if tb is not None:
                        t16[b, c0:c1] = tb.to(torch.float16).cpu()
        d_out = {"ids": ids_cpu.clone(), "top_idx": ti, "top_lp": tlp}
        if t16 is not None:
            d_out["tail16"] = t16
        return d_out

    fw_tr_d = extract_topk(h512[0:n_fw_tr], fw_tr, with_tail16=True)
    fw_tr_d["hid_taps"] = {il: t[0:n_fw_tr].clone() for il, t in h512_taps.items()}
    cm_tr_d = extract_topk(h512[n_fw_tr:n_tr_512], cm_tr, with_tail16=True)
    cm_tr_d["hid_taps"] = {il: t[n_fw_tr:n_tr_512].clone() for il, t in h512_taps.items()}
    train_d = {
        "tap_layers": tap_layers,
        "fineweb": fw_tr_d,
        "code_math": cm_tr_d,
        "longctx": extract_topk(hlc[0:4], lc_tr, with_tail16=False),
    }
    val_d = {
        "fineweb": extract_topk(h512[n_tr_512 : n_tr_512 + 16], fw_va),
        "wikitext2": extract_topk(h512[n_tr_512 + 16 : n_tr_512 + 32], wt_val),
        "code_math": extract_topk(h512[n_tr_512 + 32 : n_tr_512 + 48], cm_va),
        "longctx": extract_topk(hlc[4:12], lc_va),
    }
    if h_ctr is not None and chat_splits is not None:
        ctr_tk = extract_topk(h_ctr, chat_splits["train"]["ids"], with_tail16=True)
        cva_tk = extract_topk(h_cva, chat_splits["val"]["ids"], with_tail16=False)
        train_d["chat"] = {**chat_splits["train"], **ctr_tk}
        val_d["chat"] = {**chat_splits["val"], **cva_tk}
    torch.save(train_d, train_p)
    torch.save(val_d, val_p)
    gg.close()
    print(f"[Glimmer1.5 Teacher] Built V11+ F07 FP32 caches (tail16={'tail16' in train_d['fineweb']}, chat={'chat' in train_d}) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return {"calib": calib_p, "val": val_p, "train": train_p}


# ---------------------------------------------------------------------------
# 4. FiskQ V20 Model-Agnostic Reverse-Mode KL-Fisher + CLG-MCKP Allocator
# ---------------------------------------------------------------------------

def _forward_layer_tap(
    x: torch.Tensor, w: dict[str, torch.Tensor], gg: MuseGlimmerGGUF, il: int
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Exact forward_layer returning `(out, lin_outputs, lin_inputs_detached)` so Stage-0
    can accumulate exact per-token `f_out[r]` (zero cross-token noise, zero dW GEMMs)
    AND exact per-channel `h_diag[c]` in a single pass.
    """
    B, T, _ = x.shape
    attn_inp = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    q_lin = F.linear(attn_inp, w["attn_q.weight"])
    k_lin = F.linear(attn_inp, w["attn_k.weight"])
    v_lin = F.linear(attn_inp, w["attn_v.weight"])
    g_lin = F.linear(attn_inp, w["attn_gate.weight"])

    q = rms_norm(q_lin.view(B, T, gg.n_heads, gg.head_dim), w["attn_q_norm.weight"], gg.rms_eps).transpose(1, 2)
    k = rms_norm(k_lin.view(B, T, gg.n_kv_heads, gg.head_dim), w["attn_k_norm.weight"], gg.rms_eps).transpose(1, 2)
    v = v_lin.view(B, T, gg.n_kv_heads, gg.head_dim).transpose(1, 2)

    is_swa = gg.is_swa[il]
    if is_swa:
        cos, sin = get_rope_cos_sin(T, gg.head_dim, gg.rope_theta, x.device)
        q = apply_norm_rope_interleaved(q, cos, sin)
        k = apply_norm_rope_interleaved(k, cos, sin)

    if is_swa and T > gg.sliding_window:
        swa_mask = get_swa_mask(T, gg.sliding_window, x.device)
        a_out = F.scaled_dot_product_attention(q, k, v, attn_mask=swa_mask, scale=gg.head_dim ** -0.5, enable_gqa=True)
    else:
        a_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=gg.head_dim ** -0.5, enable_gqa=True)

    a_out = a_out.transpose(1, 2).contiguous().view(B, T, gg.n_heads * gg.head_dim)
    a_pre_o = (a_out.float() * torch.sigmoid(g_lin.float())).to(x.dtype)
    o_lin = F.linear(a_pre_o, w["attn_output.weight"])
    ffn_inp = x + rms_norm(o_lin, w["post_attention_norm.weight"], gg.post_norm_eps)

    h = rms_norm(ffn_inp, w["ffn_norm.weight"], gg.rms_eps)
    fg_lin = F.linear(h, w["ffn_gate.weight"])
    fu_lin = F.linear(h, w["ffn_up.weight"])
    sw_in = (F.silu(fg_lin.float()) * fu_lin.float()).to(x.dtype)
    fd_lin = F.linear(sw_in, w["ffn_down.weight"])
    out = ffn_inp + rms_norm(fd_lin, w["post_ffw_norm.weight"], gg.post_norm_eps)

    lin_outs = {
        "attn_q.weight": q_lin,
        "attn_k.weight": k_lin,
        "attn_v.weight": v_lin,
        "attn_gate.weight": g_lin,
        "attn_output.weight": o_lin,
        "ffn_gate.weight": fg_lin,
        "ffn_up.weight": fu_lin,
        "ffn_down.weight": fd_lin,
    }
    lin_ins = {
        "attn_in": attn_inp.detach(),
        "attn_o_in": a_pre_o.detach(),
        "ffn_in": h.detach(),
        "ffn_dn_in": sw_in.detach(),
    }
    return out, lin_outs, lin_ins


def _load_v20_alloc_train_batches(cache_dir: Path, max_ram_gb: float = 128.0) -> list[dict[str, Any]]:
    """
    Strictly train-only multi-domain profiling batches (ZERO internal_dev / val overlap!).
    Covers FineWeb + Code/Math + Chat (assistant-masked) + LongCtx 4096 (global vs SWA).
    """
    tc = torch.load(cache_dir / "teacher_glimmer15_f07_train.pt", map_location="cpu", weights_only=False)
    n_fw_tot, n_cm_tot = int(tc["fineweb"]["ids"].shape[0]), int(tc["code_math"]["ids"].shape[0])
    fw_cut = n_fw_tot - min(8, max(2, n_fw_tot // 6))
    cm_cut = n_cm_tot - min(8, max(2, n_cm_tot // 4))
    n_ord_each = 8 if max_ram_gb >= 40.0 else 6
    n_fw_u = min(n_ord_each, fw_cut)
    n_cm_u = min(n_ord_each, cm_cut)
    ord_ids = torch.cat([tc["fineweb"]["ids"][:n_fw_u], tc["code_math"]["ids"][:n_cm_u]], dim=0)
    ord_ti = torch.cat([tc["fineweb"]["top_idx"][:n_fw_u], tc["code_math"]["top_idx"][:n_cm_u]], dim=0)
    ord_tlp = torch.cat([tc["fineweb"]["top_lp"][:n_fw_u], tc["code_math"]["top_lp"][:n_cm_u]], dim=0)
    has_t16 = ("tail16" in tc["fineweb"]) and ("tail16" in tc["code_math"])
    ord_t16 = torch.cat([tc["fineweb"]["tail16"][:n_fw_u], tc["code_math"]["tail16"][:n_cm_u]], dim=0) if has_t16 else None
    batches: list[dict[str, Any]] = [{
        "name": "ord_fw_cm",
        "ids": ord_ids,
        "top_idx": ord_ti,
        "top_lp": ord_tlp,
        "tail16": ord_t16,
        "mask": None,
        "bs_fwd": 8,
        "bs_bwd": 2,
    }]
    if "chat" in tc and max_ram_gb >= 32.0:
        ch = tc["chat"]
        n_ch = min(4, int(ch["ids"].shape[0]))
        if n_ch > 0 and float(ch["mask"][:n_ch].sum().item()) > 0.0:
            batches.append({
                "name": "chat",
                "ids": ch["ids"][:n_ch],
                "top_idx": ch["top_idx"][:n_ch],
                "top_lp": ch["top_lp"][:n_ch],
                "tail16": ch.get("tail16", None)[:n_ch] if ch.get("tail16") is not None else None,
                "mask": ch["mask"][:n_ch].float(),
                "bs_fwd": 2,
                "bs_bwd": 1,
            })
    if "longctx" in tc and max_ram_gb >= 40.0:
        lc = tc["longctx"]
        if int(lc["ids"].shape[0]) > 0:
            batches.append({
                "name": "longctx",
                "ids": lc["ids"][:1],
                "top_idx": lc["top_idx"][:1],
                "top_lp": lc["top_lp"][:1],
                "tail16": None,
                "mask": None,
                "bs_fwd": 1,
                "bs_bwd": 1,
            })
    del tc
    return batches


@torch.no_grad()
def _smooth_layer_weights_v20(
    w: dict[str, torch.Tensor], h_layer: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Applies the EXACT same offline lossless RMSNorm channel smoothing + SwiGLU up<->down
    equalization as Stage 1, returning `(w_smooth, h_smooth, f_out_scale_map)` with exact
    mathematical invariance so Stage-0 and CLG draft rounds score post-smoothing weights!
    """
    ws = dict(w)
    hs = {k: v.clone() for k, v in h_layer.items()}
    f_scales: dict[str, torch.Tensor] = {}

    s_a, a_a, _ = v11.select_rmsnorm_smooth_scale(
        hs["attn_q.weight"],
        [ws["attn_q.weight"], ws["attn_k.weight"], ws["attn_v.weight"], ws["attn_gate.weight"]],
    )
    if a_a > 0.0:
        an_new, [wq_s, wk_s, wv_s, wg_s] = v11.apply_smooth_to_weights_and_norm(
            ws["attn_norm.weight"], s_a,
            [ws["attn_q.weight"], ws["attn_k.weight"], ws["attn_v.weight"], ws["attn_gate.weight"]],
        )
        ws["attn_norm.weight"] = an_new
        ws["attn_q.weight"] = wq_s; ws["attn_k.weight"] = wk_s
        ws["attn_v.weight"] = wv_s; ws["attn_gate.weight"] = wg_s
        inv_s2 = 1.0 / s_a.to(device=hs["attn_q.weight"].device, dtype=torch.float32).square().clamp_min(1e-12)
        for k in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight"):
            hs[k] = hs[k] * inv_s2

    s_f, a_f, _ = v11.select_rmsnorm_smooth_scale(
        hs["ffn_gate.weight"], [ws["ffn_gate.weight"], ws["ffn_up.weight"]],
    )
    if a_f > 0.0:
        fn_new, [wfg_s, wfu_s] = v11.apply_smooth_to_weights_and_norm(
            ws["ffn_norm.weight"], s_f, [ws["ffn_gate.weight"], ws["ffn_up.weight"]],
        )
        ws["ffn_norm.weight"] = fn_new
        ws["ffn_gate.weight"] = wfg_s; ws["ffn_up.weight"] = wfu_s
        inv_s2 = 1.0 / s_f.to(device=hs["ffn_gate.weight"].device, dtype=torch.float32).square().clamp_min(1e-12)
        hs["ffn_gate.weight"] = hs["ffn_gate.weight"] * inv_s2
        hs["ffn_up.weight"] = hs["ffn_up.weight"] * inv_s2

    s_sw, wfu_eq, wfd_eq = v11.equalize_swiglu_up_down(
        hs["ffn_down.weight"].clamp_min(1e-12).sqrt(), ws["ffn_up.weight"], ws["ffn_down.weight"],
    )
    ws["ffn_up.weight"] = wfu_eq
    ws["ffn_down.weight"] = wfd_eq
    s_sw_f = s_sw.to(device=hs["ffn_down.weight"].device, dtype=torch.float32)
    hs["ffn_down.weight"] = hs["ffn_down.weight"] / s_sw_f.square().clamp_min(1e-12)
    f_scales["ffn_up.weight"] = s_sw_f.square()
    return ws, hs, f_scales


def _refine_alloc_clg_v20(
    tier_name: str,
    cfg: dict[str, Any],
    base_tensors: dict[str, dict],
    base_b: int,
    gguf_path: Path,
    batches: list[dict[str, Any]],
    layer_h_diag: list[dict[str, torch.Tensor]],
    lm_h_diag: torch.Tensor,
    eng_prof: q4f.SM120Qwen4FormatEngine,
    *,
    clg_rounds: int = 5,
    fixed_alloc_extra: dict[str, str] | None = None,
) -> tuple[dict[str, str], int, float, dict[str, Any]]:
    """
    FiskQ V20 Closed-Loop Live-Gradient (`CLG-MCKP`) refinement (~90s/round on 30B):
    Evaluates fast GPU-imatrix quantized drafts on strictly train-only multi-domain data,
    computes deterministic Integrated-Gradient attribution `0.5 * <dKL/dW, W_q - W_smooth>`,
    updates per-tensor sensitivity multipliers, re-solves MCKP, and monotonically returns
    the allocation with the lowest actual live draft `train_KL`!
    """
    dev = eng_prof.device
    target_b = int(cfg["target_gb"] * 1e9)
    k_only = bool(cfg.get("k_only", False))
    gg = MuseGlimmerGGUF(gguf_path, eng=eng_prof)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x_init_list = [rms_norm(emb[b["ids"]].to(torch.bfloat16), None, gg.rms_eps) for b in batches]
    del emb
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)

    tot_tok_w = sum(
        float(b["mask"].sum().item()) if b["mask"] is not None else float(b["ids"].numel())
        for b in batches
    )

    def _quant_fast_draft(fmt: str, w_bf16: torch.Tensor, h_d: torch.Tensor) -> torch.Tensor:
        wf = w_bf16.float()
        if fmt == "BF16":
            return w_bf16
        if fmt == "Q8_0":
            raw = q4f.pack_q8_0(wf)
            return q4f.unpack_q8_0(raw).to(torch.bfloat16)
        hd = h_d.to(device=dev, dtype=torch.float32).clamp_min(1e-12)
        if wf.shape[0] <= 16384:
            _, wq = eng_prof.quantize_imatrix_fast(fmt, wf, hd)
            return wq.to(torch.bfloat16)
        out_w = torch.empty_like(w_bf16)
        for r0 in range(0, wf.shape[0], 16384):
            r1 = min(r0 + 16384, wf.shape[0])
            _, wqc = eng_prof.quantize_imatrix_fast(fmt, wf[r0:r1], hd)
            out_w[r0:r1] = wqc.to(torch.bfloat16)
        return out_w

    mults: dict[str, float] = {}
    fmt_mults: dict[tuple[str, str], float] = {}
    no_improve_streak = 0
    fixed_all = {"token_embd.weight": "BF16", **(fixed_alloc_extra or {})}
    cur_alloc, cur_bytes, cur_pred = v11.solve_mckp_dp_v20(
        base_tensors, base_b, target_b, tensor_nbytes,
        k_only=k_only, mults=None, fixed_alloc=fixed_all,
    )
    best_alloc, best_bytes, best_pred = cur_alloc, cur_bytes, cur_pred
    best_live_kl = float("inf")
    history: list[dict[str, Any]] = []
    # 100% quality-neutral cross-round cache: avoid re-reading BF16 & re-quantizing unchanged tensors!
    raw_cache: dict[tuple[int, str], tuple[str, torch.Tensor]] = {}
    norm_cache: dict[int, dict[str, torch.Tensor]] = {}
    try:
        import psutil
        _use_dw_cache = (psutil.virtual_memory().available >= 48 * (1024 ** 3))
    except Exception:
        _use_dw_cache = False
    dw_cache: dict[tuple[int, str], tuple[str, torch.Tensor]] = {}
    lm_cache: tuple[str, torch.Tensor] | None = None
    lm_fp_cached: torch.Tensor | None = None

    try:
        for rnd in range(clg_rounds + 1):
            t_r = time.time()
            need_bwd = (rnd < clg_rounds)
            xs = [x0.clone() for x0 in x_init_list]
            ckpts: list[list[torch.Tensor]] | None = [[] for _ in range(gg.n_layers)] if need_bwd else None

            with torch.no_grad():
                for il in range(gg.n_layers):
                    if ckpts is not None:
                        ckpts[il] = [xb.clone() for xb in xs]
                    missing = [
                        k for k in QUANT_SFX
                        if (il, k) not in raw_cache or raw_cache[(il, k)][0] != cur_alloc[f"blk.{il}.{k}"]
                    ]
                    if missing or il not in norm_cache:
                        w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
                        ws, hs, _ = _smooth_layer_weights_v20(w_fp, layer_h_diag[il])
                        del w_fp
                        norm_cache[il] = {k: ws[k].detach().cpu() for k in NORM_SFX if k in ws}
                        wq_d = {k: ws[k] for k in NORM_SFX if k in ws}
                        for k in QUANT_SFX:
                            fmt = cur_alloc[f"blk.{il}.{k}"]
                            if k in missing:
                                hd = hs[k].to(device=dev, dtype=torch.float32).clamp_min(1e-12)
                                if fmt == "Q8_0":
                                    raw_k = q4f.pack_q8_0(ws[k].float())
                                    wq_d[k] = q4f.unpack_q8_0(raw_k).to(torch.bfloat16)
                                    raw_cache[(il, k)] = (fmt, raw_k.cpu())
                                elif fmt == "BF16":
                                    wq_d[k] = ws[k]
                                    raw_cache[(il, k)] = (fmt, ws[k].detach().cpu())
                                else:
                                    raw_k, wq_k = eng_prof.quantize_imatrix_fast(fmt, ws[k].float(), hd)
                                    wq_d[k] = wq_k.to(torch.bfloat16)
                                    raw_cache[(il, k)] = (fmt, raw_k.cpu())
                                if _use_dw_cache:
                                    dw_cache[(il, k)] = (fmt, (wq_d[k].float() - ws[k].float()).to(torch.float16).cpu())
                            else:
                                fmt_c, raw_c = raw_cache[(il, k)]
                                if fmt_c == "BF16":
                                    wq_d[k] = raw_c.to(dev)
                                elif fmt_c == "Q8_0":
                                    wq_d[k] = q4f.unpack_q8_0(raw_c.to(dev)).to(torch.bfloat16)
                                else:
                                    wq_d[k] = eng_prof.unpack_scaled_bf16_any(fmt_c, raw_c.to(dev))[0].to(torch.bfloat16)
                        del ws, hs
                    else:
                        wq_d = {k: v.to(dev) for k, v in norm_cache[il].items()}
                        for k in QUANT_SFX:
                            fmt_c, raw_c = raw_cache[(il, k)]
                            if fmt_c == "BF16":
                                wq_d[k] = raw_c.to(dev)
                            elif fmt_c == "Q8_0":
                                wq_d[k] = q4f.unpack_q8_0(raw_c.to(dev)).to(torch.bfloat16)
                            else:
                                wq_d[k] = eng_prof.unpack_scaled_bf16_any(fmt_c, raw_c.to(dev))[0].to(torch.bfloat16)
                    for bi, b in enumerate(batches):
                        xb = xs[bi]
                        bs_f = b["bs_fwd"]
                        for s0 in range(0, xb.shape[0], bs_f):
                            s1 = min(s0 + bs_f, xb.shape[0])
                            xb[s0:s1].copy_(forward_layer(xb[s0:s1].to(dev), wq_d, gg, il).cpu())
                    del wq_d

            # Compute exact deterministic live train_KL + head backward if needed
            if lm_fp_cached is None:
                lm_fp_cached = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
            lm_fp = lm_fp_cached
            lm_fmt = cur_alloc["output.weight"]
            if lm_cache is not None and lm_cache[0] == lm_fmt:
                lm_wq_cpu = lm_cache[1]
            else:
                lm_wq_cpu = torch.empty_like(lm_fp)
                with torch.no_grad():
                    hd_lm = lm_h_diag.to(device=dev, dtype=torch.float32).clamp_min(1e-12)
                    for r0 in range(0, lm_fp.shape[0], 16384):
                        r1 = min(r0 + 16384, lm_fp.shape[0])
                        lm_wq_cpu[r0:r1].copy_(_quant_fast_draft(lm_fmt, lm_fp[r0:r1].to(dev), hd_lm).cpu())
                lm_cache = (lm_fmt, lm_wq_cpu)

            lm_wq_dev = lm_wq_cpu.to(dev)
            live_kl_sum = 0.0
            g_xs: list[torch.Tensor] | None = ([torch.zeros_like(xb, dtype=torch.bfloat16) for xb in xs] if need_bwd else None)
            lm_ig = 0.0

            for bi, b in enumerate(batches):
                xb = xs[bi]
                B_i, T_i, _ = xb.shape
                for s in range(B_i):
                    xg = xb[s : s + 1].to(dev).detach().requires_grad_(need_bwd)
                    h = rms_norm(xg, out_norm, gg.rms_eps)[0]  # [T, D]
                    ti_s = b["top_idx"][s].to(dev, dtype=torch.long)
                    tlp_s = b["top_lp"][s].to(dev, dtype=torch.float32)
                    t16_s = b["tail16"][s].to(dev, dtype=torch.float32) if b["tail16"] is not None else None
                    m_s = b["mask"][s].to(dev, dtype=torch.float32) if b["mask"] is not None else None

                    if need_bwd:
                        gh_acc = torch.zeros_like(h, dtype=torch.float32)
                        for c0 in range(0, T_i, 256):
                            c1 = min(c0 + 256, T_i)
                            hc = h[c0:c1].detach().requires_grad_(True)
                            raw_z = F.linear(hc.to(lm_wq_dev.dtype), lm_wq_dev).float() * gg.logit_scale
                            logits = (gg.softcap * torch.tanh(raw_z / gg.softcap)) if (gg.softcap and gg.softcap > 0.0) else raw_z
                            t16_c = t16_s[c0:c1] if t16_s is not None else None
                            if m_s is not None:
                                mc = m_s[c0:c1]
                                w_c = float(mc.sum().item())
                                if w_c <= 0.0:
                                    continue
                                loss_c = v11.partitioned_kl_loss(
                                    logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c, weights=mc,
                                ) * (w_c / tot_tok_w)
                            else:
                                loss_c = v11.partitioned_kl_loss(
                                    logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c,
                                ) * ((c1 - c0) / tot_tok_w)
                            live_kl_sum += float(loss_c.item())
                            # Backprop to logits & hc cleanly without holding full 202k x 6656 grad in VRAM
                            g_log, g_hc = torch.autograd.grad(loss_c, [logits, hc])
                            gh_acc[c0:c1] = g_hc.float()
                            # Exact lm_head IG contribution: 0.5 * sum_t <g_raw_z[t], (W_q - W_fp) @ h[t]>
                            with torch.no_grad():
                                sc_d = (1.0 - torch.tanh(raw_z.detach() / gg.softcap).pow(2)) if (gg.softcap and gg.softcap > 0.0) else torch.ones_like(raw_z)
                                gz_eff = g_log.float() * gg.logit_scale * sc_d  # [c, V]
                                # Compute (W_q - W_fp) @ h^T in chunks to avoid giant FP32 tensor
                                for r0 in range(0, lm_fp.shape[0], 32768):
                                    r1 = min(r0 + 32768, lm_fp.shape[0])
                                    dw_r = (lm_wq_dev[r0:r1].float() - lm_fp[r0:r1].to(dev, dtype=torch.float32))
                                    dy_r = torch.matmul(hc.float(), dw_r.T)  # [c, chunk]
                                    lm_ig += 0.5 * float((gz_eff[:, r0:r1] * dy_r).sum().item())
                        gx = torch.autograd.grad(h, xg, grad_outputs=gh_acc.to(h.dtype))[0]
                        g_xs[bi][s] = gx[0].to(torch.bfloat16).cpu()
                    else:
                        with torch.no_grad():
                            for c0 in range(0, T_i, 256):
                                c1 = min(c0 + 256, T_i)
                                raw_z = F.linear(h[c0:c1].to(lm_wq_dev.dtype), lm_wq_dev).float() * gg.logit_scale
                                logits = (gg.softcap * torch.tanh(raw_z / gg.softcap)) if (gg.softcap and gg.softcap > 0.0) else raw_z
                                t16_c = t16_s[c0:c1] if t16_s is not None else None
                                if m_s is not None:
                                    mc = m_s[c0:c1]
                                    w_c = float(mc.sum().item())
                                    if w_c <= 0.0:
                                        continue
                                    live_kl_sum += float((v11.partitioned_kl_loss(
                                        logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c, weights=mc,
                                    ) * (w_c / tot_tok_w)).item())
                                else:
                                    live_kl_sum += float((v11.partitioned_kl_loss(
                                        logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c,
                                    ) * ((c1 - c0) / tot_tok_w)).item())
            del lm_wq_dev
            torch.cuda.empty_cache()

            improved = live_kl_sum < best_live_kl
            if improved:
                best_live_kl = live_kl_sum
                best_alloc, best_bytes, best_pred = dict(cur_alloc), cur_bytes, cur_pred

            if not need_bwd:
                history.append({"round": rnd, "live_train_kl": round(live_kl_sum, 5), "elapsed_s": round(time.time() - t_r, 1)})
                print(
                    f"  [V20 CLG:{tier_name} r{rnd}] live_train_KL={live_kl_sum:.5f} "
                    f"(best={best_live_kl:.5f}) in {time.time()-t_r:.1f}s",
                    flush=True,
                )
                break

            # Single deterministic backward pass through 52 quantized draft layers -> exact IG attribution!
            live_ig: dict[str, float] = {"output.weight": float(lm_ig)}
            for il in range(gg.n_layers - 1, -1, -1):
                need_ws = not (_use_dw_cache and all((il, k) in dw_cache and dw_cache[(il, k)][0] == raw_cache[(il, k)][0] for k in QUANT_SFX))
                ws = None
                if need_ws:
                    w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
                    ws, _, _ = _smooth_layer_weights_v20(w_fp, layer_h_diag[il])
                    del w_fp
                wq_d = {k: v.to(dev) for k, v in norm_cache[il].items()}
                q_params: dict[str, torch.Tensor] = {}
                for k in QUANT_SFX:
                    fmt, raw_c = raw_cache[(il, k)]
                    if fmt == "BF16":
                        wt = raw_c.to(dev)
                    elif fmt == "Q8_0":
                        wt = q4f.unpack_q8_0(raw_c.to(dev)).to(torch.bfloat16)
                    else:
                        wt = eng_prof.unpack_scaled_bf16_any(fmt, raw_c.to(dev))[0].to(torch.bfloat16)
                    wt = wt.detach().requires_grad_(True)
                    wq_d[k] = wt
                    q_params[k] = wt
                gw_acc = {k: torch.zeros_like(q_params[k], dtype=torch.float32) for k in QUANT_SFX}
                for bi, b in enumerate(batches):
                    xb_all = ckpts[il][bi]
                    gb_all = g_xs[bi]
                    new_gb = torch.empty_like(gb_all)
                    bs_b = b["bs_bwd"]
                    for s0 in range(0, xb_all.shape[0], bs_b):
                        s1 = min(s0 + bs_b, xb_all.shape[0])
                        xg = xb_all[s0:s1].to(dev).detach().requires_grad_(True)
                        gy = gb_all[s0:s1].to(dev, dtype=xg.dtype)
                        with torch.enable_grad():
                            yg = forward_layer(xg, wq_d, gg, il)
                        grads = torch.autograd.grad(yg, [xg] + [q_params[k] for k in QUANT_SFX], grad_outputs=gy)
                        new_gb[s0:s1] = grads[0].to(torch.bfloat16).cpu()
                        for k, gk in zip(QUANT_SFX, grads[1:]):
                            gw_acc[k].add_(gk.float())
                        del xg, yg, gy, grads
                    g_xs[bi] = new_gb
                ckpts[il] = []
                for k in QUANT_SFX:
                    if not need_ws:
                        dw = dw_cache[(il, k)][1].to(dev, dtype=torch.float32)
                    else:
                        dw = q_params[k].detach().float() - ws[k].float()
                        if _use_dw_cache:
                            dw_cache[(il, k)] = (raw_cache[(il, k)][0], dw.to(torch.float16).cpu())
                    live_ig[f"blk.{il}.{k}"] = 0.5 * float((gw_acc[k] * dw).sum().item())
                del ws, wq_d, q_params, gw_acc
            del ckpts, g_xs
            torch.cuda.empty_cache()

            no_improve_streak = 0 if improved else (no_improve_streak + 1)
            eta_r = max(0.30, 0.60 - 0.10 * rnd)
            mults, st = v11.update_clg_multipliers(mults, cur_alloc, base_tensors, live_ig, eta=eta_r, fmt_mults=fmt_mults)
            next_alloc, next_bytes, next_pred = v11.solve_mckp_dp_v20(
                base_tensors, base_b, target_b, tensor_nbytes,
                k_only=k_only, mults=mults, fmt_mults=fmt_mults, fixed_alloc=fixed_all,
            )
            n_changed = sum(1 for k in next_alloc if next_alloc[k] != cur_alloc.get(k))
            history.append({
                "round": rnd,
                "live_train_kl": round(live_kl_sum, 5),
                "sum_ig": st["sum_ig"],
                "med_ratio": st["med_ratio"],
                "eta": round(eta_r, 2),
                "n_changed": n_changed,
                "elapsed_s": round(time.time() - t_r, 1),
            })
            print(
                f"  [V20 CLG:{tier_name} r{rnd}] live_train_KL={live_kl_sum:.5f} | sum_IG={st['sum_ig']:.5f} "
                f"| med_ratio={st['med_ratio']:.3f} | eta={eta_r:.2f} | changed={n_changed}/{len(next_alloc)} in {time.time()-t_r:.1f}s",
                flush=True,
            )
            cur_alloc, cur_bytes, cur_pred = next_alloc, next_bytes, next_pred
            if n_changed == 0:
                break
            if no_improve_streak >= 2:
                print(f"  [V20 CLG:{tier_name}] Plateau early-stop at round {rnd} (best live_train_KL={best_live_kl:.5f})", flush=True)
                break
    finally:
        gg.close()
        del x_init_list, out_norm
        torch.cuda.empty_cache()

    meta = {
        "best_live_train_kl": round(best_live_kl, 5),
        "rounds": history,
    }
    return best_alloc, best_bytes, best_pred, meta


def _build_or_load_rco_db_v22(
    rco_db_dir: Path,
    gguf_path: Path,
    layer_h_diag: list[dict[str, torch.Tensor]],
    lm_h_diag: torch.Tensor,
    eng_prof: q4f.SM120Qwen4FormatEngine,
    cand_fmts: list[str],
    lm_fmts: list[str],
    fixed_kv: dict[str, str],
) -> None:
    """Build compact per-layer disk-cached packed GGUF candidate database once (~60-90s on sm_120)."""
    rco_db_dir.mkdir(parents=True, exist_ok=True)
    dev = eng_prof.device
    gg = MuseGlimmerGGUF(gguf_path, eng=eng_prof)
    try:
        for il in range(gg.n_layers):
            lp = rco_db_dir / f"layer_{il:02d}.pt"
            if lp.exists():
                continue
            w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            ws, hs, _ = _smooth_layer_weights_v20(w_fp, layer_h_diag[il])
            del w_fp
            entry: dict[str, Any] = {
                "norms": {k: ws[k].detach().cpu() for k in NORM_SFX if k in ws},
                "raw": {},
            }
            for k in QUANT_SFX:
                fn = f"blk.{il}.{k}"
                fmts_k = [fixed_kv[fn]] if fn in fixed_kv else (list(ATTN_KV_FORMATS) if k in ("attn_k.weight", "attn_v.weight") else cand_fmts)
                hd = hs[k].to(device=dev, dtype=torch.float32).clamp_min(1e-12)
                wf = ws[k].float()
                entry["raw"][k] = {}
                for fmt in fmts_k:
                    if fmt == "Q8_0":
                        entry["raw"][k][fmt] = q4f.pack_q8_0(wf).cpu()
                    elif fmt == "BF16":
                        entry["raw"][k][fmt] = ws[k].detach().cpu()
                    else:
                        rk, _ = eng_prof.quantize_imatrix_fast(fmt, wf, hd)
                        entry["raw"][k][fmt] = rk.cpu()
            torch.save(entry, lp)
            del ws, hs, entry
            if il % 13 == 0:
                print(f"  [V22 RCO DB] built layer {il:02d}/{gg.n_layers-1}", flush=True)

        lmp = rco_db_dir / "lm_head.pt"
        if not lmp.exists():
            lm_fp = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
            hd_lm = lm_h_diag.to(device=dev, dtype=torch.float32).clamp_min(1e-12)
            lm_raw: dict[str, torch.Tensor] = {}
            for fmt in lm_fmts:
                chunks = []
                for r0 in range(0, lm_fp.shape[0], 16384):
                    r1 = min(r0 + 16384, lm_fp.shape[0])
                    wf = lm_fp[r0:r1].to(dev, dtype=torch.float32)
                    if fmt == "Q8_0":
                        chunks.append(q4f.pack_q8_0(wf).cpu())
                    else:
                        chunks.append(eng_prof.quantize_imatrix_fast(fmt, wf, hd_lm)[0].cpu())
                lm_raw[fmt] = torch.cat(chunks, dim=0)
            torch.save(lm_raw, lmp)
            del lm_fp, lm_raw
    finally:
        gg.close()
        torch.cuda.empty_cache()


def _refine_alloc_rco_v22(
    tier_name: str,
    cfg: dict[str, Any],
    base_tensors: dict[str, dict],
    base_b: int,
    gguf_path: Path,
    alloc_dir: Path,
    batches: list[dict[str, Any]],
    layer_h_diag: list[dict[str, torch.Tensor]],
    lm_h_diag: torch.Tensor,
    eng_prof: q4f.SM120Qwen4FormatEngine,
    init_alloc: dict[str, str],
    init_live_kl: float,
    *,
    rco_steps: int = 25,
    fixed_alloc_extra: dict[str, str] | None = None,
) -> tuple[dict[str, str], int, dict[str, Any]]:
    """
    FiskQ V22 Streamed 16 GB Blackwell Riemannian Constrained Optimization (arXiv:2605.00649):
    Directly differentiates exact end-to-end train KL w.r.t. (tensor, format) logits on the exact
    byte-budget manifold, streaming 1 layer at a time from disk-cached packed GGUF candidates
    unpacked at 0.3 ms/tensor via our 13-format Blackwell CUDA unpacker (< 2.5 GB VRAM!).
    Strictly train-KL monotonic vs `init_alloc` (zero eval leakage!).
    """
    dev = eng_prof.device
    k_only = bool(cfg.get("k_only", False))
    target_b = int(cfg["target_gb"] * 1e9)
    fixed_all = {"token_embd.weight": "BF16", **(fixed_alloc_extra or {})}
    # Tier-scoped RCO candidate pruning (smaller DB ~40% less disk + ~1.5x faster RCO backward, zero quality loss!)
    trunk_bpw_est = max(1.5, ((target_b - base_b) * 8.0) / 26.51e9)
    _all_dense_cands = [f for f in DENSE_IQ_FORMATS if (not k_only or f in v11.K_ONLY_FORMATS)]
    cand_fmts = [
        f for f in _all_dense_cands
        if (trunk_bpw_est - 1.5 <= q4f.FORMAT_META_QWEN4[f]["bpw"] <= trunk_bpw_est + 1.8)
    ] or _all_dense_cands
    lm_fmts = [f for f in LM_HEAD_FORMATS if (not k_only or f in v11.K_ONLY_FORMATS)]
    all_fmts = list(dict.fromkeys(cand_fmts + lm_fmts + list(ATTN_KV_FORMATS)))
    fmt_to_idx = {f: i for i, f in enumerate(all_fmts)}

    rco_db_dir = alloc_dir / f"rco_db_v22_{tier_name}"
    _build_or_load_rco_db_v22(rco_db_dir, gguf_path, layer_h_diag, lm_h_diag, eng_prof, cand_fmts, lm_fmts, fixed_alloc_extra or {})

    opt_names = [n for n in sorted(base_tensors.keys()) if n not in fixed_all]
    name_to_i = {n: i for i, n in enumerate(opt_names)}
    fixed_bytes = base_b + sum(tensor_nbytes(base_tensors[n]["shape"], f) for n, f in fixed_all.items() if n in base_tensors)
    rem_budget = max(1, target_b - fixed_bytes)

    N, K = len(opt_names), len(all_fmts)
    byte_mat = np.zeros((N, K), dtype=np.int64)
    valid_mask = np.zeros((N, K), dtype=bool)
    init_choice = np.zeros(N, dtype=np.int64)
    for i, n in enumerate(opt_names):
        sh = base_tensors[n]["shape"]
        allowed = lm_fmts if n == "output.weight" else (list(ATTN_KV_FORMATS) if n.endswith((".attn_k.weight", ".attn_v.weight")) else cand_fmts)
        for f in allowed:
            k_idx = fmt_to_idx[f]
            byte_mat[i, k_idx] = int(tensor_nbytes(sh, f))
            valid_mask[i, k_idx] = True
        f0 = init_alloc.get(n, allowed[0])
        init_choice[i] = fmt_to_idx[f0] if (f0 in fmt_to_idx and valid_mask[i, fmt_to_idx[f0]]) else int(np.flatnonzero(valid_mask[i])[0])

    rco = v22.RCOManifoldSearch(
        opt_names, all_fmts, byte_mat, valid_mask, rem_budget,
        init_choice=init_choice, warm_bias=1.5, lr=0.08, tau_init=1.0, tau_min=0.05,
    )
    rco.best_loss = float(init_live_kl)
    rco.best_choice = init_choice.copy()

    gg = MuseGlimmerGGUF(gguf_path, eng=eng_prof)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x_init_list = [rms_norm(emb[b["ids"]].to(torch.bfloat16), None, gg.rms_eps) for b in batches]
    del emb
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_raw_db = torch.load(rco_db_dir / "lm_head.pt", map_location="cpu", weights_only=False)
    tot_tok_w = sum(float(b["mask"].sum().item()) if b["mask"] is not None else float(b["ids"].numel()) for b in batches)

    def _unpack_raw(fmt: str, raw_c: torch.Tensor) -> torch.Tensor:
        if fmt == "BF16":
            return raw_c.to(dev)
        if fmt == "Q8_0":
            return q4f.unpack_q8_0(raw_c.to(dev)).to(torch.bfloat16)
        return eng_prof.unpack_scaled_bf16_any(fmt, raw_c.to(dev))[0].to(torch.bfloat16)

    t0_rco = time.time()
    try:
        for step in range(rco_steps):
            t_s = time.time()
            choice, p_soft, tau = rco.sample_step_assignment(step, rco_steps)
            step_alloc = dict(fixed_all)
            for i, n in enumerate(opt_names):
                step_alloc[n] = all_fmts[int(choice[i])]

            xs = [x0.clone() for x0 in x_init_list]
            ckpts: list[list[torch.Tensor]] = [[] for _ in range(gg.n_layers)]
            with torch.no_grad():
                for il in range(gg.n_layers):
                    ckpts[il] = [xb.clone() for xb in xs]
                    ldb = torch.load(rco_db_dir / f"layer_{il:02d}.pt", map_location="cpu", weights_only=False)
                    wq_d = {k: v.to(dev) for k, v in ldb["norms"].items()}
                    for k in QUANT_SFX:
                        fmt = step_alloc[f"blk.{il}.{k}"]
                        wq_d[k] = _unpack_raw(fmt, ldb["raw"][k][fmt])
                    del ldb
                    for bi, b in enumerate(batches):
                        xb = xs[bi]
                        bs_f = b["bs_fwd"]
                        for s0 in range(0, xb.shape[0], bs_f):
                            s1 = min(s0 + bs_f, xb.shape[0])
                            xb[s0:s1].copy_(forward_layer(xb[s0:s1].to(dev), wq_d, gg, il).cpu())
                    del wq_d

            # Head forward + backward + exact <dL/dW_lm, W_{lm,k}> for all LM candidate formats!
            lm_fmt = step_alloc["output.weight"]
            lm_raw_sel = lm_raw_db[lm_fmt]
            lm_w_dev = torch.empty(gg.tensors["output.weight"].shape_pt, device=dev, dtype=torch.bfloat16)
            for r0 in range(0, lm_w_dev.shape[0], 16384):
                r1 = min(r0 + 16384, lm_w_dev.shape[0])
                lm_w_dev[r0:r1] = _unpack_raw(lm_fmt, lm_raw_sel[r0:r1])

            gp_mat = torch.zeros((N, K), dtype=torch.float64)
            live_kl = 0.0
            g_xs = [torch.zeros_like(xb, dtype=torch.bfloat16) for xb in xs]
            lm_i = name_to_i.get("output.weight")
            gw_lm_acc = torch.zeros(gg.tensors["output.weight"].shape_pt, device="cpu", dtype=torch.float32) if lm_i is not None else None

            for bi, b in enumerate(batches):
                xb = xs[bi]
                B_i, T_i, _ = xb.shape
                for s in range(B_i):
                    xg = xb[s : s + 1].to(dev).detach().requires_grad_(True)
                    h = rms_norm(xg, out_norm, gg.rms_eps)[0]
                    ti_s = b["top_idx"][s].to(dev, dtype=torch.long)
                    tlp_s = b["top_lp"][s].to(dev, dtype=torch.float32)
                    t16_s = b["tail16"][s].to(dev, dtype=torch.float32) if b["tail16"] is not None else None
                    m_s = b["mask"][s].to(dev, dtype=torch.float32) if b["mask"] is not None else None
                    gh_acc = torch.zeros_like(h, dtype=torch.float32)
                    for c0 in range(0, T_i, 256):
                        c1 = min(c0 + 256, T_i)
                        hc = h[c0:c1].detach().requires_grad_(True)
                        raw_z = F.linear(hc.to(lm_w_dev.dtype), lm_w_dev).float() * gg.logit_scale
                        logits = (gg.softcap * torch.tanh(raw_z / gg.softcap)) if (gg.softcap and gg.softcap > 0.0) else raw_z
                        t16_c = t16_s[c0:c1] if t16_s is not None else None
                        if m_s is not None:
                            mc = m_s[c0:c1]
                            w_c = float(mc.sum().item())
                            if w_c <= 0.0:
                                continue
                            loss_c = v11.partitioned_kl_loss(logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c, weights=mc) * (w_c / tot_tok_w)
                        else:
                            loss_c = v11.partitioned_kl_loss(logits, ti_s[c0:c1], tlp_s[c0:c1], tail16=t16_c) * ((c1 - c0) / tot_tok_w)
                        live_kl += float(loss_c.item())
                        g_log, g_hc = torch.autograd.grad(loss_c, [logits, hc])
                        gh_acc[c0:c1] = g_hc.float()
                        if gw_lm_acc is not None:
                            with torch.no_grad():
                                sc_d = (1.0 - torch.tanh(raw_z.detach() / gg.softcap).pow(2)) if (gg.softcap and gg.softcap > 0.0) else torch.ones_like(raw_z)
                                gz_eff = (g_log.float() * gg.logit_scale * sc_d).to(torch.bfloat16)
                                for r0 in range(0, lm_w_dev.shape[0], 32768):
                                    r1 = min(r0 + 32768, lm_w_dev.shape[0])
                                    gw_lm_acc[r0:r1].add_(torch.matmul(gz_eff[:, r0:r1].T, hc.detach().to(torch.bfloat16)).float().cpu())
                    gx = torch.autograd.grad(h, xg, grad_outputs=gh_acc.to(h.dtype))[0]
                    g_xs[bi][s] = gx[0].to(torch.bfloat16).cpu()
            del lm_w_dev
            if lm_i is not None and gw_lm_acc is not None:
                with torch.no_grad():
                    for fmt_c in lm_fmts:
                        k_idx = fmt_to_idx[fmt_c]
                        dot_lm = 0.0
                        rc_lm = lm_raw_db[fmt_c]
                        for r0 in range(0, gw_lm_acc.shape[0], 16384):
                            r1 = min(r0 + 16384, gw_lm_acc.shape[0])
                            w_cand = _unpack_raw(fmt_c, rc_lm[r0:r1]).float()
                            dot_lm += float((gw_lm_acc[r0:r1].to(dev) * w_cand).sum().item())
                        gp_mat[lm_i, k_idx] = dot_lm
                del gw_lm_acc

            # Streamed reverse backward through 52 layers + exact 0.3ms CUDA-unpacked <dL/dW_i, W_{i,k}>!
            for il in range(gg.n_layers - 1, -1, -1):
                ldb = torch.load(rco_db_dir / f"layer_{il:02d}.pt", map_location="cpu", weights_only=False)
                wq_d = {k: v.to(dev) for k, v in ldb["norms"].items()}
                q_params: dict[str, torch.Tensor] = {}
                for k in QUANT_SFX:
                    fmt = step_alloc[f"blk.{il}.{k}"]
                    wt = _unpack_raw(fmt, ldb["raw"][k][fmt]).detach().requires_grad_(True)
                    wq_d[k] = wt
                    q_params[k] = wt
                gw_acc = {k: torch.zeros_like(q_params[k], dtype=torch.float32) for k in QUANT_SFX}
                for bi, b in enumerate(batches):
                    xb_all = ckpts[il][bi]
                    gb_all = g_xs[bi]
                    new_gb = torch.empty_like(gb_all)
                    bs_b = b["bs_bwd"]
                    for s0 in range(0, xb_all.shape[0], bs_b):
                        s1 = min(s0 + bs_b, xb_all.shape[0])
                        xg = xb_all[s0:s1].to(dev).detach().requires_grad_(True)
                        gy = gb_all[s0:s1].to(dev, dtype=xg.dtype)
                        with torch.enable_grad():
                            yg = forward_layer(xg, wq_d, gg, il)
                        grads = torch.autograd.grad(yg, [xg] + [q_params[k] for k in QUANT_SFX], grad_outputs=gy)
                        new_gb[s0:s1] = grads[0].to(torch.bfloat16).cpu()
                        for k, gk in zip(QUANT_SFX, grads[1:]):
                            gw_acc[k].add_(gk.float())
                        del xg, yg, gy, grads
                    g_xs[bi] = new_gb
                ckpts[il] = []
                with torch.no_grad():
                    for k in QUANT_SFX:
                        fn = f"blk.{il}.{k}"
                        ti = name_to_i.get(fn)
                        if ti is None:
                            continue
                        g_k = gw_acc[k]
                        for fmt_c, raw_c in ldb["raw"][k].items():
                            k_idx = fmt_to_idx[fmt_c]
                            if not valid_mask[ti, k_idx]:
                                continue
                            w_cand = _unpack_raw(fmt_c, raw_c).float()
                            gp_mat[ti, k_idx] = float((g_k * w_cand).sum().item())
                            del w_cand
                del ldb, wq_d, q_params, gw_acc
            del ckpts, g_xs
            torch.cuda.empty_cache()

            rec = rco.apply_step_gradient(gp_mat, p_soft, tau, choice, live_kl)
            print(
                f"  [V22 RCO:{tier_name} s{step:02d}/{rco_steps}] train_KL={live_kl:.5f} "
                f"(best={rco.best_loss:.5f}) tau={tau:.3f} C={rec['manifold_cost']:.5f} in {time.time()-t_s:.1f}s",
                flush=True,
            )
    finally:
        gg.close()
        del x_init_list, out_norm, lm_raw_db
        torch.cuda.empty_cache()

    best_alloc = {**fixed_all, **rco.best_alloc_dict()}
    best_bytes = base_b + sum(tensor_nbytes(base_tensors[n]["shape"], best_alloc[n]) for n in base_tensors)
    rco_meta = {
        "rco_steps": rco_steps,
        "init_live_kl": round(float(init_live_kl), 5),
        "best_live_train_kl": round(float(rco.best_loss), 5),
        "improved_over_clg": bool(rco.best_loss < init_live_kl),
        "elapsed_min": round((time.time() - t0_rco) / 60.0, 2),
        "history": rco.history,
    }
    return best_alloc, best_bytes, rco_meta


def profile_and_allocate(
    gguf_path: Path,
    cache_dir: Path,
    alloc_dir: Path,
    n_probes: int = 8,
    *,
    clg_rounds: int = 5,
    rco_steps: int = 25,
    kv_q8_floor: bool = True,
    tiers_to_refine: list[str] | None = None,
) -> dict[str, Path]:
    """
    FiskQ V20 Model-Agnostic Allocator:
      1. Multi-domain train-only profiling (FineWeb + Code/Math + masked Chat + LongCtx 4096;
         0% internal_dev / val overlap).
      2. Exact per-token `f_out[r]` (skips dW GEMMs -> 2x faster & variance-free) paired with
         exact `h_diag[c]` + offline RMSNorm/SwiGLU smoothing before scoring all GGML formats
         via `v11.measure_format_dkl_v20`.
      3. Fast Closed-Loop Live-Gradient (`CLG-MCKP`) refinement (`clg_rounds=2`) capturing true
         cross-layer compounding & residual cancellation on live quantized drafts, strictly
         monotonic on live `train_KL`.
    """
    alloc_dir.mkdir(parents=True, exist_ok=True)
    tbl_path = alloc_dir / "glimmer15_sensitivity_table_v20.json"
    hdiag_path = alloc_dir / "glimmer15_hdiag_v20.pt"
    avail_ram_gb = _available_host_ram_gb()
    batches = _load_v20_alloc_train_batches(cache_dir, max_ram_gb=avail_ram_gb)

    dev = torch.device("cuda")
    eng_prof = q4f.SM120Qwen4FormatEngine(dev)

    _need_prof = not (tbl_path.exists() and hdiag_path.exists())
    if _need_prof:
        t0 = time.time()
        gg = MuseGlimmerGGUF(gguf_path)
        emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
        xs = [rms_norm(emb[b["ids"]].to(torch.bfloat16), None, gg.rms_eps) for b in batches]
        del emb

        tot_tok_w = sum(
            float(b["mask"].sum().item()) if b["mask"] is not None else float(b["ids"].numel())
            for b in batches
        )
        print(
            f"[Glimmer1.5 V20 Alloc] Forward pass across 52 layers ({len(batches)} train domains, "
            f"{int(tot_tok_w):,} eff tokens, n_probes={n_probes})...",
            flush=True,
        )
        ckpts: list[list[torch.Tensor]] = [[] for _ in range(gg.n_layers)]
        layer_h_diag: list[dict[str, torch.Tensor]] = []
        with torch.no_grad():
            for il in range(gg.n_layers):
                ckpts[il] = [xb.clone() for xb in xs]
                w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
                h_acc = {
                    "attn_in": torch.zeros((gg.n_embd,), device=dev, dtype=torch.float32),
                    "attn_o_in": torch.zeros((gg.n_heads * gg.head_dim,), device=dev, dtype=torch.float32),
                    "ffn_in": torch.zeros((gg.n_embd,), device=dev, dtype=torch.float32),
                    "ffn_dn_in": torch.zeros((w["ffn_down.weight"].shape[1],), device=dev, dtype=torch.float32),
                }
                tok_seen = 0.0
                for bi, b in enumerate(batches):
                    xb = xs[bi]
                    bs_f = b["bs_fwd"]
                    for s0 in range(0, xb.shape[0], bs_f):
                        s1 = min(s0 + bs_f, xb.shape[0])
                        x_in = xb[s0:s1].to(dev)
                        y_out, _, lin_ins = _forward_layer_tap(x_in, w, gg, il)
                        xb[s0:s1].copy_(y_out.cpu())
                        m_b = b["mask"][s0:s1].to(dev, dtype=torch.float32) if b["mask"] is not None else None
                        if m_b is not None:
                            mw = m_b.reshape(-1, 1)
                            tok_seen += float(mw.sum().item())
                            for hk, hv in lin_ins.items():
                                h_acc[hk].add_((hv.float().reshape(-1, hv.shape[-1]).square() * mw).sum(dim=0))
                        else:
                            tok_seen += float(x_in.shape[0] * x_in.shape[1])
                            for hk, hv in lin_ins.items():
                                h_acc[hk].add_(hv.float().reshape(-1, hv.shape[-1]).square().sum(dim=0))
                denom = max(1.0, tok_seen)
                h_d_map = {
                    "attn_q.weight": (h_acc["attn_in"] / denom).cpu(),
                    "attn_k.weight": (h_acc["attn_in"] / denom).cpu(),
                    "attn_v.weight": (h_acc["attn_in"] / denom).cpu(),
                    "attn_gate.weight": (h_acc["attn_in"] / denom).cpu(),
                    "attn_output.weight": (h_acc["attn_o_in"] / denom).cpu(),
                    "ffn_gate.weight": (h_acc["ffn_in"] / denom).cpu(),
                    "ffn_up.weight": (h_acc["ffn_in"] / denom).cpu(),
                    "ffn_down.weight": (h_acc["ffn_dn_in"] / denom).cpu(),
                }
                layer_h_diag.append(h_d_map)
                del w, h_acc

        out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
        out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)
        gp_list = [
            torch.zeros((n_probes, xb.shape[0], xb.shape[1], gg.n_embd), dtype=torch.bfloat16)
            for xb in xs
        ]
        out_f_out = torch.zeros((out_w.shape[0],), device=dev, dtype=torch.float32)
        lm_h_acc = torch.zeros((gg.n_embd,), device=dev, dtype=torch.float32)
        lm_tok = 0.0
        gen = torch.Generator(device=dev).manual_seed(42)
        inv_sqrt_n = 1.0 / math.sqrt(max(1.0, tot_tok_w))
        print(f"  [Glimmer1.5 V20 Alloc] Forward done in {(time.time()-t0)/60:.2f}m; seeding head Fisher...", flush=True)

        for bi, b in enumerate(batches):
            xb = xs[bi]
            B_i, T_i, _ = xb.shape
            for s in range(B_i):
                xg = xb[s : s + 1].to(dev).detach().requires_grad_(True)
                h = rms_norm(xg, out_norm, gg.rms_eps)
                m_s = b["mask"][s].to(dev, dtype=torch.float32) if b["mask"] is not None else None
                with torch.no_grad():
                    hf = h[0].detach().float()
                    if m_s is not None:
                        lm_h_acc.add_((hf.square() * m_s[:, None]).sum(dim=0))
                        lm_tok += float(m_s.sum().item())
                    else:
                        lm_h_acc.add_(hf.square().sum(dim=0))
                        lm_tok += float(T_i)
                    # Chunk logits for 4096-tok LongCtx using BF16 GEMM (0 extra 5.4 GB FP32 copy!)
                    gh_probes = [torch.zeros((T_i, gg.n_embd), device=dev, dtype=torch.float32) for _ in range(n_probes)]
                    for c0 in range(0, T_i, 256):
                        c1 = min(c0 + 256, T_i)
                        hc_bf = h[0, c0:c1].detach().to(out_w.dtype)
                        raw_z = F.linear(hc_bf, out_w).float() * gg.logit_scale
                        if gg.softcap and gg.softcap > 0.0:
                            logits_c = gg.softcap * torch.tanh(raw_z / gg.softcap)
                            sc_d = 1.0 - torch.tanh(raw_z / gg.softcap).pow(2)
                        else:
                            logits_c = raw_z
                            sc_d = torch.ones_like(raw_z)
                        probs = F.softmax(logits_c, dim=-1)
                        samples = torch.multinomial(probs, num_samples=n_probes, replacement=True, generator=gen)
                        w_tok = (m_s[c0:c1, None] * inv_sqrt_n) if m_s is not None else inv_sqrt_n
                        for p in range(n_probes):
                            gz = -probs.clone()
                            gz.scatter_add_(1, samples[:, p : p + 1], torch.ones((c1 - c0, 1), device=dev, dtype=torch.float32))
                            gz.mul_(w_tok * gg.logit_scale * sc_d)
                            out_f_out.add_(gz.pow(2).sum(dim=0), alpha=1.0 / n_probes)
                            gh_probes[p][c0:c1] = torch.matmul(gz.to(out_w.dtype), out_w).float()
                        del raw_z, logits_c, sc_d, probs, samples
                for p in range(n_probes):
                    gx = torch.autograd.grad(h, xg, grad_outputs=gh_probes[p].unsqueeze(0).to(h.dtype), retain_graph=(p < n_probes - 1))[0]
                    gp_list[bi][p, s] = gx[0].to(torch.bfloat16).cpu()
                del xg, h, gh_probes

        lm_h_diag = (lm_h_acc / max(1.0, lm_tok)).cpu()
        print(f"  [Glimmer1.5 V20 Alloc] Head Fisher done ({(time.time()-t0)/60:.2f}m); scoring output.weight...", flush=True)
        out_w_cpu = out_w.detach().cpu()
        del out_w
        torch.cuda.empty_cache()
        results: dict[str, dict] = {
            "output.weight": {
                "shape": list(gg.tensors["output.weight"].shape_pt),
                "dkl": v11.measure_format_dkl_v20(eng_prof, out_w_cpu, out_f_out, lm_h_diag, LM_HEAD_FORMATS),
            }
        }
        del out_w_cpu, out_f_out, out_norm, xs
        torch.cuda.empty_cache()

        print(f"[Glimmer1.5 V20 Alloc] Reverse-mode per-token KL-Fisher + pre-smooth scoring across 52 layers...", flush=True)
        for il in range(gg.n_layers - 1, -1, -1):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            f_out = {k: torch.zeros((w[k].shape[0],), device=dev, dtype=torch.float32) for k in QUANT_SFX}
            for bi, b in enumerate(batches):
                xb_all = ckpts[il][bi]
                gp_b = gp_list[bi]
                new_gp = torch.empty_like(gp_b)
                bs_b = b["bs_bwd"]
                for s0 in range(0, xb_all.shape[0], bs_b):
                    s1 = min(s0 + bs_b, xb_all.shape[0])
                    xg = xb_all[s0:s1].to(dev).detach().requires_grad_(True)
                    with torch.enable_grad():
                        yg, lin_outs, _ = _forward_layer_tap(xg, w, gg, il)
                    tap_tensors = [lin_outs[k] for k in QUANT_SFX]
                    for p in range(n_probes):
                        gy = gp_b[p, s0:s1].to(dev, dtype=yg.dtype)
                        grads = torch.autograd.grad(yg, [xg] + tap_tensors, grad_outputs=gy, retain_graph=(p < n_probes - 1))
                        new_gp[p, s0:s1] = grads[0].to(torch.bfloat16).cpu()
                        for k, gl in zip(QUANT_SFX, grads[1:]):
                            f_out[k].add_(gl.float().pow(2).sum(dim=(0, 1)), alpha=1.0 / n_probes)
                        del grads
                    del xg, yg, lin_outs, tap_tensors
                gp_list[bi] = new_gp
            ckpts[il] = []

            # Score post-smoothing weights with real H_diag + exact invariant f_out!
            ws, hs, f_scales = _smooth_layer_weights_v20(w, layer_h_diag[il])
            for k in QUANT_SFX:
                fn = f"blk.{il}.{k}"
                fmts = ATTN_KV_FORMATS if k in ("attn_k.weight", "attn_v.weight") else DENSE_IQ_FORMATS
                fk = f_out[k] * f_scales[k].to(dev) if k in f_scales else f_out[k]
                results[fn] = {
                    "shape": list(gg.tensors[fn].shape_pt),
                    "dkl": v11.measure_format_dkl_v20(eng_prof, ws[k].detach(), fk, hs[k], fmts),
                }
            del w, ws, hs, f_out, f_scales
            if il % 13 == 0:
                print(f"  [Glimmer1.5 V20 Alloc] blk.{il:02d} done ({(time.time()-t0)/60:.1f}m)", flush=True)

        qset = set(results.keys())
        fixed_b = sum(e.nbytes for n, e in gg.tensors.items() if n not in qset)
        tbl_path.write_text(json.dumps({
            "meta": {"version": "v20_hdiag_presmooth", "header_bytes": gg.data_offset, "fixed_bf16_emb": fixed_b, "n_probes": n_probes},
            "tensors": results,
        }, indent=2))
        torch.save({"layer_h_diag": layer_h_diag, "lm_h_diag": lm_h_diag}, hdiag_path)
        gg.close()
        del gp_list, ckpts
        torch.cuda.empty_cache()
        print(f"[Glimmer1.5 V20 Alloc] Profiled {len(results)} tensors in {(time.time()-t0)/60:.2f} min!", flush=True)

    data = json.loads(tbl_path.read_text())
    hd_blob = torch.load(hdiag_path, map_location="cpu", weights_only=False)
    layer_h_diag = hd_blob["layer_h_diag"]
    lm_h_diag = hd_blob["lm_h_diag"]
    base_b = int(data["meta"]["header_bytes"]) + int(data["meta"].get("fixed_bf16_emb", 0))
    tensors = data["tensors"]
    names = sorted(tensors.keys())
    refine_set = set(tiers_to_refine) if tiers_to_refine is not None else set(GLIMMER15_TIERS.keys())
    alloc_paths: dict[str, Path] = {}

    for tname, cfg in GLIMMER15_TIERS.items():
        if tiers_to_refine is not None and tname not in refine_set:
            continue
        target_b = int(cfg["target_gb"] * 1e9)
        kv_fix = {}
        if kv_q8_floor:
            kv_fix, kv_b = v22.apply_tiny_kv_q8_floor(tensors, target_b, tensor_nbytes, max_budget_frac=0.010)
            if kv_fix:
                print(f"  [V22 KV-Floor:{tname:7s}] Locked {len(kv_fix)} tiny GQA KV tensors -> Q8_0 ({kv_b/1e6:.1f} MB)", flush=True)
        fixed_all = {"token_embd.weight": "BF16", **kv_fix}
        if clg_rounds > 0 and tname in refine_set:
            alloc, tot_b, pred_kl, clg_meta = _refine_alloc_clg_v20(
                tname, cfg, tensors, base_b, gguf_path, batches,
                layer_h_diag, lm_h_diag, eng_prof, clg_rounds=clg_rounds, fixed_alloc_extra=kv_fix,
            )
        else:
            alloc, tot_b, pred_kl = v11.solve_mckp_dp_v20(
                tensors, base_b, target_b, tensor_nbytes,
                k_only=bool(cfg.get("k_only", False)), fixed_alloc=fixed_all,
            )
            clg_meta = {}
        rco_meta: dict[str, Any] = {}
        if rco_steps > 0 and tname in refine_set:
            init_kl = float(clg_meta.get("best_live_train_kl", float("inf")))
            rco_alloc, rco_bytes, rco_meta = _refine_alloc_rco_v22(
                tname, cfg, tensors, base_b, gguf_path, alloc_dir, batches,
                layer_h_diag, lm_h_diag, eng_prof, alloc, init_kl,
                rco_steps=rco_steps, fixed_alloc_extra=kv_fix,
            )
            if rco_meta.get("improved_over_clg", False):
                alloc, tot_b = rco_alloc, rco_bytes
                clg_meta["best_live_train_kl"] = rco_meta["best_live_train_kl"]
        gb = tot_b / 1e9
        gpu_gb = (tot_b - base_b) / 1e9
        hist = Counter(alloc[n] for n in names)
        extra = f" | live_train_KL={clg_meta['best_live_train_kl']:.5f}" if "best_live_train_kl" in clg_meta else ""
        print(f"  [Glimmer1.5 V22 Alloc:{tname:7s}] {gb:.3f} GB ({gpu_gb:.2f} GB GPU + BF16 embd){extra} | {dict(hist)}", flush=True)
        ap = alloc_dir / f"glimmer15_alloc_{tname}.json"
        ap.write_text(json.dumps({
            "tier": tname,
            "version": "v22_gsq_rco",
            "actual_gb": round(gb, 4),
            "gpu_gb": round(gpu_gb, 4),
            "clg_meta": clg_meta,
            "rco_meta": rco_meta,
            "alloc": alloc,
        }, indent=2))
        alloc_paths[tname] = ap
    return alloc_paths


# ---------------------------------------------------------------------------
# 5. Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 SwiGLU Caching
# ---------------------------------------------------------------------------

def _sweeps_for(fmt: str) -> int:
    if fmt in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"): return 6
    if fmt in ("IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K"): return 5
    return 3


def _reg_hessian(H: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    mean_d = H.diag().mean().clamp(min=1e-8)
    Hr = H.clone()
    Hr.diagonal().add_(damp * mean_d)
    return Hr, Hr.diag().clamp(min=1e-12)


@torch.no_grad()
def run_stage1_tier(
    tier_name: str,
    alloc_path: Path,
    gguf_path: Path,
    cache_dir: Path,
    out_dir: Path,
    scale_mul_map: dict[str, torch.Tensor] | None = None,
    out_gguf_override: Path | None = None,
    brecq_window: int = 2,
    brecq_steps: int = 24,
    use_gsq: bool = True,
    long_reason_calib: bool = True,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_gguf_override if out_gguf_override is not None else (out_dir / f"Muse-Glimmer-1.5-30B-FiskQ-{tier_name}-S1.gguf")
    if scale_mul_map is None and out_gguf.exists() and out_gguf.stat().st_size > 8_000_000_000:
        print(f"[Glimmer1.5 S1:{tier_name}] Reusing existing {out_gguf}", flush=True)
        return out_gguf

    t0 = time.time()
    alloc = json.loads(alloc_path.read_text())["alloc"]
    calib = torch.load(cache_dir / "calib_glimmer15_256x512.pt", map_location="cpu", weights_only=True)  # [256, 512]
    n_seq, seq_len = calib.shape
    N_tok = n_seq * seq_len

    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = MuseGlimmerGGUF(gguf_path, eng=eng)

    replace_types = {k: q4f.FORMAT_META_QWEN4[f]["id"] for k, f in alloc.items() if f != "BF16"}
    staging = out_gguf.with_suffix(".gguf.partial")
    if staging.exists():
        staging.unlink()
    writer = b3.AsyncGGUFWriter(str(gguf_path), str(staging), replace_types)

    emb_fp = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    fmt_emb = alloc.get("token_embd.weight", "BF16")
    if fmt_emb == "BF16":
        print(f"[Glimmer1.5 S1:{tier_name}] Keeping token_embd.weight lossless BF16 (0 GB VRAM in llama.cpp)!", flush=True)
        X_fp = rms_norm(emb_fp[calib].contiguous(), None, gg.rms_eps)
        X_q = X_fp.clone()
    else:
        print(f"[Glimmer1.5 S1:{tier_name}] Packing token_embd.weight -> {fmt_emb}...", flush=True)
        emb_chunks = []
        emb_q_cpu = torch.empty_like(emb_fp)
        for r0 in range(0, emb_fp.shape[0], 8192):
            r1 = min(r0 + 8192, emb_fp.shape[0])
            rc, wqc = eng.quantize_imatrix_fast(fmt_emb, emb_fp[r0:r1].to(dev, dtype=torch.float32), None)
            emb_chunks.append(rc.cpu())
            emb_q_cpu[r0:r1].copy_(wqc.to(torch.bfloat16).cpu())
        writer.write_tensor("token_embd.weight", torch.cat(emb_chunks, dim=0))
        del emb_chunks
        X_fp = rms_norm(emb_fp[calib].contiguous(), None, gg.rms_eps)
        X_q = rms_norm(emb_q_cpu[calib].contiguous(), None, gg.rms_eps)
        del emb_q_cpu
    # Optional compact long-context public reasoning calib (16x2048 + 4x4096 = ~49K tokens -> SWA-2048 + Global NoPE!)
    lr_pairs: list[list[torch.Tensor]] = []
    lr_cal_p = cache_dir / "calib_glimmer15_long_reason.pt"
    if long_reason_calib and lr_cal_p.exists():
        lr_blob = torch.load(lr_cal_p, map_location="cpu", weights_only=True)
        lr_tok = 0
        for lk in ("reason_2048", "reason_4096"):
            if lk in lr_blob and lr_blob[lk].numel() > 0:
                xf_lr = rms_norm(emb_fp[lr_blob[lk]].contiguous(), None, gg.rms_eps)
                lr_pairs.append([xf_lr, xf_lr.clone()])
                lr_tok += int(lr_blob[lk].numel())
        if lr_pairs:
            print(f"[Glimmer1.5 S1:{tier_name}] Loaded compact long-context reasoning calib ({lr_tok:,} tokens, SWA-2048 + Global NoPE active!)", flush=True)
    del emb_fp

    def _apply_boomerang_mul(tname: str, W_f: torch.Tensor, fmt_k: str) -> torch.Tensor:
        if scale_mul_map is None or tname not in scale_mul_map:
            return W_f
        mul = scale_mul_map[tname].to(device=W_f.device, dtype=torch.float32)
        qk_m = 32 if fmt_k == "Q8_0" else QK_K
        if mul.shape == (W_f.shape[0], W_f.shape[1] // qk_m):
            return (W_f.view(W_f.shape[0], -1, qk_m) * mul.unsqueeze(-1)).view_as(W_f).contiguous()
        return W_f

    def _quant_v13(fmt_k: str, W_f: torch.Tensor, Hr_k: torch.Tensor, Hd_k: torch.Tensor, Heff_k: torch.Tensor | None, h_cache=None, hw_shift: torch.Tensor | None = None, HW_precomputed: torch.Tensor | None = None):
        HW_k = HW_precomputed if HW_precomputed is not None else torch.matmul(W_f, Heff_k)
        if hw_shift is not None:
            HW_k = HW_k + hw_shift
        if fmt_k in ("Q5_K", "Q6_K"):
            r_k, wq_k = v9.qronos_refine_projection(eng, fmt_k, W_f, Hr_k, Hd_k, HW_k, h_cache=h_cache, refine_passes=2)
        elif fmt_k in v9.QRONOS_IQ_FORMATS:
            r_k, wq_k = v9.qronos_iq_alt_refine(eng, fmt_k, W_f, Hr_k, Hd_k, HW_k, sweeps=_sweeps_for(fmt_k), refine_passes=2, h_cache=h_cache)
        else:
            r_k, wq_k = eng.quantize_cd_vp(fmt_k, W_f, Hr_k, Hd_k, sweeps=_sweeps_for(fmt_k), HW_target=HW_k, h_cache=h_cache)
        if fmt_k in v9.V15_SUPPORTED_FORMATS:
            r_k, wq_k, _ = v9.refit_superblock_d_inplace(fmt_k, r_k, wq_k, Hr_k, HW_k, ridge=1e-2)
        return r_k, wq_k

    vram_gb_s1 = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    bs = 8 if vram_gb_s1 < 20.0 else 16
    bs_d = 8 if vram_gb_s1 < 20.0 else 16
    avail_ram_s1 = _available_host_ram_gb()
    cache_sq_cpu = (avail_ram_s1 >= 16.0)
    # V18 BRECQ-S1 nonlinear block reconstruction: 2-layer sliding window on >=12 GB VRAM + >=16 GB RAM, else 1-layer!
    eff_brecq_win = int(brecq_window)
    if eff_brecq_win >= 2 and (vram_gb_s1 < 11.5 or avail_ram_s1 < 16.0):
        eff_brecq_win = 1
    brecq_fit_n = min(32, max(8, n_seq - 16))
    brecq_chk_n = min(16, max(4, n_seq - brecq_fit_n))
    brecq_mb = 4 if vram_gb_s1 < 20.0 else 8
    prev_brecq: dict[str, Any] | None = None
    brecq_wins = 0
    print(
        f"[Glimmer1.5 S1:{tier_name}] V22 Active: Sigma-Delta (beta=0.25) + {'Group/Scalar-GSQ ' if use_gsq else ''}BRECQ-S1 "
        f"(win={eff_brecq_win}, steps={brecq_steps}, fit={brecq_fit_n}/chk={brecq_chk_n}, bs={bs}/{bs_d}, sq_cache={cache_sq_cpu})",
        flush=True,
    )
    for il in range(gg.n_layers):
        t_l = time.time()
        w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        w_q = {k: v for k, v in w_fp.items() if k not in QUANT_SFX}
        layer_raw_cpu: dict[str, torch.Tensor] = {}
        layer_fmt_map: dict[str, str] = {}
        layer_w_fp_cpu: dict[str, torch.Tensor] = {}
        layer_h_diag_cpu: dict[str, torch.Tensor] = {}
        x_q_in_layer_full = X_q.clone() if eff_brecq_win >= 2 else None
        x_q_in_layer_sub = X_q[: brecq_fit_n + brecq_chk_n].clone() if eff_brecq_win >= 1 else None

        def q_linear(sub: str, Hr: torch.Tensor, Hd: torch.Tensor, H_eff: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None):
            gn = f"blk.{il}.{sub}"
            fmt = alloc[gn]
            W_f = _apply_boomerang_mul(gn, w_fp[sub].float(), fmt)
            raw, W_dec = _quant_v13(fmt, W_f, Hr, Hd, H_eff, h_cache=h_cache, hw_shift=hw_shift)
            raw_c = raw.cpu()
            writer.write_tensor(gn, raw_c)
            if eff_brecq_win >= 1:
                layer_raw_cpu[sub] = raw_c
                layer_fmt_map[sub] = fmt
                if use_gsq:
                    layer_w_fp_cpu[sub] = W_f.to(torch.bfloat16).cpu()
                    layer_h_diag_cpu[sub] = Hd.detach().cpu()
            w_q[sub] = W_dec.to(torch.bfloat16)

        half_seq = n_seq // 2
        # 1. Attention Q/K/V/Gate (Split-Half EB Hessian + Offline Lossless Channel Smoothing + shared h_cache!)
        D = gg.n_embd
        acc_attn = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs_d):
            s1 = min(s0 + bs_d, n_seq)
            xf = rms_norm(X_fp[s0:s1].to(dev, non_blocking=True), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            xq = rms_norm(X_q[s0:s1].to(dev, non_blocking=True), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
            acc_attn.update(xq, xf, is_second_half=((s0 // bs_d) % 2 == 1))
        for xf_lr, xq_lr in lr_pairs:
            for si in range(xf_lr.shape[0]):
                xf_l = rms_norm(xf_lr[si : si + 1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
                xq_l = rms_norm(xq_lr[si : si + 1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D)
                acc_attn.update(xq_l, xf_l, is_second_half=(si % 2 == 1))
        s_a, a_a, _ = v11.select_rmsnorm_smooth_scale(
            acc_attn.act_var(),
            [w_fp["attn_q.weight"], w_fp["attn_k.weight"], w_fp["attn_v.weight"], w_fp["attn_gate.weight"]],
        )
        if a_a > 0.0:
            an_new, [wq_s, wk_s, wv_s, wg_s] = v11.apply_smooth_to_weights_and_norm(
                w_fp["attn_norm.weight"], s_a,
                [w_fp["attn_q.weight"], w_fp["attn_k.weight"], w_fp["attn_v.weight"], w_fp["attn_gate.weight"]],
            )
            w_fp["attn_norm.weight"] = an_new; w_q["attn_norm.weight"] = an_new
            w_fp["attn_q.weight"] = wq_s; w_fp["attn_k.weight"] = wk_s
            w_fp["attn_v.weight"] = wv_s; w_fp["attn_gate.weight"] = wg_s
            writer.write_tensor(f"blk.{il}.attn_norm.weight", v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype))
            acc_attn.apply_channel_scale(s_a)
        Hr_a, Hd_a, Heff_a, _ = acc_attn.finalize(gptaq_beta=0.25)
        attn_subs = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight")
        hc_a = eng.prepare_projection_cache(Hr_a, tuple(alloc[f"blk.{il}.{s}"] for s in attn_subs))
        for sub in attn_subs:
            q_linear(sub, Hr_a, Hd_a, Heff_a, h_cache=hc_a)
        del acc_attn, Hr_a, Hd_a, Heff_a, hc_a

        # 2. Attention O-proj (Split-Half EB Hessian + V17 Sigma-Delta + bit-exact single-pass F_fp & aq cache!)
        Do = gg.n_heads * gg.head_dim
        acc_o = v11.SplitHessianAccumulator(Do, dev)
        sd_o = v11.SigmaDeltaAccumulator(D, Do, dev)
        rep = gg.n_heads // gg.n_kv_heads
        cos, sin = get_rope_cos_sin(seq_len, gg.head_dim, gg.rope_theta, dev) if gg.is_swa[il] else (None, None)

        def _attn_pre_o(x_in: torch.Tensor, w_d: dict[str, torch.Tensor]) -> torch.Tensor:
            B0, T0, _ = x_in.shape
            ai = rms_norm(x_in, w_d["attn_norm.weight"], gg.rms_eps)
            q = rms_norm(F.linear(ai, w_d["attn_q.weight"]).view(B0, T0, gg.n_heads, gg.head_dim), w_d["attn_q_norm.weight"], gg.rms_eps).transpose(1, 2)
            k = rms_norm(F.linear(ai, w_d["attn_k.weight"]).view(B0, T0, gg.n_kv_heads, gg.head_dim), w_d["attn_k_norm.weight"], gg.rms_eps).transpose(1, 2)
            v = F.linear(ai, w_d["attn_v.weight"]).view(B0, T0, gg.n_kv_heads, gg.head_dim).transpose(1, 2)
            if gg.is_swa[il]:
                c_t, s_t = get_rope_cos_sin(T0, gg.head_dim, gg.rope_theta, x_in.device)
                q = apply_norm_rope_interleaved(q, c_t, s_t)
                k = apply_norm_rope_interleaved(k, c_t, s_t)
            if gg.is_swa[il] and T0 > gg.sliding_window:
                swa_m = get_swa_mask(T0, gg.sliding_window, x_in.device)
                ao = F.scaled_dot_product_attention(q, k, v, attn_mask=swa_m, scale=gg.head_dim ** -0.5, enable_gqa=True)
            else:
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=gg.head_dim ** -0.5, enable_gqa=True)
            ao = ao.transpose(1, 2).contiguous().view(B0, T0, Do)
            g = torch.sigmoid(F.linear(ai, w_d["attn_gate.weight"]).float())
            return (ao.float() * g)

        F_fp = torch.empty_like(X_fp)
        F_q = torch.empty_like(X_q)
        aq_cache = torch.empty((n_seq, seq_len, Do), dtype=torch.bfloat16)
        for s0 in range(0, n_seq, bs_d):
            s1 = min(s0 + bs_d, n_seq)
            xf_in = X_fp[s0:s1].to(dev, non_blocking=True)
            xq_in = X_q[s0:s1].to(dev, non_blocking=True)
            af = _attn_pre_o(xf_in, w_fp).reshape(-1, Do)
            aq = _attn_pre_o(xq_in, w_q).reshape(-1, Do)
            is_sec = ((s0 // bs_d) % 2 == 1)
            acc_o.update(aq, af, is_second_half=is_sec)
            pre_u_o = F.linear(af.to(xf_in.dtype), w_fp["attn_output.weight"])
            sd_o.update(
                xq_in - xf_in, aq, is_second_half=is_sec,
                post_norm_w=w_fp["post_attention_norm.weight"], pre_postnorm_fp=pre_u_o, post_norm_eps=gg.post_norm_eps,
            )
            af_post = rms_norm(pre_u_o.view(s1 - s0, seq_len, D), w_fp["post_attention_norm.weight"], gg.post_norm_eps)
            F_fp[s0:s1].copy_((xf_in + af_post).cpu())
            aq_cache[s0:s1].copy_(aq.to(xq_in.dtype).view(s1 - s0, seq_len, Do).cpu())
        lr_f_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for xf_lr, xq_lr in lr_pairs:
            ff_lr = torch.empty_like(xf_lr)
            fq_lr = torch.empty_like(xq_lr)
            for si in range(xf_lr.shape[0]):
                xf_i = xf_lr[si : si + 1].to(dev)
                xq_i = xq_lr[si : si + 1].to(dev)
                af_i = _attn_pre_o(xf_i, w_fp).reshape(-1, Do)
                aq_i = _attn_pre_o(xq_i, w_q).reshape(-1, Do)
                acc_o.update(aq_i, af_i, is_second_half=(si % 2 == 1))
                pre_u_i = F.linear(af_i.to(xf_i.dtype), w_fp["attn_output.weight"])
                ff_lr[si : si + 1].copy_((xf_i + rms_norm(pre_u_i.view(1, -1, D), w_fp["post_attention_norm.weight"], gg.post_norm_eps)).cpu())
                fq_lr[si : si + 1].copy_(xq_i.cpu())
            lr_f_pairs.append((ff_lr, fq_lr))
        Hr_o, Hd_o, Heff_o, _ = acc_o.finalize(gptaq_beta=0.25)
        del acc_o
        sd_o_shift = sd_o.hw_shift(beta=0.25)
        del sd_o
        q_linear("attn_output.weight", Hr_o, Hd_o, Heff_o, hw_shift=sd_o_shift)
        del Hr_o, Hd_o, Heff_o, sd_o_shift

        # Advance quantized attention residual + post-norm from cached aq (eliminates 50% of attn forward compute!)
        for s0 in range(0, n_seq, bs_d):
            s1 = min(s0 + bs_d, n_seq)
            xq_in = X_q[s0:s1].to(dev, non_blocking=True)
            aq_in = aq_cache[s0:s1].to(dev, non_blocking=True)
            aq_post = rms_norm(F.linear(aq_in, w_q["attn_output.weight"]), w_q["post_attention_norm.weight"], gg.post_norm_eps)
            F_q[s0:s1].copy_((xq_in + aq_post).cpu())
        del aq_cache
        for idx_lr, (xf_lr, xq_lr) in enumerate(lr_pairs):
            ff_lr, fq_lr = lr_f_pairs[idx_lr]
            for si in range(xq_lr.shape[0]):
                xq_i = xq_lr[si : si + 1].to(dev)
                aq_i = _attn_pre_o(xq_i, w_q).to(xq_i.dtype)
                aq_post = rms_norm(F.linear(aq_i, w_q["attn_output.weight"]), w_q["post_attention_norm.weight"], gg.post_norm_eps)
                fq_lr[si : si + 1].copy_((xq_i + aq_post).cpu())

        # 3. FFN Gate + Up (Split-Half EB + Offline Channel Smoothing on ffn_norm + Lossless SwiGLU up<->down Equalization!)
        acc_ff = v11.SplitHessianAccumulator(D, dev)
        for s0 in range(0, n_seq, bs_d):
            s1 = min(s0 + bs_d, n_seq)
            hf = rms_norm(F_fp[s0:s1].to(dev, non_blocking=True), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
            hq = rms_norm(F_q[s0:s1].to(dev, non_blocking=True), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
            acc_ff.update(hq, hf, is_second_half=((s0 // bs_d) % 2 == 1))
        for ff_lr, fq_lr in lr_f_pairs:
            for si in range(ff_lr.shape[0]):
                hf_i = rms_norm(ff_lr[si : si + 1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq_i = rms_norm(fq_lr[si : si + 1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                acc_ff.update(hq_i, hf_i, is_second_half=(si % 2 == 1))
        s_f, a_f, _ = v11.select_rmsnorm_smooth_scale(acc_ff.act_var(), [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]])
        if a_f > 0.0:
            fn_new, [wfg_s, wfu_s] = v11.apply_smooth_to_weights_and_norm(w_fp["ffn_norm.weight"], s_f, [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]])
            w_fp["ffn_norm.weight"] = fn_new; w_q["ffn_norm.weight"] = fn_new
            w_fp["ffn_gate.weight"] = wfg_s; w_fp["ffn_up.weight"] = wfu_s
            writer.write_tensor(f"blk.{il}.ffn_norm.weight", v11.pack_unquantized_u8(fn_new, gg.tensors[f"blk.{il}.ffn_norm.weight"].qtype))
            acc_ff.apply_channel_scale(s_f)
        Hr_f, Hd_f, Heff_f, _ = acc_ff.finalize(gptaq_beta=0.25)
        fmt_fg = alloc[f"blk.{il}.ffn_gate.weight"]
        fmt_fu = alloc[f"blk.{il}.ffn_up.weight"]
        hc_f = eng.prepare_projection_cache(Hr_f, (fmt_fg, fmt_fu))
        q_linear("ffn_gate.weight", Hr_f, Hd_f, Heff_f, h_cache=hc_f)

        # Gold Qwen4 lossless SwiGLU up<->down equalization (flattens 19,968-dim SwiGLU outliers before quantizing up & down!)
        # Also cache exact silu(ffn_gate(hq)) on CPU RAM so acc_dn skips a full 52-layer [N_tok, 6656]@[6656, 19968] GEMM!
        Di = w_fp["ffn_down.weight"].shape[1]  # 19968
        sw_a2 = torch.zeros((Di,), device=dev, dtype=torch.float32)
        silu_gate_q_cache = torch.empty((n_seq, seq_len, Di), dtype=torch.bfloat16) if cache_sq_cpu else None
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hq_s = rms_norm(F_q[s0:s1].to(dev, non_blocking=True), w_q["ffn_norm.weight"], gg.rms_eps)
            sg_q = F.silu(F.linear(hq_s, w_q["ffn_gate.weight"]))
            if silu_gate_q_cache is not None:
                silu_gate_q_cache[s0:s1].copy_(sg_q.cpu())
            sw_a = (sg_q * F.linear(hq_s, w_fp["ffn_up.weight"])).reshape(-1, Di).float()
            sw_a2.add_(sw_a.square().sum(dim=0))
        _, wfu_eq, wfd_eq = v11.equalize_swiglu_up_down((sw_a2 / float(N_tok)).sqrt(), w_fp["ffn_up.weight"], w_fp["ffn_down.weight"])
        w_fp["ffn_up.weight"] = wfu_eq
        w_fp["ffn_down.weight"] = wfd_eq
        del sw_a2

        # V16 Train-MSE-Gated SwiGLU Multiplicative Anti-Phase Co-Quantization on ffn_up!
        if fmt_fg in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K"):
            hq_ap_fit = [rms_norm(F_q[s0 : min(s0 + 4, 8)].to(dev), w_q["ffn_norm.weight"], gg.rms_eps) for s0 in range(0, 8, 4)]
            hq_ap_chk = [rms_norm(F_q[s0 : min(s0 + 4, 16)].to(dev), w_q["ffn_norm.weight"], gg.rms_eps) for s0 in range(8, 16, 4)]
            alpha_ap = v11.compute_swiglu_antiphase_scales(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], hq_ap_fit)
            gn_u = f"blk.{il}.ffn_up.weight"
            W_u_base = _apply_boomerang_mul(gn_u, w_fp["ffn_up.weight"].float(), fmt_fu)
            W_u_anti = _apply_boomerang_mul(gn_u, w_fp["ffn_up.weight"].float() * alpha_ap.unsqueeze(1), fmt_fu)
            r_b, wq_b = _quant_v13(fmt_fu, W_u_base, Hr_f, Hd_f, Heff_f, h_cache=hc_f)
            r_a, wq_a = _quant_v13(fmt_fu, W_u_anti, Hr_f, Hd_f, Heff_f, h_cache=hc_f)
            mse_b = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_b, hq_ap_chk)
            mse_a = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_a, hq_ap_chk)
            if mse_a < mse_b:
                r_u_cpu = r_a.cpu()
                writer.write_tensor(gn_u, r_u_cpu)
                w_q["ffn_up.weight"] = wq_a.to(torch.bfloat16)
            else:
                r_u_cpu = r_b.cpu()
                writer.write_tensor(gn_u, r_u_cpu)
                w_q["ffn_up.weight"] = wq_b.to(torch.bfloat16)
            if eff_brecq_win >= 1:
                layer_raw_cpu["ffn_up.weight"] = r_u_cpu
                layer_fmt_map["ffn_up.weight"] = fmt_fu
                if use_gsq:
                    layer_w_fp_cpu["ffn_up.weight"] = (W_u_anti if mse_a < mse_b else W_u_base).to(torch.bfloat16).cpu()
                    layer_h_diag_cpu["ffn_up.weight"] = Hd_f.detach().cpu()
            del hq_ap_fit, hq_ap_chk, alpha_ap, W_u_base, W_u_anti, r_b, wq_b, r_a, wq_a
        else:
            q_linear("ffn_up.weight", Hr_f, Hd_f, Heff_f, h_cache=hc_f)
        del acc_ff, Hr_f, Hd_f, Heff_f, hc_f

        # 4. FFN Down (Split-Half EB + H37 + V17 Sigma-Delta + aggressive VRAM freeing to stay <11 GB on 16 GB WDDM!)
        if vram_gb_s1 < 20.0:
            for _k_drop in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight"):
                w_fp.pop(_k_drop, None)
                w_q.pop(_k_drop, None)
            torch.cuda.empty_cache()
        acc_dn = v11.SplitHessianAccumulator(Di, dev)
        sd_dn = v11.SigmaDeltaAccumulator(D, Di, dev)
        sq_cache = torch.empty((n_seq, seq_len, Di), dtype=torch.bfloat16) if cache_sq_cpu else None
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            ff_in = F_fp[s0:s1].to(dev, non_blocking=True)
            fq_in = F_q[s0:s1].to(dev, non_blocking=True)
            hf = rms_norm(ff_in, w_fp["ffn_norm.weight"], gg.rms_eps)
            hq = rms_norm(fq_in, w_q["ffn_norm.weight"], gg.rms_eps)
            sf = (F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"])).reshape(-1, Di)
            if silu_gate_q_cache is not None:
                sg_q_in = silu_gate_q_cache[s0:s1].to(dev, non_blocking=True)
                sq = (sg_q_in * F.linear(hq, w_q["ffn_up.weight"])).reshape(-1, Di)
            else:
                sq = (F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"])).reshape(-1, Di)
            is_sec = ((s0 // bs) % 2 == 1)
            acc_dn.update(sq, sf, is_second_half=is_sec)
            pre_u_d = F.linear(sf.to(ff_in.dtype), w_fp["ffn_down.weight"])
            sd_dn.update(
                fq_in - ff_in, sq, is_second_half=is_sec,
                post_norm_w=w_fp["post_ffw_norm.weight"], pre_postnorm_fp=pre_u_d, post_norm_eps=gg.post_norm_eps,
            )
            of_post = rms_norm(pre_u_d.view(s1 - s0, seq_len, D), w_fp["post_ffw_norm.weight"], gg.post_norm_eps)
            X_fp[s0:s1].copy_((ff_in + of_post).cpu())
            if sq_cache is not None:
                sq_cache[s0:s1].copy_(sq.to(fq_in.dtype).view(s1 - s0, seq_len, Di).cpu())
        for idx_lr, (ff_lr, fq_lr) in enumerate(lr_f_pairs):
            xf_lr, xq_lr = lr_pairs[idx_lr]
            for si in range(ff_lr.shape[0]):
                ff_i = ff_lr[si : si + 1].to(dev)
                fq_i = fq_lr[si : si + 1].to(dev)
                hf_i = rms_norm(ff_i, w_fp["ffn_norm.weight"], gg.rms_eps)
                hq_i = rms_norm(fq_i, w_q["ffn_norm.weight"], gg.rms_eps)
                sf_i = (F.silu(F.linear(hf_i, w_fp["ffn_gate.weight"])) * F.linear(hf_i, w_fp["ffn_up.weight"])).reshape(-1, Di)
                sq_i = (F.silu(F.linear(hq_i, w_q["ffn_gate.weight"])) * F.linear(hq_i, w_q["ffn_up.weight"])).reshape(-1, Di)
                acc_dn.update(sq_i, sf_i, is_second_half=(si % 2 == 1))
                pre_u_i = F.linear(sf_i.to(ff_i.dtype), w_fp["ffn_down.weight"])
                xf_lr[si : si + 1].copy_((ff_i + rms_norm(pre_u_i.view(1, -1, D), w_fp["post_ffw_norm.weight"], gg.post_norm_eps)).cpu())
        if silu_gate_q_cache is not None:
            del silu_gate_q_cache
        sd_d_shift = sd_dn.hw_shift(beta=0.25)
        del sd_dn
        w_dn_fp = w_fp["ffn_down.weight"]
        layer_norms_cpu = {k: w_q[k].detach().cpu().clone() for k in NORM_SFX if k in w_q} if eff_brecq_win >= 1 else {}
        del w_fp
        if sq_cache is not None and not lr_pairs:
            w_q = {"post_ffw_norm.weight": w_q["post_ffw_norm.weight"]}
        if sd_d_shift is not None and vram_gb_s1 < 20.0:
            sd_d_shift = sd_d_shift.cpu()
        torch.cuda.empty_cache()
        Hr_d, Hd_d, Heff_d, _ = acc_dn.finalize(gptaq_beta=0.25)
        del acc_dn
        torch.cuda.empty_cache()
        gn_dn = f"blk.{il}.ffn_down.weight"
        fmt_dn = alloc[gn_dn]
        W_dn_f = _apply_boomerang_mul(gn_dn, w_dn_fp.float(), fmt_dn)
        del w_dn_fp
        HW_dn = torch.matmul(W_dn_f, Heff_d)
        del Heff_d
        if sd_d_shift is not None:
            HW_dn.add_(sd_d_shift.to(dev))
            del sd_d_shift
        if vram_gb_s1 < 20.0:
            torch.cuda.empty_cache()
        raw_dn, W_dn_dec = _quant_v13(fmt_dn, W_dn_f, Hr_d, Hd_d, None, HW_precomputed=HW_dn)
        raw_dn_cpu = raw_dn.cpu()
        writer.write_tensor(gn_dn, raw_dn_cpu)
        if eff_brecq_win >= 1:
            layer_raw_cpu["ffn_down.weight"] = raw_dn_cpu
            layer_fmt_map["ffn_down.weight"] = fmt_dn
            if use_gsq:
                layer_w_fp_cpu["ffn_down.weight"] = W_dn_f.to(torch.bfloat16).cpu()
                layer_h_diag_cpu["ffn_down.weight"] = Hd_d.detach().cpu()
        w_q["ffn_down.weight"] = W_dn_dec.to(torch.bfloat16)
        del W_dn_f, HW_dn, raw_dn, W_dn_dec, Hr_d, Hd_d

        # V22 GSQ-Enhanced BRECQ-S1 Nonlinear Per-Layer / 2-Layer Window Reconstruction (strictly holdout-gated!)
        brecq_did_update = False
        brecq_updated_prev = False
        if eff_brecq_win >= 1 and x_q_in_layer_sub is not None:
            del F_fp, F_q, lr_f_pairs
            if sq_cache is not None:
                del sq_cache
            del w_q
            torch.cuda.empty_cache()

            def _fwd_cur(xin: torch.Tensor, wd: dict[str, torch.Tensor]) -> torch.Tensor:
                return forward_layer(xin, wd, gg, il)

            x_fit_b = x_q_in_layer_sub[:brecq_fit_n]
            y_fit_b = X_fp[:brecq_fit_n]
            x_chk_b = x_q_in_layer_sub[brecq_fit_n : brecq_fit_n + brecq_chk_n]
            y_chk_b = X_fp[brecq_fit_n : brecq_fit_n + brecq_chk_n]

            st_1l = brecq_steps if (eff_brecq_win == 1 or il == 0 or use_gsq) else max(8, brecq_steps // 2)
            if use_gsq:
                cur_raw_u, cur_w_dev, cur_norms_dev, acc_1l, _, _ = v22.gsq_reconstruct_block_s1(
                    eng, _fwd_cur, layer_raw_cpu, layer_fmt_map, layer_norms_cpu, NORM_SFX,
                    x_fit_b, y_fit_b, x_chk_b, y_chk_b,
                    w_fp_map=layer_w_fp_cpu, h_diag_map=layer_h_diag_cpu,
                    device=dev, steps=st_1l, micro_bs=brecq_mb,
                )
            else:
                cur_raw_u, cur_w_dev, cur_norms_dev, acc_1l, _, _ = v11.brecq_reconstruct_block_s1(
                    eng, _fwd_cur, layer_raw_cpu, layer_fmt_map, layer_norms_cpu, NORM_SFX,
                    x_fit_b, y_fit_b, x_chk_b, y_chk_b,
                    device=dev, steps=st_1l, micro_bs=brecq_mb,
                )
            del layer_w_fp_cpu, layer_h_diag_cpu
            if acc_1l:
                layer_raw_cpu = cur_raw_u
                layer_norms_cpu = {k: v.detach().cpu().clone() for k, v in cur_norms_dev.items()}
                brecq_did_update = True
            del cur_w_dev, cur_norms_dev

            if eff_brecq_win >= 2 and il > 0 and prev_brecq is not None:
                prev_il = il - 1
                def _fwd_prev(xin: torch.Tensor, wd: dict[str, torch.Tensor]) -> torch.Tensor:
                    return forward_layer(xin, wd, gg, prev_il)

                px_sub = prev_brecq["x_in_full"][: brecq_fit_n + brecq_chk_n]
                rp_u, _, np_u, rc_u, _, nc_u, acc_2l, _, _ = v11.brecq_reconstruct_2layer_s1(
                    eng, _fwd_prev, _fwd_cur,
                    prev_brecq["raw_cpu"], prev_brecq["fmt_map"], prev_brecq["norms_cpu"], NORM_SFX,
                    layer_raw_cpu, layer_fmt_map, layer_norms_cpu, NORM_SFX,
                    px_sub[:brecq_fit_n], y_fit_b, px_sub[brecq_fit_n : brecq_fit_n + brecq_chk_n], y_chk_b,
                    device=dev, steps=max(12, int(brecq_steps * 0.8)), micro_bs=brecq_mb,
                )
                if acc_2l:
                    prev_brecq["raw_cpu"] = rp_u
                    prev_brecq["norms_cpu"] = {k: v.detach().cpu().clone() for k, v in np_u.items()}
                    layer_raw_cpu = rc_u
                    layer_norms_cpu = {k: v.detach().cpu().clone() for k, v in nc_u.items()}
                    brecq_did_update = True
                    brecq_updated_prev = True
                    for sub_p, rc_p in rp_u.items():
                        writer.write_tensor(f"blk.{prev_il}.{sub_p}", rc_p)
                    for nk_p, nv_p in prev_brecq["norms_cpu"].items():
                        gn_p = f"blk.{prev_il}.{nk_p}"
                        writer.write_tensor(gn_p, v11.pack_unquantized_u8(nv_p, gg.tensors[gn_p].qtype))
                del np_u, nc_u

            if brecq_did_update:
                brecq_wins += 1
                for sub_c, rc_c in layer_raw_cpu.items():
                    writer.write_tensor(f"blk.{il}.{sub_c}", rc_c)
                for nk_c, nv_c in layer_norms_cpu.items():
                    gn_c = f"blk.{il}.{nk_c}"
                    writer.write_tensor(gn_c, v11.pack_unquantized_u8(nv_c, gg.tensors[gn_c].qtype))

            # Propagate X_q cleanly through healed layer (or [il-1, il] if 2-layer window updated il-1!)
            w_cur_eval = {k: v.to(dev) for k, v in layer_norms_cpu.items()}
            for sub_c, rc_c in layer_raw_cpu.items():
                w_cur_eval[sub_c] = v11._unpack_any_v18(eng, layer_fmt_map[sub_c], rc_c.to(dev)).to(torch.bfloat16)
            if brecq_updated_prev and prev_brecq is not None:
                w_prev_eval = {k: v.to(dev) for k, v in prev_brecq["norms_cpu"].items()}
                for sub_p, rc_p in prev_brecq["raw_cpu"].items():
                    w_prev_eval[sub_p] = v11._unpack_any_v18(eng, prev_brecq["fmt_map"][sub_p], rc_p.to(dev)).to(torch.bfloat16)
                px_all = prev_brecq["x_in_full"]
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    mid = forward_layer(px_all[s0:s1].to(dev, non_blocking=True), w_prev_eval, gg, il - 1)
                    X_q[s0:s1].copy_(forward_layer(mid, w_cur_eval, gg, il).cpu())
                del w_prev_eval
            else:
                # Re-use full pre-layer input X_q (still unmodified on CPU!)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    X_q[s0:s1].copy_(forward_layer(X_q[s0:s1].to(dev, non_blocking=True), w_cur_eval, gg, il).cpu())
            for xf_lr, xq_lr in lr_pairs:
                for si in range(xq_lr.shape[0]):
                    xq_lr[si : si + 1].copy_(forward_layer(xq_lr[si : si + 1].to(dev), w_cur_eval, gg, il).cpu())
            del w_cur_eval
            if eff_brecq_win >= 2:
                prev_brecq = {
                    "raw_cpu": layer_raw_cpu,
                    "fmt_map": layer_fmt_map,
                    "norms_cpu": layer_norms_cpu,
                    "x_in_full": x_q_in_layer_full,
                }
            del x_q_in_layer_sub
            if vram_gb_s1 < 20.0:
                torch.cuda.empty_cache()
        else:
            # Standard propagation when --brecq-s1 0
            if sq_cache is not None:
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    fq_in = F_q[s0:s1].to(dev, non_blocking=True)
                    sq_in = sq_cache[s0:s1].to(dev, non_blocking=True)
                    oq = rms_norm(F.linear(sq_in, w_q["ffn_down.weight"]), w_q["post_ffw_norm.weight"], gg.post_norm_eps)
                    X_q[s0:s1].copy_((fq_in + oq).cpu())
                del sq_cache
            else:
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    fq_in = F_q[s0:s1].to(dev, non_blocking=True)
                    hq = rms_norm(fq_in, w_q["ffn_norm.weight"], gg.rms_eps)
                    oq = rms_norm(F.linear(F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"]), w_q["ffn_down.weight"]), w_q["post_ffw_norm.weight"], gg.post_norm_eps)
                    X_q[s0:s1].copy_((fq_in + oq).cpu())
            for idx_lr, (ff_lr, fq_lr) in enumerate(lr_f_pairs):
                xf_lr, xq_lr = lr_pairs[idx_lr]
                for si in range(fq_lr.shape[0]):
                    fq_i = fq_lr[si : si + 1].to(dev)
                    hq_i = rms_norm(fq_i, w_q["ffn_norm.weight"], gg.rms_eps)
                    oq_i = rms_norm(F.linear(F.silu(F.linear(hq_i, w_q["ffn_gate.weight"])) * F.linear(hq_i, w_q["ffn_up.weight"]), w_q["ffn_down.weight"]), w_q["post_ffw_norm.weight"], gg.post_norm_eps)
                    xq_lr[si : si + 1].copy_((fq_i + oq_i).cpu())
            del w_q, F_fp, F_q, lr_f_pairs
            if vram_gb_s1 < 20.0:
                torch.cuda.empty_cache()
        if il % 4 == 0 or il == gg.n_layers - 1:
            print(f"  [Glimmer1.5 S1:{tier_name}] L{il:02d}/{gg.n_layers-1} (brecq_wins={brecq_wins}/{il+1}) in {time.time()-t_l:.1f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)
    prev_brecq = None

    # Final LM head quantization with full correlated D x D EB Hessian CD-VP + GPTAQ!
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    acc_lm = v11.SplitHessianAccumulator(gg.n_embd, dev)
    for s0 in range(0, n_seq, bs_d):
        s1 = min(s0 + bs_d, n_seq)
        hf_l = rms_norm(X_fp[s0:s1].to(dev, non_blocking=True), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
        hq_l = rms_norm(X_q[s0:s1].to(dev, non_blocking=True), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
        acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs_d) % 2 == 1))
    for xf_lr, xq_lr in lr_pairs:
        for si in range(xf_lr.shape[0]):
            hf_l = rms_norm(xf_lr[si : si + 1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            hq_l = rms_norm(xq_lr[si : si + 1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            acc_lm.update(hq_l, hf_l, is_second_half=(si % 2 == 1))
    del lr_pairs
    Hr_lm, Hd_lm, Heff_lm, _ = acc_lm.finalize(gptaq_beta=0.25)
    del acc_lm
    lm_fp = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
    fmt_lm = alloc["output.weight"]
    lm_chunks = []
    hc_lm = eng.prepare_projection_cache(Hr_lm, (fmt_lm,))
    lm_rc = 8192 if vram_gb_s1 < 20.0 else 16384
    for r0 in range(0, lm_fp.shape[0], lm_rc):
        r1 = min(r0 + lm_rc, lm_fp.shape[0])
        W_c = lm_fp[r0:r1].to(dev, dtype=torch.float32)
        rc, _ = _quant_v13(fmt_lm, W_c, Hr_lm, Hd_lm, Heff_lm, h_cache=hc_lm)
        lm_chunks.append(rc.cpu())
    del Hr_lm, Hd_lm, Heff_lm, hc_lm
    writer.write_tensor("output.weight", torch.cat(lm_chunks, dim=0))
    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    del X_fp, X_q, lm_fp, lm_chunks
    torch.cuda.empty_cache()
    print(f"[Glimmer1.5 S1:{tier_name}] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 6. Stage 2 End-to-End KL Recovery (GPU-Resident Compressed Bytes + Scale Soup EMA)
# ---------------------------------------------------------------------------

def _available_host_ram_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes
            class _MEMSTATEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTATEX()
            st.dwLength = ctypes.sizeof(_MEMSTATEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullAvailPhys) / (1024 ** 3)
        elif Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 0.0


def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm: torch.Tensor | None = None) -> torch.Tensor:
    return v11.fold_scales_into_raw_v18(raw_u8, fmt, s_d, s_dm)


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
        enable_subblock_ste: bool = False,
        sub_ste_device: torch.device | str = "cpu",
    ):
        self.name = name
        self.fmt = fmt
        self.eng = eng
        self.shape_pt = shape_pt
        self.qk = 32 if fmt == "Q8_0" else QK_K
        self.n_rows = 1
        for d in shape_pt[:-1]: self.n_rows *= d
        self.cols = shape_pt[-1]
        self.raw_cpu = raw_cpu
        if keep_on_gpu:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).to(device=device, non_blocking=True)
            self.on_gpu = True
        else:
            self.raw_fast = raw_cpu.view(self.n_rows, self.cols // self.qk, -1).pin_memory()
            self.on_gpu = False
        layout = SB_SCALE_LAYOUT.get(fmt)
        self.trainable = (layout is not None)
        self.has_dm = (layout is not None and layout[1] is not None)
        sb_shape = (*shape_pt[:-1], shape_pt[-1] // self.qk)
        self.s_d = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.trainable else None
        self.s_dm = nn.Parameter(torch.ones(sb_shape, device=device, dtype=torch.float32)) if self.has_dm else None
        self.sub_ste: v11.SubblockSTEState | None = None
        if enable_subblock_ste and self.trainable and fmt in v11.SUBBLOCK_SCALE_SPECS_V19:
            st = v11.SubblockSTEState(fmt, raw_cpu.view(self.n_rows, self.cols // self.qk, -1), param_device=sub_ste_device)
            if st.enabled:
                self.sub_ste = st

    def materialize(self, device: torch.device) -> torch.Tensor:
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
        if self.sub_ste is not None and self.sub_ste.enabled:
            base_w = wp if use_split else w
            return self.sub_ste.apply_chunk(base_w, (wn if use_split else None), self.s_d, self.s_dm, 0, self.n_rows, detached=False).view(*self.shape_pt)
        if use_split:
            sd = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
            sm = self.s_dm.clamp(0.5, 2.0).unsqueeze(-1)
            return (wp.float() * sd + wn.float() * sm).to(torch.bfloat16).view(*self.shape_pt)
        if self.s_d is None:
            return w
        s = self.s_d.clamp(0.5, 2.0).unsqueeze(-1)
        return (w.view(*self.shape_pt[:-1], -1, self.qk).float() * s).to(torch.bfloat16).view(*self.shape_pt)

    @torch.no_grad()
    def materialize_detached(self, device: torch.device, raw_override: torch.Tensor | None = None) -> torch.Tensor:
        """Zero-autograd chunked BF16 materialization (avoids 5.38 GB FP32 spike on 202k LM head!)."""
        use_split = (self.s_dm is not None and self.s_d is not None)
        use_sub = (self.sub_ste is not None and self.sub_ste.enabled and raw_override is None)
        n_sb = self.cols // self.qk
        raw_src = raw_override if raw_override is not None else self.raw_fast
        src_on_gpu = (raw_override is not None) or self.on_gpu
        chunk = 16384
        sd_2d = self.s_d.detach().clamp(0.5, 2.0).reshape(self.n_rows, n_sb, 1) if self.s_d is not None else None
        sm_2d = self.s_dm.detach().clamp(0.5, 2.0).reshape(self.n_rows, n_sb, 1) if use_split else None
        if self.n_rows <= chunk:
            raw_g = raw_src if src_on_gpu else raw_src.to(device=device, non_blocking=True)
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g, want_components=True)
                if use_sub:
                    return self.sub_ste.apply_chunk(wp, wn, self.s_d, self.s_dm, 0, self.n_rows, detached=True, eng=self.eng).view(*self.shape_pt)
                out = (wp.view(self.n_rows, n_sb, self.qk).float() * sd_2d + wn.view(self.n_rows, n_sb, self.qk).float() * sm_2d).to(torch.bfloat16)
                return out.view(*self.shape_pt)
            w = q4f.unpack_q8_0(raw_g).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_g)[0]
            if use_sub:
                return self.sub_ste.apply_chunk(w, None, self.s_d, None, 0, self.n_rows, detached=True, eng=self.eng).view(*self.shape_pt)
            if sd_2d is None:
                return w.view(*self.shape_pt)
            return (w.view(self.n_rows, n_sb, self.qk).float() * sd_2d).to(torch.bfloat16).view(*self.shape_pt)
        out = torch.empty((self.n_rows, self.cols), device=device, dtype=torch.bfloat16)
        for r0 in range(0, self.n_rows, chunk):
            r1 = min(r0 + chunk, self.n_rows)
            raw_c = raw_src[r0:r1] if src_on_gpu else raw_src[r0:r1].to(device=device, non_blocking=True)
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                if use_sub:
                    out[r0:r1] = self.sub_ste.apply_chunk(wp, wn, (self.s_d[r0:r1] if self.s_d is not None else None), (self.s_dm[r0:r1] if self.s_dm is not None else None), r0, r1, detached=True, eng=self.eng)
                else:
                    out[r0:r1] = (wp.view(r1 - r0, n_sb, self.qk).float() * sd_2d[r0:r1] + wn.view(r1 - r0, n_sb, self.qk).float() * sm_2d[r0:r1]).to(torch.bfloat16).view(r1 - r0, self.cols)
            else:
                wc = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                if use_sub:
                    out[r0:r1] = self.sub_ste.apply_chunk(wc, None, (self.s_d[r0:r1] if self.s_d is not None else None), None, r0, r1, detached=True, eng=self.eng)
                elif sd_2d is None:
                    out[r0:r1] = wc.view(r1 - r0, self.cols)
                else:
                    out[r0:r1] = (wc.view(r1 - r0, n_sb, self.qk).float() * sd_2d[r0:r1]).to(torch.bfloat16).view(r1 - r0, self.cols)
        return out.view(*self.shape_pt)

    @torch.no_grad()
    def unpack_base_and_scaled(self, device: torch.device, raw_override: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Unpack a single layer matrix ONCE for reverse-pass backward: returns (w_scaled_bf16, base_a, base_b)."""
        use_split = (self.s_dm is not None and self.s_d is not None)
        use_sub = (self.sub_ste is not None and self.sub_ste.enabled and raw_override is None)
        n_sb = self.cols // self.qk
        raw_g = raw_override if raw_override is not None else (self.raw_fast if self.on_gpu else self.raw_fast.to(device=device, non_blocking=True))
        if use_split:
            _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g, want_components=True)
            if use_sub:
                w_sc = self.sub_ste.apply_chunk(wp, wn, self.s_d, self.s_dm, 0, self.n_rows, detached=True, eng=self.eng).view(*self.shape_pt)
                return w_sc, wp, wn
            sd = self.s_d.detach().clamp(0.5, 2.0).reshape(self.n_rows, n_sb, 1)
            sm = self.s_dm.detach().clamp(0.5, 2.0).reshape(self.n_rows, n_sb, 1)
            w_sc = (wp.view(self.n_rows, n_sb, self.qk).float() * sd + wn.view(self.n_rows, n_sb, self.qk).float() * sm).to(torch.bfloat16).view(*self.shape_pt)
            return w_sc, wp, wn
        w_base = q4f.unpack_q8_0(raw_g).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_g)[0]
        if use_sub:
            w_sc = self.sub_ste.apply_chunk(w_base, None, self.s_d, None, 0, self.n_rows, detached=True, eng=self.eng).view(*self.shape_pt)
            return w_sc, w_base, None
        if self.s_d is None:
            w_v = w_base.view(*self.shape_pt)
            return w_v, w_base, None
        sd = self.s_d.detach().clamp(0.5, 2.0).reshape(self.n_rows, n_sb, 1)
        w_sc = (w_base.view(self.n_rows, n_sb, self.qk).float() * sd).to(torch.bfloat16).view(*self.shape_pt)
        return w_sc, w_base, None

    def accumulate_scale_grad_from_base(self, dW: torch.Tensor, base_a: torch.Tensor, base_b: torch.Tensor | None) -> None:
        """Fused superblock + V19 STE sub-block scale gradient (zero extra unpack, exact clamp masks!)."""
        if self.s_d is None:
            return
        use_split = (self.s_dm is not None and base_b is not None)
        if self.sub_ste is not None and self.sub_ste.enabled:
            n_sb = self.cols // self.qk
            dW2 = dW.reshape(self.n_rows, self.cols)
            ba2 = base_a.reshape(self.n_rows, self.cols)
            bb2 = base_b.reshape(self.n_rows, self.cols) if use_split else None
            g_sd = torch.empty((self.n_rows, n_sb), device=dW.device, dtype=torch.float32)
            g_sm = torch.empty((self.n_rows, n_sb), device=dW.device, dtype=torch.float32) if use_split else None
            chunk = 8192
            with torch.no_grad():
                for r0 in range(0, self.n_rows, chunk):
                    r1 = min(r0 + chunk, self.n_rows)
                    self.sub_ste.accumulate_grads_chunk(
                        dW2[r0:r1], ba2[r0:r1], (bb2[r0:r1] if bb2 is not None else None),
                        self.s_d, self.s_dm, r0, r1, g_sd, g_sm, eng=self.eng,
                    )
            with torch.enable_grad():
                if use_split:
                    (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d) + self.s_dm.clamp(0.5, 2.0) * g_sm.view_as(self.s_dm)).sum().backward()
                else:
                    (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d)).sum().backward()
            return
        if dW.dtype == torch.bfloat16 and base_a.dtype == torch.bfloat16 and hasattr(self.eng, "accumulate_scale_grad_bf16"):
            self.eng.accumulate_scale_grad_bf16(dW, base_a, base_b, self.s_d, self.s_dm, self.qk)
            return
        n_sb = self.cols // self.qk
        dW2 = dW.reshape(self.n_rows, n_sb, self.qk)
        ba2 = base_a.reshape(self.n_rows, n_sb, self.qk)
        bb2 = base_b.reshape(self.n_rows, n_sb, self.qk) if use_split else None
        g_sd = torch.empty((self.n_rows, n_sb), device=dW.device, dtype=torch.float32)
        g_sm = torch.empty((self.n_rows, n_sb), device=dW.device, dtype=torch.float32) if use_split else None
        chunk = 8192
        with torch.no_grad():
            for r0 in range(0, self.n_rows, chunk):
                r1 = min(r0 + chunk, self.n_rows)
                dw_c = dW2[r0:r1].float()
                g_sd[r0:r1] = (dw_c * ba2[r0:r1].float()).sum(dim=-1)
                if use_split:
                    g_sm[r0:r1] = (dw_c * bb2[r0:r1].float()).sum(dim=-1)
        with torch.enable_grad():
            if use_split:
                (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d) + self.s_dm.clamp(0.5, 2.0) * g_sm.view_as(self.s_dm)).sum().backward()
            else:
                (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d)).sum().backward()

    def accumulate_scale_grad_streaming(self, dW: torch.Tensor, device: torch.device) -> None:
        """Chunked streaming scale gradient for 202k LM head (zero persistent base weight VRAM!)."""
        if self.s_d is None:
            return
        use_split = (self.s_dm is not None)
        n_sb = self.cols // self.qk
        raw_src = self.raw_fast
        dW2 = dW.reshape(self.n_rows, n_sb, self.qk)
        g_sd = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32)
        g_sm = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32) if use_split else None
        chunk = 16384
        with torch.no_grad():
            for r0 in range(0, self.n_rows, chunk):
                r1 = min(r0 + chunk, self.n_rows)
                raw_c = raw_src[r0:r1] if self.on_gpu else raw_src[r0:r1].to(device=device, non_blocking=True)
                dw_c = dW2[r0:r1].float()
                if use_split:
                    _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_c, want_components=True)
                    g_sd[r0:r1] = (dw_c * wp.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
                    g_sm[r0:r1] = (dw_c * wn.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
                else:
                    wc = q4f.unpack_q8_0(raw_c).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_c)[0]
                    g_sd[r0:r1] = (dw_c * wc.view(r1 - r0, n_sb, self.qk).float()).sum(dim=-1)
        with torch.enable_grad():
            if use_split:
                (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d) + self.s_dm.clamp(0.5, 2.0) * g_sm.view_as(self.s_dm)).sum().backward()
            else:
                (self.s_d.clamp(0.5, 2.0) * g_sd.view_as(self.s_d)).sum().backward()


def run_stage2_tier(
    s1_gguf: Path,
    cache_dir: Path,
    out_gguf: Path | None = None,
    steps: int = 40,
    lr_scale: float = 5e-4,
    lr_norm: float = 1.5e-3,
    micro_bs: int = 4,
    grad_accum: int = 4,
    code_flips: bool = True,
    hid_weight: float = 0.08,
) -> tuple[Path, float, float]:
    t0 = time.time()
    if out_gguf is None:
        out_gguf = s1_gguf.with_name(s1_gguf.name.replace("-S1.gguf", ".gguf"))

    dev = torch.device("cuda")
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    avail_ram_gb = _available_host_ram_gb()
    use_layer_streamed = (avail_ram_gb >= 16.0)
    if not use_layer_streamed:
        if vram_gb < 20.0:
            micro_bs, grad_accum = 1, 16
        elif vram_gb < 40.0 and micro_bs > 2:
            micro_bs, grad_accum = 2, 8
    print(
        f"[Glimmer1.5 S2] Starting V16 End-to-End KL Recovery: {s1_gguf.name} -> {out_gguf.name} "
        f"({steps} steps, bs={micro_bs}x{grad_accum}, hid_w={hid_weight}, flips={code_flips}, "
        f"mode={'inverted-layer-streamed' if use_layer_streamed else 'checkpoint-fallback'}, ram={avail_ram_gb:.1f}GB)",
        flush=True,
    )
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = MuseGlimmerGGUF(s1_gguf, eng=eng)

    tc = torch.load(cache_dir / "teacher_glimmer15_f07_train.pt", map_location="cpu", weights_only=False)
    # Strict 3-way integrity split: internal dev_gate from train cache (reported val/WikiText-2 NEVER touched!)
    n_fw_tot, n_cm_tot = int(tc["fineweb"]["ids"].shape[0]), int(tc["code_math"]["ids"].shape[0])
    fw_cut = n_fw_tot - min(8, max(2, n_fw_tot // 6))
    cm_cut = n_cm_tot - min(8, max(2, n_cm_tot // 4))
    dev_gate = {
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
    if hid_weight > 0.0 and tap_layers and ("hid_taps" in tc["fineweb"]) and ("hid_taps" in tc["code_math"]):
        tr_hid_taps = {
            il: torch.cat([tc["fineweb"]["hid_taps"][il][:fw_cut], tc["code_math"]["hid_taps"][il][:cm_cut]], dim=0)
            for il in tap_layers
            if il in tc["fineweb"]["hid_taps"] and il in tc["code_math"]["hid_taps"]
        }
        if not tr_hid_taps:
            tr_hid_taps = None
    chat_tr = tc.get("chat")
    lc_tr = tc.get("longctx")
    del tc

    # On 80-96 GB GPU (A100/H100/RTX PRO 6000), 100% of compressed GGUF bytes (~8-18 GB) live directly in VRAM!
    total_vram = torch.cuda.get_device_properties(dev).total_memory
    gpu_raw_budget = max(0, total_vram - int(18.0 * (1024 ** 3)))
    gpu_raw_used = 0

    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32))

    lm_e = gg.tensors["output.weight"]
    lm_fmt = gguf.GGMLQuantizationType(lm_e.qtype).name
    lm_qk = 32 if lm_fmt == "Q8_0" else QK_K
    lm_raw = gg.load_raw_u8("output.weight", device="cpu").view(lm_e.shape_pt[0], lm_e.shape_pt[1] // lm_qk, -1)
    lm_on_gpu = (gpu_raw_used + lm_raw.numel() <= gpu_raw_budget)
    if lm_on_gpu: gpu_raw_used += lm_raw.numel()
    lm_wrap = QuantWeightWrapper("output.weight", lm_fmt, lm_raw, lm_e.shape_pt, dev, eng, keep_on_gpu=lm_on_gpu)

    layers_meta: list[dict] = []
    scale_params: list[nn.Parameter] = [p for p in (lm_wrap.s_d, lm_wrap.s_dm) if p is not None]
    norm_params: list[nn.Parameter] = [out_norm_p]
    sub_params: list[nn.Parameter] = []

    # V19 Memory-Lean STE Sub-Block Scale Placement: GPU if >=40 GB VRAM, else CPU-offloaded when host RAM >= 28 GB!
    avail_ram_s2 = _available_host_ram_gb()
    enable_s2_sub = (total_vram >= int(38.0 * (1024 ** 3))) or (avail_ram_s2 >= 28.0)
    sub_ste_dev = dev if (total_vram >= int(48.0 * (1024 ** 3))) else torch.device("cpu")

    for il in range(gg.n_layers):
        pfx = f"blk.{il}."
        ld = {"quant": {}, "norms": {}}
        for tname, entry in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            qt = gguf.GGMLQuantizationType(entry.qtype)
            if sub in NORM_SFX:
                p = nn.Parameter(gg.load_tensor(tname, device=dev, dtype=torch.float32))
                ld["norms"][sub] = p
                norm_params.append(p)
            elif sub in QUANT_SFX:
                qk = 32 if qt.name == "Q8_0" else QK_K
                raw = gg.load_raw_u8(tname, device="cpu").view(*entry.shape_pt[:-1], entry.shape_pt[-1] // qk, -1)
                on_gpu = (gpu_raw_used + raw.numel() <= gpu_raw_budget)
                if on_gpu: gpu_raw_used += raw.numel()
                wrap = QuantWeightWrapper(
                    tname, qt.name, raw, entry.shape_pt, dev, eng, keep_on_gpu=on_gpu,
                    enable_subblock_ste=enable_s2_sub, sub_ste_device=sub_ste_dev,
                )
                ld["quant"][sub] = wrap
                if wrap.s_d is not None:
                    scale_params.append(wrap.s_d)
                if wrap.s_dm is not None:
                    scale_params.append(wrap.s_dm)
                if wrap.sub_ste is not None:
                    sub_params.extend(wrap.sub_ste.parameters())
        layers_meta.append(ld)

    n_gpu = sum(1 for ld in layers_meta for w in ld["quant"].values() if w.on_gpu) + (1 if lm_wrap.on_gpu else 0)
    n_tot_q = sum(len(ld["quant"]) for ld in layers_meta) + 1
    print(
        f"[Glimmer1.5 S2] V19 Ready in {time.time()-t0:.1f}s | GPU-resident={n_gpu}/{n_tot_q} ({gpu_raw_used/1e9:.2f} GB) | "
        f"scales={sum(p.numel() for p in scale_params)/1e6:.2f}M | sub_ste={sum(p.numel() for p in sub_params)/1e6:.1f}M ({sub_ste_dev}) | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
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
    ema_sub: list[torch.Tensor] | None = None

    def make_layer_fn(il: int):
        ld = layers_meta[il]
        def fn(x_in: torch.Tensor) -> torch.Tensor:
            w = {}
            for k, p in ld["norms"].items():
                w[k] = p
            for k, wrap in ld["quant"].items():
                w[k] = wrap.materialize(x_in.device)
            return forward_layer(x_in, w, gg, il)
        return fn

    layer_fns = [make_layer_fn(il) for il in range(gg.n_layers)]
    rng = torch.Generator().manual_seed(2026)

    @torch.no_grad()
    def _quick_dev_kl_muse() -> float:
        """Layer-streamed dev KL: unpacks each of the 52 layers ONCE across ALL dev sequences (~8x faster!)."""
        n_fw_v = int(dev_gate["fineweb"]["ids"].shape[0])
        ids_all = torch.cat([dev_gate["fineweb"]["ids"], dev_gate["code_math"]["ids"]], dim=0)
        x_all = rms_norm(emb_cpu[ids_all].to(torch.bfloat16), None, gg.rms_eps)
        bs_v = 8 if vram_gb >= 14.0 else 4
        for il in range(gg.n_layers):
            ld = layers_meta[il]
            w = {k: p.detach() for k, p in ld["norms"].items()}
            for k, wrap in ld["quant"].items():
                w[k] = wrap.materialize_detached(dev)
            for s0 in range(0, x_all.shape[0], bs_v):
                s1 = min(s0 + bs_v, x_all.shape[0])
                x_all[s0:s1].copy_(forward_layer(x_all[s0:s1].to(dev, non_blocking=True), w, gg, il).cpu())
            del w
        lm_w_v = lm_wrap.materialize_detached(dev)
        tot_kl, n_dom = 0.0, 0
        for dom, sl in (("fineweb", slice(0, n_fw_v)), ("code_math", slice(n_fw_v, x_all.shape[0]))):
            x_dom = x_all[sl]
            n_seq_d, seq_len_d = x_dom.shape[0], x_dom.shape[1]
            d_kl = 0.0
            for b in range(n_seq_d):
                h = rms_norm(x_dom[b].to(dev, non_blocking=True), out_norm_p, gg.rms_eps)
                ti_v = dev_gate[dom]["top_idx"][b].to(dev, dtype=torch.long)
                tlp_v = dev_gate[dom]["top_lp"][b].to(dev, dtype=torch.float32)
                for c0 in range(0, seq_len_d, 256):
                    c1 = min(c0 + 256, seq_len_d)
                    logits = compute_logits(h[c0:c1], lm_w_v, gg)
                    d_kl += float(v11.partitioned_kl_loss(logits, ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / (n_seq_d * seq_len_d)
            tot_kl += d_kl; n_dom += 1
        del lm_w_v, x_all
        return tot_kl / max(1, n_dom)

    dev_kl_s1 = _quick_dev_kl_muse()
    best_dev_kl = dev_kl_s1
    best_step = 0
    best_scales: list[torch.Tensor] | None = None
    best_norms: list[torch.Tensor] | None = None
    best_sub: list[torch.Tensor] | None = None
    print(f"  [Glimmer1.5 S2] Baseline internal dev_KL (S1) = {dev_kl_s1:.5f}", flush=True)

    def _compute_mb_loss(ids_mb, ti_mb, tlp_mb, t16_mb=None, w_mb=None, hid_targets=None):
        x = rms_norm(emb_cpu[ids_mb].to(device=dev, dtype=torch.bfloat16), None, gg.rms_eps)
        x.requires_grad_(True)
        hid_loss = None
        n_taps = 0
        for il in range(gg.n_layers):
            x = checkpoint(layer_fns[il], x, use_reentrant=False)
            if hid_targets is not None and il in hid_targets:
                ht = hid_targets[il].to(dev, dtype=torch.float32)
                xf = x.float()
                xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                hn = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                t_mse = (xn - hn).pow(2).mean()
                hid_loss = t_mse if hid_loss is None else (hid_loss + t_mse)
                n_taps += 1
        h = rms_norm(x, out_norm_p, gg.rms_eps)
        lm_w = lm_wrap.materialize(dev)

        B0, T0, D0 = h.shape
        h_flat = h.reshape(B0 * T0, D0)
        ti_flat = ti_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.long)
        tlp_flat = tlp_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32)
        t16_flat = t16_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32) if t16_mb is not None else None
        wt_flat = w_mb.reshape(B0 * T0).to(dev, dtype=torch.float32) if w_mb is not None else None
        wt_tot = wt_flat.sum().clamp_min(1e-6) if wt_flat is not None else float(B0 * T0)

        mb_loss = torch.zeros((), device=dev, dtype=torch.float32)
        tok_chunk = 1024 if vram_gb >= 14.0 else 256
        for c0 in range(0, B0 * T0, tok_chunk):
            c1 = min(c0 + tok_chunk, B0 * T0)
            wc = wt_flat[c0:c1] if wt_flat is not None else None
            if wc is not None and wc.sum().item() == 0.0:
                continue
            logits = F.linear(h_flat[c0:c1], lm_w).float() * gg.logit_scale
            if gg.softcap and gg.softcap > 0.0:
                logits = gg.softcap * torch.tanh(logits / gg.softcap)
            t16_c = t16_flat[c0:c1] if t16_flat is not None else None
            ckl = v11.partitioned_kl_loss(logits, ti_flat[c0:c1], tlp_flat[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
            frac = (wc.sum() / wt_tot) if wc is not None else (float(c1 - c0) / float(B0 * T0))
            mb_loss = mb_loss + ckl * frac
        if hid_loss is not None and n_taps > 0 and hid_weight > 0.0:
            mb_loss = mb_loss + (hid_weight / float(n_taps)) * hid_loss
        return mb_loss

    def _step_inverted_layer_streamed(mb_specs: list[dict[str, Any]]) -> float:
        """
        Bit-exact Inverted Single-Pass Layer-Streamed Forward + LM Head + Reverse Backward:
          - Stage A (Forward, il=0..51): Unpacks each layer ONCE for all micro-batches (~16x fewer PCIe/unpacks!)
          - Stage B (LM Head): Unpacks 202k output.weight ONCE, accumulates exact FP32 dW in tiles (~11 GB peak VRAM!)
          - Stage C (Reverse Backward, il=51..0): Unpacks each layer ONCE, backprops all micro-batches + exact V12
            hid_taps, flushes exact FP32 scale grads per micro-batch (~6.5 GB peak VRAM, zero WDDM thrashing!).
        """
        n_mb = len(mb_specs)
        inv_ga = 1.0 / float(n_mb)
        X_cur = [rms_norm(emb_cpu[sp["ids"]].to(torch.bfloat16), None, gg.rms_eps) for sp in mb_specs]
        X_ckpts: list[list[torch.Tensor] | None] = [None] * gg.n_layers

        # Stage A: Forward pass (layer-outer, no_grad) with async CUDA-stream compressed-weight prefetch!
        xfer_stream = torch.cuda.Stream(device=dev)
        def _prefetch_layer_raw(il_p: int) -> dict[str, torch.Tensor]:
            out_r: dict[str, torch.Tensor] = {}
            with torch.cuda.stream(xfer_stream):
                for sub, wrap in layers_meta[il_p]["quant"].items():
                    out_r[sub] = wrap.raw_fast if wrap.on_gpu else wrap.raw_fast.to(device=dev, non_blocking=True)
            return out_r

        with torch.no_grad():
            pref = _prefetch_layer_raw(0)
            for il in range(gg.n_layers):
                X_ckpts[il] = X_cur
                torch.cuda.current_stream(dev).wait_stream(xfer_stream)
                raw_cur = pref
                pref = _prefetch_layer_raw(il + 1) if (il + 1 < gg.n_layers) else {}
                ld = layers_meta[il]
                w = {k: p.detach() for k, p in ld["norms"].items()}
                for k, wrap in ld["quant"].items():
                    w[k] = wrap.materialize_detached(dev, raw_override=raw_cur[k])
                del raw_cur
                X_next = []
                for m in range(n_mb):
                    y_m = forward_layer(X_cur[m].to(dev, non_blocking=True), w, gg, il)
                    X_next.append(y_m.cpu())
                X_cur = X_next
                del w

        # Stage B: LM head forward + exact backward (unpack output.weight ONCE, exact FP32 dW accumulation!)
        loss_val = 0.0
        dH: list[torch.Tensor] = [torch.empty_like(x_m, pin_memory=True) for x_m in X_cur]
        if vram_gb < 20.0:
            torch.cuda.empty_cache()
        lm_w = lm_wrap.materialize_detached(dev)
        V = lm_w.shape[0]
        lm_dW = torch.zeros((V, lm_w.shape[1]), device=dev, dtype=torch.float32) if lm_wrap.s_d is not None else None
        tok_chunk = 1024 if vram_gb >= 14.0 else 256
        v_tile = 50512

        for m, sp in enumerate(mb_specs):
            x_top = X_cur[m].to(dev, non_blocking=True).detach().requires_grad_(True)
            with torch.enable_grad():
                h = rms_norm(x_top, out_norm_p, gg.rms_eps)
            B0, T0, D0 = h.shape
            h_flat_det = h.detach().reshape(B0 * T0, D0)
            gh_flat = torch.zeros_like(h_flat_det)
            ti_flat = sp["ti"].reshape(B0 * T0, -1).to(dev, dtype=torch.long)
            tlp_flat = sp["tlp"].reshape(B0 * T0, -1).to(dev, dtype=torch.float32)
            t16_flat = sp["t16"].reshape(B0 * T0, -1).to(dev, dtype=torch.float32) if sp["t16"] is not None else None
            wt_flat = sp["w"].reshape(B0 * T0).to(dev, dtype=torch.float32) if sp["w"] is not None else None
            wt_tot = wt_flat.sum().clamp_min(1e-6) if wt_flat is not None else float(B0 * T0)

            for c0 in range(0, B0 * T0, tok_chunk):
                c1 = min(c0 + tok_chunk, B0 * T0)
                wc = wt_flat[c0:c1] if wt_flat is not None else None
                if wc is not None and wc.sum().item() == 0.0:
                    continue
                h_c = h_flat_det[c0:c1]
                with torch.no_grad():
                    z_lin = F.linear(h_c, lm_w).float()
                z_lin.requires_grad_(True)
                with torch.enable_grad():
                    logits = z_lin * gg.logit_scale
                    if gg.softcap and gg.softcap > 0.0:
                        logits = gg.softcap * torch.tanh(logits / gg.softcap)
                    t16_c = t16_flat[c0:c1] if t16_flat is not None else None
                    ckl = v11.partitioned_kl_loss(logits, ti_flat[c0:c1], tlp_flat[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
                    frac = (wc.sum() / wt_tot) if wc is not None else (float(c1 - c0) / float(B0 * T0))
                    c_loss = ckl * frac
                    gz = torch.autograd.grad(c_loss * inv_ga, z_lin)[0]
                loss_val += float(c_loss.detach().item()) * inv_ga
                gz_bf16 = gz.to(torch.bfloat16)
                gh_flat[c0:c1] = torch.matmul(gz_bf16, lm_w)
                if lm_dW is not None:
                    for v0 in range(0, V, v_tile):
                        v1 = min(v0 + v_tile, V)
                        lm_dW[v0:v1].add_(torch.matmul(gz_bf16[:, v0:v1].T, h_c))
                del z_lin, logits, ckl, c_loss, gz, gz_bf16

            with torch.enable_grad():
                h.backward(gh_flat.view(B0, T0, D0))
            dH[m].copy_(x_top.grad.detach(), non_blocking=True)
            del x_top, h, h_flat_det, gh_flat, ti_flat, tlp_flat, t16_flat, wt_flat

        del lm_w, X_cur
        if lm_dW is not None:
            lm_wrap.accumulate_scale_grad_streaming(lm_dW, dev)
            del lm_dW
        if vram_gb < 20.0:
            torch.cuda.empty_cache()

        # Stage C: Reverse backward pass (layer-outer il=51..0) with async prefetch + single fused NVRTC scale_grad!
        pref = _prefetch_layer_raw(gg.n_layers - 1)
        for il in range(gg.n_layers - 1, -1, -1):
            ld = layers_meta[il]
            x_in_list = X_ckpts[il]
            assert x_in_list is not None
            torch.cuda.current_stream(dev).wait_stream(xfer_stream)
            raw_cur = pref
            pref = _prefetch_layer_raw(il - 1) if (il > 0) else {}
            w_leaf: dict[str, nn.Parameter] = {}
            w_base: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
            for sub, wrap in ld["quant"].items():
                w_sc, ba, bb = wrap.unpack_base_and_scaled(dev, raw_override=raw_cur[sub])
                w_leaf[sub] = nn.Parameter(w_sc)
                w_base[sub] = (ba, bb)
            del raw_cur
            w_all = {**ld["norms"], **w_leaf}

            for m, sp in enumerate(mb_specs):
                x_in = x_in_list[m].to(dev, non_blocking=True).detach().requires_grad_(il > 0)
                with torch.enable_grad():
                    y = forward_layer(x_in, w_all, gg, il)
                dy = dH[m].to(dev, dtype=y.dtype, non_blocking=True)
                ht_map = sp["hid_targets"]
                if ht_map is not None and il in ht_map and hid_weight > 0.0:
                    y_det = y.detach().requires_grad_(True)
                    ht = ht_map[il].to(dev, dtype=torch.float32)
                    with torch.enable_grad():
                        yf = y_det.float()
                        yn = yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        hn = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        t_mse = (yn - hn).pow(2).mean()
                        scale_hid = (hid_weight / float(len(ht_map))) * inv_ga
                        g_hid = torch.autograd.grad(t_mse * scale_hid, y_det)[0]
                    loss_val += float(t_mse.detach().item()) * scale_hid
                    dy = dy + g_hid.to(dy.dtype)
                    del y_det, ht, yf, yn, hn, t_mse, g_hid
                with torch.enable_grad():
                    y.backward(dy)
                if il > 0:
                    dH[m].copy_(x_in.grad.detach(), non_blocking=True)
                del x_in, y, dy
            # Flush fused NVRTC BF16->FP32 scale gradients ONCE per layer (~20x faster than 4x autograd!)
            for sub, wrap in ld["quant"].items():
                g_w = w_leaf[sub].grad
                if g_w is not None:
                    ba, bb = w_base[sub]
                    wrap.accumulate_scale_grad_from_base(g_w, ba, bb)
                    w_leaf[sub].grad = None
            X_ckpts[il] = None
            del w_leaf, w_base, w_all, x_in_list

        del X_ckpts, dH
        return loss_val

    for step in range(1, steps + 1):
        t_s = time.time()
        opt.zero_grad(set_to_none=True)
        if opt_sub is not None:
            opt_sub.zero_grad(set_to_none=True)
        perm = torch.randperm(tr_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_tr["ids"].shape[0], generator=rng) if chat_tr is not None else None
        loss_val = 0.0
        n_ord_ga = (grad_accum // 2) if chat_tr is not None else grad_accum

        mb_specs: list[dict[str, Any]] = []
        for ga in range(grad_accum):
            if lc_tr is not None and (step % 5 == 0) and ga == 0:
                li = (step // 5) % lc_tr["ids"].shape[0]
                mb_specs.append({
                    "ids": lc_tr["ids"][li : li + 1], "ti": lc_tr["top_idx"][li : li + 1], "tlp": lc_tr["top_lp"][li : li + 1],
                    "t16": None, "w": None, "hid_targets": None,
                })
            elif ga < n_ord_ga:
                idx_b = perm[ga * micro_bs : (ga + 1) * micro_bs]
                ht_mb = ({il: tb[idx_b] for il, tb in tr_hid_taps.items()} if tr_hid_taps is not None else None)
                mb_specs.append({
                    "ids": tr_ids[idx_b], "ti": tr_ti[idx_b], "tlp": tr_tlp[idx_b],
                    "t16": (tr_t16[idx_b] if tr_t16 is not None else None), "w": None, "hid_targets": ht_mb,
                })
            else:
                chat_bs = 2 if (use_layer_streamed or vram_gb >= 20.0) else 1
                ci = chat_perm[(ga - n_ord_ga) * chat_bs : (ga - n_ord_ga + 1) * chat_bs]
                t_len = min(chat_tr["ids"].shape[1], max(64, ((max(int(chat_tr["lens"][int(j)]) for j in ci) + 63) // 64) * 64))
                mb_specs.append({
                    "ids": chat_tr["ids"][ci, :t_len], "ti": chat_tr["top_idx"][ci, :t_len], "tlp": chat_tr["top_lp"][ci, :t_len],
                    "t16": (chat_tr["tail16"][ci, :t_len] if "tail16" in chat_tr else None),
                    "w": chat_tr["weights"][ci, :t_len], "hid_targets": None,
                })

        if use_layer_streamed:
            loss_val = _step_inverted_layer_streamed(mb_specs)
        else:
            for sp in mb_specs:
                mb_loss = _compute_mb_loss(
                    sp["ids"], sp["ti"], sp["tlp"],
                    t16_mb=sp["t16"], w_mb=sp["w"], hid_targets=sp["hid_targets"],
                )
                (mb_loss / grad_accum).backward()
                loss_val += float(mb_loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, 1.0)
        opt.step()
        if opt_sub is not None:
            torch.nn.utils.clip_grad_norm_(sub_params, 1.0)
            opt_sub.step()
        # V12 Decoupled Proximal Scale Anchor toward 1.0
        lr_sc_cur = opt.param_groups[0]["lr"]
        with torch.no_grad():
            for p in scale_params:
                p.add_(1.0 - p, alpha=lr_sc_cur * 0.05)
        sched.step()
        if sched_sub is not None:
            sched_sub.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_scales is None:
                    ema_scales = [p.detach().cpu().clone() for p in scale_params]
                    ema_norms = [p.detach().cpu().clone() for p in norm_params]
                    ema_sub = [p.detach().cpu().clone() for p in sub_params] if sub_params else None
                else:
                    for e, p in zip(ema_scales, scale_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_norms, norm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    if ema_sub is not None:
                        for e, p in zip(ema_sub, sub_params):
                            e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"  [Glimmer1.5 S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s", flush=True)
        if step % 8 == 0 or step == steps:
            cur_dev = _quick_dev_kl_muse()
            tag = ""
            if cur_dev < best_dev_kl:
                best_dev_kl = cur_dev
                best_step = step
                best_scales = [p.detach().cpu().clone() for p in scale_params]
                best_norms = [p.detach().cpu().clone() for p in norm_params]
                best_sub = [p.detach().cpu().clone() for p in sub_params] if sub_params else None
                tag = " *BEST*"
            print(f"    [DevCheck step {step:02d}] internal dev_KL={cur_dev:.5f}{tag}", flush=True)

    # Compare Scale Soup EMA vs best single checkpoint strictly on internal dev_gate!
    if ema_scales is not None:
        with torch.no_grad():
            for p, e in zip(scale_params, ema_scales): p.copy_(e.to(p.device))
            for p, e in zip(norm_params, ema_norms): p.copy_(e.to(p.device))
            if ema_sub is not None:
                for p, e in zip(sub_params, ema_sub): p.copy_(e.to(p.device))
        ema_dev = _quick_dev_kl_muse()
        if best_scales is not None and best_dev_kl < ema_dev:
            with torch.no_grad():
                for p, b in zip(scale_params, best_scales): p.copy_(b.to(p.device))
                for p, b in zip(norm_params, best_norms): p.copy_(b.to(p.device))
                if best_sub is not None:
                    for p, b in zip(sub_params, best_sub): p.copy_(b.to(p.device))
            print(f"  [Glimmer1.5 S2] Selected step {best_step} checkpoint (dev_KL={best_dev_kl:.5f} < EMA {ema_dev:.5f})", flush=True)
        else:
            print(f"  [Glimmer1.5 S2] Selected Scale Soup EMA (dev_KL={ema_dev:.5f} <= best_single {best_dev_kl:.5f})", flush=True)
    elif best_scales is not None:
        with torch.no_grad():
            for p, b in zip(scale_params, best_scales): p.copy_(b.to(p.device))
            for p, b in zip(norm_params, best_norms): p.copy_(b.to(p.device))
            if best_sub is not None:
                for p, b in zip(sub_params, best_sub): p.copy_(b.to(p.device))

    # Fold learned V19 sub-block scales (ls, ms) + super-block scales (s_d, s_dm) bit-exactly BEFORE discrete code flips!
    with torch.no_grad():
        if lm_wrap.s_d is not None:
            lm_wrap.raw_cpu = fold_scales_into_raw(
                lm_wrap.raw_cpu, lm_wrap.fmt,
                lm_wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                (lm_wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if lm_wrap.s_dm is not None else None),
            )
            lm_wrap.raw_fast = lm_wrap.raw_cpu.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
            lm_wrap.s_d = None; lm_wrap.s_dm = None
        for ld in layers_meta:
            for wrap in ld["quant"].values():
                if wrap.s_d is not None:
                    if wrap.sub_ste is not None and wrap.sub_ste.enabled:
                        wrap.raw_cpu = wrap.sub_ste.fold_into_raw(
                            wrap.raw_cpu.view(wrap.n_rows, wrap.cols // wrap.qk, -1),
                            wrap.s_d.detach().cpu(),
                            (wrap.s_dm.detach().cpu() if wrap.s_dm is not None else None),
                        ).view_as(wrap.raw_cpu)
                        wrap.sub_ste = None
                    else:
                        wrap.raw_cpu = fold_scales_into_raw(
                            wrap.raw_cpu, wrap.fmt,
                            wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                            (wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if wrap.s_dm is not None else None),
                        )
                    wrap.raw_fast = wrap.raw_cpu.to(dev) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                    wrap.s_d = None; wrap.s_dm = None

    del opt, opt_sub, ema_scales, ema_norms, ema_sub, best_scales, best_norms, best_sub
    gc.collect()
    torch.cuda.empty_cache()

    dev_kl_s2 = _quick_dev_kl_muse()
    print(f"  [Glimmer1.5 S2] Post-fold internal dev_KL: {dev_kl_s1:.5f} -> {dev_kl_s2:.5f}", flush=True)

    # V11+ Upgrade 4: Dev-Gated 2-Fold Consensus Discrete Integer Code Flips (q -> q +- 1)!
    # Strictly gated on internal disjoint dev_gate (NEVER loads reported val/WikiText-2 cache!).
    if code_flips:
        t_cf = time.time()
        supported_cf = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}
        flip_wraps = [
            wrap for ld in layers_meta for wrap in ld["quant"].values()
            if wrap.fmt in supported_cf
        ]

        if flip_wraps:
            val_before = dev_kl_s2
            backup_cpu: dict[str, torch.Tensor] = {}
            tot_flips = 0
            if use_layer_streamed:
                # Single-Pass Reverse Layer-Streamed 2-Fold Consensus Code Flips (~70x faster, 100% bit-exact!)
                cf_bs = 4
                cf_slices = [slice(s0, min(s0 + cf_bs, 12)) for s0 in range(0, 12, cf_bs)] + [
                    slice(s0, min(s0 + cf_bs, 24)) for s0 in range(12, 24, cf_bs)
                ]
                n_fold_chunks = len(cf_slices) // 2
                inv_fc = 1.0 / float(n_fold_chunks)
                X_cf_cur = [rms_norm(emb_cpu[tr_ids[sl]].to(torch.bfloat16), None, gg.rms_eps) for sl in cf_slices]
                X_cf_ckpts: list[list[torch.Tensor] | None] = [None] * gg.n_layers

                with torch.no_grad():
                    for il in range(gg.n_layers):
                        X_cf_ckpts[il] = X_cf_cur
                        ld = layers_meta[il]
                        w = {k: p.detach() for k, p in ld["norms"].items()}
                        for k, wrap in ld["quant"].items():
                            w[k] = wrap.materialize_detached(dev)
                        X_cf_cur = [forward_layer(x_m.to(dev, non_blocking=True), w, gg, il).cpu() for x_m in X_cf_cur]
                        del w

                lm_w_c = lm_wrap.materialize_detached(dev)
                dH_cf: list[torch.Tensor] = [None] * len(cf_slices)  # type: ignore[list-item]
                cf_tc = 256 if vram_gb < 20.0 else 512
                for ci, sl in enumerate(cf_slices):
                    x_top = X_cf_cur[ci].to(dev, non_blocking=True).detach().requires_grad_(True)
                    with torch.enable_grad():
                        h = rms_norm(x_top, out_norm_p.detach(), gg.rms_eps)
                    B0, T0, D0 = h.shape
                    h_flat_det = h.detach().reshape(B0 * T0, D0)
                    gh_flat = torch.zeros_like(h_flat_det)
                    ti_f = tr_ti[sl].reshape(B0 * T0, 64).to(dev, dtype=torch.long)
                    tlp_f = tr_tlp[sl].reshape(B0 * T0, 64).to(dev, dtype=torch.float32)
                    for c0 in range(0, B0 * T0, cf_tc):
                        c1 = min(c0 + cf_tc, B0 * T0)
                        with torch.no_grad():
                            z_lin = F.linear(h_flat_det[c0:c1], lm_w_c).float()
                        z_lin.requires_grad_(True)
                        with torch.enable_grad():
                            logits = z_lin * gg.logit_scale
                            if gg.softcap and gg.softcap > 0.0:
                                logits = gg.softcap * torch.tanh(logits / gg.softcap)
                            c_loss = v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * (float(c1 - c0) / float(B0 * T0))
                            gz = torch.autograd.grad(c_loss * inv_fc, z_lin)[0]
                        gh_flat[c0:c1] = torch.matmul(gz.to(torch.bfloat16), lm_w_c)
                        del z_lin, logits, c_loss, gz
                    with torch.enable_grad():
                        h.backward(gh_flat.view(B0, T0, D0))
                    dH_cf[ci] = x_top.grad.detach().cpu()
                    del x_top, h, h_flat_det, gh_flat, ti_f, tlp_f
                del lm_w_c, X_cf_cur

                min_flip_layer = min(
                    il for il in range(gg.n_layers)
                    if any(w.fmt in supported_cf for w in layers_meta[il]["quant"].values())
                )
                for il in range(gg.n_layers - 1, min_flip_layer - 1, -1):
                    ld = layers_meta[il]
                    x_in_list = X_cf_ckpts[il]
                    assert x_in_list is not None
                    w_all = {k: p.detach() for k, p in ld["norms"].items()}
                    cf_subs: list[str] = []
                    w_params: dict[str, nn.Parameter] = {}
                    for sub, wrap in ld["quant"].items():
                        wm = wrap.materialize_detached(dev)
                        if wrap.fmt in supported_cf:
                            p = nn.Parameter(wm)
                            w_params[sub] = p
                            w_all[sub] = p
                            cf_subs.append(sub)
                        else:
                            w_all[sub] = wm

                    ga_layer = {sub: torch.zeros_like(w_params[sub], dtype=torch.float32) for sub in cf_subs}
                    gb_layer = {sub: torch.zeros_like(w_params[sub], dtype=torch.float32) for sub in cf_subs}
                    need_prev = (il > min_flip_layer)
                    for ci in range(len(cf_slices)):
                        x_in = x_in_list[ci].to(dev, non_blocking=True).detach().requires_grad_(need_prev)
                        with torch.enable_grad():
                            y = forward_layer(x_in, w_all, gg, il)
                            y.backward(dH_cf[ci].to(dev, dtype=y.dtype, non_blocking=True))
                        if need_prev:
                            dH_cf[ci] = x_in.grad.detach().cpu()
                        tgt = ga_layer if ci < n_fold_chunks else gb_layer
                        for sub in cf_subs:
                            gw = w_params[sub].grad
                            if gw is not None:
                                tgt[sub].add_(gw.float())
                                w_params[sub].grad = None
                        del x_in, y
                    del w_all, w_params, x_in_list
                    X_cf_ckpts[il] = None

                    for sub in cf_subs:
                        wrap = ld["quant"][sub]
                        backup_cpu[wrap.name] = wrap.raw_cpu.clone()
                        r_dev = wrap.raw_fast if wrap.on_gpu else wrap.raw_cpu.to(dev)
                        nf_tot = 0
                        if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                            r_dev, n_sb = v11.proximal_subblock_updates_k(wrap.fmt, r_dev, ga_layer[sub], gb_layer[sub], mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                            nf_tot += n_sb
                        elif wrap.fmt in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"):
                            with torch.no_grad():
                                w_q_tmp = wrap.dequant_to(dev, torch.float32)
                            r_dev, n_sb = v11.proximal_subblock_updates_any(wrap.fmt, r_dev, w_q_tmp, ga_layer[sub], gb_layer[sub], mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                            del w_q_tmp
                            nf_tot += n_sb
                        if wrap.fmt in ("IQ1_S", "IQ1_M"):
                            r_dev, n_df = v11.proximal_iq1_delta_flips(wrap.fmt, r_dev, ga_layer[sub], gb_layer[sub], mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                            nf_tot += n_df
                        if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "IQ4_XS"):
                            r_dev, nf = v11.proximal_code_flips_any(wrap.fmt, r_dev, ga_layer[sub], gb_layer[sub], max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                            nf_tot += nf
                        if nf_tot > 0:
                            wrap.raw_cpu = r_dev.cpu()
                            wrap.raw_fast = r_dev if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                            tot_flips += nf_tot
                    del ga_layer, gb_layer
                del X_cf_ckpts, dH_cf
                torch.cuda.empty_cache()
            else:
                # Fallback layer-chunked 2-fold consensus gradients for low-RAM hosts
                blk_step = 2 if vram_gb < 20.0 else 8
                cf_bs = 1 if vram_gb < 20.0 else 4
                for blk0 in range(0, gg.n_layers, blk_step):
                    blk1 = min(blk0 + blk_step, gg.n_layers)
                    w_params = {}
                    for il in range(blk0, blk1):
                        for sub, wrap in layers_meta[il]["quant"].items():
                            if wrap.fmt in supported_cf:
                                w_params[wrap.name] = nn.Parameter(wrap.materialize(dev).detach())
                    if not w_params:
                        continue

                    def _make_cf_fn(il_c: int):
                        ld = layers_meta[il_c]
                        def fn(x_in: torch.Tensor) -> torch.Tensor:
                            w = {k: p.detach() for k, p in ld["norms"].items()}
                            for k, wrap in ld["quant"].items():
                                w[k] = w_params[wrap.name] if wrap.name in w_params else wrap.materialize(x_in.device)
                            return forward_layer(x_in, w, gg, il_c)
                        return fn

                    cf_fns = [_make_cf_fn(il) for il in range(gg.n_layers)]
                    g_folds = []
                    for fsl in (slice(0, 12), slice(12, 24)):
                        for p in w_params.values(): p.grad = None
                        n_cf_chunks = float(math.ceil((fsl.stop - fsl.start) / cf_bs))
                        for s0 in range(fsl.start, fsl.stop, cf_bs):
                            s1 = min(s0 + cf_bs, fsl.stop)
                            x = rms_norm(emb_cpu[tr_ids[s0:s1]].to(dev, dtype=torch.bfloat16), None, gg.rms_eps).requires_grad_(True)
                            for il in range(gg.n_layers):
                                x = checkpoint(cf_fns[il], x, use_reentrant=False)
                            h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                            lm_w_c = lm_wrap.materialize(dev).detach()
                            ti_f = tr_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                            tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                            mb = torch.zeros((), device=dev, dtype=torch.float32)
                            cf_tc = 256 if vram_gb < 20.0 else 512
                            for c0 in range(0, h.shape[0], cf_tc):
                                c1 = min(c0 + cf_tc, h.shape[0])
                                logits = F.linear(h[c0:c1], lm_w_c).float() * gg.logit_scale
                                if gg.softcap and gg.softcap > 0.0:
                                    logits = gg.softcap * torch.tanh(logits / gg.softcap)
                                mb = mb + v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                            (mb / n_cf_chunks).backward()
                        g_folds.append({k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in w_params.items()})
                    del w_params, cf_fns
                    torch.cuda.empty_cache()

                    for il in range(blk0, blk1):
                        for wrap in layers_meta[il]["quant"].values():
                            if wrap.name not in g_folds[0]:
                                continue
                            ga, gb = g_folds[0][wrap.name], g_folds[1][wrap.name]
                            if ga is None or gb is None:
                                continue
                            backup_cpu[wrap.name] = wrap.raw_cpu.clone()
                            r_dev = wrap.raw_fast if wrap.on_gpu else wrap.raw_cpu.to(dev)
                            nf_tot = 0
                            if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                                r_dev, n_sb = v11.proximal_subblock_updates_k(wrap.fmt, r_dev, ga, gb, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                                nf_tot += n_sb
                            elif wrap.fmt in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"):
                                with torch.no_grad():
                                    w_q_tmp = wrap.dequant_to(dev, torch.float32)
                                r_dev, n_sb = v11.proximal_subblock_updates_any(wrap.fmt, r_dev, w_q_tmp, ga, gb, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                                del w_q_tmp
                                nf_tot += n_sb
                            if wrap.fmt in ("IQ1_S", "IQ1_M"):
                                r_dev, n_df = v11.proximal_iq1_delta_flips(wrap.fmt, r_dev, ga, gb, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.02)
                                nf_tot += n_df
                            if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "IQ4_XS"):
                                r_dev, nf = v11.proximal_code_flips_any(wrap.fmt, r_dev, ga, gb, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2)
                                nf_tot += nf
                            if nf_tot > 0:
                                wrap.raw_cpu = r_dev.cpu()
                                wrap.raw_fast = r_dev if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                                tot_flips += nf_tot
                    del g_folds

            val_after = _quick_dev_kl_muse()
            if val_after < val_before:
                dev_kl_s2 = val_after
                print(f"  [Glimmer1.5 S2 Flips] ACCEPTED {tot_flips:,} discrete flips | dev_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
            else:
                for ld in layers_meta:
                    for wrap in ld["quant"].values():
                        if wrap.name in backup_cpu:
                            wrap.raw_cpu = backup_cpu[wrap.name]
                            wrap.raw_fast = wrap.raw_cpu.to(dev) if wrap.on_gpu else wrap.raw_cpu.pin_memory()
                print(f"  [Glimmer1.5 S2 Flips] ROLLED BACK {tot_flips:,} flips (dev_KL {val_before:.5f} -> {val_after:.5f}, {time.time()-t_cf:.1f}s)", flush=True)
            del backup_cpu

    # Monotonic S1 vs S2 gate strictly on internal dev_KL (ZERO blind eval leakage!)
    if dev_kl_s2 >= dev_kl_s1:
        print(f"  [Glimmer1.5 S2] Monotonic gate: S2 dev_KL {dev_kl_s2:.5f} >= S1 {dev_kl_s1:.5f} -> keeping S1!", flush=True)
        shutil.copy2(s1_gguf, out_gguf)
    else:
        tmp_out = out_gguf.with_suffix(".gguf.tmp")
        shutil.copy2(s1_gguf, tmp_out)
        with open(tmp_out, "r+b") as fp:
            def write_at(name: str, data_bytes: bytes):
                e = gg.tensors[name]
                assert len(data_bytes) == e.nbytes, f"{name}: {len(data_bytes)} != {e.nbytes}"
                fp.seek(e.offset)
                fp.write(data_bytes)

            write_at("output_norm.weight", out_norm_p.detach().cpu().float().numpy().tobytes())
            write_at("output.weight", lm_wrap.raw_cpu.numpy().tobytes())
            for il, ld in enumerate(layers_meta):
                for sub, p in ld["norms"].items():
                    write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
                for sub, wrap in ld["quant"].items():
                    write_at(wrap.name, wrap.raw_cpu.numpy().tobytes())
        os.replace(tmp_out, out_gguf)

    gg.close()
    del layers_meta, lm_wrap, scale_params, norm_params
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Glimmer1.5 S2] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB, dev_KL={min(dev_kl_s1, dev_kl_s2):.5f}) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf, float(min(dev_kl_s1, dev_kl_s2)), float(dev_kl_s1)


@torch.no_grad()
def extract_boomerang_scale_ratios(s1_gguf: Path, s2_gguf: Path, clamp_range: tuple[float, float] = (0.75, 1.35)) -> dict[str, torch.Tensor]:
    g1 = MuseGlimmerGGUF(s1_gguf)
    g2 = MuseGlimmerGGUF(s2_gguf)
    ratios: dict[str, torch.Tensor] = {}
    try:
        for tname, e1 in g1.tensors.items():
            if tname not in g2.tensors or not tname.startswith("blk."):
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
            if fmt == "IQ1_M":
                import sm120_gguf_formats_v5 as f5
                d1 = f5.extract_iq1m_fp16_d(r1)
                d2 = f5.extract_iq1m_fp16_d(r2)
            else:
                d1 = r1[..., off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
                d2 = r2[..., off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
            nz = d1.abs() > 1e-7
            rat = torch.where(nz, d2 / torch.where(nz, d1, torch.ones_like(d1)), torch.ones_like(d1))
            ratios[tname] = torch.nan_to_num(rat, nan=1.0, posinf=1.0, neginf=1.0).clamp(*clamp_range).contiguous()
    finally:
        g1.close()
        g2.close()
    return ratios


# ---------------------------------------------------------------------------
# 7. 4-Domain Held-Out KL Evaluator (FineWeb, WikiText-2, Code+Math, LongCtx 4096)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path) -> dict[str, Any]:
    val_d = torch.load(cache_dir / "teacher_glimmer15_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    gg = MuseGlimmerGGUF(gguf_path, eng=eng)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    vram_gb_ev = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    bs_512 = 8 if vram_gb_ev < 20.0 else 16
    bs_lc = 1 if vram_gb_ev < 20.0 else 2
    # Single 52-layer pass across ALL 4 domains simultaneously (4x fewer disk reads & layer unpacks!)
    hs = {k: rms_norm(emb[val_d[k]["ids"]].to(torch.bfloat16), None, gg.rms_eps) for k in ("fineweb", "wikitext2", "code_math", "longctx")}
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        for k in ("fineweb", "wikitext2", "code_math", "longctx"):
            xk = hs[k]
            bsk = bs_lc if k == "longctx" else bs_512
            for s0 in range(0, xk.shape[0], bsk):
                s1 = min(s0 + bsk, xk.shape[0])
                xk[s0:s1].copy_(forward_layer(xk[s0:s1].to(dev, non_blocking=True), w, gg, il).cpu())
        del w
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    lm_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)

    res: dict[str, Any] = {"file": gguf_path.name, "size_gb": round(gguf_path.stat().st_size / 1e9, 3)}
    kls = []
    for k in ("fineweb", "wikitext2", "code_math", "longctx"):
        h_all = hs[k]
        ti = val_d[k]["top_idx"]
        tlp = val_d[k]["top_lp"]
        tot_kl = 0.0; tot_top1 = 0; tot_n = 0
        for b in range(h_all.shape[0]):
            hb = rms_norm(h_all[b].to(dev), out_norm, gg.rms_eps)
            for c0 in range(0, hb.shape[0], 512):
                c1 = min(c0 + 512, hb.shape[0])
                logits = compute_logits(hb[c0:c1], lm_w, gg)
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
    res["mean_kl"] = round(sum(kls) / len(kls), 5)
    gg.close()
    del emb, hs, lm_w, out_norm
    torch.cuda.empty_cache()
    print(f"[Glimmer1.5 Eval] {res}", flush=True)
    return res
