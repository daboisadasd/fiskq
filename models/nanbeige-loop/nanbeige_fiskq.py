"""
FiskQ (Fisher-Knapsack Quantization) V15 Engine for Looped & Standard Llama-Style Transformers
(e.g. Nanbeige/Nanbeige4.3-3B with num_loops=2, skip_loop_final_norm=False, LLAMA_ROPE_TYPE_NORM).

Exact 1-to-1 match to upstream ggml-org/llama.cpp `src/models/nanbeige.cpp` & `src/llama-model.cpp`:
  - Interleaved RoPE (`LLAMA_ROPE_TYPE_NORM`, consecutive pairs (2i, 2i+1))
  - Physical layer sharing across `num_loops` loops with inter-loop `output_norm` when `!skip_loop_final_norm`
  - Standard pre-norm GQA attention + SwiGLU FFN + untied (or tied) LM head

Includes ALL proven FiskQ V15 quality upgrades + strict 3-way data hygiene (zero eval/WT2 leak):
  - Stage 0: Coherent multi-loop reverse-mode MC KL-Fisher (sums g_loop0 + g_loop1 per probe BEFORE squaring!)
             + exact empirical per-format dKL + Lagrange MCKP allocator
  - Stage 1: Exact Dual-Loop Coupled SplitHessian (H_loop0 + H_loop1) + GPTAQ + Channel Smoothing
             + lossless SwiGLU up<->down equalization + Qronos/IQ-Qronos + V15 Diophantine superblock d-refit
  - Stage 2: 100% GPU-resident end-to-end looped KL recovery (F07 tail16 + 0.15 RKL + V12 hidden-state taps
             at Loop-0 & Loop-1 milestones + Proximal Scale Anchor + Scale Soup EMA)
             + strictly internal-dev-gated 2-fold consensus sub-block (sc, m) & discrete integer code flips
             + FiskQ-Boomerang (V12) on sub-4-bit tiers with monotonic internal-dev rollback gating.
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
for _p in (
    str(BASE_DIR),
    str(CODE_DIR),
    str(CODE_DIR / "fiskq" / "engine"),
    str(_SIBLING_LLAMA) if _SIBLING_LLAMA is not None else "",
    os.environ.get("LLAMA_CPP_GGUF_PY", ""),
    str(Path.home() / "llama.cpp" / "gguf-py"),
    "/content/llama.cpp/gguf-py",
):
    if _p and _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from fiskq import hf_factory
from fiskq import v11_upgrades as v11
from fiskq.engine import nvrtc_nvfp4 as nv4

if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability(0)
    _vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Nanbeige] GPU={torch.cuda.get_device_name(0)} (sm_{_cap[0]}{_cap[1]}, {_vram:.1f} GiB)", flush=True)

import gguf
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_gguf_qwen4_formats as q4f

torch.set_float32_matmul_precision("high")
QK_K = 256

# Bottom-up tier ladder calibrated for Nanbeige4.3-3B (8.344 GB BF16, official Q4_K_M = 2.794 GB, Q6_K = 3.723 GB)
NANBEIGE_3B_TIERS = {
    "IQ3_XXS": {"target_gb": 1.95, "k_only": False, "nvfp4": False, "boomerang": True},   # Ultra-compact <2 GB
    "IQ3_S":   {"target_gb": 2.20, "k_only": False, "nvfp4": False, "boomerang": True},   # 4 GB VRAM sweet spot
    "IQ4_XS":  {"target_gb": 2.45, "k_only": False, "nvfp4": False, "boomerang": False},  # 340 MB smaller than official Q4_K_M
    "Q4_K_XL": {"target_gb": 2.75, "k_only": True,  "nvfp4": False, "boomerang": False},  # Pure K-quant (44 MB smaller than official QAD+RL-QAT Q4_K_M!)
    "NVFP4":   {"target_gb": 2.85, "k_only": False, "nvfp4": True,  "boomerang": False},  # Native Blackwell FP4 Tensor Core tier
    "Q5_K_XL": {"target_gb": 3.25, "k_only": True,  "nvfp4": False, "boomerang": False},  # High-precision K-quant
}
REF_BF16_GB = 8.344

DENSE_IQ_FORMATS = ["IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
DENSE_K_FORMATS  = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
ATTN_KV_FORMATS  = ["Q5_K", "Q6_K", "Q8_0"]
EMBD_FORMATS     = ["IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
EMBD_K_FORMATS   = ["Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]

QUANT_SFX = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)
NORM_SFX = ("attn_norm.weight", "ffn_norm.weight")

SB_SCALE_LAYOUT = {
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


# ---------------------------------------------------------------------------
# 1. Zero-Copy MMAP GGUF Reader & Exact Looped Forward (stock llama.cpp parity)
# ---------------------------------------------------------------------------

class NanbeigeGGUF:
    def __init__(self, path: str | Path, eng: q4f.SM120Qwen4FormatEngine | None = None):
        self.path = Path(path)
        self.eng = eng
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        self.arch = str(self.kv.get("general.architecture", "nanbeige"))
        p = self.arch
        self.n_layers = int(self.kv[f"{p}.block_count"])
        self.n_loops = int(self.kv.get(f"{p}.num_loops", 1))
        self.skip_loop_final_norm = bool(self.kv.get(f"{p}.skip_loop_final_norm", False))
        self.n_embd = int(self.kv[f"{p}.embedding_length"])
        self.n_ff = int(self.kv[f"{p}.feed_forward_length"])
        self.n_head = int(self.kv[f"{p}.attention.head_count"])
        self.n_head_kv = int(self.kv.get(f"{p}.attention.head_count_kv", self.n_head))
        self.head_dim = int(self.kv.get(f"{p}.attention.key_length", self.n_embd // self.n_head))
        self.rope_theta = float(self.kv.get(f"{p}.rope.freq_base", 10000.0))
        self.rms_eps = float(self.kv.get(f"{p}.attention.layer_norm_rms_epsilon", 1e-5))
        self.vocab_size = int(self.kv.get(f"{p}.vocab_size", 0))
        # Upstream llama-model.cpp: LLM_ARCH_NANBEIGE & LLM_ARCH_LLAMA use LLAMA_ROPE_TYPE_NORM (interleaved pairs)
        self.rope_interleaved = (self.arch in ("nanbeige", "llama"))

        self.has_output = "output.weight" in self.tensors
        self.output_name = "output.weight" if self.has_output else "token_embd.weight"
        if self.vocab_size <= 0:
            self.vocab_size = self.tensors["token_embd.weight"].shape_pt[0]

        self._rope_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _parse_header(self) -> None:
        mm = self._mm
        off = 0
        magic, _ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, off)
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

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._f.close()
        except Exception:
            pass

    def load_raw_u8(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        e = self.tensors[name]
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)
        t = torch.from_numpy(arr.copy())
        return t.to(device) if str(device) != "cpu" else t

    def load_tensor(self, name: str, device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        e = self.tensors[name]
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)
        qt = e.qtype
        if qt == int(gguf.GGMLQuantizationType.F32):
            t = torch.from_numpy(arr.view(np.float32).copy()).view(*e.shape_pt)
            return t.to(device=device, dtype=dtype)
        if qt == int(gguf.GGMLQuantizationType.F16):
            t = torch.from_numpy(arr.view(np.float16).copy()).view(*e.shape_pt)
            return t.to(device=device, dtype=dtype)
        if qt == int(gguf.GGMLQuantizationType.BF16):
            t = torch.from_numpy(arr.view(np.uint16).copy()).view(torch.bfloat16).view(*e.shape_pt)
            return t.to(device=device, dtype=dtype)
        if qt == nv4.GGML_TYPE_NVFP4:
            dev_u = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            raw_u = torch.from_numpy(arr.copy()).view(*e.shape_pt[:-1], e.shape_pt[-1] // nv4.QK_NVFP4, nv4.NVFP4_BLOCK_BYTES).to(dev_u)
            sn = nv4.scale_name_for(name)
            s2 = float(self.load_tensor(sn, device="cpu", dtype=torch.float32).item()) if sn in self.tensors else 1.0
            w = nv4.NVRTCNVFP4Engine.get(dev_u).unpack(raw_u, s2, dtype=dtype).view(*e.shape_pt)
            return w.to(device=device, dtype=dtype)
        fmt = gguf.GGMLQuantizationType(qt).name
        if fmt == "Q8_0":
            dev_u = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            raw_u = torch.from_numpy(arr.copy()).view(-1, e.shape_pt[-1] // 32, 34).to(dev_u)
            w = q4f.unpack_q8_0(raw_u).view(*e.shape_pt)
            return w.to(device=device, dtype=dtype)
        if self.eng is None:
            self.eng = q4f.SM120Qwen4FormatEngine(torch.device("cuda"))
        n_rows = 1
        for d in e.shape_pt[:-1]:
            n_rows *= d
        cols = e.shape_pt[-1]
        bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qt)]
        raw_cpu = torch.from_numpy(arr.copy()).view(n_rows, cols // bs, ts)
        if n_rows <= 32768:
            w = self.eng.unpack(fmt, raw_cpu.to(self.eng.device)).view(*e.shape_pt)
            return w.to(device=device, dtype=dtype)
        out = torch.empty((n_rows, cols), device=device, dtype=dtype)
        for r0 in range(0, n_rows, 16384):
            r1 = min(r0 + 16384, n_rows)
            wc = self.eng.unpack(fmt, raw_cpu[r0:r1].to(self.eng.device))
            out[r0:r1].copy_(wc.to(device=device, dtype=dtype))
        return out.view(*e.shape_pt)

    def rope_cos_sin(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, str(device))
        if key not in self._rope_cache:
            inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float64) / self.head_dim))
            pos = torch.arange(seq_len, device=device, dtype=torch.float64)
            freqs = torch.outer(pos, inv_freq)  # [T, head_dim//2]
            cos = freqs.cos().to(torch.float32)
            sin = freqs.sin().to(torch.float32)
            self._rope_cache[key] = (cos, sin)
        return self._rope_cache[key]


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = True) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D//2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    xf = x.float()
    if interleaved:
        # LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1)
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        o0 = x0 * c - x1 * s
        o1 = x0 * s + x1 * c
        return torch.stack((o0, o1), dim=-1).flatten(-2).to(x.dtype)
    # LLAMA_ROPE_TYPE_NEOX: split halves
    half = xf.shape[-1] // 2
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    return torch.cat((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).to(x.dtype)


def load_layer_weights(gg: NanbeigeGGUF, il: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    w: dict[str, torch.Tensor] = {}
    pfx = f"blk.{il}."
    for sub in NORM_SFX:
        w[sub] = gg.load_tensor(pfx + sub, device=device, dtype=torch.float32)
    for sub in QUANT_SFX:
        w[sub] = gg.load_tensor(pfx + sub, device=device, dtype=dtype)
    return w


def forward_attn(h: torch.Tensor, w: dict[str, torch.Tensor], gg: NanbeigeGGUF) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = h.shape
    q = F.linear(h, w["attn_q.weight"]).view(B, T, gg.n_head, gg.head_dim).transpose(1, 2)
    k = F.linear(h, w["attn_k.weight"]).view(B, T, gg.n_head_kv, gg.head_dim).transpose(1, 2)
    v = F.linear(h, w["attn_v.weight"]).view(B, T, gg.n_head_kv, gg.head_dim).transpose(1, 2)
    cos, sin = gg.rope_cos_sin(T, h.device)
    q = apply_rope(q, cos, sin, interleaved=gg.rope_interleaved)
    k = apply_rope(k, cos, sin, interleaved=gg.rope_interleaved)
    if gg.n_head_kv != gg.n_head:
        rep = gg.n_head // gg.n_head_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y_flat = y.transpose(1, 2).contiguous().view(B, T, gg.n_head * gg.head_dim)
    out = F.linear(y_flat, w["attn_output.weight"])
    return out, y_flat


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: NanbeigeGGUF) -> torch.Tensor:
    h = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    a_out, _ = forward_attn(h, w, gg)
    x = x + a_out
    h2 = rms_norm(x, w["ffn_norm.weight"], gg.rms_eps)
    ffn = F.linear(F.silu(F.linear(h2, w["ffn_gate.weight"])) * F.linear(h2, w["ffn_up.weight"]), w["ffn_down.weight"])
    return x + ffn


@torch.no_grad()
def sanity_check_parity(bf16_gguf: Path, hf_dir: Path, prompt: str = "The capital of France is") -> list[tuple[str, float]]:
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    gg = NanbeigeGGUF(bf16_gguf)
    ids = tok.encode(prompt, add_special_tokens=True)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    x = emb[torch.tensor([ids], dtype=torch.long)].to(dev, dtype=torch.bfloat16)
    for loop_idx in range(gg.n_loops):
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            x = forward_layer(x, w, gg)
            del w
        if loop_idx < gg.n_loops - 1 and not gg.skip_loop_final_norm:
            x = rms_norm(x, out_norm, gg.rms_eps)
    h = rms_norm(x[0, -1:], out_norm, gg.rms_eps)
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    logits = F.linear(h, lm_w).float()[0]
    probs = F.softmax(logits, dim=-1)
    topv, topi = probs.topk(5)
    top5 = [(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(topv, topi)]
    print(f"[Nanbeige Parity] loops={gg.n_loops} rope_interleaved={gg.rope_interleaved} {prompt!r} -> top5={top5}", flush=True)
    gg.close()
    del emb, lm_w, out_norm
    torch.cuda.empty_cache()
    assert any("paris" in t.lower() for t, _ in top5[:3]), f"PARITY FAILED! Got {top5}"
    return top5


# ---------------------------------------------------------------------------
# 2. Leak-Free F07 FP32 Teacher Caches + Diverse Calibration (Strict 3-Way Split)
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
    """Build leak-free OpenThoughts reasoning chat train & val tensors matching Nanbeige's chat template."""
    ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
    end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    close_ids = tok.encode("</think>", add_special_tokens=False)
    end_tok = end_ids[0] if end_ids else (tok.eos_token_id or 166101)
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
        a_norm = a.replace("<|begin_of_thought|>", "<think>\n").replace("<|end_of_thought|>", "\n</think>\n\n")
        a_norm = a_norm.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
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
    tr_p = cache_dir / "teacher_nanbeige_f07_train.pt"
    va_p = cache_dir / "teacher_nanbeige_f07_val.pt"
    cal_p = cache_dir / "calib_nanbeige_multidomain_512x512.pt"

    if tr_p.exists() and va_p.exists() and cal_p.exists():
        tr_chk = torch.load(tr_p, map_location="cpu", weights_only=False)
        if "tail16" in tr_chk.get("fineweb", {}) and "chat" in tr_chk and "tap_steps" in tr_chk:
            print(f"[Nanbeige Teacher] Reusing existing V15 caches in {cache_dir}", flush=True)
            return

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    print("[Nanbeige Teacher] Streaming leak-free public corpora (FineWeb, WikiText-2, Code+Math, Diverse, Chat)...", flush=True)

    fw_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    fw_cal, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 224)
    fw_tr, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 64, skip_docs=250)
    fw_va, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 16, skip_docs=250)

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_txt = "\n\n".join([x for x in wt_ds["text"] if len(x.strip()) > 30])
    wt_ids = tok.encode(wt_txt, add_special_tokens=False)
    wt_va = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)

    cm_it = iter(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True))
    cm_cal, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 192)
    cm_tr, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 64, skip_docs=250)
    cm_va, _ = _stream_chunks(cm_it, tok, lambda r: f"{r['instruction']}\n{r['output']}", 512, 16, skip_docs=250)

    lc_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    lc_tr, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=3000)
    lc_va, _ = _stream_chunks(lc_it, tok, lambda r: r["text"], 4096, 8, skip_docs=100)
    lc_cal = lc_tr[:4].reshape(-1, 512)

    div_cal = v11.stream_diverse_calib_chunks(tok, seq_len=512, n_tool=32, n_multi=32)
    if div_cal is not None and div_cal.shape[0] > 0:
        calib = torch.cat([fw_cal, cm_cal, lc_cal, div_cal], dim=0)[:512]
    else:
        calib = torch.cat([fw_cal, cm_cal, lc_cal], dim=0)
    torch.save(calib, cal_p)

    chat_tr_meta, chat_va_meta = _stream_chat_chunks(tok, seq_len=512, n_tr=32, n_va=16)

    dev = torch.device("cuda")
    gg = NanbeigeGGUF(bf16_gguf)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)

    tr_doms = {"fineweb": fw_tr, "code_math": cm_tr, "longctx": lc_tr, "chat": chat_tr_meta["ids"]}
    va_doms = {"fineweb": fw_va, "wikitext2": wt_va, "code_math": cm_va, "longctx": lc_va, "chat": chat_va_meta["ids"]}
    bs_t = 8

    total_steps = gg.n_layers * gg.n_loops
    # V12 hidden-state distillation taps across BOTH loops (quarter, end-loop-0, three-quarter, end-loop-1)
    tap_steps = sorted(set([
        max(0, total_steps // 4 - 1),
        max(0, gg.n_layers - 1),
        max(0, (3 * total_steps) // 4 - 1),
        total_steps - 1,
    ]))
    tap_set = set(tap_steps)
    tr_states = {k: emb[v].to(torch.bfloat16) for k, v in tr_doms.items()}
    va_states = {k: emb[v].to(torch.bfloat16) for k, v in va_doms.items()}
    tr_taps: dict[str, dict[int, torch.Tensor]] = {"fineweb": {}, "code_math": {}}

    for loop_idx in range(gg.n_loops):
        for il in range(gg.n_layers):
            step_idx = loop_idx * gg.n_layers + il
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for k, x in tr_states.items():
                bs_cur = 1 if k == "longctx" else bs_t
                for s0 in range(0, x.shape[0], bs_cur):
                    s1 = min(s0 + bs_cur, x.shape[0])
                    x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg).cpu())
                if step_idx in tap_set and k in tr_taps:
                    tr_taps[k][step_idx] = x.clone()
            for k, x in va_states.items():
                bs_cur = 1 if k == "longctx" else bs_t
                for s0 in range(0, x.shape[0], bs_cur):
                    s1 = min(s0 + bs_cur, x.shape[0])
                    x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg).cpu())
            del w
            if (step_idx + 1) % 11 == 0 or step_idx == total_steps - 1:
                print(f"  [Nanbeige Teacher] step {step_idx+1:02d}/{total_steps} (loop {loop_idx}, L{il:02d}) ({time.time()-t0:.1f}s)", flush=True)
        if loop_idx < gg.n_loops - 1 and not gg.skip_loop_final_norm:
            for st_map in (tr_states, va_states):
                for k, x in st_map.items():
                    bs_cur = 1 if k == "longctx" else bs_t
                    for s0 in range(0, x.shape[0], bs_cur):
                        s1 = min(s0 + bs_cur, x.shape[0])
                        x[s0:s1].copy_(rms_norm(x[s0:s1].to(dev), out_norm, gg.rms_eps).cpu())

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

    tr_out = {k: project_f07(tr_doms[k], tr_states[k], with_tail16=(k != "longctx")) for k in tr_doms}
    tr_out["chat"].update({k: chat_tr_meta[k] for k in ("weights", "lens", "close_tok", "end_tok")})
    tr_out["tap_steps"] = tap_steps
    for k in ("fineweb", "code_math"):
        tr_out[k]["hid_taps"] = {st: tr_taps[k][st] for st in tap_steps}
    del tr_taps
    va_out = {k: project_f07(va_doms[k], va_states[k], with_tail16=False) for k in va_doms}
    va_out["chat"].update({k: chat_va_meta[k] for k in ("weights", "lens", "close_tok", "end_tok")})

    torch.save(tr_out, tr_p)
    torch.save(va_out, va_p)
    gg.close()
    del emb, lm_w, out_norm, tr_states, va_states
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Nanbeige Teacher] Built V15 F07 caches (loops={gg.n_loops}, taps={tap_steps}, calib={calib.shape[0]}x512) in {(time.time()-t0)/60:.2f} min!", flush=True)


# ---------------------------------------------------------------------------
# 3. Stage 0: Coherent Multi-Loop Reverse-Mode MC KL-Fisher + MCKP Allocator
# ---------------------------------------------------------------------------

def build_sensitivity_table(bf16_gguf: Path, cache_dir: Path, out_path: Path) -> Path:
    if out_path.exists():
        tbl = json.loads(out_path.read_text(encoding="utf-8"))
        if tbl.get("exact_measured_dkl") and tbl.get("coherent_loop_fisher") and len(tbl.get("tensors", {})) >= 100:
            print(f"[Nanbeige Alloc] Reusing coherent looped MC-Fisher table ({len(tbl['tensors'])} tensors)", flush=True)
            return out_path

    t0 = time.time()
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = NanbeigeGGUF(bf16_gguf, eng=eng)
    tr_c = torch.load(cache_dir / "teacher_nanbeige_f07_train.pt", map_location="cpu", weights_only=False)
    # Train-only rows (never touch internal dev slice [-8:] or val!)
    ids = torch.cat([tr_c["fineweb"]["ids"][:10], tr_c["code_math"]["ids"][:10], tr_c["chat"]["ids"][:4]], dim=0)
    del tr_c

    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    x_in = emb[ids].to(torch.bfloat16)

    # Forward across all n_loops * n_layers logical steps, saving per-step inputs on CPU (~3.3 GB RAM total)
    n_steps = gg.n_loops * gg.n_layers
    xs_step_in: list[torch.Tensor] = []
    pre_loop_norm: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        x_cur = x_in
        for loop_idx in range(gg.n_loops):
            for il in range(gg.n_layers):
                xs_step_in.append(x_cur.clone())
                w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
                x_next = torch.empty_like(x_cur)
                for s0 in range(0, x_cur.shape[0], 4):
                    s1 = min(s0 + 4, x_cur.shape[0])
                    x_next[s0:s1].copy_(forward_layer(x_cur[s0:s1].to(dev), w, gg).cpu())
                del w
                x_cur = x_next
            if loop_idx < gg.n_loops - 1 and not gg.skip_loop_final_norm:
                pre_loop_norm[loop_idx] = x_cur.clone()
                x_norm = torch.empty_like(x_cur)
                for s0 in range(0, x_cur.shape[0], 4):
                    s1 = min(s0 + 4, x_cur.shape[0])
                    x_norm[s0:s1].copy_(rms_norm(x_cur[s0:s1].to(dev), out_norm, gg.rms_eps).cpu())
                x_cur = x_norm
        x_final = x_cur

    # Exact closed-form analytical lm_head Fisher P*(1-P) + K=4 score probes at final pre-norm hidden state
    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    n_probes = 4
    n_tok_tot = int(ids.shape[0] * ids.shape[1])
    scale_probe = 1.0 / math.sqrt(float(n_probes * n_tok_tot))
    rng = torch.Generator(device=dev).manual_seed(202901)
    n_sb32_emb = gg.n_embd // 32
    f_lm_sb32 = torch.zeros((lm_w.shape[0], n_sb32_emb), device=dev, dtype=torch.float32)
    grad_final_probes = [torch.zeros_like(x_final, dtype=torch.bfloat16) for _ in range(n_probes)]

    for b in range(ids.shape[0]):
        xb = x_final[b].to(dev, dtype=torch.bfloat16).detach().requires_grad_(True)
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
            grad_final_probes[kp][b].copy_(xb.grad.to(torch.bfloat16).cpu())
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
    del lm_w, f_lm_sb32
    torch.cuda.empty_cache()

    # Allocate Fisher accumulators per physical layer (CPU float32 -> tiny!)
    f_phys_sb32: list[dict[str, torch.Tensor]] = []
    for il in range(gg.n_layers):
        d_il = {}
        for s in QUANT_SFX:
            sh = gg.tensors[f"blk.{il}.{s}"].shape_pt
            d_il[s] = torch.zeros((sh[0], sh[1] // 32), dtype=torch.float32)
        f_phys_sb32.append(d_il)
    f_emb_sb32 = torch.zeros((emb.shape[0], gg.n_embd // 32), dtype=torch.float32)

    # Probe-by-probe coherent looped reverse-mode sweep:
    # Sums g_k(W_L) = g_k^(loop0)(W_L) + g_k^(loop1)(W_L) BEFORE squaring!
    for kp in range(n_probes):
        t_kp = time.time()
        gy_steps: list[torch.Tensor | None] = [None] * n_steps
        g_cur = grad_final_probes[kp]
        for step_idx in range(n_steps - 1, -1, -1):
            loop_idx = step_idx // gg.n_layers
            il = step_idx % gg.n_layers
            gy_steps[step_idx] = g_cur
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            g_prev = torch.empty_like(g_cur)
            for s0 in range(0, ids.shape[0], 2):
                s1 = min(s0 + 2, ids.shape[0])
                xb = xs_step_in[step_idx][s0:s1].to(dev, dtype=torch.bfloat16).detach().requires_grad_(True)
                yb = forward_layer(xb, w, gg)
                gy = g_cur[s0:s1].to(dev, dtype=torch.bfloat16)
                (yb * gy).sum().backward()
                g_prev[s0:s1].copy_(xb.grad.to(torch.bfloat16).cpu())
            del w
            g_cur = g_prev
            # Propagate through inter-loop output_norm when crossing from Loop 1 layer 0 back to Loop 0 layer 21!
            if il == 0 and loop_idx > 0 and not gg.skip_loop_final_norm:
                x_pre = pre_loop_norm[loop_idx - 1]
                g_norm_in = torch.empty_like(g_cur)
                for s0 in range(0, ids.shape[0], 2):
                    s1 = min(s0 + 2, ids.shape[0])
                    xb = x_pre[s0:s1].to(dev, dtype=torch.bfloat16).detach().requires_grad_(True)
                    yb = rms_norm(xb, out_norm, gg.rms_eps)
                    gy = g_cur[s0:s1].to(dev, dtype=torch.bfloat16)
                    (yb * gy).sum().backward()
                    g_norm_in[s0:s1].copy_(xb.grad.to(torch.bfloat16).cpu())
                g_cur = g_norm_in

        # Accumulate token_embd Fisher for probe kp
        with torch.no_grad():
            g0 = g_cur.float()  # [B, T, D]
            ids_flat = ids.reshape(-1)
            g_sb = g0.pow(2).view(-1, gg.n_embd // 32, 32).sum(dim=-1)
            f_emb_sb32.index_add_(0, ids_flat, g_sb)

        # Now compute COHERENT sum gw_total = sum_{loop} gw^(loop) per physical layer BEFORE squaring!
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            w_params = {s: nn.Parameter(w[s].detach().clone()) for s in QUANT_SFX}
            w_run = dict(w)
            w_run.update(w_params)
            for loop_idx in range(gg.n_loops):
                st = loop_idx * gg.n_layers + il
                gy_st = gy_steps[st]
                assert gy_st is not None
                for s0 in range(0, ids.shape[0], 2):
                    s1 = min(s0 + 2, ids.shape[0])
                    xb = xs_step_in[st][s0:s1].to(dev, dtype=torch.bfloat16)
                    yb = forward_layer(xb, w_run, gg)
                    gy = gy_st[s0:s1].to(dev, dtype=torch.bfloat16)
                    (yb * gy).sum().backward()
            with torch.no_grad():
                for s in QUANT_SFX:
                    gw = w_params[s].grad
                    if gw is not None:
                        f_phys_sb32[il][s].add_(gw.float().pow(2).view(w[s].shape[0], -1, 32).sum(dim=-1).cpu())
            del w, w_params, w_run
        del gy_steps, g_cur
        torch.cuda.empty_cache()
        print(f"  [Nanbeige Fisher] probe {kp+1}/{n_probes} complete ({time.time()-t_kp:.1f}s, elapsed={time.time()-t0:.1f}s)", flush=True)

    # Measure exact empirical per-format dKL for all physical layers + token_embd
    with torch.no_grad():
        e_emb = gg.tensors["token_embd.weight"]
        fmts_emb = [f for f in EMBD_FORMATS if e_emb.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
        dkl_emb = v11.measure_format_dkl_exact(eng, emb.to(dev), f_emb_sb32.to(dev), fmts_emb)
        tensors_info["token_embd.weight"] = {
            "shape": list(e_emb.shape_pt),
            "group": "embd",
            "dkl": dkl_emb,
            "bytes": {f: tensor_nbytes(e_emb.shape_pt, f) for f in fmts_emb},
        }
        nv_eng = nv4.NVRTCNVFP4Engine.get(dev)
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for s in QUANT_SFX:
                tname = f"blk.{il}.{s}"
                e = gg.tensors[tname]
                if s in ("attn_k.weight", "attn_v.weight"):
                    grp, cands = "attn_kv", ATTN_KV_FORMATS
                else:
                    grp, cands = "dense", DENSE_IQ_FORMATS
                cands = [f for f in cands if e.shape_pt[-1] % (32 if f == "Q8_0" else QK_K) == 0]
                f_dev = f_phys_sb32[il][s].to(dev)
                dkl_map = v11.measure_format_dkl_exact(eng, w[s], f_dev, cands)
                # Also measure NVFP4 exact dKL directly so MCKP automatically protects sensitive layers on NVFP4 tier!
                if e.shape_pt[-1] % nv4.QK_NVFP4 == 0:
                    _, s2_n, wq_n = nv_eng.pack_imatrix(w[s].float())
                    err_sb = (w[s].float() - wq_n.float()).pow(2).view(e.shape_pt[0], -1, 32).mean(dim=-1)
                    dkl_map["NVFP4"] = float(0.5 * (f_dev * err_sb).sum().item())
                    del wq_n
                b_map = {f: tensor_nbytes(e.shape_pt, f) for f in cands}
                if "NVFP4" in dkl_map:
                    b_map["NVFP4"] = tensor_nbytes(e.shape_pt, "NVFP4") + 64
                tensors_info[tname] = {
                    "shape": list(e.shape_pt),
                    "group": grp,
                    "fisher_g2": float(f_dev.sum().item()),
                    "dkl": dkl_map,
                    "bytes": b_map,
                }
            del w

    fixed_bytes = sum(e.nbytes for k, e in gg.tensors.items() if k not in tensors_info)
    out = {
        "model": bf16_gguf.name,
        "arch": gg.arch,
        "n_layers": gg.n_layers,
        "n_loops": gg.n_loops,
        "exact_measured_dkl": True,
        "coherent_loop_fisher": True,
        "fixed_bytes": fixed_bytes,
        "tensors": tensors_info,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    gg.close()
    del emb, out_norm, xs_step_in, pre_loop_norm, grad_final_probes, f_phys_sb32, f_emb_sb32
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Nanbeige Alloc] Saved coherent looped MC-Fisher table ({len(tensors_info)} tensors) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_path


def solve_mckp(sens_path: Path, tier_name: str, target_gb: float, k_only: bool, out_dir: Path, nvfp4: bool = False) -> Path:
    tbl = json.loads(sens_path.read_text(encoding="utf-8"))
    fixed_bytes = int(tbl["fixed_bytes"]) + 4_500_000  # GGUF header + tokenizer overhead
    budget_bytes = int(target_gb * 1e9) - fixed_bytes
    tensors = tbl["tensors"]

    opts: dict[str, list[tuple[str, int, float]]] = {}
    for k, info in tensors.items():
        grp = info["group"]
        if grp == "embd":
            allowed = EMBD_K_FORMATS if k_only else EMBD_FORMATS
            if nvfp4:
                allowed = ["Q5_K", "Q6_K", "Q8_0"]
        elif grp == "attn_kv":
            allowed = ATTN_KV_FORMATS
        elif nvfp4:
            # Allow NVFP4 + higher-precision K formats so MCKP automatically upgrades sensitive tensors!
            allowed = ["NVFP4", "Q5_K", "Q6_K", "Q8_0"]
        else:
            allowed = DENSE_K_FORMATS if k_only else DENSE_IQ_FORMATS
        cands = []
        for f in allowed:
            if f in info["dkl"] and f in info["bytes"]:
                cands.append((f, int(info["bytes"][f]), float(info["dkl"][f])))
        cands.sort(key=lambda x: x[1])
        # Pareto prune
        pruned: list[tuple[str, int, float]] = []
        for c in cands:
            if not pruned or c[2] < pruned[-1][2]:
                pruned.append(c)
        opts[k] = pruned

    names = sorted(opts.keys())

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
    print(f"  [Nanbeige Alloc:{tier_name:7s}] {tot_gb:.3f} GB (target {target_gb:.2f}) | pred_dKL={pred_d:.5f} | {counts}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ap = out_dir / f"alloc_nanbeige_{tier_name}.json"
    ap.write_text(json.dumps({"tier": tier_name, "target_gb": target_gb, "pred_gb": round(tot_gb, 4), "pred_dkl": pred_d, "counts": counts, "alloc": alloc}, indent=2), encoding="utf-8")
    return ap


# ---------------------------------------------------------------------------
# 4. Stage 1: Exact Dual-Loop Coupled Hessian CD-VP + GPTAQ + Smoothing + V15 d-Refit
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
    model_prefix: str = "Nanbeige4.3-3B-FiskQ",
    scale_mul_map: dict[str, torch.Tensor] | None = None,
    out_gguf_override: Path | None = None,
) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_gguf_override if out_gguf_override is not None else (out_dir / f"{model_prefix}-{tier_name}-S1.gguf")
    if scale_mul_map is None and out_gguf.exists() and out_gguf.stat().st_size > 500_000_000:
        print(f"[Nanbeige S1:{tier_name}] Reusing existing {out_gguf.name}", flush=True)
        return out_gguf

    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))["alloc"]
    calib = torch.load(cache_dir / "calib_nanbeige_multidomain_512x512.pt", map_location="cpu", weights_only=True)
    # 256x512 = 131K tokens x 2 loops = 262K effective layer-token samples, <1.6 GB RAM for dual streams!
    calib = calib[:256]
    n_seq = calib.shape[0]

    dev = torch.device("cuda")
    bs = 8
    has_nvfp4 = any(fmt == "NVFP4" for fmt in alloc.values())
    eng = q4f.SM120Qwen4FormatEngine(dev)
    eng.correction_passes = 3
    nv_eng = nv4.NVRTCNVFP4Engine.get(dev) if has_nvfp4 else None
    gg = NanbeigeGGUF(bf16_gguf, eng=eng)

    replace_types = {
        k: (nv4.GGML_TYPE_NVFP4 if fmt == "NVFP4" else int(getattr(gguf.GGMLQuantizationType, fmt).value))
        for k, fmt in alloc.items()
    }
    staging = out_gguf.with_suffix(".gguf.partial")
    if has_nvfp4:
        extra_scales = [nv4.scale_name_for(k) for k, fmt in alloc.items() if fmt == "NVFP4"]
        writer = nv4.NVFP4GGUFWriter(str(bf16_gguf), str(staging), replace_types, extra_scales)
    else:
        writer = b3.AsyncGGUFWriter(str(bf16_gguf), str(staging), replace_types)

    def _apply_boomerang_mul(tname: str, W_f: torch.Tensor, fmt: str) -> torch.Tensor:
        if scale_mul_map is None or tname not in scale_mul_map:
            return W_f
        mul = scale_mul_map[tname].to(device=W_f.device, dtype=torch.float32)
        qk_m = nv4.QK_NVFP4 if fmt == "NVFP4" else (32 if fmt == "Q8_0" else QK_K)
        if mul.shape == (W_f.shape[0], W_f.shape[1] // qk_m):
            return (W_f.view(W_f.shape[0], -1, qk_m) * mul.unsqueeze(-1)).view_as(W_f).contiguous()
        return W_f

    def _quant_one_tensor(fmt: str, W_eff: torch.Tensor, Hr: torch.Tensor, Hd: torch.Tensor, Heff: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None):
        HW_t = torch.matmul(W_eff, Heff)
        if hw_shift is not None:
            HW_t = HW_t + hw_shift
        if fmt in ("Q5_K", "Q6_K"):
            r, wq = v9.qronos_refine_projection(eng, fmt, W_eff, Hr, Hd, HW_t, h_cache=h_cache, refine_passes=2)
        elif fmt in v9.QRONOS_IQ_FORMATS:
            r, wq = v9.qronos_iq_alt_refine(eng, fmt, W_eff, Hr, Hd, HW_t, sweeps=_sweeps_for(fmt), refine_passes=2, h_cache=h_cache)
        else:
            r, wq = eng.quantize_cd_vp(fmt, W_eff, Hr, Hd, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache)
        if fmt in v9.V15_SUPPORTED_FORMATS:
            r, wq, _ = v9.refit_superblock_d_inplace(fmt, r, wq, Hr, HW_t, ridge=1e-2)
        return r, wq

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
        r, wq = _quant_one_tensor(fmt, W_eff, Hr, Hd, Heff, h_cache=h_cache, hw_shift=hw_shift)
        writer.write_tensor(tname, r.cpu())
        return wq

    # 1. Quantize token_embd.weight
    emb_fp = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    fmt_emb = alloc["token_embd.weight"]
    print(f"[Nanbeige S1:{tier_name}] Packing token_embd.weight -> {fmt_emb}...", flush=True)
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

    # 2. Initialize simultaneous Loop-0 and Loop-1 activation streams!
    #    For num_loops=2, pre-compute exact BF16 entry states to Loop 1 (~5s) so every layer's
    #    SplitHessian, Channel Smoothing, SwiGLU Equalization, and GPTAQ see BOTH Loop 0 AND Loop 1!
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    X_fp_loops: list[torch.Tensor] = [emb_fp[calib].to(torch.bfloat16)]
    X_q_loops: list[torch.Tensor] = [emb_q_cpu[calib].to(torch.bfloat16)]
    del emb_fp, emb_q_cpu, emb_raw_chunks
    gc.collect()

    if gg.n_loops > 1:
        t_lp = time.time()
        x_run = X_fp_loops[0].clone()
        for loop_prev in range(gg.n_loops - 1):
            for il in range(gg.n_layers):
                w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    x_run[s0:s1].copy_(forward_layer(x_run[s0:s1].to(dev), w, gg).cpu())
                del w
            if not gg.skip_loop_final_norm:
                for s0 in range(0, n_seq, bs):
                    s1 = min(s0 + bs, n_seq)
                    x_run[s0:s1].copy_(rms_norm(x_run[s0:s1].to(dev), out_norm, gg.rms_eps).cpu())
            X_fp_loops.append(x_run.clone())
            X_q_loops.append(x_run.clone())
        del x_run
        print(f"[Nanbeige S1:{tier_name}] Pre-computed {gg.n_loops}-loop coupled entry states in {time.time()-t_lp:.1f}s!", flush=True)

    # 3. Layer-by-layer Dual-Loop Coupled Quantization (V17: V<->O Hadamard + Sigma-Delta Noise Shaping!)
    for il in range(gg.n_layers):
        t_l = time.time()
        w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        # V17 Breaker #3C: Exact GL(head_dim) V <-> O Head-Space Hadamard Gauge Rotation (0 bytes, 0 ops!)
        w_fp["attn_v.weight"], w_fp["attn_output.weight"] = v11.apply_vo_hadamard(
            w_fp["attn_v.weight"], w_fp["attn_output.weight"], gg.n_head, gg.n_head_kv, gg.head_dim
        )
        w_q = dict(w_fp)

        # --- Sub-block A: Pre-Attention RMSNorm + Dual-Loop Channel Smoothing + Q/K/V ---
        acc_a = v11.SplitHessianAccumulator(gg.n_embd, dev)
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                hf = rms_norm(X_fp_loops[lp][s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
                hq = rms_norm(X_q_loops[lp][s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
                acc_a.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
        in_projs = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
        s_a, alpha_a, _ = v11.select_rmsnorm_smooth_scale(acc_a.act_var(), [w_fp[s] for s in in_projs])
        if alpha_a > 0.0:
            an_new, w_sm = v11.apply_smooth_to_weights_and_norm(w_fp["attn_norm.weight"], s_a, [w_fp[s] for s in in_projs])
            w_q["attn_norm.weight"] = an_new
            writer.write_tensor(f"blk.{il}.attn_norm.weight", v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype))
            for s, wm in zip(in_projs, w_sm):
                w_fp[s] = wm
            acc_a.apply_channel_scale(s_a)
        Hr_a, Hd_a, Heff_a, _ = acc_a.finalize(gptaq_beta=0.25)
        non_nv4 = tuple(alloc[f"blk.{il}.{s}"] for s in in_projs if alloc[f"blk.{il}.{s}"] != "NVFP4")
        hc_a = eng.prepare_projection_cache(Hr_a, non_nv4) if non_nv4 else None
        for s in in_projs:
            fmt = alloc[f"blk.{il}.{s}"]
            w_q[s] = _quant_write(f"blk.{il}.{s}", fmt, w_fp[s].float(), Hr_a, Hd_a, Heff_a, h_cache=hc_a).to(torch.bfloat16)
        del acc_a, Hr_a, Hd_a, Heff_a, hc_a

        # --- Sub-block B: Attention Output Projection (Dual-Loop Post-Attn Hessian + V17 Sigma-Delta!) ---
        d_out_in = w_fp["attn_output.weight"].shape[1]
        acc_o = v11.SplitHessianAccumulator(d_out_in, dev)
        sd_o = v11.SigmaDeltaAccumulator(gg.n_embd, d_out_in, dev)
        F_fp_loops = [torch.empty_like(X_fp_loops[lp]) for lp in range(gg.n_loops)]
        F_q_in_loops = [torch.empty((n_seq, calib.shape[1], d_out_in), dtype=torch.bfloat16) for _ in range(gg.n_loops)]
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                xf = X_fp_loops[lp][s0:s1].to(dev)
                xq = X_q_loops[lp][s0:s1].to(dev)
                hf = rms_norm(xf, w_q["attn_norm.weight"], gg.rms_eps)
                hq = rms_norm(xq, w_q["attn_norm.weight"], gg.rms_eps)
                a_f, in_f = forward_attn(hf, w_fp, gg)
                _, in_q = forward_attn(hq, w_q, gg)
                is_sec = ((s0 // bs) % 2 == 1)
                acc_o.update(in_q.reshape(-1, d_out_in), in_f.reshape(-1, d_out_in), is_second_half=is_sec)
                sd_o.update(xq - xf, in_q, is_second_half=is_sec)
                F_fp_loops[lp][s0:s1].copy_((xf + a_f).cpu())
                F_q_in_loops[lp][s0:s1].copy_(in_q.to(torch.bfloat16).cpu())
        sd_o_shift = sd_o.hw_shift(beta=0.25)
        del sd_o
        Hr_o, Hd_o, Heff_o, _ = acc_o.finalize(gptaq_beta=0.25)
        del acc_o
        w_q["attn_output.weight"] = _quant_write(
            f"blk.{il}.attn_output.weight", alloc[f"blk.{il}.attn_output.weight"],
            w_fp["attn_output.weight"].float(), Hr_o, Hd_o, Heff_o, hw_shift=sd_o_shift,
        ).to(torch.bfloat16)
        del Hr_o, Hd_o, Heff_o, sd_o_shift

        F_q_loops = [torch.empty_like(X_q_loops[lp]) for lp in range(gg.n_loops)]
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                a_q = F.linear(F_q_in_loops[lp][s0:s1].to(dev), w_q["attn_output.weight"])
                F_q_loops[lp][s0:s1].copy_((X_q_loops[lp][s0:s1].to(dev) + a_q).cpu())
        del F_q_in_loops

        # --- Sub-block C: Dense SwiGLU FFN (Dual-Loop Smoothing + SwiGLU Equalization + H37 Down) ---
        acc_f1 = v11.SplitHessianAccumulator(gg.n_embd, dev)
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                hf = rms_norm(F_fp_loops[lp][s0:s1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
                hq = rms_norm(F_q_loops[lp][s0:s1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, gg.n_embd)
                acc_f1.update(hq, hf, is_second_half=((s0 // bs) % 2 == 1))
        s_f, alpha_f, _ = v11.select_rmsnorm_smooth_scale(acc_f1.act_var(), [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]])
        if alpha_f > 0.0:
            fn_new, [wg_sm, wu_sm] = v11.apply_smooth_to_weights_and_norm(
                w_fp["ffn_norm.weight"], s_f, [w_fp["ffn_gate.weight"], w_fp["ffn_up.weight"]]
            )
            w_q["ffn_norm.weight"] = fn_new
            writer.write_tensor(f"blk.{il}.ffn_norm.weight", v11.pack_unquantized_u8(fn_new, gg.tensors[f"blk.{il}.ffn_norm.weight"].qtype))
            w_fp["ffn_gate.weight"] = wg_sm
            w_fp["ffn_up.weight"] = wu_sm
            acc_f1.apply_channel_scale(s_f)
        Hr_f1, Hd_f1, Heff_f1, _ = acc_f1.finalize(gptaq_beta=0.25)

        # Lossless Dual-Loop SwiGLU up <-> down equalization (0-ULP invariant!)
        act_sq = torch.zeros(gg.n_ff, device=dev, dtype=torch.float32)
        n_act = 0
        for lp in range(gg.n_loops):
            for s0 in range(0, min(n_seq, 64), bs):
                s1 = min(s0 + bs, min(n_seq, 64))
                hq = rms_norm(F_q_loops[lp][s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps)
                a_pre = (F.silu(F.linear(hq, w_fp["ffn_gate.weight"])) * F.linear(hq, w_fp["ffn_up.weight"])).float()
                act_sq.add_(a_pre.pow(2).sum(dim=(0, 1)))
                n_act += a_pre.shape[0] * a_pre.shape[1]
        act_rms = (act_sq / max(1, n_act)).sqrt()
        _, wu_eq, wd_eq = v11.equalize_swiglu_up_down(act_rms, w_fp["ffn_up.weight"], w_fp["ffn_down.weight"])
        w_fp["ffn_up.weight"] = wu_eq
        w_fp["ffn_down.weight"] = wd_eq

        # Quantize ffn_gate first, then run train-MSE-gated SwiGLU Multiplicative Anti-Phase Co-Quantization on ffn_up!
        fmt_fg = alloc[f"blk.{il}.ffn_gate.weight"]
        fmt_fu = alloc[f"blk.{il}.ffn_up.weight"]
        non_nv4_f = tuple(f for f in (fmt_fg, fmt_fu) if f != "NVFP4")
        hc_f = eng.prepare_projection_cache(Hr_f1, non_nv4_f) if non_nv4_f else None
        w_q["ffn_gate.weight"] = _quant_write(f"blk.{il}.ffn_gate.weight", fmt_fg, w_fp["ffn_gate.weight"].float(), Hr_f1, Hd_f1, Heff_f1, h_cache=hc_f).to(torch.bfloat16)
        if fmt_fg in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "NVFP4"):
            hq_ap_all = [
                rms_norm(F_q_loops[lp][s0:min(s0 + bs, min(n_seq, 16))].to(dev), w_q["ffn_norm.weight"], gg.rms_eps)
                for lp in range(gg.n_loops)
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
                r_b, wq_b = _quant_one_tensor(fmt_fu, W_u_base, Hr_f1, Hd_f1, Heff_f1, h_cache=hc_f)
                r_a, wq_a = _quant_one_tensor(fmt_fu, W_u_anti, Hr_f1, Hd_f1, Heff_f1, h_cache=hc_f)
                mse_b = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_b, hq_chk)
                mse_a = v11.eval_swiglu_mse(w_fp["ffn_gate.weight"], w_q["ffn_gate.weight"], w_fp["ffn_up.weight"], wq_a, hq_chk)
                if mse_a < mse_b:
                    writer.write_tensor(tname_u, r_a.cpu())
                    w_q["ffn_up.weight"] = wq_a.to(torch.bfloat16)
                else:
                    writer.write_tensor(tname_u, r_b.cpu())
                    w_q["ffn_up.weight"] = wq_b.to(torch.bfloat16)
            del hq_ap_all, hq_fit, hq_chk, alpha_ap, W_u_base, W_u_anti
        else:
            w_q["ffn_up.weight"] = _quant_write(f"blk.{il}.ffn_up.weight", fmt_fu, w_fp["ffn_up.weight"].float(), Hr_f1, Hd_f1, Heff_f1, h_cache=hc_f).to(torch.bfloat16)
        del acc_f1, Hr_f1, Hd_f1, Heff_f1, hc_f

        # Dual-Loop Post-SwiGLU Hessian for ffn_down + V17 Sigma-Delta Depth Residual Noise Shaping!
        acc_fd = v11.SplitHessianAccumulator(gg.n_ff, dev)
        sd_fd = v11.SigmaDeltaAccumulator(gg.n_embd, gg.n_ff, dev)
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                ff_b = F_fp_loops[lp][s0:s1].to(dev)
                fq_b = F_q_loops[lp][s0:s1].to(dev)
                hf = rms_norm(ff_b, w_q["ffn_norm.weight"], gg.rms_eps)
                hq = rms_norm(fq_b, w_q["ffn_norm.weight"], gg.rms_eps)
                af = (F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"])).reshape(-1, gg.n_ff)
                aq = (F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"])).reshape(-1, gg.n_ff)
                is_sec = ((s0 // bs) % 2 == 1)
                acc_fd.update(aq, af, is_second_half=is_sec)
                sd_fd.update(fq_b - ff_b, aq, is_second_half=is_sec)
        sd_fd_shift = sd_fd.hw_shift(beta=0.25)
        del sd_fd
        Hr_fd, Hd_fd, Heff_fd, _ = acc_fd.finalize(gptaq_beta=0.25)
        del acc_fd
        w_q["ffn_down.weight"] = _quant_write(
            f"blk.{il}.ffn_down.weight", alloc[f"blk.{il}.ffn_down.weight"],
            w_fp["ffn_down.weight"].float(), Hr_fd, Hd_fd, Heff_fd, hw_shift=sd_fd_shift,
        ).to(torch.bfloat16)
        del Hr_fd, Hd_fd, Heff_fd, sd_fd_shift

        # Propagate ALL loop streams forward through blk.il
        for lp in range(gg.n_loops):
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                hf = rms_norm(F_fp_loops[lp][s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps)
                hq = rms_norm(F_q_loops[lp][s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps)
                ff_f = F.linear(F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"]), w_fp["ffn_down.weight"])
                ff_q = F.linear(F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"]), w_q["ffn_down.weight"])
                X_fp_loops[lp][s0:s1].copy_((F_fp_loops[lp][s0:s1].to(dev) + ff_f).cpu())
                X_q_loops[lp][s0:s1].copy_((F_q_loops[lp][s0:s1].to(dev) + ff_q).cpu())

        del w_fp, w_q, F_fp_loops, F_q_loops
        if il % 4 == 0 or il == gg.n_layers - 1:
            print(f"  [Nanbeige S1:{tier_name}] L{il:02d}/{gg.n_layers-1} ({gg.n_loops}-loop coupled) in {time.time()-t_l:.1f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)

    # 4. Quantize output.weight with final Loop-1 post-output_norm GPTAQ Hessian
    if gg.has_output and "output.weight" in alloc:
        acc_lm = v11.SplitHessianAccumulator(gg.n_embd, dev)
        X_fp_last = X_fp_loops[-1]
        X_q_last = X_q_loops[-1]
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf_l = rms_norm(X_fp_last[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            hq_l = rms_norm(X_q_last[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs) % 2 == 1))
        Hr_lm, Hd_lm, Heff_lm, _ = acc_lm.finalize(gptaq_beta=0.25)
        lm_fp = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
        fmt_lm = alloc["output.weight"]
        # Train-gated Softmax-Shift Nullspace Centering (-u_pi) on untied output.weight (exact softmax invariance!)
        if fmt_lm not in ("Q8_0", "BF16", "F16", "F32"):
            h_lm_tr = rms_norm(X_fp_last[:2].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd)
            lm_chosen, lm_shifted, lm_pct = v11.select_softmax_nullspace_shift(
                lm_fp,
                h_lm_tr,
                lambda wc: eng.quantize_imatrix_fast(fmt_lm, wc, Hd_lm)[1],
                train_cache_path=cache_dir / "teacher_nanbeige_f07_train.pt",
            )
            if lm_shifted:
                lm_fp = lm_chosen
                print(f"[Nanbeige S1:{tier_name}] Softmax-Shift Nullspace (-u_pi) ACCEPTED on output.weight ({fmt_lm}, {lm_pct:+.2f}% train LM-head KL)", flush=True)
            del h_lm_tr
        lm_chunks = []
        hc_lm = eng.prepare_projection_cache(Hr_lm, (fmt_lm,))
        for r0 in range(0, lm_fp.shape[0], 16384):
            r1 = min(r0 + 16384, lm_fp.shape[0])
            W_c = lm_fp[r0:r1].to(dev, dtype=torch.float32)
            rc, _ = _quant_one_tensor(fmt_lm, W_c, Hr_lm, Hd_lm, Heff_lm, h_cache=hc_lm)
            lm_chunks.append(rc.cpu())
        writer.write_tensor("output.weight", torch.cat(lm_chunks, dim=0))
        del acc_lm, Hr_lm, Hd_lm, Heff_lm, lm_fp, lm_chunks, hc_lm

    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    del X_fp_loops, X_q_loops, out_norm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Nanbeige S1:{tier_name}] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 5. Stage 2: GPU-Resident End-to-End Looped KL Recovery + Scale Soup + Dev-Gated Flips
# ---------------------------------------------------------------------------

def fold_scales_into_raw(raw_u8: torch.Tensor, fmt: str, s_d: torch.Tensor, s_dm: torch.Tensor | None = None) -> torch.Tensor:
    layout = SB_SCALE_LAYOUT.get(fmt)
    if layout is None:
        return raw_u8
    off_d, off_dm = layout
    out = raw_u8.clone().contiguous()
    flat = out.view(-1, out.shape[-1])
    sf = s_d.reshape(-1).float()
    d_old = flat[:, off_d : off_d + 2].contiguous().view(torch.float16).squeeze(-1).float()
    d_new = (d_old * sf).clamp(-65504.0, 65504.0).to(torch.float16)
    flat[:, off_d : off_d + 2] = d_new.contiguous().view(torch.uint8).view(-1, 2)
    if off_dm is not None:
        sm = s_dm.reshape(-1).float() if s_dm is not None else sf
        dm_old = flat[:, off_dm : off_dm + 2].contiguous().view(torch.float16).squeeze(-1).float()
        dm_new = (dm_old * sm).clamp(-65504.0, 65504.0).to(torch.float16)
        flat[:, off_dm : off_dm + 2] = dm_new.contiguous().view(torch.uint8).view(-1, 2)
    return out


class _ApplyScale1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w_blk: torch.Tensor, s_d: torch.Tensor, shape_pt: tuple[int, ...]):
        sd_c = s_d.clamp(0.5, 2.0)
        # Multiply in FP32 to eliminate the BF16 deadzone around 1.0 ([0.998, 1.0039] -> 1.0)!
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
    @staticmethod
    def forward(ctx, wp_blk: torch.Tensor, wn_blk: torch.Tensor, s_d: torch.Tensor, s_dm: torch.Tensor, shape_pt: tuple[int, ...]):
        sd_c = s_d.clamp(0.5, 2.0).unsqueeze(-1)
        sm_c = s_dm.clamp(0.5, 2.0).unsqueeze(-1)
        # Multiply in FP32 to eliminate the BF16 deadzone around 1.0 ([0.998, 1.0039] -> 1.0)!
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


class QuantWeightWrapper:
    def __init__(self, name: str, fmt: str, raw_cpu: torch.Tensor, shape_pt: tuple[int, ...], device: torch.device, eng: q4f.SM120Qwen4FormatEngine, keep_on_gpu: bool, scale2: float = 1.0):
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
        self.nv_gran = 16 if fmt == "NVFP4" else self.qk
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

    @torch.no_grad()
    def materialize_detached(self, device: torch.device) -> torch.Tensor:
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
        chunk = 8192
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
        if self.s_d is None:
            return
        use_split = (self.s_dm is not None)
        dw_2d = dw_buf.reshape(self.n_rows, self.cols)
        n_sb = self.cols // self.qk
        g_sd = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32)
        g_sm = torch.empty((self.n_rows, n_sb), device=device, dtype=torch.float32) if use_split else None
        for r0 in range(0, self.n_rows, 8192):
            r1 = min(r0 + 8192, self.n_rows)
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
        self.s_d.grad = g_sd if self.s_d.grad is None else (self.s_d.grad + g_sd)
        if use_split and g_sm is not None:
            g_sm = g_sm.view_as(self.s_dm)
            g_sm.mul_((self.s_dm >= 0.5) & (self.s_dm <= 2.0))
            self.s_dm.grad = g_sm if self.s_dm.grad is None else (self.s_dm.grad + g_sm)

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
            if use_split:
                _, wp, wn = self.eng.unpack_scaled_bf16_any(self.fmt, raw_g, want_components=True)
                wp_blk = wp.view(*self.shape_pt[:-1], self.cols // self.qk, self.qk)
                wn_blk = wn.view(*self.shape_pt[:-1], self.cols // self.qk, self.qk)
            else:
                w = q4f.unpack_q8_0(raw_g).to(torch.bfloat16) if self.fmt == "Q8_0" else self.eng.unpack_scaled_bf16_any(self.fmt, raw_g)[0]
                w_blk = w.view(*self.shape_pt[:-1], self.cols // self.qk, self.qk)
        if use_split:
            return _ApplyScale2Fn.apply(wp_blk, wn_blk, self.s_d, self.s_dm, self.shape_pt)
        if self.s_d is None:
            return w_blk.view(*self.shape_pt)
        return _ApplyScale1Fn.apply(w_blk, self.s_d, self.shape_pt)


def run_stage2_tier(
    s1_gguf: Path,
    cache_dir: Path,
    out_gguf: Path,
    steps: int = 40,
    lr_scale: float = 8e-5,
    lr_norm: float = 2e-5,
    grad_accum: int = 8,
    micro_bs: int = 2,
    code_flips: bool = True,
    hid_weight: float = 0.08,
    prox_l2: float = 0.05,
) -> tuple[Path, float, float]:
    t0 = time.time()
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = NanbeigeGGUF(s1_gguf, eng=eng)

    # Strict 3-way data hygiene: ONLY load train cache; carve disjoint internal dev_gate from train tail!
    # Reported eval/blind caches are NEVER loaded or referenced in Stage 2!
    tr_d = torch.load(cache_dir / "teacher_nanbeige_f07_train.pt", map_location="cpu", weights_only=False)
    n_fw_dev = min(8, max(2, tr_d["fineweb"]["ids"].shape[0] // 8))
    n_cm_dev = min(8, max(2, tr_d["code_math"]["ids"].shape[0] // 8))
    n_lc_dev = min(2, max(1, tr_d["longctx"]["ids"].shape[0] // 4)) if "longctx" in tr_d else 0
    dev_gate: dict[str, dict[str, torch.Tensor]] = {
        "fineweb": {k: v[-n_fw_dev:] for k, v in tr_d["fineweb"].items() if isinstance(v, torch.Tensor)},
        "code_math": {k: v[-n_cm_dev:] for k, v in tr_d["code_math"].items() if isinstance(v, torch.Tensor)},
    }
    if n_lc_dev > 0:
        dev_gate["longctx"] = {k: v[-n_lc_dev:] for k, v in tr_d["longctx"].items() if isinstance(v, torch.Tensor)}

    fw_tr_n = tr_d["fineweb"]["ids"].shape[0] - n_fw_dev
    cm_tr_n = tr_d["code_math"]["ids"].shape[0] - n_cm_dev
    tr_ids = torch.cat([tr_d["fineweb"]["ids"][:fw_tr_n], tr_d["code_math"]["ids"][:cm_tr_n]], dim=0)
    tr_ti = torch.cat([tr_d["fineweb"]["top_idx"][:fw_tr_n], tr_d["code_math"]["top_idx"][:cm_tr_n]], dim=0)
    tr_tlp = torch.cat([tr_d["fineweb"]["top_lp"][:fw_tr_n], tr_d["code_math"]["top_lp"][:cm_tr_n]], dim=0)
    tr_t16 = (
        torch.cat([tr_d["fineweb"]["tail16"][:fw_tr_n], tr_d["code_math"]["tail16"][:cm_tr_n]], dim=0)
        if ("tail16" in tr_d["fineweb"] and "tail16" in tr_d["code_math"]) else None
    )
    tr_hid_taps: dict[int, torch.Tensor] | None = None
    if hid_weight > 0.0 and "hid_taps" in tr_d["fineweb"] and "hid_taps" in tr_d["code_math"]:
        tr_hid_taps = {
            st: torch.cat([tr_d["fineweb"]["hid_taps"][st][:fw_tr_n], tr_d["code_math"]["hid_taps"][st][:cm_tr_n]], dim=0)
            for st in tr_d.get("tap_steps", [])
            if st in tr_d["fineweb"]["hid_taps"] and st in tr_d["code_math"]["hid_taps"]
        }
    lc_tr = None
    if "longctx" in tr_d and tr_d["longctx"]["ids"].shape[0] > n_lc_dev:
        lc_tr = {k: (v[:-n_lc_dev] if isinstance(v, torch.Tensor) else v) for k, v in tr_d["longctx"].items()}
    chat_tr = None
    if "chat" in tr_d:
        n_ch_dev = min(4, max(1, tr_d["chat"]["ids"].shape[0] // 8))
        chat_tr = {k: (v[:-n_ch_dev] if isinstance(v, torch.Tensor) else v) for k, v in tr_d["chat"].items()}

    emb_cpu = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm_p = nn.Parameter(gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32))
    scale_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [out_norm_p]

    e_lm = gg.tensors[gg.output_name]
    fmt_lm = "NVFP4" if e_lm.qtype == nv4.GGML_TYPE_NVFP4 else gguf.GGMLQuantizationType(e_lm.qtype).name
    lm_qk = nv4.QK_NVFP4 if fmt_lm == "NVFP4" else (32 if fmt_lm == "Q8_0" else QK_K)
    lm_raw = gg.load_raw_u8(gg.output_name, device="cpu").view(*e_lm.shape_pt[:-1], e_lm.shape_pt[-1] // lm_qk, -1)
    lm_wrap = QuantWeightWrapper(gg.output_name, fmt_lm, lm_raw, e_lm.shape_pt, dev, eng, keep_on_gpu=False)
    if lm_wrap.s_d is not None:
        scale_params.append(lm_wrap.s_d)
    if lm_wrap.s_dm is not None:
        scale_params.append(lm_wrap.s_dm)

    layers_meta: list[dict[str, Any]] = []
    for il in range(gg.n_layers):
        ld: dict[str, Any] = {"quant": {}, "norms": {}}
        for sub in NORM_SFX:
            p = nn.Parameter(gg.load_tensor(f"blk.{il}.{sub}", device=dev, dtype=torch.float32))
            ld["norms"][sub] = p
            norm_params.append(p)
        for sub in QUANT_SFX:
            tname = f"blk.{il}.{sub}"
            e = gg.tensors[tname]
            fmt_n = "NVFP4" if e.qtype == nv4.GGML_TYPE_NVFP4 else gguf.GGMLQuantizationType(e.qtype).name
            qk = nv4.QK_NVFP4 if fmt_n == "NVFP4" else (32 if fmt_n == "Q8_0" else QK_K)
            raw = gg.load_raw_u8(tname, device="cpu").view(*e.shape_pt[:-1], e.shape_pt[-1] // qk, -1)
            s2 = float(gg.load_tensor(nv4.scale_name_for(tname), device="cpu", dtype=torch.float32).item()) if fmt_n == "NVFP4" else 1.0
            wrap = QuantWeightWrapper(tname, fmt_n, raw, e.shape_pt, dev, eng, keep_on_gpu=True, scale2=s2)
            ld["quant"][sub] = wrap
            if wrap.s_d is not None:
                scale_params.append(wrap.s_d)
            if wrap.s_dm is not None:
                scale_params.append(wrap.s_dm)
            if wrap.s_t is not None:
                scale_params.append(wrap.s_t)
        layers_meta.append(ld)

    print(
        f"[Nanbeige S2] Ready in {time.time()-t0:.1f}s | GPU-resident 100% ({torch.cuda.memory_allocated(dev)/1e9:.2f} GB VRAM) | "
        f"scales={sum(p.numel() for p in scale_params)/1e6:.2f}M | loops={gg.n_loops}",
        flush=True,
    )

    def make_layer_fn(il: int):
        ld = layers_meta[il]
        def fn(x_in: torch.Tensor) -> torch.Tensor:
            w = {}
            for k, p in ld["norms"].items():
                w[k] = p
            for k, wrap in ld["quant"].items():
                w[k] = wrap.materialize(x_in.device)
            return forward_layer(x_in, w, gg)
        return fn

    layer_fns = [make_layer_fn(il) for il in range(gg.n_layers)]

    @torch.no_grad()
    def _quick_dev_kl(return_parts: bool = False):
        parts: dict[str, float] = {}
        lm_w_v = lm_wrap.materialize_detached(dev)
        for dom in ("fineweb", "code_math", "longctx"):
            if dom not in dev_gate:
                continue
            ids_v = dev_gate[dom]["ids"]
            bs_v = 1 if dom == "longctx" else 4
            d_kl = 0.0
            for s0 in range(0, ids_v.shape[0], bs_v):
                s1 = min(s0 + bs_v, ids_v.shape[0])
                x = emb_cpu[ids_v[s0:s1]].to(dev, dtype=torch.bfloat16)
                for lp in range(gg.n_loops):
                    for il in range(gg.n_layers):
                        x = layer_fns[il](x)
                    if lp < gg.n_loops - 1 and not gg.skip_loop_final_norm:
                        x = rms_norm(x, out_norm_p, gg.rms_eps)
                h = rms_norm(x, out_norm_p, gg.rms_eps).reshape(-1, gg.n_embd)
                ti_v = dev_gate[dom]["top_idx"][s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                tlp_v = dev_gate[dom]["top_lp"][s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                for c0 in range(0, h.shape[0], 256):
                    c1 = min(c0 + 256, h.shape[0])
                    logits = F.linear(h[c0:c1], lm_w_v).float()
                    d_kl += float(v11.partitioned_kl_loss(logits, ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / (ids_v.shape[0] * ids_v.shape[1])
            parts[dom] = d_kl
        del lm_w_v
        mean_kl = sum(parts.values()) / max(1, len(parts))
        return (mean_kl, parts) if return_parts else mean_kl

    dev_kl_s1, dev_parts_s1 = _quick_dev_kl(return_parts=True)
    print(f"  [Nanbeige S2] Baseline internal dev_KL (S1) = {dev_kl_s1:.5f} ({ {k: round(v, 5) for k, v in dev_parts_s1.items()} })", flush=True)
    best_dev_kl = dev_kl_s1
    best_scales: list[torch.Tensor] | None = None
    best_norms: list[torch.Tensor] | None = None
    best_step = 0

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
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
    rng = torch.Generator().manual_seed(2026)

    def _fb_mb(ids_mb, ti_mb, tlp_mb, inv_ga: float, t16_mb=None, w_mb=None, hid_targets=None, lm_w_cached=None, lm_grad_acc=None) -> float:
        x = emb_cpu[ids_mb].to(dev, dtype=torch.bfloat16)
        x.requires_grad_(True)
        hid_loss = None
        n_taps = 0
        for lp in range(gg.n_loops):
            for il in range(gg.n_layers):
                step_idx = lp * gg.n_layers + il
                x = checkpoint(layer_fns[il], x, use_reentrant=False)
                if hid_targets is not None and step_idx in hid_targets:
                    ht = hid_targets[step_idx].to(dev, dtype=torch.float32)
                    xf = x.float()
                    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    hn = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    t_mse = (xn - hn).pow(2).mean()
                    hid_loss = t_mse if hid_loss is None else (hid_loss + t_mse)
                    n_taps += 1
            if lp < gg.n_loops - 1 and not gg.skip_loop_final_norm:
                x = rms_norm(x, out_norm_p, gg.rms_eps)
        h = rms_norm(x, out_norm_p, gg.rms_eps)

        B0, T0, D0 = h.shape
        h_flat = h.reshape(B0 * T0, D0)
        ti_flat = ti_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.long)
        tlp_flat = tlp_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32)
        t16_flat = t16_mb.reshape(B0 * T0, -1).to(dev, dtype=torch.float32) if t16_mb is not None else None
        wt_flat = w_mb.reshape(B0 * T0).to(dev, dtype=torch.float32) if w_mb is not None else None
        wt_tot = wt_flat.sum().clamp_min(1e-6) if wt_flat is not None else float(B0 * T0)

        h_leaf = h_flat.detach().requires_grad_(True)
        lm_leaf = lm_w_cached.detach().requires_grad_(lm_grad_acc is not None)
        if lm_grad_acc is not None:
            lm_leaf.grad = lm_grad_acc

        mb_val = 0.0
        for c0 in range(0, B0 * T0, 256):
            c1 = min(c0 + 256, B0 * T0)
            wc = wt_flat[c0:c1] if wt_flat is not None else None
            if wc is not None and wc.sum().item() == 0.0:
                continue
            logits = F.linear(h_leaf[c0:c1], lm_leaf).float()
            t16_c = t16_flat[c0:c1] if t16_flat is not None else None
            ckl = v11.partitioned_kl_loss(logits, ti_flat[c0:c1], tlp_flat[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
            frac = (wc.sum() / wt_tot) if wc is not None else (float(c1 - c0) / float(B0 * T0))
            chunk_loss = ckl * frac
            mb_val += float(chunk_loss.item())
            (chunk_loss * inv_ga).backward()
            del logits, ckl, chunk_loss
        del lm_leaf

        if hid_loss is not None and n_taps > 0 and hid_weight > 0.0:
            hs = hid_weight / float(n_taps)
            mb_val += float(hid_loss.item()) * hs
            if h_leaf.grad is not None:
                torch.autograd.backward([h_flat, hid_loss], [h_leaf.grad, torch.full_like(hid_loss, hs * inv_ga)])
            else:
                (hid_loss * (hs * inv_ga)).backward()
        elif h_leaf.grad is not None:
            h_flat.backward(h_leaf.grad)
        return mb_val

    for step in range(1, steps + 1):
        t_s = time.time()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(tr_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_tr["ids"].shape[0], generator=rng) if chat_tr is not None else None
        inv_ga = 1.0 / float(grad_accum)
        n_chat_ga = max(1, grad_accum // 4) if chat_tr is not None else 0
        n_ord_ga = grad_accum - n_chat_ga

        lm_w_step = lm_wrap.materialize_detached(dev)
        lm_grad_acc = torch.zeros_like(lm_w_step) if lm_wrap.s_d is not None else None
        loss_val = 0.0

        for ga in range(grad_accum):
            if lc_tr is not None and (step % 4 == 0) and ga == 0:
                li = (step // 4) % lc_tr["ids"].shape[0]
                mb_val = _fb_mb(lc_tr["ids"][li : li + 1], lc_tr["top_idx"][li : li + 1], lc_tr["top_lp"][li : li + 1], inv_ga, lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc)
            elif ga < n_ord_ga:
                offs = (torch.arange(micro_bs) + ga * micro_bs) % tr_ids.shape[0]
                idx_b = perm[offs]
                ht_mb = ({st: tb[idx_b] for st, tb in tr_hid_taps.items()} if tr_hid_taps is not None else None)
                mb_val = _fb_mb(
                    tr_ids[idx_b], tr_ti[idx_b], tr_tlp[idx_b], inv_ga,
                    t16_mb=(tr_t16[idx_b] if tr_t16 is not None else None),
                    hid_targets=ht_mb, lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            else:
                cb = min(2, micro_bs)
                coffs = (torch.arange(cb) + (ga - n_ord_ga) * cb) % chat_tr["ids"].shape[0]
                ci = chat_perm[coffs]
                t_len = min(chat_tr["ids"].shape[1], max(64, ((max(int(chat_tr["lens"][int(j)]) for j in ci) + 63) // 64) * 64))
                mb_val = _fb_mb(
                    chat_tr["ids"][ci, :t_len], chat_tr["top_idx"][ci, :t_len], chat_tr["top_lp"][ci, :t_len], inv_ga,
                    t16_mb=(chat_tr["tail16"][ci, :t_len] if "tail16" in chat_tr else None),
                    w_mb=chat_tr["weights"][ci, :t_len], lm_w_cached=lm_w_step, lm_grad_acc=lm_grad_acc,
                )
            loss_val += mb_val * inv_ga

        del lm_w_step
        if lm_grad_acc is not None:
            lm_wrap.backward_from_dw(lm_grad_acc, dev)
            del lm_grad_acc

        if not math.isfinite(loss_val) or loss_val > 10.0:
            print(f"  [Nanbeige S2] step {step:02d}/{steps} | SPIKE GUARD: {loss_val:.5f} -> skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, 1.0)
        opt.step()
        if prox_l2 > 0.0:
            lr_cur = opt.param_groups[0]["lr"]
            with torch.no_grad():
                for p in scale_params:
                    p.add_(1.0 - p, alpha=lr_cur * prox_l2)
        sched.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_scales is None:
                    ema_scales = [p.detach().cpu().clone() for p in scale_params]
                    ema_norms = [p.detach().cpu().clone() for p in norm_params]
                else:
                    for e, p in zip(ema_scales, scale_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
                    for e, p in zip(ema_norms, norm_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"  [Nanbeige S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s:.1f}s", flush=True)
        if step % 8 == 0 or step == steps:
            cur_dev, cur_parts = _quick_dev_kl(return_parts=True)
            tag = ""
            if cur_dev < best_dev_kl:
                best_dev_kl = cur_dev
                best_step = step
                best_scales = [p.detach().cpu().clone() for p in scale_params]
                best_norms = [p.detach().cpu().clone() for p in norm_params]
                tag = " *BEST*"
            print(f"    [DevCheck step {step:02d}] dev_KL={cur_dev:.5f} ({ {k: round(v, 5) for k, v in cur_parts.items()} }){tag}", flush=True)

    # Compare Scale Soup EMA vs Best single dev checkpoint (strictly on internal dev_gate!)
    if ema_scales is not None:
        with torch.no_grad():
            for p, e in zip(scale_params, ema_scales):
                p.copy_(e.to(p.device))
            for p, e in zip(norm_params, ema_norms):
                p.copy_(e.to(p.device))
        ema_dev = _quick_dev_kl()
        if best_scales is not None and best_dev_kl < ema_dev:
            with torch.no_grad():
                for p, b in zip(scale_params, best_scales):
                    p.copy_(b.to(p.device))
                for p, b in zip(norm_params, best_norms):
                    p.copy_(b.to(p.device))
            print(f"  [Nanbeige S2] Selected step {best_step} checkpoint (dev_KL={best_dev_kl:.5f} < EMA {ema_dev:.5f})", flush=True)
        else:
            print(f"  [Nanbeige S2] Selected Scale Soup EMA (dev_KL={ema_dev:.5f} <= best_single {best_dev_kl:.5f})", flush=True)
    elif best_scales is not None:
        with torch.no_grad():
            for p, b in zip(scale_params, best_scales):
                p.copy_(b.to(p.device))
            for p, b in zip(norm_params, best_norms):
                p.copy_(b.to(p.device))
    pre_fold_dev = _quick_dev_kl()
    print(f"  [Nanbeige S2] Pre-fold internal dev_KL = {pre_fold_dev:.5f}", flush=True)

    # Fold learned scales into raw bytes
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
                    if wrap.fmt == "NVFP4":
                        s_sub = wrap.s_d.detach().clamp(0.5, 2.0).cpu()
                        s_ten = float(wrap.s_t.detach().clamp(0.5, 2.0).item()) if wrap.s_t is not None else 1.0
                        wrap.raw_cpu, wrap.scale2 = nv4.fold_nvfp4_scales(wrap.raw_cpu, wrap.scale2, s_sub, s_ten)
                        wrap.raw_fast = wrap.raw_cpu.to(dev)
                        wrap.s_d = None
                        wrap.s_t = None
                    else:
                        wrap.raw_cpu = fold_scales_into_raw(
                            wrap.raw_cpu, wrap.fmt,
                            wrap.s_d.detach().clamp(0.5, 2.0).cpu(),
                            (wrap.s_dm.detach().clamp(0.5, 2.0).cpu() if wrap.s_dm is not None else None),
                        )
                        wrap.raw_fast = wrap.raw_cpu.to(dev)
                        wrap.s_d = None
                        wrap.s_dm = None

    del opt, sched, scale_params, ema_scales, ema_norms
    gc.collect()
    torch.cuda.empty_cache()

    # Strictly internal-dev-gated 2-fold consensus discrete sub-block & code flips (trunk + lm_head)
    dev_kl_s2 = _quick_dev_kl()
    print(f"  [Nanbeige S2] Post-fold internal dev_KL: {dev_kl_s1:.5f} -> {dev_kl_s2:.5f}", flush=True)

    if code_flips:
        t_cf = time.time()
        supported_cf = {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "NVFP4"}
        flip_wraps = [wrap for ld in layers_meta for wrap in ld["quant"].values() if wrap.fmt in supported_cf]
        if flip_wraps or (gg.has_output and lm_wrap.fmt in supported_cf):
            val_before = dev_kl_s2
            backup_cpu: dict[str, torch.Tensor] = {}
            tot_flips = 0
            cf_bs = 2
            _vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
            blk_step = 3 if _vram_gb < 16.0 else 6
            for blk0 in range(0, gg.n_layers, blk_step):
                blk1 = min(blk0 + blk_step, gg.n_layers)
                w_params: dict[str, nn.Parameter] = {}
                for il in range(blk0, blk1):
                    for sub, wrap in layers_meta[il]["quant"].items():
                        if wrap.fmt in supported_cf:
                            w_params[wrap.name] = nn.Parameter(wrap.materialize_detached(dev))
                if not w_params:
                    continue

                def _make_cf_fn(il_c: int):
                    ld = layers_meta[il_c]
                    def fn(x_in: torch.Tensor) -> torch.Tensor:
                        w = {k: p.detach() for k, p in ld["norms"].items()}
                        for k, wrap in ld["quant"].items():
                            w[k] = w_params[wrap.name] if wrap.name in w_params else wrap.materialize_detached(dev)
                        return forward_layer(x_in, w, gg)
                    return fn

                cf_fns = [_make_cf_fn(il) for il in range(gg.n_layers)]
                g_folds = []
                for fsl in (slice(0, 12), slice(12, 24)):
                    for p in w_params.values():
                        p.grad = None
                    n_chunks = math.ceil((fsl.stop - fsl.start) / cf_bs)
                    lm_w_c = lm_wrap.materialize_detached(dev)
                    for s0 in range(fsl.start, fsl.stop, cf_bs):
                        s1 = min(s0 + cf_bs, fsl.stop)
                        x = emb_cpu[tr_ids[s0:s1]].to(dev, dtype=torch.bfloat16)
                        x.requires_grad_(True)
                        for lp in range(gg.n_loops):
                            for il in range(gg.n_layers):
                                x = checkpoint(cf_fns[il], x, use_reentrant=False)
                            if lp < gg.n_loops - 1 and not gg.skip_loop_final_norm:
                                x = rms_norm(x, out_norm_p.detach(), gg.rms_eps)
                        h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                        ti_f = tr_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                        tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                        mb = torch.zeros((), device=dev, dtype=torch.float32)
                        for c0 in range(0, h.shape[0], 256):
                            c1 = min(c0 + 256, h.shape[0])
                            logits = F.linear(h[c0:c1], lm_w_c).float()
                            mb = mb + v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                        (mb / float(n_chunks)).backward()
                    del lm_w_c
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
                        r_dev = wrap.raw_fast
                        nf_tot = 0
                        if wrap.fmt == "NVFP4":
                            r_dev, nf = nv4.proximal_code_flips_nvfp4(r_dev, wrap.scale2, ga, gb, mu_scale=12.0, min_rel_gain=1e-2, max_frac=0.002)
                            nf_tot += nf
                        if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                            r_dev, n_sb = v11.proximal_subblock_updates_k(wrap.fmt, r_dev, ga, gb, mu_scale=12.0, min_rel_gain=1e-2, max_frac=0.003)
                            nf_tot += n_sb
                        if wrap.fmt in ("Q3_K", "Q4_K", "Q5_K"):
                            r_dev, nf = v11.proximal_code_flips_any(wrap.fmt, r_dev, ga, gb, max_flips_per_block=1, mu_scale=12.0, min_rel_gain=1e-2)
                            nf_tot += nf
                        if nf_tot > 0:
                            wrap.raw_cpu = r_dev.cpu()
                            wrap.raw_fast = r_dev
                            tot_flips += nf_tot
                del g_folds

            # Win-5 LM head discrete polish
            if gg.has_output and lm_wrap.fmt in supported_cf:
                lm_p = nn.Parameter(lm_wrap.materialize_detached(dev))
                g_lm_folds = []
                for fsl in (slice(0, 12), slice(12, 24)):
                    lm_p.grad = None
                    n_chunks = math.ceil((fsl.stop - fsl.start) / cf_bs)
                    for s0 in range(fsl.start, fsl.stop, cf_bs):
                        s1 = min(s0 + cf_bs, fsl.stop)
                        with torch.no_grad():
                            x = emb_cpu[tr_ids[s0:s1]].to(dev, dtype=torch.bfloat16)
                            for lp in range(gg.n_loops):
                                for il in range(gg.n_layers):
                                    x = layer_fns[il](x)
                                if lp < gg.n_loops - 1 and not gg.skip_loop_final_norm:
                                    x = rms_norm(x, out_norm_p.detach(), gg.rms_eps)
                            h = rms_norm(x, out_norm_p.detach(), gg.rms_eps).reshape(-1, gg.n_embd)
                        ti_f = tr_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                        tlp_f = tr_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                        for c0 in range(0, h.shape[0], 256):
                            c1 = min(c0 + 256, h.shape[0])
                            logits = F.linear(h[c0:c1], lm_p).float()
                            (v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1]) * ((c1 - c0) / float(h.shape[0] * n_chunks))).backward()
                    g_lm_folds.append(lm_p.grad.detach().cpu().clone() if lm_p.grad is not None else None)
                del lm_p
                torch.cuda.empty_cache()
                if g_lm_folds[0] is not None and g_lm_folds[1] is not None:
                    backup_cpu["output.weight"] = lm_wrap.raw_cpu.clone()
                    r_lm_new = lm_wrap.raw_cpu.clone()
                    nf_lm = 0
                    for r0 in range(0, r_lm_new.shape[0], 8192):
                        r1 = min(r0 + 8192, r_lm_new.shape[0])
                        rc = r_lm_new[r0:r1].to(dev)
                        ga_c = g_lm_folds[0][r0:r1].to(dev)
                        gb_c = g_lm_folds[1][r0:r1].to(dev)
                        if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K", "Q6_K"):
                            rc, n_sb = v11.proximal_subblock_updates_k(lm_wrap.fmt, rc, ga_c, gb_c, mu_scale=6.0, min_rel_gain=1e-2, max_frac=0.005)
                            nf_lm += n_sb
                        if lm_wrap.fmt in ("Q3_K", "Q4_K", "Q5_K"):
                            rc, nf = v11.proximal_code_flips_any(lm_wrap.fmt, rc, ga_c, gb_c, max_flips_per_block=1, mu_scale=6.0, min_rel_gain=1e-2)
                            nf_lm += nf
                        r_lm_new[r0:r1].copy_(rc.cpu())
                    if nf_lm > 0:
                        lm_wrap.raw_cpu = r_lm_new
                        lm_wrap.raw_fast = r_lm_new.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                        tot_flips += nf_lm
                del g_lm_folds

            val_after = _quick_dev_kl()
            if val_after < val_before:
                dev_kl_s2 = val_after
                print(f"  [Nanbeige S2 Flips] ACCEPTED {tot_flips:,} discrete updates | dev_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
            else:
                if "output.weight" in backup_cpu:
                    lm_wrap.raw_cpu = backup_cpu["output.weight"]
                    lm_wrap.raw_fast = lm_wrap.raw_cpu.to(dev) if lm_wrap.on_gpu else lm_wrap.raw_cpu.pin_memory()
                for ld in layers_meta:
                    for wrap in ld["quant"].values():
                        if wrap.name in backup_cpu:
                            wrap.raw_cpu = backup_cpu[wrap.name]
                            wrap.raw_fast = wrap.raw_cpu.to(dev)
                print(f"  [Nanbeige S2 Flips] ROLLED BACK {tot_flips:,} updates (dev_KL {val_before:.5f} -> {val_after:.5f}, {time.time()-t_cf:.1f}s)", flush=True)
            del backup_cpu

    # Monotonic S1 vs S2 gate (strictly internal dev_KL!)
    if dev_kl_s2 >= dev_kl_s1:
        print(f"  [Nanbeige S2] Monotonic gate: S2 dev_KL {dev_kl_s2:.5f} >= S1 {dev_kl_s1:.5f} -> keeping S1!", flush=True)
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
            if gg.has_output:
                write_at("output.weight", lm_wrap.raw_cpu.numpy().tobytes())
            for il, ld in enumerate(layers_meta):
                for sub, p in ld["norms"].items():
                    write_at(f"blk.{il}.{sub}", p.detach().cpu().float().numpy().tobytes())
                for wrap in ld["quant"].values():
                    write_at(wrap.name, wrap.raw_cpu.numpy().tobytes())
                    if wrap.fmt == "NVFP4":
                        sn = nv4.scale_name_for(wrap.name)
                        if sn in gg.tensors:
                            write_at(sn, struct.pack("<f", float(wrap.scale2)))
        os.replace(tmp_out, out_gguf)

    gg.close()
    del layers_meta, lm_wrap, norm_params
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Nanbeige S2] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB, dev_KL={min(dev_kl_s1, dev_kl_s2):.5f}) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf, float(min(dev_kl_s1, dev_kl_s2)), float(dev_kl_s1)


@torch.no_grad()
def extract_boomerang_scale_ratios(s1_gguf: Path, s2_gguf: Path, clamp_range: tuple[float, float] = (0.75, 1.35)) -> dict[str, torch.Tensor]:
    g1 = NanbeigeGGUF(s1_gguf)
    g2 = NanbeigeGGUF(s2_gguf)
    ratios: dict[str, torch.Tensor] = {}
    try:
        for tname, e1 in g1.tensors.items():
            if tname not in g2.tensors or not tname.startswith("blk.") or e1.qtype == nv4.GGML_TYPE_NVFP4:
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
            ratios[tname] = torch.nan_to_num(rat, nan=1.0, posinf=1.0, neginf=1.0).clamp(*clamp_range).contiguous()
    finally:
        g1.close()
        g2.close()
    return ratios


# ---------------------------------------------------------------------------
# 6. 100% Blind 5-Domain Held-Out Evaluator (+ Blind WikiText-2 PPL!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path) -> dict[str, Any]:
    val_d = torch.load(cache_dir / "teacher_nanbeige_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = NanbeigeGGUF(gguf_path, eng=eng)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)

    doms = ("fineweb", "wikitext2", "code_math", "longctx")
    eval_doms = list(doms) + (["chat"] if "chat" in val_d else [])
    hs = {k: emb[val_d[k]["ids"]].to(torch.bfloat16) for k in eval_doms}

    for lp in range(gg.n_loops):
        for il in range(gg.n_layers):
            w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
            for k, x in hs.items():
                bs_cur = 1 if k == "longctx" else 8
                for s0 in range(0, x.shape[0], bs_cur):
                    s1 = min(s0 + bs_cur, x.shape[0])
                    x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg).cpu())
            del w
        if lp < gg.n_loops - 1 and not gg.skip_loop_final_norm:
            for k, x in hs.items():
                bs_cur = 1 if k == "longctx" else 8
                for s0 in range(0, x.shape[0], bs_cur):
                    s1 = min(s0 + bs_cur, x.shape[0])
                    x[s0:s1].copy_(rms_norm(x[s0:s1].to(dev), out_norm, gg.rms_eps).cpu())

    lm_w = gg.load_tensor(gg.output_name, device=dev, dtype=torch.bfloat16)
    res: dict[str, Any] = {"file": gguf_path.name, "size_gb": round(gguf_path.stat().st_size / 1e9, 3)}
    kls = []
    for k in doms:
        h_all = hs[k]
        ti = val_d[k]["top_idx"]
        tlp = val_d[k]["top_lp"]
        ids_k = val_d[k]["ids"]
        tot_kl = 0.0; tot_top1 = 0; tot_n = 0
        tot_nll = 0.0; tot_nll_n = 0
        for b in range(h_all.shape[0]):
            hb = rms_norm(h_all[b].to(dev), out_norm, gg.rms_eps)
            ids_b = ids_k[b].to(dev, dtype=torch.long)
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
                if k == "wikitext2":
                    c1_n = min(c1, hb.shape[0] - 1)
                    if c1_n > c0:
                        tgt = ids_b[c0 + 1 : c1_n + 1]
                        tot_nll += float((-lp_q[: c1_n - c0].gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                        tot_nll_n += (c1_n - c0)
        res[f"{k}_kl"] = round(tot_kl / tot_n, 5)
        res[f"{k}_top1"] = round(100.0 * tot_top1 / tot_n, 2)
        if k == "wikitext2" and tot_nll_n > 0:
            res["wikitext2_ppl"] = round(math.exp(tot_nll / tot_nll_n), 4)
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
    print(f"[Nanbeige Eval] {res}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="FiskQ V15 End-to-End Looped Transformer Pipeline (Nanbeige4.3-3B)")
    ap.add_argument("--bf16-gguf", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-prefix", default="Nanbeige4.3-3B-FiskQ")
    ap.add_argument("--tiers", nargs="+", default=["IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K_XL", "NVFP4"])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--eval-baseline-gguf", nargs="*", default=[])
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    bf16_gguf = Path(args.bf16_gguf)
    hf_dir = Path(args.hf_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    cache_dir = work_dir / "caches"
    alloc_dir = work_dir / "allocs"
    stage_dir = work_dir / "stage"
    for d in (work_dir, out_dir, cache_dir, alloc_dir, stage_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not args.skip_parity:
        sanity_check_parity(bf16_gguf, hf_dir)

    build_teacher_caches(bf16_gguf, hf_dir, cache_dir)
    sens_path = build_sensitivity_table(bf16_gguf, cache_dir, alloc_dir / "nanbeige_sensitivity_table.json")

    summary_path = out_dir / "kl_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    # Optional apples-to-apples blind evaluation of official BF16 / Q4_K_M / Q6_K baselines
    for b_str in args.eval_baseline_gguf:
        bp = Path(b_str)
        if bp.exists() and bp.name not in summary:
            summary[bp.name] = evaluate_gguf_kl(bp, cache_dir)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    uploader = hf_factory.DirectHFUploader(args.hf_repo, private=(not args.public)) if args.hf_repo else None

    for tier in args.tiers:
        cfg = NANBEIGE_3B_TIERS[tier]
        alloc_path = solve_mckp(sens_path, tier, cfg["target_gb"], cfg["k_only"], alloc_dir, nvfp4=cfg.get("nvfp4", False))
        final_gguf = out_dir / f"{args.model_prefix}-{tier}.gguf"

        s1_gguf = run_stage1_tier(tier, alloc_path, bf16_gguf, cache_dir, stage_dir, model_prefix=args.model_prefix)
        s2_gguf, dev_kl_base, dev_kl_s1 = run_stage2_tier(s1_gguf, cache_dir, final_gguf, steps=args.steps)

        # FiskQ-Boomerang (V12) on sub-4-bit tiers — only trigger if S2 meaningfully moved scales over S1!
        if cfg.get("boomerang", False) and dev_kl_base < dev_kl_s1 * 0.995:
            print(f"[Nanbeige Boomerang:{tier}] Extracting d_s2/d_s1 ratios and re-running coupled Stage 1 -> Stage 2...", flush=True)
            ratios = extract_boomerang_scale_ratios(s1_gguf, s2_gguf)
            s1_b = stage_dir / f"{args.model_prefix}-{tier}-S1-boom.gguf"
            s2_b = stage_dir / f"{args.model_prefix}-{tier}-S2-boom.gguf"
            run_stage1_tier(tier, alloc_path, bf16_gguf, cache_dir, stage_dir, model_prefix=args.model_prefix, scale_mul_map=ratios, out_gguf_override=s1_b)
            _, dev_kl_boom, _ = run_stage2_tier(s1_b, cache_dir, s2_b, steps=args.steps)
            if dev_kl_boom < dev_kl_base:
                print(f"[Nanbeige Boomerang:{tier}] ACCEPTED! internal dev_KL {dev_kl_base:.5f} -> {dev_kl_boom:.5f}", flush=True)
                os.replace(s2_b, final_gguf)
            else:
                print(f"[Nanbeige Boomerang:{tier}] REJECTED (internal dev_KL {dev_kl_base:.5f} -> {dev_kl_boom:.5f}), keeping base S2.", flush=True)
                if s2_b.exists():
                    s2_b.unlink()
            if s1_b.exists():
                s1_b.unlink()

        if s1_gguf.exists():
            s1_gguf.unlink()

        ev = evaluate_gguf_kl(final_gguf, cache_dir)
        summary[tier] = ev
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if uploader is not None:
            uploader.submit_tier(final_gguf, tier, eval_dict=ev, alloc_path=alloc_path, delete_after=False)
            uploader.upload_aux_file(summary_path, "kl_summary.json")

    if uploader is not None:
        uploader.wait_all()


if __name__ == "__main__":
    main()
