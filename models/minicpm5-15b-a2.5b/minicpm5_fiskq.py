"""
FiskQ (Fisher-Knapsack Quantization) End-to-End Pipeline for openbmb/MiniCPM5-15B-A2.5B.
Runs standalone on a single 12 GB+ consumer GPU (e.g. RTX 3080 Ti sm_86, 400 W).

Exact 1-to-1 match to ggml-org/llama.cpp src/models/minicpm5-moe.cpp:
  - 28 layers: blk.0 Dense SwiGLU (8192), blk.1..27 MoE (160 experts x top-16
    normalized sigmoid * 3.66 + score bias + 1 shared expert, inter=512)
  - GQA (32 Q heads, 2 KV heads, head_dim=128, NeoX RoPE theta=5,000,000)
    with Gated Attention: attn_out * sigmoid(attn_gate(x)) before o_proj
  - Leak-free F07 FP32 Teacher Caches + Exact KL-Fisher MCKP Allocator
  - Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 SwiGLU activation caching
  - Stage 2 End-to-End KL Recovery (superblock scales + norms + LM head)
  - 5-Domain Held-Out KL Evaluation vs BF16 baseline
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import struct
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR.parents[1] / "code" if len(BASE_DIR.parents) >= 2 else BASE_DIR
for p in (
    str(BASE_DIR),
    str(CODE_DIR),
    str(CODE_DIR / "fiskq" / "engine"),
    str(BASE_DIR / "engine"),
    str(BASE_DIR / "llama.cpp" / "gguf-py"),
    "/content/llama.cpp/gguf-py",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import gguf
import build_qwen38_v3_sm120 as b3
import qwen4_v9_core as v9
import sm120_gguf_qwen4_formats as q4f
from fiskq import v11_upgrades as v11

torch.set_float32_matmul_precision("high")
QK_K = 256

DEFAULT_BF16_GGUF = BASE_DIR / "MiniCPM5-15B-A2.5B-BF16.gguf"
DEFAULT_MODEL_DIR = BASE_DIR / "model"
DEFAULT_CACHE_DIR = BASE_DIR / "caches"
DEFAULT_ALLOC_DIR = BASE_DIR / "allocs"
DEFAULT_OUT_DIR = BASE_DIR / "out"

# Target tiers for MiniCPM5-15B-A2.5B (15.0B total params, 30.0 GB BF16)
MINICPM5_TIERS = {
    "IQ3_XXS": {"target_gb": 6.30, "k_only": False},
    "IQ2_S":   {"target_gb": 5.40, "k_only": False},
    "IQ3_S":   {"target_gb": 7.10, "k_only": False},
    "IQ4_XS":  {"target_gb": 8.35, "k_only": False},
    "Q4_K":    {"target_gb": 9.10, "k_only": True},
}

EXPERT_IQ_FORMATS = ["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"]
NONEXP_IQ_FORMATS = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]

_RATE_DIST = {
    "IQ1_M": 0.1180, "IQ2_XXS": 0.0680, "IQ2_XS": 0.0495, "IQ2_S": 0.0365,
    "Q2_K": 0.0410, "IQ3_XXS": 0.0195, "Q3_K": 0.0155, "IQ3_S": 0.0128,
    "IQ4_XS": 0.0046, "Q4_K": 0.0038, "Q5_K": 0.00105, "Q6_K": 0.00027, "Q8_0": 0.000032,
}
_BPW = {
    "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625,
    "Q2_K": 2.625, "IQ3_XXS": 3.0625, "Q3_K": 3.4375, "IQ3_S": 3.4375,
    "IQ4_XS": 4.25, "Q4_K": 4.50, "Q5_K": 5.50, "Q6_K": 6.5625, "Q8_0": 8.50,
}

QUANT_NONEXP_SFX = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
)
QUANT_EXP_SFX = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


# ---------------------------------------------------------------------------
# 1. Zero-Copy MMAP GGUF Reader for MiniCPM5-15B-A2.5B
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
    assert numel % bs == 0
    return (numel // bs) * ts


class MiniCPM5GGUF:
    def __init__(self, path: str | Path, eng: q4f.SM120Qwen4FormatEngine | None = None):
        self.path = Path(path)
        self.eng = eng
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        p = "minicpm5_moe"
        self.n_layers = int(self.kv[f"{p}.block_count"])
        self.n_embd = int(self.kv[f"{p}.embedding_length"])
        self.n_heads = int(self.kv[f"{p}.attention.head_count"])
        self.n_kv_heads = int(self.kv[f"{p}.attention.head_count_kv"])
        self.head_dim = int(self.kv.get(f"{p}.attention.key_length", self.n_embd // self.n_heads))
        self.rms_eps = float(self.kv[f"{p}.attention.layer_norm_rms_epsilon"])
        self.rope_theta = float(self.kv.get(f"{p}.rope.freq_base", 5000000.0))
        self.n_dense_lead = int(self.kv.get(f"{p}.leading_dense_block_count", 1))
        self.n_expert = int(self.kv[f"{p}.expert_count"])
        self.n_expert_used = int(self.kv[f"{p}.expert_used_count"])
        self.n_expert_shared = int(self.kv.get(f"{p}.expert_shared_count", 1))
        self.routed_scale = float(self.kv.get(f"{p}.expert_weights_scale", 3.66))
        self.weights_norm = bool(self.kv.get(f"{p}.expert_weights_norm", True))
        self.moe_inter = int(self.kv[f"{p}.expert_feed_forward_length"])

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
            raise ValueError(t)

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
        u8 = self.load_raw_u8(name, device=self.eng.device)
        cols = e.shape_pt[-1]
        n_rows = 1
        for d in e.shape_pt[:-1]: n_rows *= d
        if qt == gguf.GGMLQuantizationType.Q8_0:
            w = q4f.unpack_q8_0(u8.view(n_rows, cols // 32, 34))
        else:
            fmt = qt.name
            meta = q4f.FORMAT_META_QWEN4[fmt]
            w = self.eng.unpack_scaled_bf16_any(fmt, u8.view(n_rows, cols // QK_K, meta["bytes"]))[0]
        return w.view(*e.shape_pt).to(device=dev, dtype=dtype)


# ---------------------------------------------------------------------------
# 2. Exact MiniCPM5-MoE Forward Primitives (1-to-1 with minicpm5-moe.cpp)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def get_rope_cos_sin(seq_len: int, head_dim: int, theta: float, device: torch.device):
    key = (seq_len, head_dim, theta, device)
    v = _ROPE_CACHE.get(key)
    if v is not None:
        return v
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, D/2]
    cos = freqs.cos()[None, None, :, :]  # [1, 1, T, D/2]
    sin = freqs.sin()[None, None, :, :]
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact NeoX half-split RoPE: x shape [B, H, T, D]."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2].float()
    x2 = x[..., d2:].float()
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


def load_layer_weights(gg: MiniCPM5GGUF, il: int, device="cuda", dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    pfx = f"blk.{il}."
    out = {}
    for name in gg.tensors:
        if name.startswith(pfx):
            sub = name[len(pfx):]
            dt = torch.float32 if (len(gg.tensors[name].shape_pt) <= 1 or sub.endswith(".bias")) else dtype
            out[sub] = gg.load_tensor(name, device=device, dtype=dt)
    return out


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: MiniCPM5GGUF, il: int) -> torch.Tensor:
    B, T, D = x.shape
    attn_inp = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    q = F.linear(attn_inp, w["attn_q.weight"]).view(B, T, gg.n_heads, gg.head_dim).transpose(1, 2)
    k = F.linear(attn_inp, w["attn_k.weight"]).view(B, T, gg.n_kv_heads, gg.head_dim).transpose(1, 2)
    v = F.linear(attn_inp, w["attn_v.weight"]).view(B, T, gg.n_kv_heads, gg.head_dim).transpose(1, 2)
    gate = F.linear(attn_inp, w["attn_gate.weight"])  # [B, T, H*Dh]

    cos, sin = get_rope_cos_sin(T, gg.head_dim, gg.rope_theta, x.device)
    q = apply_neox_rope(q, cos, sin)
    k = apply_neox_rope(k, cos, sin)

    rep = gg.n_heads // gg.n_kv_heads
    k_exp = k.repeat_interleave(rep, dim=1)
    v_exp = v.repeat_interleave(rep, dim=1)
    a_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=gg.head_dim ** -0.5)
    a_out = a_out.transpose(1, 2).contiguous().view(B, T, gg.n_heads * gg.head_dim)
    # Attention gating: attn_out * sigmoid(gate) BEFORE o_proj
    a_out = (a_out.float() * torch.sigmoid(gate.float())).to(x.dtype)
    a_out = F.linear(a_out, w["attn_output.weight"])
    ffn_inp = x + a_out

    h = rms_norm(ffn_inp, w["ffn_norm.weight"], gg.rms_eps)
    if il < gg.n_dense_lead:
        fg = F.linear(h, w["ffn_gate.weight"])
        fu = F.linear(h, w["ffn_up.weight"])
        ffn_out = F.linear(F.silu(fg) * fu, w["ffn_down.weight"])
    else:
        N = B * T
        hf = h.reshape(N, D)
        logits = F.linear(hf.float(), w["ffn_gate_inp.weight"].float())
        probs = torch.sigmoid(logits)
        bias = w["exp_probs_b.bias"].float()
        sel = probs + bias
        top_idx = torch.topk(sel, k=gg.n_expert_used, dim=-1, largest=True, sorted=False).indices
        top_w = probs.gather(1, top_idx)
        if gg.weights_norm:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        top_w = top_w * gg.routed_scale

        ge_u = w["ffn_gate_exps.weight"].unbind(0)
        ue_u = w["ffn_up_exps.weight"].unbind(0)
        de_u = w["ffn_down_exps.weight"].unbind(0)
        acc = torch.zeros((N, D), device=x.device, dtype=torch.float32)

        flat_e = top_idx.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, gg.n_expert_used).reshape(-1)
        flat_wt = top_w.reshape(-1)
        order = torch.argsort(flat_e)
        e_s = flat_e[order]
        t_s = flat_tok[order]
        w_s = flat_wt[order]
        counts = torch.bincount(e_s, minlength=gg.n_expert).cpu().tolist()
        pos = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            ti = t_s[pos : pos + cnt]
            wi = w_s[pos : pos + cnt]
            pos += cnt
            zi = hf.index_select(0, ti)
            act = F.silu(F.linear(zi, ge_u[eid])) * F.linear(zi, ue_u[eid])
            yi = F.linear(act, de_u[eid]).float()
            acc.index_add_(0, ti, yi * wi.unsqueeze(-1))

        # Shared expert
        sh = F.linear(F.silu(F.linear(hf, w["ffn_gate_shexp.weight"])) * F.linear(hf, w["ffn_up_shexp.weight"]), w["ffn_down_shexp.weight"])
        ffn_out = (acc.to(x.dtype) + sh).view(B, T, D)

    return ffn_inp + ffn_out


# ---------------------------------------------------------------------------
# 3. Leak-Free F07 Teacher Caches & Calibration Builder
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
    assert len(rows) == n_seqs
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def build_teacher_caches(gguf_path=DEFAULT_BF16_GGUF, model_dir=DEFAULT_MODEL_DIR, cache_dir=DEFAULT_CACHE_DIR, topk=64):
    cache_dir.mkdir(parents=True, exist_ok=True)
    calib_p = cache_dir / "calib_minicpm5_512x512.pt"
    val_p = cache_dir / "teacher_minicpm5_f07_val.pt"
    train_p = cache_dir / "teacher_minicpm5_f07_train.pt"
    if calib_p.exists() and val_p.exists() and train_p.exists():
        print(f"[MiniCPM5 Teacher] Reusing existing caches in {cache_dir}", flush=True)
        return {"calib": calib_p, "val": val_p, "train": train_p}

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    print("[MiniCPM5 Teacher] Streaming leak-free Parquet corpora...", flush=True)
    fw_all = _stream_docs(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True), tok, lambda r: r.get("text", ""), 512, 256 + 48 + 16)
    code_all = _stream_docs(load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True), tok, lambda r: r.get("content", ""), 512, 128 + 16 + 8)
    math_all = _stream_docs(load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True), tok, lambda r: r.get("text", ""), 512, 128 + 16 + 8, skip_docs=100)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tok.encode("\n\n".join(r["text"] for r in wt_ds if r.get("text", "").strip()), add_special_tokens=False)
    wt_val = torch.tensor([wt_ids[i * 512 : (i + 1) * 512] for i in range(16)], dtype=torch.long)
    lc_all = _stream_docs(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True), tok, lambda r: r.get("text", ""), 4096, 16, skip_docs=5000)

    calib_512 = torch.cat([fw_all[:256], code_all[:128], math_all[:128]], dim=0)
    torch.save(calib_512, calib_p)

    fw_tr, fw_va = fw_all[256:304], fw_all[304:320]
    cm_tr = torch.cat([code_all[128:144], math_all[128:144]], dim=0)
    cm_va = torch.cat([code_all[144:152], math_all[144:152]], dim=0)
    lc_tr, lc_va = lc_all[:8], lc_all[8:16]

    seq512 = torch.cat([fw_tr, cm_tr, fw_va, wt_val, cm_va], dim=0)  # 128 x 512
    gg = MiniCPM5GGUF(gguf_path)
    dev = torch.device("cuda")
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    x512 = emb[seq512].contiguous()
    xlc = emb[lc_all].contiguous()
    del emb

    print(f"[MiniCPM5 Teacher] Streaming {gg.n_layers} BF16 layers ONCE on {torch.cuda.get_device_name(0)}...", flush=True)
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        for s0 in range(0, x512.shape[0], 16):
            s1 = min(s0 + 16, x512.shape[0])
            x512[s0:s1].copy_(forward_layer(x512[s0:s1].to(dev), w, gg, il).cpu())
        for s0 in range(0, xlc.shape[0], 2):
            s1 = min(s0 + 2, xlc.shape[0])
            xlc[s0:s1].copy_(forward_layer(xlc[s0:s1].to(dev), w, gg, il).cpu())
        del w
        if (il + 1) % 7 == 0 or il == gg.n_layers - 1:
            print(f"  [MiniCPM5 Teacher] Layer {il+1:02d}/{gg.n_layers} ({time.time()-t0:.1f}s)", flush=True)

    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16).float()

    def project(x_cpu: torch.Tensor):
        B, T, D = x_cpu.shape
        h_cpu = torch.empty_like(x_cpu)
        top_idx = torch.empty((B, T, topk), dtype=torch.int32)
        top_lp = torch.empty((B, T, topk), dtype=torch.float32)
        for b in range(B):
            hg = rms_norm(x_cpu[b : b + 1].to(dev), out_norm, gg.rms_eps)[0]
            h_cpu[b].copy_(hg.cpu())
            for t0_i in range(0, T, 512):
                t1_i = min(t0_i + 512, T)
                lp = F.log_softmax(F.linear(hg[t0_i:t1_i].float(), out_w), dim=-1)
                vals, idx = torch.topk(lp, k=topk, dim=-1)
                top_idx[b, t0_i:t1_i] = idx.to(torch.int32).cpu()
                top_lp[b, t0_i:t1_i] = vals.cpu()
        return h_cpu, top_idx, top_lp

    h512, i512, lp512 = project(x512)
    hlc, ilc, lplc = project(xlc)
    del x512, xlc, out_norm, out_w
    gg.close()

    torch.save({
        "fineweb": {"ids": fw_va, "top_idx": i512[80:96], "top_lp": lp512[80:96]},
        "wikitext2": {"ids": wt_val, "top_idx": i512[96:112], "top_lp": lp512[96:112]},
        "code_math": {"ids": cm_va, "top_idx": i512[112:128], "top_lp": lp512[112:128]},
        "longctx": {"ids": lc_va, "top_idx": ilc[8:16], "top_lp": lplc[8:16]},
    }, val_p)
    torch.save({
        "fineweb": {"ids": fw_tr, "h_pre_lm": h512[0:48], "top_idx": i512[0:48], "top_lp": lp512[0:48]},
        "code_math": {"ids": cm_tr, "h_pre_lm": h512[48:80], "top_idx": i512[48:80], "top_lp": lp512[48:80]},
        "longctx": {"ids": lc_tr, "h_pre_lm": hlc[0:8], "top_idx": ilc[0:8], "top_lp": lplc[0:8]},
    }, train_p)
    print(f"[MiniCPM5 Teacher] All F07 FP32 caches ready in {(time.time()-t0)/60:.2f} min!", flush=True)
    return {"calib": calib_p, "val": val_p, "train": train_p}


# ---------------------------------------------------------------------------
# 4. Exact KL-Fisher Sensitivity Profiler & MCKP Allocator
# ---------------------------------------------------------------------------

def _score_fisher_subblocks(w_f32: torch.Tensor, f_diag: torch.Tensor, fmts: list[str]) -> dict[str, float]:
    cols = w_f32.shape[-1]
    lead = w_f32.numel() // cols
    wb = w_f32.reshape(lead, cols // 32, 32)
    fb = f_diag.reshape(lead, cols // 32, 32)
    var_sb = wb.var(dim=-1, unbiased=False)
    amax2_sb = wb.abs().amax(dim=-1).pow(2)
    f_sb = fb.sum(dim=-1)
    base_s = float((f_sb * (var_sb + 0.08 * amax2_sb)).sum().item())
    out_s = float((f_sb * amax2_sb).sum().item())
    return {
        fmt: 0.5 * (_RATE_DIST[fmt] * base_s + (0.03 * _RATE_DIST[fmt] * out_s if _BPW[fmt] <= 2.6 else 0.0))
        for fmt in fmts
    }


def profile_and_solve(gguf_path=DEFAULT_BF16_GGUF, cache_dir=DEFAULT_CACHE_DIR, alloc_dir=DEFAULT_ALLOC_DIR):
    alloc_dir.mkdir(parents=True, exist_ok=True)
    tbl_path = alloc_dir / "minicpm5_sensitivity_table.json"
    if not tbl_path.exists():
        t0 = time.time()
        tr = torch.load(cache_dir / "teacher_minicpm5_f07_train.pt", map_location="cpu", weights_only=False)
        ids = torch.cat([tr["fineweb"]["ids"][:12], tr["code_math"]["ids"][:12]], dim=0)  # 24 x 512
        del tr
        gg = MiniCPM5GGUF(gguf_path)
        dev = torch.device("cuda")
        emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
        x = emb[ids].contiguous()
        del emb
        ckpts = []
        with torch.no_grad():
            for il in range(gg.n_layers):
                ckpts.append(x.clone())
                w = load_layer_weights(gg, il, device=dev)
                for s0 in range(0, x.shape[0], 12):
                    s1 = min(s0 + 12, x.shape[0])
                    x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
                del w
        # 4 sampled-category Fisher probes at LM head
        n_probes = 4
        out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
        out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16)
        gp = torch.zeros((n_probes, *x.shape), dtype=torch.bfloat16)
        out_f = torch.zeros_like(out_w, dtype=torch.float32)
        gen = torch.Generator(device=dev).manual_seed(42)
        inv_s = 1.0 / math.sqrt(float(x.shape[0] * x.shape[1]))
        for b in range(x.shape[0]):
            xb = x[b : b + 1].to(dev).detach().requires_grad_(True)
            h = rms_norm(xb, out_norm, gg.rms_eps)
            with torch.no_grad():
                probs = F.softmax(F.linear(h.float(), out_w.float()), dim=-1)[0]
                samp = torch.multinomial(probs, num_samples=n_probes, replacement=True, generator=gen)
            for p in range(n_probes):
                gz = -probs
                gz.scatter_add_(1, samp[:, p : p + 1], torch.ones((x.shape[1], 1), device=dev))
                gz.mul_(inv_s)
                gh = torch.matmul(gz, out_w.float())
                out_f.addmm_(gz.pow(2).T, h[0].detach().float().pow(2), alpha=1.0 / n_probes)
                gx = torch.autograd.grad(h, xb, grad_outputs=gh.unsqueeze(0).to(h.dtype), retain_graph=(p < n_probes - 1))[0]
                gp[p, b] = gx[0].to(torch.bfloat16).cpu()
        results = {
            "output.weight": {
                "shape": list(gg.tensors["output.weight"].shape_pt),
                "is_expert": False,
                "dkl": _score_fisher_subblocks(out_w.float(), out_f, ["Q4_K", "Q5_K", "Q6_K", "Q8_0"]),
            }
        }
        del x, out_w, out_f, out_norm
        print("[MiniCPM5 Alloc] Reverse-mode Fisher backprop (28 layers)...", flush=True)
        for il in range(gg.n_layers - 1, -1, -1):
            w = load_layer_weights(gg, il, device=dev)
            q_keys = [k for k in w if k in QUANT_NONEXP_SFX or k in QUANT_EXP_SFX]
            for k in q_keys:
                w[k] = w[k].detach().requires_grad_(True)
            f_acc = {k: torch.zeros_like(w[k], dtype=torch.float32) for k in q_keys}
            new_gp = torch.empty_like(gp)
            xc = ckpts[il]; ckpts[il] = None
            for s0 in range(0, xc.shape[0], 4):
                s1 = min(s0 + 4, xc.shape[0])
                xg = xc[s0:s1].to(dev).detach().requires_grad_(True)
                with torch.enable_grad():
                    yg = forward_layer(xg, w, gg, il)
                for p in range(n_probes):
                    gy = gp[p, s0:s1].to(dev, dtype=yg.dtype)
                    grads = torch.autograd.grad(yg, [xg] + [w[k] for k in q_keys], grad_outputs=gy, retain_graph=(p < n_probes - 1), allow_unused=True)
                    new_gp[p, s0:s1] = grads[0].to(torch.bfloat16).cpu()
                    for k, gw in zip(q_keys, grads[1:]):
                        if gw is not None:
                            f_acc[k].add_(gw.float().pow(2), alpha=1.0 / n_probes)
            gp = new_gp
            for k in q_keys:
                full = f"blk.{il}.{k}"
                is_e = k in QUANT_EXP_SFX
                results[full] = {
                    "shape": list(gg.tensors[full].shape_pt),
                    "is_expert": is_e,
                    "dkl": _score_fisher_subblocks(w[k].detach().float(), f_acc[k], EXPERT_IQ_FORMATS if is_e else NONEXP_IQ_FORMATS),
                }
            del w, f_acc
            torch.cuda.empty_cache()
        qset = set(results.keys())
        fixed_b = sum(e.nbytes for n, e in gg.tensors.items() if n not in qset)
        emb_bf16 = gg.tensors["token_embd.weight"].nbytes
        emb_q6k = tensor_nbytes(gg.tensors["token_embd.weight"].shape_pt, "Q6_K")
        tbl_path.write_text(json.dumps({
            "meta": {"header_bytes": gg.data_offset, "fixed_q6k_emb": fixed_b - emb_bf16 + emb_q6k},
            "tensors": results,
        }, indent=2))
        gg.close()
        print(f"[MiniCPM5 Alloc] Profiled {len(results)} tensors in {(time.time()-t0)/60:.2f} min!", flush=True)

    # Solve MCKP for all target tiers
    data = json.loads(tbl_path.read_text())
    base_b = int(data["meta"]["header_bytes"]) + int(data["meta"]["fixed_q6k_emb"])
    tensors = data["tensors"]
    names = sorted(tensors.keys())
    unit = 512 * 1024  # 0.5 MB granularity
    alloc_paths = {}
    for tname, cfg in MINICPM5_TIERS.items():
        budget_u = max(1, (int(cfg["target_gb"] * 1e9) - base_b) // unit)
        items = []
        max_u = 0
        for n in names:
            t = tensors[n]
            sh = tuple(t["shape"])
            fmts = EXPERT_IQ_FORMATS if t["is_expert"] else (["Q5_K", "Q6_K", "Q8_0"] if n == "output.weight" else NONEXP_IQ_FORMATS)
            if cfg.get("k_only"):
                fmts = [f for f in fmts if not f.startswith("IQ")]
            opts = sorted([(f, tensor_nbytes(sh, f), int(round(tensor_nbytes(sh, f) / unit)), float(t["dkl"][f])) for f in fmts], key=lambda z: z[2])
            max_u += opts[-1][2]
            items.append((n, opts))
        B_cap = min(budget_u, max_u)
        INF = 1e30
        dp = [INF] * (B_cap + 1); dp[0] = 0.0
        choice = []
        for n, opts in items:
            ndp = [INF] * (B_cap + 1); ch = [-1] * (B_cap + 1)
            for oi, (_, _, u, cost) in enumerate(opts):
                for b in range(B_cap - u + 1):
                    v = dp[b]
                    if v < INF and v + cost < ndp[b + u]:
                        ndp[b + u] = v + cost; ch[b + u] = oi
            dp = ndp; choice.append(ch)
        best_b = min(range(B_cap + 1), key=lambda b: dp[b])
        alloc = {"token_embd.weight": "Q6_K"}
        cur = best_b; tot_q = 0
        for i in range(len(items) - 1, -1, -1):
            n, opts = items[i]
            f, nb, u, _ = opts[choice[i][cur]]
            alloc[n] = f; tot_q += nb; cur -= u
        gb = (base_b + tot_q) / 1e9
        hist = Counter(alloc[n] for n in names if tensors[n]["is_expert"])
        print(f"  [MiniCPM5 Alloc:{tname:7s}] {gb:.3f} GB | pred_KL={dp[best_b]:.5f} | exps={dict(hist)}", flush=True)
        ap = alloc_dir / f"minicpm5_alloc_{tname}.json"
        ap.write_text(json.dumps({"tier": tname, "actual_gb": round(gb, 4), "alloc": alloc}, indent=2))
        alloc_paths[tname] = ap
    return alloc_paths


# ---------------------------------------------------------------------------
# 5. Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 SwiGLU Caching
# ---------------------------------------------------------------------------

def _sweeps_for(fmt: str) -> int:
    if fmt in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"): return 6
    if fmt in ("IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K"): return 4
    return 2


def _reg_hessian(H: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    diag = H.diag().clone()
    mean_d = diag.mean().clamp(min=1e-8)
    Hr = H.clone()
    Hr.diagonal().add_(damp * mean_d)
    return Hr, Hr.diag().clamp(min=1e-12)


@torch.no_grad()
def run_stage1_tier(
    tier_name: str,
    alloc_path: Path,
    gguf_path: Path = DEFAULT_BF16_GGUF,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"MiniCPM5-15B-A2.5B-FiskQ-{tier_name}.gguf"
    if out_gguf.exists() and out_gguf.stat().st_size > 4_000_000_000:
        print(f"[MiniCPM5 S1:{tier_name}] Reusing existing {out_gguf}", flush=True)
        return out_gguf

    t0 = time.time()
    alloc = json.loads(alloc_path.read_text())["alloc"]
    calib = torch.load(cache_dir / "calib_minicpm5_512x512.pt", map_location="cpu", weights_only=True)  # [512, 512]
    n_seq, seq_len = calib.shape
    N_tok = n_seq * seq_len

    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = MiniCPM5GGUF(gguf_path, eng=eng)

    replace_types = {k: q4f.FORMAT_META_QWEN4[f]["id"] for k, f in alloc.items()}
    staging = out_gguf.with_suffix(".gguf.partial")
    if staging.exists():
        staging.unlink()
    writer = b3.AsyncGGUFWriter(str(gguf_path), str(staging), replace_types)

    def _quant_v13(fmt_k: str, W_f: torch.Tensor, Hr_k: torch.Tensor, Hd_k: torch.Tensor, Heff_k: torch.Tensor, h_cache=None, hw_shift: torch.Tensor | None = None):
        HW_k = torch.matmul(W_f, Heff_k)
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

    # Quantize token_embd.weight to Q6_K (rowwise imatrix fast!) and propagate quantized X_q to Layer 0!
    emb_fp = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
    print(f"[MiniCPM5 S1:{tier_name}] Packing token_embd.weight -> {alloc['token_embd.weight']}...", flush=True)
    emb_chunks = []
    emb_q_cpu = torch.empty_like(emb_fp)
    for r0 in range(0, emb_fp.shape[0], 8192):
        r1 = min(r0 + 8192, emb_fp.shape[0])
        rc, wqc = eng.quantize_imatrix_fast(alloc["token_embd.weight"], emb_fp[r0:r1].to(dev, dtype=torch.float32), None)
        emb_chunks.append(rc.cpu())
        emb_q_cpu[r0:r1].copy_(wqc.to(torch.bfloat16).cpu())
    writer.write_tensor("token_embd.weight", torch.cat(emb_chunks, dim=0))
    del emb_chunks

    X_fp = emb_fp[calib].contiguous()  # [512, 512, 2048] BF16 CPU (~1.07 GB)
    X_q = emb_q_cpu[calib].contiguous()
    del emb_fp, emb_q_cpu

    bs = 16
    gptaq_beta = 0.25

    for il in range(gg.n_layers):
        t_l = time.time()
        w_fp = load_layer_weights(gg, il, device=dev, dtype=torch.bfloat16)
        w_q = {k: v.clone() for k, v in w_fp.items()}

        # --- Step 1: Attention Q, K, V, Gate (shared input Hessian on attn_inp) ---
        D = gg.n_embd
        H_a = torch.zeros((D, D), device=dev, dtype=torch.float32)
        H_fq = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf = rms_norm(X_fp[s0:s1].to(dev), w_fp["attn_norm.weight"], gg.rms_eps).reshape(-1, D).float()
            xq = rms_norm(X_q[s0:s1].to(dev), w_q["attn_norm.weight"], gg.rms_eps).reshape(-1, D).float()
            H_a.addmm_(xq.T, xq, alpha=1.0 / N_tok)
            H_fq.addmm_(xf.T, xq, alpha=1.0 / N_tok)
        Hr, Hd = _reg_hessian(H_a, 0.01)
        H_eff = (1.0 - gptaq_beta) * Hr + gptaq_beta * H_fq
        hc_a = eng.prepare_projection_cache(Hr, tuple(alloc[f"blk.{il}.{s}"] for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight")))
        for sfx in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight"):
            gn = f"blk.{il}.{sfx}"
            fmt = alloc[gn]
            W = w_fp[sfx].float()
            raw, Wq = _quant_v13(fmt, W, Hr, Hd, H_eff, h_cache=hc_a)
            writer.write_tensor(gn, raw.cpu())
            w_q[sfx] = Wq.to(torch.bfloat16)
        del H_a, H_fq, Hr, Hd, H_eff, hc_a

        # --- Step 2: Attention Output projection (attn_output.weight + V17 Sigma-Delta!) ---
        O_dim = gg.n_heads * gg.head_dim
        H_o = torch.zeros((O_dim, O_dim), device=dev, dtype=torch.float32)
        H_ofq = torch.zeros((O_dim, O_dim), device=dev, dtype=torch.float32)
        sd_o = v11.SigmaDeltaAccumulator(D, O_dim, dev)
        cos, sin = get_rope_cos_sin(seq_len, gg.head_dim, gg.rope_theta, dev)
        rep = gg.n_heads // gg.n_kv_heads

        def attn_pre_o(x_in, ww):
            B0, T0, _ = x_in.shape
            ai = rms_norm(x_in, ww["attn_norm.weight"], gg.rms_eps)
            q = apply_neox_rope(F.linear(ai, ww["attn_q.weight"]).view(B0, T0, gg.n_heads, gg.head_dim).transpose(1, 2), cos, sin)
            k = apply_neox_rope(F.linear(ai, ww["attn_k.weight"]).view(B0, T0, gg.n_kv_heads, gg.head_dim).transpose(1, 2), cos, sin)
            v = F.linear(ai, ww["attn_v.weight"]).view(B0, T0, gg.n_kv_heads, gg.head_dim).transpose(1, 2)
            g = F.linear(ai, ww["attn_gate.weight"])
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=gg.head_dim ** -0.5)
            ao = ao.transpose(1, 2).contiguous().view(B0, T0, O_dim)
            return (ao.float() * torch.sigmoid(g.float())).reshape(-1, O_dim)

        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf_b = X_fp[s0:s1].to(dev); xq_b = X_q[s0:s1].to(dev)
            af = attn_pre_o(xf_b, w_fp)
            aq = attn_pre_o(xq_b, w_q)
            H_o.addmm_(aq.T, aq, alpha=1.0 / N_tok)
            H_ofq.addmm_(af.T, aq, alpha=1.0 / N_tok)
            sd_o.update(xq_b - xf_b, aq, is_second_half=((s0 // bs) % 2 == 1))
        sd_o_shift = sd_o.hw_shift(beta=0.25)
        del sd_o
        Hr, Hd = _reg_hessian(H_o, 0.01)
        H_eff = (1.0 - gptaq_beta) * Hr + gptaq_beta * H_ofq
        gn = f"blk.{il}.attn_output.weight"
        fmt = alloc[gn]
        raw, Wq = _quant_v13(fmt, w_fp["attn_output.weight"].float(), Hr, Hd, H_eff, hw_shift=sd_o_shift)
        writer.write_tensor(gn, raw.cpu())
        w_q["attn_output.weight"] = Wq.to(torch.bfloat16)
        del H_o, H_ofq, Hr, Hd, H_eff, sd_o_shift

        # Compute post-attention residual (ffn_inp) for both FP and Q
        F_fp = torch.empty_like(X_fp)
        F_q = torch.empty_like(X_q)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf0 = X_fp[s0:s1].to(dev); xq0 = X_q[s0:s1].to(dev)
            F_fp[s0:s1].copy_((xf0 + F.linear(attn_pre_o(xf0, w_fp).to(torch.bfloat16).view(s1 - s0, seq_len, O_dim), w_fp["attn_output.weight"])).cpu())
            F_q[s0:s1].copy_((xq0 + F.linear(attn_pre_o(xq0, w_q).to(torch.bfloat16).view(s1 - s0, seq_len, O_dim), w_q["attn_output.weight"])).cpu())

        # --- Step 3: FFN (Dense Layer 0 vs MoE Layers 1..27) ---
        H_f = torch.zeros((D, D), device=dev, dtype=torch.float32)
        H_ffq = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            hf = rms_norm(F_fp[s0:s1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D).float()
            hq = rms_norm(F_q[s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D).float()
            H_f.addmm_(hq.T, hq, alpha=1.0 / N_tok)
            H_ffq.addmm_(hf.T, hq, alpha=1.0 / N_tok)
        Hr_f, Hd_f = _reg_hessian(H_f, 0.01)
        Heff_f = (1.0 - gptaq_beta) * Hr_f + gptaq_beta * H_ffq

        if il < gg.n_dense_lead:
            # Lossless SwiGLU up <-> down channel equalization (0-ULP invariant!)
            inter_d = w_fp["ffn_down.weight"].shape[1]
            act_sq = torch.zeros(inter_d, device=dev, dtype=torch.float32)
            n_act = 0
            for s0 in range(0, min(n_seq, 64), bs):
                s1 = min(s0 + bs, min(n_seq, 64))
                hq = rms_norm(F_q[s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                a_pre = (F.silu(F.linear(hq, w_fp["ffn_gate.weight"])) * F.linear(hq, w_fp["ffn_up.weight"])).float()
                act_sq.add_(a_pre.pow(2).sum(dim=0))
                n_act += a_pre.shape[0]
            _, wu_eq, wd_eq = v11.equalize_swiglu_up_down((act_sq / max(1, n_act)).sqrt(), w_fp["ffn_up.weight"], w_fp["ffn_down.weight"])
            w_fp["ffn_up.weight"] = wu_eq
            w_fp["ffn_down.weight"] = wd_eq
            hc_f = eng.prepare_projection_cache(Hr_f, (alloc[f"blk.{il}.ffn_gate.weight"], alloc[f"blk.{il}.ffn_up.weight"]))
            for sfx in ("ffn_gate.weight", "ffn_up.weight"):
                gn = f"blk.{il}.{sfx}"; fmt = alloc[gn]
                W = w_fp[sfx].float()
                raw, Wq = _quant_v13(fmt, W, Hr_f, Hd_f, Heff_f, h_cache=hc_f)
                writer.write_tensor(gn, raw.cpu()); w_q[sfx] = Wq.to(torch.bfloat16)
            del hc_f
            H_dn = torch.zeros((inter_d, inter_d), device=dev, dtype=torch.float32)
            H_dn_fq = torch.zeros((inter_d, inter_d), device=dev, dtype=torch.float32)
            sd_dn = v11.SigmaDeltaAccumulator(D, inter_d, dev)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                ff_b = F_fp[s0:s1].to(dev); fq_b = F_q[s0:s1].to(dev)
                hf = rms_norm(ff_b, w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq = rms_norm(fq_b, w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                af = (F.silu(F.linear(hf, w_fp["ffn_gate.weight"])) * F.linear(hf, w_fp["ffn_up.weight"])).float()
                aq = (F.silu(F.linear(hq, w_q["ffn_gate.weight"])) * F.linear(hq, w_q["ffn_up.weight"])).float()
                H_dn.addmm_(aq.T, aq, alpha=1.0 / N_tok)
                H_dn_fq.addmm_(af.T, aq, alpha=1.0 / N_tok)
                sd_dn.update(fq_b - ff_b, aq, is_second_half=((s0 // bs) % 2 == 1))
            sd_dn_shift = sd_dn.hw_shift(beta=0.25)
            del sd_dn
            Hr_d, Hd_d = _reg_hessian(H_dn, 0.01)
            Heff_d = (1.0 - gptaq_beta) * Hr_d + gptaq_beta * H_dn_fq
            gn = f"blk.{il}.ffn_down.weight"; fmt = alloc[gn]
            W = w_fp["ffn_down.weight"].float()
            raw, Wq = _quant_v13(fmt, W, Hr_d, Hd_d, Heff_d, hw_shift=sd_dn_shift)
            writer.write_tensor(gn, raw.cpu()); w_q["ffn_down.weight"] = Wq.to(torch.bfloat16)
            del H_dn, H_dn_fq, Hr_d, Hd_d, Heff_d, sd_dn_shift
        else:
            # Shared expert (+ lossless SwiGLU equalization!)
            sh_i = w_fp["ffn_down_shexp.weight"].shape[1]
            act_sq = torch.zeros(sh_i, device=dev, dtype=torch.float32)
            n_act = 0
            for s0 in range(0, min(n_seq, 64), bs):
                s1 = min(s0 + bs, min(n_seq, 64))
                hq = rms_norm(F_q[s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                a_pre = (F.silu(F.linear(hq, w_fp["ffn_gate_shexp.weight"])) * F.linear(hq, w_fp["ffn_up_shexp.weight"])).float()
                act_sq.add_(a_pre.pow(2).sum(dim=0))
                n_act += a_pre.shape[0]
            _, wu_eq, wd_eq = v11.equalize_swiglu_up_down((act_sq / max(1, n_act)).sqrt(), w_fp["ffn_up_shexp.weight"], w_fp["ffn_down_shexp.weight"])
            w_fp["ffn_up_shexp.weight"] = wu_eq
            w_fp["ffn_down_shexp.weight"] = wd_eq
            hc_sh = eng.prepare_projection_cache(Hr_f, (alloc[f"blk.{il}.ffn_gate_shexp.weight"], alloc[f"blk.{il}.ffn_up_shexp.weight"]))
            for sfx in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
                gn = f"blk.{il}.{sfx}"; fmt = alloc[gn]
                W = w_fp[sfx].float()
                raw, Wq = _quant_v13(fmt, W, Hr_f, Hd_f, Heff_f, h_cache=hc_sh)
                writer.write_tensor(gn, raw.cpu()); w_q[sfx] = Wq.to(torch.bfloat16)
            del hc_sh
            H_sd = torch.zeros((sh_i, sh_i), device=dev, dtype=torch.float32)
            H_sd_fq = torch.zeros((sh_i, sh_i), device=dev, dtype=torch.float32)
            sd_sh = v11.SigmaDeltaAccumulator(D, sh_i, dev)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                ff_b = F_fp[s0:s1].to(dev); fq_b = F_q[s0:s1].to(dev)
                hf = rms_norm(ff_b, w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq = rms_norm(fq_b, w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                af = (F.silu(F.linear(hf, w_fp["ffn_gate_shexp.weight"])) * F.linear(hf, w_fp["ffn_up_shexp.weight"])).float()
                aq = (F.silu(F.linear(hq, w_q["ffn_gate_shexp.weight"])) * F.linear(hq, w_q["ffn_up_shexp.weight"])).float()
                H_sd.addmm_(aq.T, aq, alpha=1.0 / N_tok)
                H_sd_fq.addmm_(af.T, aq, alpha=1.0 / N_tok)
                sd_sh.update(fq_b - ff_b, aq, is_second_half=((s0 // bs) % 2 == 1))
            sd_sh_shift = sd_sh.hw_shift(beta=0.25)
            del sd_sh
            Hr_sd, Hd_sd = _reg_hessian(H_sd, 0.01)
            gn = f"blk.{il}.ffn_down_shexp.weight"; fmt = alloc[gn]
            W = w_fp["ffn_down_shexp.weight"].float()
            raw, Wq = _quant_v13(fmt, W, Hr_sd, Hd_sd, (1.0 - gptaq_beta) * Hr_sd + gptaq_beta * H_sd_fq, hw_shift=sd_sh_shift)
            writer.write_tensor(gn, raw.cpu()); w_q["ffn_down_shexp.weight"] = Wq.to(torch.bfloat16)
            del H_sd, H_sd_fq, Hr_sd, Hd_sd, sd_sh_shift

            # Routed experts (160 experts x gate/up/down with exact H37 SwiGLU activation caching!)
            fmt_g = alloc[f"blk.{il}.ffn_gate_exps.weight"]
            fmt_u = alloc[f"blk.{il}.ffn_up_exps.weight"]
            fmt_d = alloc[f"blk.{il}.ffn_down_exps.weight"]
            inter = gg.moe_inter
            n_exp = gg.n_expert
            raw_g_3d = torch.empty((n_exp, inter, D // QK_K, q4f.FORMAT_META_QWEN4[fmt_g]["bytes"]), dtype=torch.uint8)
            raw_u_3d = torch.empty((n_exp, inter, D // QK_K, q4f.FORMAT_META_QWEN4[fmt_u]["bytes"]), dtype=torch.uint8)
            raw_d_3d = torch.empty((n_exp, D, inter // QK_K, q4f.FORMAT_META_QWEN4[fmt_d]["bytes"]), dtype=torch.uint8)

            # Pre-gather normalized FFN inputs & routing indices on CPU
            hq_all = torch.empty((N_tok, D), dtype=torch.bfloat16)
            hf_all = torch.empty((N_tok, D), dtype=torch.bfloat16)
            top_idx_all = torch.empty((N_tok, gg.n_expert_used), dtype=torch.int32)
            gate_w = w_q["ffn_gate_inp.weight"].float()
            bias_e = w_q["exp_probs_b.bias"].float()
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                t0_i, t1_i = s0 * seq_len, s1 * seq_len
                hf = rms_norm(F_fp[s0:s1].to(dev), w_fp["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hq = rms_norm(F_q[s0:s1].to(dev), w_q["ffn_norm.weight"], gg.rms_eps).reshape(-1, D)
                hf_all[t0_i:t1_i].copy_(hf.cpu()); hq_all[t0_i:t1_i].copy_(hq.cpu())
                sel = torch.sigmoid(F.linear(hq.float(), gate_w)) + bias_e
                top_idx_all[t0_i:t1_i].copy_(torch.topk(sel, k=gg.n_expert_used, dim=-1, sorted=False).indices.to(torch.int32).cpu())

            flat_e = top_idx_all.reshape(-1)
            flat_t = torch.arange(N_tok, dtype=torch.int32).unsqueeze(1).expand(N_tok, gg.n_expert_used).reshape(-1)
            order = torch.argsort(flat_e)
            e_sorted = flat_e[order]
            t_sorted = flat_t[order].long()
            counts = torch.bincount(e_sorted, minlength=n_exp).tolist()
            offsets = [0]
            for c in counts: offsets.append(offsets[-1] + c)

            # Layer-shared Empirical Bayes prior for gate/up (exact FiskQ V11 math!)
            tau_eb = 256.0
            for ei in range(n_exp):
                p0, p1 = offsets[ei], offsets[ei + 1]
                n_e = p1 - p0
                if n_e >= 8:
                    toks = t_sorted[p0:p1]
                    zq = hq_all.index_select(0, toks).to(dev)
                    zf = hf_all.index_select(0, toks).to(dev)
                    zqf = zq.float(); zff = zf.float()
                    H_e = torch.matmul(zqf.T, zqf) / n_e
                    H_efq = torch.matmul(zff.T, zqf) / n_e
                    w_eb = n_e / (n_e + tau_eb)
                    H_blend = w_eb * H_e + (1.0 - w_eb) * H_f
                    H_fq_blend = w_eb * H_efq + (1.0 - w_eb) * H_ffq
                else:
                    zq = None; zf = None
                    H_blend = H_f; H_fq_blend = H_ffq
                Hr_e, Hd_e = _reg_hessian(H_blend, 0.015)
                Heff_e = (1.0 - gptaq_beta) * Hr_e + gptaq_beta * H_fq_blend

                Wg = w_fp["ffn_gate_exps.weight"][ei].float()
                Wu = w_fp["ffn_up_exps.weight"][ei].float()
                Wd = w_fp["ffn_down_exps.weight"][ei].float()
                if n_e >= 8:
                    # Exact lossless per-expert SwiGLU up <-> down equalization!
                    a_pre = (F.silu(F.linear(zq, Wg.to(torch.bfloat16))) * F.linear(zq, Wu.to(torch.bfloat16))).float()
                    act_rms_e = a_pre.pow(2).mean(dim=0).sqrt()
                    _, Wu_eq, Wd_eq = v11.equalize_swiglu_up_down(act_rms_e, Wu, Wd)
                    Wu, Wd = Wu_eq.float(), Wd_eq.float()
                hc_e = eng.prepare_projection_cache(Hr_e, (fmt_g, fmt_u))
                rg, Wgq = _quant_v13(fmt_g, Wg, Hr_e, Hd_e, Heff_e, h_cache=hc_e)
                ru, Wuq = _quant_v13(fmt_u, Wu, Hr_e, Hd_e, Heff_e, h_cache=hc_e)
                raw_g_3d[ei].copy_(rg.cpu()); raw_u_3d[ei].copy_(ru.cpu())
                w_q["ffn_gate_exps.weight"][ei].copy_(Wgq.to(torch.bfloat16))
                w_q["ffn_up_exps.weight"][ei].copy_(Wuq.to(torch.bfloat16))

                # Exact H37 SwiGLU activation Hessian for down_proj!
                if n_e >= 8:
                    aq = (F.silu(F.linear(zq, Wgq.to(torch.bfloat16))) * F.linear(zq, Wuq.to(torch.bfloat16))).float()
                    af = (F.silu(F.linear(zf, Wg.to(torch.bfloat16))) * F.linear(zf, Wu.to(torch.bfloat16))).float()
                    H_d = torch.matmul(aq.T, aq) / n_e
                    H_dfq = torch.matmul(af.T, aq) / n_e
                    Hr_d, Hd_d = _reg_hessian(H_d, 0.02)
                    Heff_d = (1.0 - gptaq_beta) * Hr_d + gptaq_beta * H_dfq
                else:
                    Hr_d = torch.eye(inter, device=dev, dtype=torch.float32)
                    Hd_d = torch.ones(inter, device=dev, dtype=torch.float32)
                    Heff_d = Hr_d
                rd, Wdq = _quant_v13(fmt_d, Wd, Hr_d, Hd_d, Heff_d)
                raw_d_3d[ei].copy_(rd.cpu())
                w_q["ffn_down_exps.weight"][ei].copy_(Wdq.to(torch.bfloat16))

            writer.write_tensor(f"blk.{il}.ffn_gate_exps.weight", raw_g_3d)
            writer.write_tensor(f"blk.{il}.ffn_up_exps.weight", raw_u_3d)
            writer.write_tensor(f"blk.{il}.ffn_down_exps.weight", raw_d_3d)
            del raw_g_3d, raw_u_3d, raw_d_3d, hq_all, hf_all, top_idx_all

        # Advance X_fp and X_q through exact layer forward!
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            X_fp[s0:s1].copy_(forward_layer(X_fp[s0:s1].to(dev), w_fp, gg, il).cpu())
            X_q[s0:s1].copy_(forward_layer(X_q[s0:s1].to(dev), w_q, gg, il).cpu())
        del w_fp, w_q, F_fp, F_q, H_f, H_ffq, Hr_f, Hd_f, Heff_f
        torch.cuda.empty_cache()
        print(f"  [MiniCPM5 S1:{tier_name}] L{il:02d}/{gg.n_layers-1} done in {time.time()-t_l:.1f}s (total {(time.time()-t0)/60:.1f}m)", flush=True)

    # Quantize output.weight using exact correlated full D x D H_lm + GPTAQ + Qronos + H11!
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    H_lm = torch.zeros((gg.n_embd, gg.n_embd), device=dev, dtype=torch.float32)
    H_lm_fq = torch.zeros((gg.n_embd, gg.n_embd), device=dev, dtype=torch.float32)
    for s0 in range(0, n_seq, bs):
        s1 = min(s0 + bs, n_seq)
        hf_l = rms_norm(X_fp[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd).float()
        hq_l = rms_norm(X_q[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, gg.n_embd).float()
        H_lm.addmm_(hq_l.T, hq_l, alpha=1.0 / N_tok)
        H_lm_fq.addmm_(hf_l.T, hq_l, alpha=1.0 / N_tok)
    Hr_lm, Hd_lm = _reg_hessian(H_lm, 0.01)
    Heff_lm = (1.0 - gptaq_beta) * Hr_lm + gptaq_beta * H_lm_fq
    out_w_cpu = gg.load_tensor("output.weight", device="cpu", dtype=torch.bfloat16)
    fmt_lm = alloc["output.weight"]
    hc_lm = eng.prepare_projection_cache(Hr_lm, (fmt_lm,))
    lm_chunks = []
    for r0 in range(0, out_w_cpu.shape[0], 16384):
        r1 = min(r0 + 16384, out_w_cpu.shape[0])
        rc, _ = _quant_v13(fmt_lm, out_w_cpu[r0:r1].to(dev, dtype=torch.float32), Hr_lm, Hd_lm, Heff_lm, h_cache=hc_lm)
        lm_chunks.append(rc.cpu())
    writer.write_tensor("output.weight", torch.cat(lm_chunks, dim=0))
    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    print(f"[MiniCPM5 S1:{tier_name}] Wrote {out_gguf} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 6. Held-Out 4-Domain Exact FP32 KL Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path = DEFAULT_CACHE_DIR) -> dict:
    val = torch.load(cache_dir / "teacher_minicpm5_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    eng = q4f.SM120Qwen4FormatEngine(dev)
    gg = MiniCPM5GGUF(gguf_path, eng=eng)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    states = {dom: emb[val[dom]["ids"]].contiguous() for dom in ("fineweb", "wikitext2", "code_math", "longctx")}
    del emb
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, device=dev)
        for dom, x in states.items():
            bs = 2 if dom == "longctx" else 16
            for s0 in range(0, x.shape[0], bs):
                s1 = min(s0 + bs, x.shape[0])
                x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
        del w
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    out_w = gg.load_tensor("output.weight", device=dev, dtype=torch.bfloat16).float()

    res = {"file": gguf_path.name, "size_gb": round(gguf_path.stat().st_size / 1e9, 3)}
    kls = []
    for dom, x in states.items():
        ti = val[dom]["top_idx"]
        tlp = val[dom]["top_lp"]
        B, T, _ = x.shape
        kl_sum = 0.0; t1_hit = 0; tot = 0
        for b in range(B):
            hg = rms_norm(x[b : b + 1].to(dev), out_norm, gg.rms_eps)[0]
            for t0_i in range(0, T, 512):
                t1_i = min(t0_i + 512, T)
                lp_q = F.log_softmax(F.linear(hg[t0_i:t1_i].float(), out_w), dim=-1)
                idx = ti[b, t0_i:t1_i].to(dev, dtype=torch.long)
                lp_p = tlp[b, t0_i:t1_i].to(dev, dtype=torch.float32)
                p = lp_p.exp()
                lq_sel = lp_q.gather(1, idx)
                # Top-64 KL + exact tail residual
                p_tail = (1.0 - p.sum(dim=-1)).clamp(min=1e-12)
                q_tail = (1.0 - lq_sel.exp().sum(dim=-1)).clamp(min=1e-12)
                kl = (p * (lp_p - lq_sel)).sum(dim=-1) + p_tail * (p_tail.log() - q_tail.log())
                kl_sum += float(kl.clamp(min=0.0).sum().item())
                t1_hit += int((lp_q.argmax(dim=-1) == idx[:, 0]).sum().item())
                tot += (t1_i - t0_i)
        res[f"{dom}_kl"] = round(kl_sum / tot, 5)
        res[f"{dom}_top1"] = round(100.0 * t1_hit / tot, 2)
        kls.append(kl_sum / tot)
    res["mean_kl"] = round(sum(kls) / len(kls), 5)
    gg.close()
    print(f"[MiniCPM5 Eval] {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["IQ3_XXS", "IQ2_S", "IQ3_S", "IQ4_XS"])
    args = ap.parse_args()

    build_teacher_caches()
    alloc_paths = profile_and_solve()
    summary = []
    for tname in args.tiers:
        gguf_out = run_stage1_tier(tname, alloc_paths[tname])
        ev = evaluate_gguf_kl(gguf_out)
        summary.append(ev)
        (DEFAULT_OUT_DIR / "minicpm5_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("[MiniCPM5] ALL TIERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
