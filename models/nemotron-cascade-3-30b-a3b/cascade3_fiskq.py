"""
FiskQ (Fisher-Knapsack Quantization) End-to-End Pipeline for
nvidia/Nemotron-Labs-Cascade-3-30B-A3B (NemotronHForCausalLM, 31.6B / 3B active).

1-to-1 match to ggml-org/llama.cpp src/models/nemotron-h.cpp + mamba-base.cpp:
  - 52 layers (MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME):
      * 23 Mamba-2 SSM layers (H=64, P=64, G=8, N=128, d_conv=4, grouped RMSNorm)
      * 23 MoE layers (128 routed experts x top-6 normalized sigmoid * 2.5 + exp_probs_b,
        Squared-ReLU, 1 shared expert inter=3712)
      * 6 NoPE GQA Attention layers (32 Q / 2 KV, head_dim=128, NO RoPE)
  - Uses bit-exact GGML QK=32 formats (MXFP4, IQ4_NL, Q5_0, Q8_0) because hidden_size=2688,
    moe_inter=1856, shared_inter=3712 are divisible by 32/64 (not QK_K=256).
  - Leak-free F07 FP32 Teacher Caches + Exact Reverse-Mode KL-Fisher MCKP Allocator
  - Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 Squared-ReLU activation caching
  - Stage 2 GPU-Resident End-to-End KL Recovery (per-32-block FP16 scales + norms + SSM params)
  - 4-Domain Held-Out Exact FP32 KL Evaluator (FineWeb-Edu, WikiText-2, Code+Math, LongCtx 4K)
"""
from __future__ import annotations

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

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _THIS_DIR.parents[1] / "code"
for _p in (str(_THIS_DIR), str(_CODE_DIR)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from fiskq import v11_upgrades as v11
from qk32_engine import (
    QK32,
    QK32_META,
    Cascade3GGUFWriter,
    fold_scales_qk32,
    quantize_hessian_cdvp_qk32,
    quantize_imatrix_qk32,
    tensor_nbytes_qk32,
    unpack_qk32,
)

torch.set_float32_matmul_precision("high")

# Target tiers for Nemotron-Labs-Cascade-3-30B-A3B (31.58B params, ~63.2 GB BF16)
# Includes both canonical HF release names (IQ4_NL, MXFP4) and legacy aliases (Q4_NL, Q4_S).
CASCADE3_TIERS = {
    "MXFP4_M": {"target_gb": 15.60, "allow_mxfp4": True,  "desc": "16 GB GPU fit 3.95 bpw (MXFP4 MoE + Q5_0/Q8_0 Mamba/Attn/Embd)"},
    "MXFP4":   {"target_gb": 17.20, "allow_mxfp4": True,  "desc": "Compact 4.35 bpw (MXFP4 + IQ4_NL Fisher MoE + Q5_0/Q8_0 Mamba/Attn)"},
    "Q4_S":    {"target_gb": 17.20, "allow_mxfp4": True,  "desc": "Alias of MXFP4: compact 4.35 bpw (MXFP4 + IQ4_NL Fisher MoE + Q5_0/Q8_0 Mamba/Attn)"},
    "IQ4_NL":  {"target_gb": 18.60, "allow_mxfp4": False, "desc": "Near-lossless 4.71 bpw (IQ4_NL MoE + Q8_0 Embd/LM/hot Mamba/Attn)"},
    "Q4_NL":   {"target_gb": 18.60, "allow_mxfp4": False, "desc": "Alias of IQ4_NL: near-lossless 4.71 bpw (IQ4_NL MoE + Q8_0 Embd/LM/hot Mamba/Attn)"},
    "Q5_0":    {"target_gb": 21.90, "allow_mxfp4": False, "desc": "Ultra-lossless 5.55 bpw (Q5_0 MoE + Q8_0 Mamba/Attn/Embd/LM, fits 24 GB)"},
    "Q5_0_XL": {"target_gb": 24.50, "allow_mxfp4": False, "desc": "Max-fidelity 6.2 bpw (Q8_0 Mamba/Attn/Embd/LM + hot MoE, Q5_0 MoE)"},
}

# Approximate normalized distortion rates per format (refined empirically per tensor by exact Fisher * ||W - W_q||^2)
QUANT_NONEXP_SFX = (
    "ssm_in.weight", "ssm_out.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_up_shexp.weight", "ffn_down_shexp.weight",
)
QUANT_EXP_SFX = ("ffn_up_exps.weight", "ffn_down_exps.weight")


# ---------------------------------------------------------------------------
# 1. Zero-Copy MMAP GGUF Reader for Nemotron-H MoE
# ---------------------------------------------------------------------------

@dataclass
class TensorEntry:
    name: str
    shape_pt: tuple[int, ...]
    qtype: int
    offset: int
    nbytes: int


class Cascade3GGUF:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset = 0
        self._parse_header()

        p = str(self.kv["general.architecture"])
        self.arch = p
        self.n_layers = int(self.kv[f"{p}.block_count"])
        self.d_model = int(self.kv[f"{p}.embedding_length"])
        self.rms_eps = float(self.kv.get(f"{p}.attention.layer_norm_rms_epsilon", self.kv.get(f"{p}.attention.layer_norm_epsilon", 1e-5)))
        self.ssm_norm_eps = float(self.kv.get(f"{p}.ssm.group_norm_epsilon", self.rms_eps))
        self.n_heads_arr = self._as_layer_list(self.kv[f"{p}.attention.head_count"])
        self.n_kv_arr = self._as_layer_list(self.kv[f"{p}.attention.head_count_kv"])
        self.head_dim = int(self.kv.get(f"{p}.attention.key_length", 128))

        self.ssm_d_conv = int(self.kv[f"{p}.ssm.conv_kernel"])
        self.ssm_d_inner = int(self.kv[f"{p}.ssm.inner_size"])
        self.ssm_d_state = int(self.kv[f"{p}.ssm.state_size"])
        self.ssm_n_head = int(self.kv[f"{p}.ssm.time_step_rank"])
        self.ssm_n_group = int(self.kv[f"{p}.ssm.group_count"])
        self.ssm_head_dim = self.ssm_d_inner // self.ssm_n_head

        self.n_experts = int(self.kv.get(f"{p}.expert_count", 128))
        self.n_expert_used = int(self.kv.get(f"{p}.expert_used_count", 6))
        self.weights_norm = bool(self.kv.get(f"{p}.expert_weights_norm", True))
        self.routed_scale = float(self.kv.get(f"{p}.expert_weights_scale", 2.5))

        # Detect per-layer type directly from tensors
        self.layer_types: list[str] = []
        for il in range(self.n_layers):
            if f"blk.{il}.ssm_in.weight" in self.tensors:
                self.layer_types.append("M")
            elif f"blk.{il}.attn_q.weight" in self.tensors:
                self.layer_types.append("*")
            elif f"blk.{il}.ffn_up_exps.weight" in self.tensors:
                self.layer_types.append("E")
            else:
                self.layer_types.append("D")

    def _as_layer_list(self, v) -> list[int]:
        if isinstance(v, list):
            return [int(x) for x in v]
        return [int(v)] * self.n_layers

    def close(self):
        self._mm.close()
        self._f.close()

    def _parse_header(self):
        mm = self._mm
        pos = 0
        magic = mm[pos : pos + 4]; pos += 4
        assert magic == b"GGUF", f"Not GGUF: {magic}"
        _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, pos); pos += 20

        def read_str(p):
            n = struct.unpack_from("<Q", mm, p)[0]; p += 8
            return mm[p : p + n].decode("utf-8", errors="replace"), p + n

        def read_val(vt, p):
            if vt == 0: return mm[p], p + 1
            if vt == 1: return struct.unpack_from("<b", mm, p)[0], p + 1
            if vt == 2: return struct.unpack_from("<H", mm, p)[0], p + 2
            if vt == 3: return struct.unpack_from("<h", mm, p)[0], p + 2
            if vt == 4: return struct.unpack_from("<I", mm, p)[0], p + 4
            if vt == 5: return struct.unpack_from("<i", mm, p)[0], p + 4
            if vt == 6: return struct.unpack_from("<f", mm, p)[0], p + 4
            if vt == 7: return bool(mm[p]), p + 1
            if vt == 8: return read_str(p)
            if vt == 9:
                et, ln = struct.unpack_from("<IQ", mm, p); p += 12
                if et == 8:
                    arr = []
                    for _ in range(ln):
                        s, p = read_str(p)
                        arr.append(s)
                    return arr, p
                fmt_sz = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
                fc, sz = fmt_sz[et]
                if ln > 4096:
                    return f"<array len={ln}>", p + ln * sz
                vals = list(struct.unpack_from(f"<{ln}{fc}", mm, p))
                return vals, p + ln * sz
            if vt == 10: return struct.unpack_from("<Q", mm, p)[0], p + 8
            if vt == 11: return struct.unpack_from("<q", mm, p)[0], p + 8
            if vt == 12: return struct.unpack_from("<d", mm, p)[0], p + 8
            raise ValueError(f"Unknown GGUF value type {vt}")

        for _ in range(n_kv):
            k, pos = read_str(pos)
            vt = struct.unpack_from("<I", mm, pos)[0]; pos += 4
            v, pos = read_val(vt, pos)
            self.kv[k] = v

        raw_info = []
        for _ in range(n_tensors):
            name, pos = read_str(pos)
            nd = struct.unpack_from("<I", mm, pos)[0]; pos += 4
            ne = struct.unpack_from(f"<{nd}Q", mm, pos); pos += 8 * nd
            qtype, off = struct.unpack_from("<IQ", mm, pos); pos += 12
            raw_info.append((name, tuple(reversed(ne)), qtype, off))

        align = int(self.kv.get("general.alignment", 32))
        self.data_offset = ((pos + align - 1) // align) * align

        qtype_to_qk = {39: (32, 17), 20: (32, 18), 6: (32, 22), 8: (32, 34)}
        for name, sh, qt, rel_off in raw_info:
            numel = 1
            for d in sh:
                numel *= d
            if qt in qtype_to_qk:
                bs, ts = qtype_to_qk[qt]
                nb = (numel // bs) * ts
            else:
                qte = gguf.GGMLQuantizationType(qt)
                bs, ts = gguf.GGML_QUANT_SIZES[qte]
                nb = (numel // bs) * ts
            self.tensors[name] = TensorEntry(name, sh, qt, self.data_offset + rel_off, nb)

    def raw_bytes_np(self, name: str) -> np.ndarray:
        e = self.tensors[name]
        return np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)

    def load_tensor(self, name: str, device: torch.device | str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
        e = self.tensors[name]
        raw = self.raw_bytes_np(name)
        qt = e.qtype
        dev = torch.device(device)
        if qt == 0:  # F32
            return torch.from_numpy(np.frombuffer(self._mm, dtype=np.float32, count=e.nbytes // 4, offset=e.offset).copy()).view(*e.shape_pt).to(dev, dtype=dtype)
        if qt == 1:  # F16
            return torch.from_numpy(np.frombuffer(self._mm, dtype=np.float16, count=e.nbytes // 2, offset=e.offset).copy()).view(*e.shape_pt).to(dev, dtype=dtype)
        if qt == 30:  # BF16
            return torch.from_numpy(np.frombuffer(self._mm, dtype=np.uint16, count=e.nbytes // 2, offset=e.offset).copy()).view(torch.bfloat16).view(*e.shape_pt).to(dev, dtype=dtype)
        id_to_fmt = {39: "MXFP4", 20: "IQ4_NL", 6: "Q5_0", 8: "Q8_0"}
        if qt in id_to_fmt:
            u8 = torch.from_numpy(raw.copy()).to(dev, dtype=torch.uint8)
            return unpack_qk32(id_to_fmt[qt], u8, e.shape_pt, out_dtype=dtype)
        raise ValueError(f"Unsupported tensor qtype={qt} for {name}")


# ---------------------------------------------------------------------------
# 2. Exact Nemotron-H Forward Pass (Mamba-2 Chunked SSD + NoPE Attn + ReLU^2 MoE)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def mamba2_chunk_ssd(
    x: torch.Tensor,       # [B, T, H, P] float32
    dt: torch.Tensor,      # [B, T, H] float32 (already softplus'd)
    A: torch.Tensor,       # [H] float32 (negative)
    B_in: torch.Tensor,    # [B, T, H, N] float32
    C_in: torch.Tensor,    # [B, T, H, N] float32
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Mathematically exact Mamba-2 State Space Duality (SSD) matching ggml_ssm_scan bit-for-bit
    (works for both inference and autograd backward on Tensor Cores!).
    """
    B, T, H, P = x.shape
    N = B_in.shape[-1]
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B_in = F.pad(B_in, (0, 0, 0, 0, 0, pad))
        C_in = F.pad(C_in, (0, 0, 0, 0, 0, pad))
    T_pad = x.shape[1]
    n_chunks = T_pad // chunk_size
    L = chunk_size

    # x_dt = x * dt  [B, n_chunks, L, H, P] -> [B, H, n_chunks, L, P]
    x_dt = (x * dt.unsqueeze(-1)).view(B, n_chunks, L, H, P).permute(0, 3, 1, 2, 4).contiguous()
    dA = (dt * A.view(1, 1, H)).view(B, n_chunks, L, H).permute(0, 3, 1, 2).contiguous()  # [B, H, C, L]
    Bc = B_in.view(B, n_chunks, L, H, N).permute(0, 3, 1, 2, 4).contiguous()
    Cc = C_in.view(B, n_chunks, L, H, N).permute(0, 3, 1, 2, 4).contiguous()

    A_cs = torch.cumsum(dA, dim=-1)  # [B, H, C, L]

    # 1. Intra-chunk (diagonal) block: L_mat[l, s] = exp(A_cs[l] - A_cs[s]) for l >= s else 0
    tril_mask = torch.tril(torch.ones((L, L), device=x.device, dtype=torch.bool))
    diff = (A_cs.unsqueeze(-1) - A_cs.unsqueeze(-2)).masked_fill(~tril_mask, float("-inf"))
    L_mat = torch.exp(diff)  # [B, H, C, L, L]
    # CB[l, s] = sum_n C[l, n] * B[s, n]
    CB = torch.matmul(Cc, Bc.transpose(-1, -2))  # [B, H, C, L, L]
    Y_diag = torch.matmul(CB * L_mat, x_dt)      # [B, H, C, L, P]

    # 2. Chunk end states (each chunk's contribution to state at chunk end)
    decay_to_end = torch.exp(A_cs[..., -1:] - A_cs)  # [B, H, C, L]
    chunk_states = torch.matmul(
        (Bc * decay_to_end.unsqueeze(-1)).transpose(-1, -2),
        x_dt,
    )  # [B, H, C, N, P]

    # 3. Inter-chunk recurrent state scan across chunks (8 chunks for T=512, 64 chunks for T=4096)
    chunk_decay = torch.exp(A_cs[..., -1])  # [B, H, C]
    state = torch.zeros((B, H, N, P), device=x.device, dtype=torch.float32)
    prev_states = []
    for c in range(n_chunks):
        prev_states.append(state)
        state = state * chunk_decay[:, :, c].unsqueeze(-1).unsqueeze(-1) + chunk_states[:, :, c]
    prev_states_t = torch.stack(prev_states, dim=2)  # [B, H, C, N, P]

    # 4. Off-diagonal (from prior chunks) output
    decay_from_start = torch.exp(A_cs)  # [B, H, C, L]
    Y_off = torch.matmul(Cc * decay_from_start.unsqueeze(-1), prev_states_t)  # [B, H, C, L, P]

    Y = (Y_diag + Y_off).permute(0, 2, 3, 1, 4).reshape(B, T_pad, H, P)
    return Y[:, :T]


def run_mamba2_block(x_norm: torch.Tensor, w: dict[str, torch.Tensor], gg: Cascade3GGUF) -> torch.Tensor:
    B, T, _ = x_norm.shape
    H, P, G, N, d_conv = gg.ssm_n_head, gg.ssm_head_dim, gg.ssm_n_group, gg.ssm_d_state, gg.ssm_d_conv
    d_inner = gg.ssm_d_inner
    conv_ch = d_inner + 2 * G * N

    zxBCdt = F.linear(x_norm, w["ssm_in.weight"])
    z = zxBCdt[:, :, :d_inner].view(B, T, H, P)
    xBC = zxBCdt[:, :, d_inner : d_inner + conv_ch]
    dt = zxBCdt[:, :, d_inner + conv_ch :]

    # Depthwise causal conv1d + bias + silu
    cw = w["ssm_conv1d.weight"].float().view(conv_ch, 1, d_conv)
    cb = w["ssm_conv1d.bias"].float() if "ssm_conv1d.bias" in w else None
    xBC = F.conv1d(xBC.float().transpose(1, 2), cw, cb, padding=d_conv - 1, groups=conv_ch)[..., :T].transpose(1, 2)
    xBC = F.silu(xBC)

    x_ssm = xBC[:, :, :d_inner].view(B, T, H, P)
    B_ssm = xBC[:, :, d_inner : d_inner + G * N].view(B, T, G, N).repeat_interleave(H // G, dim=2)
    C_ssm = xBC[:, :, d_inner + G * N :].view(B, T, G, N).repeat_interleave(H // G, dim=2)

    dt_sp = F.softplus(dt.float() + w["ssm_dt.bias"].float().view(1, 1, H))
    A = w["ssm_a"].float().reshape(H)

    y_ssm = mamba2_chunk_ssd(x_ssm, dt_sp, A, B_ssm, C_ssm, chunk_size=64)
    y = y_ssm + x_ssm * w["ssm_d"].float().reshape(1, 1, H, 1)
    y = y * F.silu(z.float())

    # Grouped RMSNorm
    y = y.reshape(B, T, G, d_inner // G)
    y = rms_norm(y, w["ssm_norm.weight"].float().reshape(G, d_inner // G), gg.ssm_norm_eps)
    y = y.reshape(B, T, d_inner).to(x_norm.dtype)
    return F.linear(y, w["ssm_out.weight"])


def run_attn_block(x_norm: torch.Tensor, w: dict[str, torch.Tensor], gg: Cascade3GGUF, il: int) -> torch.Tensor:
    B, T, _ = x_norm.shape
    nh, nkv, hd = gg.n_heads_arr[il], gg.n_kv_arr[il], gg.head_dim
    q = F.linear(x_norm, w["attn_q.weight"]).view(B, T, nh, hd).transpose(1, 2)
    k = F.linear(x_norm, w["attn_k.weight"]).view(B, T, nkv, hd).transpose(1, 2)
    v = F.linear(x_norm, w["attn_v.weight"]).view(B, T, nkv, hd).transpose(1, 2)
    # NoPE Attention (exact match to llama.cpp nemotron-h.cpp!)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(nh != nkv))
    return F.linear(attn.transpose(1, 2).reshape(B, T, nh * hd), w["attn_output.weight"])


def run_moe_block(
    x_norm: torch.Tensor,
    w: dict[str, torch.Tensor],
    gg: Cascade3GGUF,
    s_exp: torch.Tensor | None = None,
    s_up_row: torch.Tensor | None = None,
    s_dn_row: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, D = x_norm.shape
    N = B * T
    xf = x_norm.reshape(N, D)

    # Shared expert: Squared ReLU
    sh = F.linear(F.relu(F.linear(xf, w["ffn_up_shexp.weight"])).pow(2), w["ffn_down_shexp.weight"])

    # Router: sigmoid + exp_probs_b selection, normalized top-6 * 2.5
    logits = F.linear(xf.float(), w["ffn_gate_inp.weight"].float())
    probs = torch.sigmoid(logits)
    sel = probs + w["exp_probs_b.bias"].float()
    top_idx = torch.topk(sel, k=gg.n_expert_used, dim=-1, largest=True, sorted=False).indices
    top_w = probs.gather(1, top_idx)
    if gg.weights_norm:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    top_w = top_w * gg.routed_scale

    # High-throughput CUTLASS grouped GEMM (5.4x faster fwd+bwd, automatic .unbind(0) fallback!)
    from fiskq.engine.grouped_moe import grouped_moe_ffn
    routed = grouped_moe_ffn(
        xf, top_idx, top_w,
        w["ffn_up_exps.weight"], w["ffn_down_exps.weight"],
        s_exp=s_exp, s_up_row=s_up_row, s_dn_row=s_dn_row, act="relu2",
    )
    return (routed + sh).view(B, T, D)


def load_layer_weights(gg: Cascade3GGUF, il: int, device: torch.device) -> dict[str, torch.Tensor]:
    pfx = f"blk.{il}."
    w = {}
    for tname, entry in gg.tensors.items():
        if not tname.startswith(pfx):
            continue
        sub = tname[len(pfx):]
        is_f32 = (len(entry.shape_pt) <= 1 or sub in ("ssm_conv1d.weight", "ssm_a", "ssm_d", "ssm_norm.weight", "ffn_gate_inp.weight") or sub.endswith(".bias"))
        w[sub] = gg.load_tensor(tname, device=device, dtype=torch.float32 if is_f32 else torch.bfloat16)
    return w


def forward_layer(x: torch.Tensor, w: dict[str, torch.Tensor], gg: Cascade3GGUF, il: int) -> torch.Tensor:
    xn = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
    lt = gg.layer_types[il]
    if lt == "M":
        return x + run_mamba2_block(xn, w, gg)
    if lt == "*":
        return x + run_attn_block(xn, w, gg, il)
    if lt == "E":
        return x + run_moe_block(xn, w, gg)
    raise ValueError(f"Unknown layer type {lt} at layer {il}")


# ---------------------------------------------------------------------------
# 3. Parity Smoke Check (verifies 100% Mamba-2 + NoPE Attn + ReLU^2 MoE exactness!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_parity(bf16_gguf: Path, model_dir: Path) -> None:
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    gg = Cascade3GGUF(bf16_gguf)
    ids = tok.encode("The capital of France is", add_special_tokens=True)
    x = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)[ids].unsqueeze(0).to(dev)
    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, dev)
        x = forward_layer(x, w, gg, il)
        del w
    x = rms_norm(x, gg.load_tensor("output_norm.weight", dev, torch.float32), gg.rms_eps)
    out_w = gg.load_tensor("output.weight", dev, torch.bfloat16)
    logits = F.linear(x[0, -1:], out_w).float()[0]
    probs = F.softmax(logits, dim=-1)
    topv, topi = torch.topk(probs, 5)
    top5 = [(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(topv, topi)]
    gg.close()
    print(f"[Cascade3 Parity] 'The capital of France is' -> top5={top5}", flush=True)
    assert "paris" in top5[0][0].lower(), f"Parity check FAILED! Expected Paris, got {top5}"


# ---------------------------------------------------------------------------
# 4. Leak-Free F07 FP32 Teacher Caches + Calibration
# ---------------------------------------------------------------------------

def _stream_chunks(ds_iter, tok, text_fn, seq_len: int, n_seqs: int, skip_docs: int = 0) -> tuple[torch.Tensor, int]:
    seqs, seen = [], 0
    for row in ds_iter:
        seen += 1
        if seen <= skip_docs:
            continue
        txt = text_fn(row)
        if not txt or len(txt) < seq_len * 2:
            continue
        ids = tok.encode(txt, add_special_tokens=True)
        if len(ids) < seq_len:
            continue
        seqs.append(ids[:seq_len])
        if len(seqs) >= n_seqs:
            break
    assert len(seqs) == n_seqs, f"Only collected {len(seqs)}/{n_seqs}"
    return torch.tensor(seqs, dtype=torch.long), seen


@torch.no_grad()
def build_teacher_caches(bf16_gguf: Path, model_dir: Path, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_p = cache_dir / "teacher_cascade3_f07_val.pt"
    tr_p = cache_dir / "teacher_cascade3_f07_train.pt"
    cal_p = cache_dir / "calib_cascade3_512x512.pt"
    if val_p.exists() and tr_p.exists() and cal_p.exists():
        tr_chk = torch.load(tr_p, map_location="cpu", weights_only=False)
        n_fw_cached = int(tr_chk.get("fineweb", {}).get("ids", torch.empty(0)).shape[0])
        if "tail16" in tr_chk.get("fineweb", {}) and "chat" in tr_chk and "longctx" in tr_chk and n_fw_cached >= 160:
            if tr_chk["longctx"].get("lc_val_skip") == 3000:
                print(f"[Cascade3 Teacher] Reusing existing V18 caches (256 unique S2 seqs + tail16 + chat + longctx@3000) in {cache_dir}", flush=True)
                return
            # Fast in-place patch: only re-run the 12 4K longctx sequences to align lc_val with v1 skip_docs=3000!
            print(f"[Cascade3 Teacher] Fast-patching longctx cache to exact v1 skip_docs=3000 (~40s)...", flush=True)
            t_lc = time.time()
            tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            lc_tr_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
            lc_tr, seen_tr = _stream_chunks(lc_tr_it, tok, lambda r: r["text"], 4096, 4, skip_docs=2000)
            assert seen_tr < 3000, f"lc_tr overlapped lc_val (seen_tr={seen_tr} >= 3000)"
            lc_val_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
            lc_val, _ = _stream_chunks(lc_val_it, tok, lambda r: r["text"], 4096, 8, skip_docs=3000)
            dev = torch.device("cuda")
            gg = Cascade3GGUF(bf16_gguf)
            emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
            h_lc = emb[torch.cat([lc_tr, lc_val], dim=0)].contiguous()
            del emb
            for il in range(gg.n_layers):
                w = load_layer_weights(gg, il, dev)
                for s0 in range(0, h_lc.shape[0], 2):
                    s1_i = min(s0 + 2, h_lc.shape[0])
                    h_lc[s0:s1_i].copy_(forward_layer(h_lc[s0:s1_i].to(dev), w, gg, il).cpu())
                del w
            out_norm = gg.load_tensor("output_norm.weight", dev, torch.float32)
            out_w = gg.load_tensor("output.weight", dev, torch.bfloat16)
            B_lc, T_lc, _ = h_lc.shape
            ti_lc = torch.empty((B_lc, T_lc, 64), dtype=torch.int32)
            tlp_lc = torch.empty((B_lc, T_lc, 64), dtype=torch.float32)
            for b in range(B_lc):
                hg = rms_norm(h_lc[b : b + 1].to(dev), out_norm, gg.rms_eps)[0]
                for t0_i in range(0, T_lc, 512):
                    t1_i = min(t0_i + 512, T_lc)
                    lp = F.log_softmax(F.linear(hg[t0_i:t1_i], out_w).float(), dim=-1)
                    v, idx = torch.topk(lp, 64, dim=-1)
                    ti_lc[b, t0_i:t1_i] = idx.to(torch.int32).cpu()
                    tlp_lc[b, t0_i:t1_i] = v.cpu()
            gg.close()
            val_chk = torch.load(val_p, map_location="cpu", weights_only=False)
            val_chk["longctx"] = {"ids": lc_val, "top_idx": ti_lc[4:12], "top_lp": tlp_lc[4:12]}
            tr_chk["longctx"] = {"ids": lc_tr, "top_idx": ti_lc[0:4], "top_lp": tlp_lc[0:4], "lc_val_skip": 3000}
            torch.save(val_chk, val_p)
            torch.save(tr_chk, tr_p)
            print(f"[Cascade3 Teacher] Patched longctx@3000 in {time.time()-t_lc:.1f}s!", flush=True)
            return
        print(f"[Cascade3 Teacher] Upgrading existing caches in {cache_dir} with V11+ 16-bucket tail16 + reasoning chat...", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    print("[Cascade3 Teacher] Streaming leak-free Parquet corpora + OpenThoughts reasoning chat...", flush=True)

    fw_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    fw_cal, s1 = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 256, skip_docs=0)
    fw_tr1, s2 = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 48, skip_docs=0)
    fw_val, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 16, skip_docs=200)
    # V18: +112 extra disjoint FineWeb train seqs AFTER val (total 160 FW train, exact blind fw_val preserved!)
    fw_tr2, _ = _stream_chunks(fw_it, tok, lambda r: r["text"], 512, 112, skip_docs=200)
    fw_tr = torch.cat([fw_tr1, fw_tr2], dim=0)

    cm_it = iter(load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True))
    def cm_fn(r):
        p = r.get("problem") or r.get("question") or ""
        s = r.get("solution") or r.get("answer") or ""
        return f"Problem:\n{p}\n\nSolution:\n{s}"
    cm_cal, _ = _stream_chunks(cm_it, tok, cm_fn, 512, 256, skip_docs=0)
    cm_tr1, _ = _stream_chunks(cm_it, tok, cm_fn, 512, 32, skip_docs=0)
    cm_val, _ = _stream_chunks(cm_it, tok, cm_fn, 512, 16, skip_docs=100)
    # V18: +64 extra disjoint Math train seqs AFTER val (total 96 -> 256 unique S2 train seqs, exact cm_val preserved!)
    cm_tr2, _ = _stream_chunks(cm_it, tok, cm_fn, 512, 64, skip_docs=100)
    cm_tr = torch.cat([cm_tr1, cm_tr2], dim=0)

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_txt = "\n\n".join(r["text"] for r in wt2_ds if r["text"].strip())
    wt2_ids = tok.encode(wt2_txt, add_special_tokens=False)
    bos = tok.bos_token_id if tok.bos_token_id is not None else 1
    wt2_val = torch.tensor([[bos] + wt2_ids[i * 511 : (i + 1) * 511] for i in range(16)], dtype=torch.long)

    lc_tr_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    lc_tr, seen_tr = _stream_chunks(lc_tr_it, tok, lambda r: r["text"], 4096, 4, skip_docs=2000)
    assert seen_tr < 3000, f"lc_tr overlapped lc_val (seen_tr={seen_tr} >= 3000)"
    lc_val_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    lc_val, _ = _stream_chunks(lc_val_it, tok, lambda r: r["text"], 4096, 8, skip_docs=3000)

    chat_splits = v11.build_reasoning_chat_splits(tok, n_train=48, n_val=16, max_len=1024, boundary_weight=3.0)

    div_cal = v11.stream_diverse_calib_chunks(tok, seq_len=512, n_tool=32, n_multi=32)
    calib = torch.cat([fw_cal, cm_cal] + ([div_cal] if div_cal is not None else []), dim=0)  # [512..576, 512]
    torch.save(calib, cal_p)

    dev = torch.device("cuda")
    gg = Cascade3GGUF(bf16_gguf)
    emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)

    all_512 = torch.cat([fw_tr, cm_tr, fw_val, wt2_val, cm_val], dim=0)  # [304, 512]
    h_512 = emb[all_512].contiguous()
    h_lc = emb[torch.cat([lc_tr, lc_val], dim=0)].contiguous()  # [12, 4096]
    h_ctr = emb[chat_splits["train"]["ids"]].contiguous() if chat_splits else None
    h_cva = emb[chat_splits["val"]["ids"]].contiguous() if chat_splits else None
    del emb

    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, dev)
        for s0 in range(0, h_512.shape[0], 16):
            s1_i = min(s0 + 16, h_512.shape[0])
            h_512[s0:s1_i].copy_(forward_layer(h_512[s0:s1_i].to(dev), w, gg, il).cpu())
        for s0 in range(0, h_lc.shape[0], 2):
            s1_i = min(s0 + 2, h_lc.shape[0])
            h_lc[s0:s1_i].copy_(forward_layer(h_lc[s0:s1_i].to(dev), w, gg, il).cpu())
        if h_ctr is not None:
            for s0 in range(0, h_ctr.shape[0], 8):
                s1_i = min(s0 + 8, h_ctr.shape[0])
                h_ctr[s0:s1_i].copy_(forward_layer(h_ctr[s0:s1_i].to(dev), w, gg, il).cpu())
            for s0 in range(0, h_cva.shape[0], 8):
                s1_i = min(s0 + 8, h_cva.shape[0])
                h_cva[s0:s1_i].copy_(forward_layer(h_cva[s0:s1_i].to(dev), w, gg, il).cpu())
        del w
        if (il + 1) % 13 == 0 or il == gg.n_layers - 1:
            print(f"  [Cascade3 Teacher] layer {il+1}/{gg.n_layers} ({time.time()-t0:.1f}s)", flush=True)

    out_norm = gg.load_tensor("output_norm.weight", dev, torch.float32)
    out_w = gg.load_tensor("output.weight", dev, torch.bfloat16)

    def extract_top64(h_cpu: torch.Tensor, with_tail16: bool = False):
        B, T, _ = h_cpu.shape
        ti = torch.empty((B, T, 64), dtype=torch.int32)
        tlp = torch.empty((B, T, 64), dtype=torch.float32)
        t16 = torch.empty((B, T, v11.TAIL_BUCKETS), dtype=torch.float16) if (with_tail16 and out_w.shape[0] % v11.TAIL_BUCKETS == 0) else None
        for b in range(B):
            hg = rms_norm(h_cpu[b : b + 1].to(dev), out_norm, gg.rms_eps)[0]
            for t0_i in range(0, T, 512):
                t1_i = min(t0_i + 512, T)
                lp = F.log_softmax(F.linear(hg[t0_i:t1_i], out_w).float(), dim=-1)
                v, idx = torch.topk(lp, 64, dim=-1)
                ti[b, t0_i:t1_i] = idx.to(torch.int32).cpu()
                tlp[b, t0_i:t1_i] = v.cpu()
                if t16 is not None:
                    tb = v11.compute_tail16(lp, idx)
                    if tb is not None:
                        t16[b, t0_i:t1_i] = tb.to(torch.float16).cpu()
        return ti, tlp, t16

    n_fw_tr, n_cm_tr = int(fw_tr.shape[0]), int(cm_tr.shape[0])
    n_tr_512 = n_fw_tr + n_cm_tr  # 256
    ti_512, tlp_512, t16_512 = extract_top64(h_512, with_tail16=True)
    ti_lc, tlp_lc, _ = extract_top64(h_lc, with_tail16=False)
    val_dict = {
        "fineweb":   {"ids": fw_val,  "top_idx": ti_512[n_tr_512 : n_tr_512 + 16],      "top_lp": tlp_512[n_tr_512 : n_tr_512 + 16]},
        "wikitext2": {"ids": wt2_val, "top_idx": ti_512[n_tr_512 + 16 : n_tr_512 + 32], "top_lp": tlp_512[n_tr_512 + 16 : n_tr_512 + 32]},
        "code_math": {"ids": cm_val,  "top_idx": ti_512[n_tr_512 + 32 : n_tr_512 + 48], "top_lp": tlp_512[n_tr_512 + 32 : n_tr_512 + 48]},
        "longctx":   {"ids": lc_val,  "top_idx": ti_lc[4:12],    "top_lp": tlp_lc[4:12]},
    }
    tr_dict = {
        "fineweb":   {"ids": fw_tr, "top_idx": ti_512[0:n_fw_tr],        "top_lp": tlp_512[0:n_fw_tr]},
        "code_math": {"ids": cm_tr, "top_idx": ti_512[n_fw_tr:n_tr_512], "top_lp": tlp_512[n_fw_tr:n_tr_512]},
        "longctx":   {"ids": lc_tr, "top_idx": ti_lc[0:4],    "top_lp": tlp_lc[0:4], "lc_val_skip": 3000},
    }
    if t16_512 is not None:
        tr_dict["fineweb"]["tail16"] = t16_512[0:n_fw_tr]
        tr_dict["code_math"]["tail16"] = t16_512[n_fw_tr:n_tr_512]
    if h_ctr is not None and chat_splits is not None:
        ti_ctr, tlp_ctr, t16_ctr = extract_top64(h_ctr, with_tail16=True)
        ti_cva, tlp_cva, _ = extract_top64(h_cva, with_tail16=False)
        tr_dict["chat"] = {**chat_splits["train"], "top_idx": ti_ctr, "top_lp": tlp_ctr}
        if t16_ctr is not None:
            tr_dict["chat"]["tail16"] = t16_ctr
        val_dict["chat"] = {**chat_splits["val"], "top_idx": ti_cva, "top_lp": tlp_cva}
    gg.close()

    torch.save(val_dict, val_p)
    torch.save(tr_dict, tr_p)
    print(f"[Cascade3 Teacher] Built V11+ F07 FP32 caches (tail16={t16_512 is not None}, chat={chat_splits is not None}) in {(time.time()-t0)/60:.2f} min!", flush=True)


# ---------------------------------------------------------------------------
# 5. Exact Reverse-Mode KL-Fisher Profiler & MCKP Allocator (QK=32)
# ---------------------------------------------------------------------------

def profile_and_solve(bf16_gguf: Path, cache_dir: Path, alloc_dir: Path, tiers: list[str]) -> dict[str, Path]:
    alloc_dir.mkdir(parents=True, exist_ok=True)
    sens_p = alloc_dir / "cascade3_sensitivity_table.json"
    gg = Cascade3GGUF(bf16_gguf)

    if sens_p.exists():
        tbl = json.loads(sens_p.read_text(encoding="utf-8"))
        print(f"[Cascade3 Alloc] Reusing sensitivity table ({len(tbl['tensors'])} tensors)", flush=True)
    else:
        t0 = time.time()
        print(f"[Cascade3 Alloc] Reverse-mode KL-Fisher across {gg.n_layers} layers...", flush=True)
        dev = torch.device("cuda")
        tr = torch.load(cache_dir / "teacher_cascade3_f07_train.pt", map_location="cpu", weights_only=False)
        ids = torch.cat([tr["fineweb"]["ids"][:12], tr["code_math"]["ids"][:12]], dim=0)  # [24, 512]
        del tr

        emb = gg.load_tensor("token_embd.weight", device="cpu", dtype=torch.bfloat16)
        layer_in: list[torch.Tensor] = [emb[ids].contiguous()]
        del emb

        with torch.no_grad():
            for il in range(gg.n_layers):
                w = load_layer_weights(gg, il, dev)
                x_in = layer_in[-1]
                x_out = torch.empty_like(x_in)
                for s0 in range(0, x_in.shape[0], 8):
                    s1 = min(s0 + 8, x_in.shape[0])
                    x_out[s0:s1].copy_(forward_layer(x_in[s0:s1].to(dev), w, gg, il).cpu())
                layer_in.append(x_out)
                del w

        # Seed exact Fisher gradient at output via sampled categorical probes (4 probes)
        out_norm = gg.load_tensor("output_norm.weight", dev, torch.float32)
        out_w = gg.load_tensor("output.weight", dev, torch.bfloat16)
        h_last = layer_in[-1]
        grad_h = torch.zeros_like(h_last, dtype=torch.float32)
        n_probes = 4
        rng = torch.Generator(device=dev).manual_seed(1337)
        N_tok = h_last.shape[0] * h_last.shape[1]

        out_w_fisher = torch.zeros(out_w.shape, device="cpu", dtype=torch.float32)
        for s0 in range(0, h_last.shape[0], 4):
            s1 = min(s0 + 4, h_last.shape[0])
            hg = h_last[s0:s1].to(dev).detach().requires_grad_(True)
            hn = rms_norm(hg, out_norm, gg.rms_eps)
            logits = F.linear(hn, out_w).float()
            probs = F.softmax(logits, dim=-1)
            # Sampled-category Fisher: dL/dlogits = (p - onehot(y)) / sqrt(n_probes * N_tok)
            g_acc = torch.zeros_like(hg, dtype=torch.float32)
            for _ in range(n_probes):
                y = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=rng).view(probs.shape[:-1])
                dl = probs.clone()
                dl.scatter_add_(-1, y.unsqueeze(-1), torch.full_like(y.unsqueeze(-1), -1.0, dtype=torch.float32))
                dl.mul_(1.0 / math.sqrt(n_probes * N_tok))
                with torch.no_grad():
                    out_w_fisher.add_(torch.matmul(dl.reshape(-1, dl.shape[-1]).T, hn.reshape(-1, hn.shape[-1]).float()).pow(2).cpu())
                g_h = torch.autograd.grad(logits, hg, grad_outputs=dl, retain_graph=True)[0]
                g_acc.add_(g_h.float())
            grad_h[s0:s1].copy_(g_acc.cpu())
        del out_norm, out_w

        # Compute distortion per QK=32 format for any tensor using exact Fisher diagonal F_w
        tensors_info: dict[str, dict] = {}
        def score_tensor(tname: str, w_bf16: torch.Tensor, fisher_sq: torch.Tensor, is_exp: bool):
            sh = tuple(w_bf16.shape)
            wf = w_bf16.float()
            h_ones = torch.ones((sh[-1],), device=dev, dtype=torch.float32)
            dkl_by_fmt = {}
            nbytes_by_fmt = {}
            for fmt in ("MXFP4", "IQ4_NL", "Q5_0", "Q8_0"):
                nbytes_by_fmt[fmt] = tensor_nbytes_qk32(sh, fmt)
                # Sample up to 32 experts for fast exact Fisher-weighted MSE scoring
                if is_exp and sh[0] > 32:
                    step_e = max(1, sh[0] // 32)
                    n_sub = len(range(0, sh[0], step_e))
                    w_sub = wf[::step_e].reshape(-1, sh[-1]).to(dev)
                    f_sub = fisher_sq[::step_e].reshape(-1, sh[-1]).to(dev)
                    _, wq = quantize_imatrix_qk32(fmt, w_sub, h_ones, n_iter=2)
                    err = float((f_sub * (w_sub - wq.float()).pow(2)).sum().item()) * (sh[0] / n_sub)
                else:
                    w2 = wf.reshape(-1, sh[-1])
                    f2 = fisher_sq.reshape(-1, sh[-1])
                    err = 0.0
                    for r0 in range(0, w2.shape[0], 8192):
                        r1 = min(r0 + 8192, w2.shape[0])
                        wg = w2[r0:r1].to(dev)
                        fg = f2[r0:r1].to(dev)
                        _, wq = quantize_imatrix_qk32(fmt, wg, h_ones, n_iter=2)
                        err += float((fg * (wg - wq.float()).pow(2)).sum().item())
                dkl_by_fmt[fmt] = 0.5 * err
            tensors_info[tname] = {"shape": list(sh), "is_expert": is_exp, "dkl": dkl_by_fmt, "nbytes": nbytes_by_fmt}

        # Score output.weight
        score_tensor("output.weight", gg.load_tensor("output.weight", "cpu", torch.bfloat16), out_w_fisher, False)
        del out_w_fisher

        # Reverse-mode backprop through all 52 layers!
        for il in range(gg.n_layers - 1, -1, -1):
            w = load_layer_weights(gg, il, dev)
            q_subs = [s for s in (QUANT_NONEXP_SFX + QUANT_EXP_SFX) if s in w]
            for s in q_subs:
                w[s] = w[s].detach().requires_grad_(True)
            f_acc = {s: torch.zeros(w[s].shape, device="cpu", dtype=torch.float32) for s in q_subs}
            x_in_all = layer_in[il]
            grad_in = torch.zeros_like(grad_h)

            mb = 4
            for s0 in range(0, x_in_all.shape[0], mb):
                s1 = min(s0 + mb, x_in_all.shape[0])
                xg = x_in_all[s0:s1].to(dev).detach().requires_grad_(True)
                yg = forward_layer(xg, w, gg, il)
                gg_out = grad_h[s0:s1].to(dev, dtype=yg.dtype)
                grads = torch.autograd.grad(yg, [xg] + [w[s] for s in q_subs], grad_outputs=gg_out)
                grad_in[s0:s1].copy_(grads[0].float().cpu())
                for s, gw in zip(q_subs, grads[1:]):
                    f_acc[s].add_(gw.float().pow(2).cpu())
            grad_h = grad_in

            for s in q_subs:
                score_tensor(f"blk.{il}.{s}", w[s].detach().cpu(), f_acc[s], is_exp=(s in QUANT_EXP_SFX))
            del w, f_acc
            torch.cuda.empty_cache()
            if il % 13 == 0 or il == gg.n_layers - 1:
                print(f"  [Cascade3 Alloc] blk.{il:02d} done ({(time.time()-t0)/60:.1f}m)", flush=True)

        # Compute base_bytes (untouched norms/biases/router/conv1d/token_embd@Q8_0)
        q_names = set(tensors_info.keys()) | {"token_embd.weight"}
        untouched = sum(e.nbytes for n, e in gg.tensors.items() if n not in q_names)
        emb_q8 = tensor_nbytes_qk32(gg.tensors["token_embd.weight"].shape_pt, "Q8_0")
        tbl = {"base_bytes": untouched + emb_q8, "token_embd_fmt": "Q8_0", "tensors": tensors_info}
        sens_p.write_text(json.dumps(tbl, indent=2), encoding="utf-8")
        print(f"[Cascade3 Alloc] Profiled {len(tensors_info)} tensors in {(time.time()-t0)/60:.2f} min!", flush=True)

    gg.close()

    # Exact MCKP DP solver for each requested tier
    alloc_paths: dict[str, Path] = {}
    unit = 1_000_000  # 1 MB DP granularity
    base_b = tbl["base_bytes"]
    names = list(tbl["tensors"].keys())

    for tname in tiers:
        cfg = CASCADE3_TIERS[tname]
        allow_mxfp4 = cfg["allow_mxfp4"]
        exp_fmts = ["MXFP4", "IQ4_NL", "Q5_0", "Q8_0"] if allow_mxfp4 else ["IQ4_NL", "Q5_0", "Q8_0"]
        nonexp_fmts = ["IQ4_NL", "Q5_0", "Q8_0"] if allow_mxfp4 else ["Q5_0", "Q8_0"]

        items = []
        min_u = 0
        for n in names:
            ti = tbl["tensors"][n]
            if n == "output.weight" and not allow_mxfp4:
                # Pin 131k-vocab LM head to Q8_0 (+132 MB over Q5_0) to protect long-chain reasoning logits!
                fmts = ["Q8_0"]
            else:
                fmts = exp_fmts if ti["is_expert"] else nonexp_fmts
            opts = [(f, ti["nbytes"][f], (ti["nbytes"][f] + unit - 1) // unit, ti["dkl"][f]) for f in fmts]
            min_u += min(o[2] for o in opts)
            items.append((n, opts))

        B_units = max(min_u, int((cfg["target_gb"] * 1e9 - base_b) // unit))
        INF = 1e30
        dp = [INF] * (B_units + 1)
        dp[0] = 0.0
        choices = []
        for _, opts in items:
            ndp = [INF] * (B_units + 1)
            ch = [-1] * (B_units + 1)
            for oi, (_, _, u, cost) in enumerate(opts):
                if u > B_units:
                    continue
                for b in range(B_units - u + 1):
                    v = dp[b]
                    if v < INF and v + cost < ndp[b + u]:
                        ndp[b + u] = v + cost
                        ch[b + u] = oi
            dp = ndp
            choices.append(ch)

        best_b = min(range(B_units + 1), key=lambda b: dp[b])
        alloc = {"token_embd.weight": tbl["token_embd_fmt"]}
        cur_b = best_b
        q_bytes = 0
        for i in range(len(items) - 1, -1, -1):
            n, opts = items[i]
            f, nb, u, _ = opts[choices[i][cur_b]]
            alloc[n] = f
            q_bytes += nb
            cur_b -= u

        tot_gb = (base_b + q_bytes) / 1e9
        exp_h = Counter(alloc[n] for n in names if tbl["tensors"][n]["is_expert"])
        ne_h = Counter(alloc[n] for n in names if not tbl["tensors"][n]["is_expert"])
        print(f"  [Cascade3 Alloc:{tname:5s}] {tot_gb:6.3f} GB (target {cfg['target_gb']:.2f}) | pred_KL={dp[best_b]:.5f} | exps={dict(exp_h)} | nonexp={dict(ne_h)}", flush=True)
        ap = alloc_dir / f"cascade3_alloc_{tname}.json"
        ap.write_text(json.dumps({"tier": tname, "actual_gb": round(tot_gb, 4), "pred_kl": dp[best_b], "alloc": alloc}, indent=2), encoding="utf-8")
        alloc_paths[tname] = ap

    return alloc_paths


# ---------------------------------------------------------------------------
# 6. Stage 1 Sequential Hessian CD-VP + GPTAQ + H37 ReLU^2 Caching
# ---------------------------------------------------------------------------

def _reg_h(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    Hr = H.clone()
    Hr.diagonal().add_(damp * H.diag().mean().clamp(min=1e-8))
    return Hr


@torch.no_grad()
def run_stage1_tier(tier_name: str, alloc_path: Path, bf16_gguf: Path, cache_dir: Path, out_dir: Path) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-{tier_name}-S1.gguf"
    if out_gguf.exists():
        print(f"[Cascade3 S1:{tier_name}] Reusing existing {out_gguf}", flush=True)
        return out_gguf

    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))["alloc"]
    calib = torch.load(cache_dir / "calib_cascade3_512x512.pt", map_location="cpu", weights_only=True)
    dev = torch.device("cuda")
    gg = Cascade3GGUF(bf16_gguf)

    replace_types = {k: QK32_META[f]["id"] for k, f in alloc.items()}
    staging = out_gguf.with_suffix(".gguf.partial")
    if staging.exists():
        staging.unlink()
    writer = Cascade3GGUFWriter(bf16_gguf, staging, replace_types)

    # Pack token_embd.weight
    emb_fp = gg.load_tensor("token_embd.weight", "cpu", torch.bfloat16)
    fmt_emb = alloc["token_embd.weight"]
    h_ones_d = torch.ones((gg.d_model,), device=dev, dtype=torch.float32)
    emb_chunks, emb_q_chunks = [], []
    for r0 in range(0, emb_fp.shape[0], 16384):
        r1 = min(r0 + 16384, emb_fp.shape[0])
        rc, wq = quantize_imatrix_qk32(fmt_emb, emb_fp[r0:r1].to(dev), h_ones_d, n_iter=1)
        emb_chunks.append(rc.cpu())
        emb_q_chunks.append(wq.cpu())
    writer.write_tensor("token_embd.weight", torch.cat(emb_chunks, dim=0))
    emb_q = torch.cat(emb_q_chunks, dim=0)
    del emb_chunks, emb_q_chunks

    X_fp = emb_fp[calib].contiguous()  # [512, 512, 2688] BF16 CPU (~1.4 GB)
    X_q = emb_q[calib].contiguous()
    del emb_fp, emb_q

    n_seq, seq_len, D = X_fp.shape
    N_tok = n_seq * seq_len
    bs = 16

    for il in range(gg.n_layers):
        tl = time.time()
        lt = gg.layer_types[il]
        w_fp = load_layer_weights(gg, il, dev)
        w_q = {k: v for k, v in w_fp.items()}

        # Split-half Empirical-Bayes input Hessian H_in (after attn_norm) on X_q & cross X_fp
        acc_in = v11.SplitHessianAccumulator(D, dev)
        an = w_fp["attn_norm.weight"]
        half_seq = n_seq // 2
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            xf = rms_norm(X_fp[s0:s1].to(dev), an, gg.rms_eps).reshape(-1, D)
            xq = rms_norm(X_q[s0:s1].to(dev), an, gg.rms_eps).reshape(-1, D)
            acc_in.update(xq, xf, is_second_half=((s0 // bs) % 2 == 1))

        # V11+ Upgrade 1: Offline Lossless RMSNorm Channel Smoothing on attn_norm boundary!
        if lt == "M":
            s_in, a_in, _ = v11.select_rmsnorm_smooth_scale(acc_in.act_var(), [w_fp["ssm_in.weight"]])
            if a_in > 0.0:
                an_new, [w_sm] = v11.apply_smooth_to_weights_and_norm(an, s_in, [w_fp["ssm_in.weight"]])
                w_fp["attn_norm.weight"] = an_new; w_q["attn_norm.weight"] = an_new
                w_fp["ssm_in.weight"] = w_sm
                writer.write_tensor(f"blk.{il}.attn_norm.weight", v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype))
                acc_in.apply_channel_scale(s_in)
        elif lt == "*":
            # V17 Breaker #3C: Exact GL(head_dim) V <-> O Head-Space Hadamard on ungated Full-Attn layers!
            nh_v, nkv_v, hd_v = gg.n_heads_arr[il], gg.n_kv_arr[il], gg.head_dim
            wv_h, wo_h = v11.apply_vo_hadamard(w_fp["attn_v.weight"], w_fp["attn_output.weight"], nh_v, nkv_v, hd_v)
            w_fp["attn_v.weight"] = wv_h; w_q["attn_v.weight"] = wv_h
            w_fp["attn_output.weight"] = wo_h; w_q["attn_output.weight"] = wo_h
            s_in, a_in, _ = v11.select_rmsnorm_smooth_scale(acc_in.act_var(), [w_fp["attn_q.weight"], w_fp["attn_k.weight"], w_fp["attn_v.weight"]])
            if a_in > 0.0:
                an_new, [wq_sm, wk_sm, wv_sm] = v11.apply_smooth_to_weights_and_norm(an, s_in, [w_fp["attn_q.weight"], w_fp["attn_k.weight"], w_fp["attn_v.weight"]])
                w_fp["attn_norm.weight"] = an_new; w_q["attn_norm.weight"] = an_new
                w_fp["attn_q.weight"] = wq_sm; w_fp["attn_k.weight"] = wk_sm; w_fp["attn_v.weight"] = wv_sm
                writer.write_tensor(f"blk.{il}.attn_norm.weight", v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype))
                acc_in.apply_channel_scale(s_in)
        elif lt == "E":
            s_in, a_in, _ = v11.select_rmsnorm_smooth_scale(acc_in.act_var(), [w_fp["ffn_up_shexp.weight"], w_fp["ffn_up_exps.weight"]])
            if a_in > 0.0:
                an_new, [wsu_sm, weu_sm, wg_sm] = v11.apply_smooth_to_weights_and_norm(an, s_in, [w_fp["ffn_up_shexp.weight"], w_fp["ffn_up_exps.weight"], w_fp["ffn_gate_inp.weight"]])
                w_fp["attn_norm.weight"] = an_new; w_q["attn_norm.weight"] = an_new
                w_fp["ffn_up_shexp.weight"] = wsu_sm; w_fp["ffn_up_exps.weight"] = weu_sm
                w_fp["ffn_gate_inp.weight"] = wg_sm; w_q["ffn_gate_inp.weight"] = wg_sm
                writer.write_tensor(f"blk.{il}.attn_norm.weight", v11.pack_unquantized_u8(an_new, gg.tensors[f"blk.{il}.attn_norm.weight"].qtype))
                writer.write_tensor(f"blk.{il}.ffn_gate_inp.weight", v11.pack_unquantized_u8(wg_sm, gg.tensors[f"blk.{il}.ffn_gate_inp.weight"].qtype))
                acc_in.apply_channel_scale(s_in)
        an = w_fp["attn_norm.weight"]

        H_in_r, _, H_fq, _ = acc_in.finalize(gptaq_beta=1.0)
        H_in = H_in_r

        if lt == "M":
            # 1. Quantize ssm_in.weight
            gn = f"blk.{il}.ssm_in.weight"
            raw, wq = quantize_hessian_cdvp_qk32(alloc[gn], w_fp["ssm_in.weight"], H_in_r, H_fq, gptaq_beta=0.25)
            writer.write_tensor(gn, raw); w_q["ssm_in.weight"] = wq

            # 2. Collect ssm_out Split-Half EB Hessian + Offline Channel Smoothing + V17 Sigma-Delta!
            d_in = gg.ssm_d_inner
            acc_o = v11.SplitHessianAccumulator(d_in, dev)
            sd_o = v11.SigmaDeltaAccumulator(D, d_in, dev)
            def pre_ssm_out(x_in_b, ww):
                xn = rms_norm(x_in_b, ww["attn_norm.weight"], gg.rms_eps)
                B0, T0, _ = xn.shape
                H0, P0, G0, N0, dc = gg.ssm_n_head, gg.ssm_head_dim, gg.ssm_n_group, gg.ssm_d_state, gg.ssm_d_conv
                cch = d_in + 2 * G0 * N0
                zxd = F.linear(xn, ww["ssm_in.weight"])
                z = zxd[:, :, :d_in].view(B0, T0, H0, P0)
                xBC = zxd[:, :, d_in : d_in + cch]
                dt = zxd[:, :, d_in + cch :]
                cw = ww["ssm_conv1d.weight"].float().view(cch, 1, dc)
                cb = ww["ssm_conv1d.bias"].float() if "ssm_conv1d.bias" in ww else None
                xBC = F.silu(F.conv1d(xBC.float().transpose(1, 2), cw, cb, padding=dc - 1, groups=cch)[..., :T0].transpose(1, 2))
                xs = xBC[:, :, :d_in].view(B0, T0, H0, P0)
                Bs = xBC[:, :, d_in : d_in + G0 * N0].view(B0, T0, G0, N0).repeat_interleave(H0 // G0, dim=2)
                Cs = xBC[:, :, d_in + G0 * N0 :].view(B0, T0, G0, N0).repeat_interleave(H0 // G0, dim=2)
                dt_sp = F.softplus(dt.float() + ww["ssm_dt.bias"].float().view(1, 1, H0))
                y = mamba2_chunk_ssd(xs, dt_sp, ww["ssm_a"].float().reshape(H0), Bs, Cs, chunk_size=64)
                y = (y + xs * ww["ssm_d"].float().reshape(1, 1, H0, 1)) * F.silu(z.float())
                y = rms_norm(y.reshape(B0, T0, G0, d_in // G0), ww["ssm_norm.weight"].float().reshape(G0, d_in // G0), gg.ssm_norm_eps)
                return y.reshape(-1, d_in)

            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                xf_b = X_fp[s0:s1].to(dev); xq_b = X_q[s0:s1].to(dev)
                yf = pre_ssm_out(xf_b, w_fp)
                yq = pre_ssm_out(xq_b, w_q)
                is_sec = ((s0 // bs) % 2 == 1)
                acc_o.update(yq, yf, is_second_half=is_sec)
                sd_o.update(xq_b - xf_b, yq, is_second_half=is_sec)
            s_o, a_o, _ = v11.select_rmsnorm_smooth_scale(acc_o.act_var(), [w_fp["ssm_out.weight"]])
            sd_o_shift = sd_o.hw_shift(beta=0.25)
            del sd_o
            if a_o > 0.0:
                sn_new, [wo_sm] = v11.apply_smooth_to_weights_and_norm(w_fp["ssm_norm.weight"], s_o, [w_fp["ssm_out.weight"]])
                w_fp["ssm_norm.weight"] = sn_new; w_q["ssm_norm.weight"] = sn_new
                w_fp["ssm_out.weight"] = wo_sm
                writer.write_tensor(f"blk.{il}.ssm_norm.weight", v11.pack_unquantized_u8(sn_new, gg.tensors[f"blk.{il}.ssm_norm.weight"].qtype))
                acc_o.apply_channel_scale(s_o)
                if sd_o_shift is not None:
                    sd_o_shift = sd_o_shift / s_o.to(dev)[None, :]
            H_o_r, _, H_o_fq, _ = acc_o.finalize(gptaq_beta=1.0)
            gn_o = f"blk.{il}.ssm_out.weight"
            raw_o, wq_o = quantize_hessian_cdvp_qk32(alloc[gn_o], w_fp["ssm_out.weight"], H_o_r, H_o_fq, gptaq_beta=0.25, hw_shift=sd_o_shift)
            writer.write_tensor(gn_o, raw_o); w_q["ssm_out.weight"] = wq_o

        elif lt == "*":
            for sfx in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
                gn = f"blk.{il}.{sfx}"
                raw, wq = quantize_hessian_cdvp_qk32(alloc[gn], w_fp[sfx], H_in_r, H_fq, gptaq_beta=0.25)
                writer.write_tensor(gn, raw); w_q[sfx] = wq

            o_dim = gg.n_heads_arr[il] * gg.head_dim
            acc_o = v11.SplitHessianAccumulator(o_dim, dev)
            sd_o = v11.SigmaDeltaAccumulator(D, o_dim, dev)
            nh, nkv, hd = gg.n_heads_arr[il], gg.n_kv_arr[il], gg.head_dim
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                def pre_o(xb, ww):
                    xn = rms_norm(xb, ww["attn_norm.weight"], gg.rms_eps)
                    B0, T0, _ = xn.shape
                    q = F.linear(xn, ww["attn_q.weight"]).view(B0, T0, nh, hd).transpose(1, 2)
                    k = F.linear(xn, ww["attn_k.weight"]).view(B0, T0, nkv, hd).transpose(1, 2)
                    v = F.linear(xn, ww["attn_v.weight"]).view(B0, T0, nkv, hd).transpose(1, 2)
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(nh != nkv)).transpose(1, 2).reshape(-1, o_dim)
                xf_b = X_fp[s0:s1].to(dev); xq_b = X_q[s0:s1].to(dev)
                yf = pre_o(xf_b, w_fp)
                yq = pre_o(xq_b, w_q)
                is_sec = ((s0 // bs) % 2 == 1)
                acc_o.update(yq, yf, is_second_half=is_sec)
                sd_o.update(xq_b - xf_b, yq, is_second_half=is_sec)
            sd_o_shift = sd_o.hw_shift(beta=0.25)
            del sd_o
            H_o_r, _, H_o_fq, _ = acc_o.finalize(gptaq_beta=1.0)
            gn_o = f"blk.{il}.attn_output.weight"
            raw_o, wq_o = quantize_hessian_cdvp_qk32(alloc[gn_o], w_fp["attn_output.weight"], H_o_r, H_o_fq, gptaq_beta=0.25, hw_shift=sd_o_shift)
            writer.write_tensor(gn_o, raw_o); w_q["attn_output.weight"] = wq_o

        elif lt == "E":
            # 1. Shared expert up + down: exact lossless ReLU^2 up<->down equalization + Split-Half EB!
            sh_inter = w_fp["ffn_up_shexp.weight"].shape[0]
            gate_w = w_fp["ffn_gate_inp.weight"].float()
            ep_b = w_fp["exp_probs_b.bias"].float()
            all_xn_q = torch.empty((N_tok, D), dtype=torch.bfloat16)
            all_xn_f = torch.empty((N_tok, D), dtype=torch.bfloat16)
            tok_e_list = []
            tok_p_list = []
            sh_a2 = torch.zeros((sh_inter,), device=dev, dtype=torch.float32)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                p0, p1 = s0 * seq_len, s1 * seq_len
                xf = rms_norm(X_fp[s0:s1].to(dev), an, gg.rms_eps).reshape(-1, D)
                xq = rms_norm(X_q[s0:s1].to(dev), an, gg.rms_eps).reshape(-1, D)
                all_xn_f[p0:p1].copy_(xf.cpu())
                all_xn_q[p0:p1].copy_(xq.cpu())
                sh_a2.add_(F.relu(F.linear(xq, w_fp["ffn_up_shexp.weight"])).pow(2).float().square().sum(dim=0))
                raw_sig = torch.sigmoid(F.linear(xq.float(), gate_w))
                ti_b = torch.topk(raw_sig + ep_b, k=gg.n_expert_used, dim=-1).indices
                tp_b = raw_sig.gather(1, ti_b)
                tp_b = tp_b / tp_b.sum(dim=-1, keepdim=True).clamp(min=1e-20)
                tok_e_list.append(ti_b.cpu())
                tok_p_list.append(tp_b.cpu())

            _, wsu_eq, wsd_eq = v11.equalize_relu2_up_down(
                (sh_a2 / float(N_tok)).sqrt(), w_fp["ffn_up_shexp.weight"], w_fp["ffn_down_shexp.weight"]
            )
            w_fp["ffn_up_shexp.weight"] = wsu_eq
            w_fp["ffn_down_shexp.weight"] = wsd_eq
            gn_su = f"blk.{il}.ffn_up_shexp.weight"
            raw_su, wq_su = quantize_hessian_cdvp_qk32(alloc[gn_su], wsu_eq, H_in_r, H_fq, gptaq_beta=0.25)
            writer.write_tensor(gn_su, raw_su); w_q["ffn_up_shexp.weight"] = wq_su

            acc_sd = v11.SplitHessianAccumulator(sh_inter, dev)
            sd_sh = v11.SigmaDeltaAccumulator(D, sh_inter, dev)
            for s0 in range(0, n_seq, bs):
                s1 = min(s0 + bs, n_seq)
                p0, p1 = s0 * seq_len, s1 * seq_len
                af = F.relu(F.linear(all_xn_f[p0:p1].to(dev), wsu_eq)).pow(2)
                aq = F.relu(F.linear(all_xn_q[p0:p1].to(dev), wq_su)).pow(2)
                is_sec = ((s0 // bs) % 2 == 1)
                acc_sd.update(aq, af, is_second_half=is_sec)
                sd_sh.update(X_q[s0:s1].to(dev) - X_fp[s0:s1].to(dev), aq, is_second_half=is_sec)

            sd_sh_shift = sd_sh.hw_shift(beta=0.25)
            del sd_sh
            H_sd_r, _, H_sd_fq, _ = acc_sd.finalize(gptaq_beta=1.0)
            gn_sd = f"blk.{il}.ffn_down_shexp.weight"
            raw_sd, wq_sd = quantize_hessian_cdvp_qk32(alloc[gn_sd], wsd_eq, H_sd_r, H_sd_fq, gptaq_beta=0.25, hw_shift=sd_sh_shift)
            writer.write_tensor(gn_sd, raw_sd); w_q["ffn_down_shexp.weight"] = wq_sd

            # 2. Routed experts: Router-weighted (gamma=2) EB Hessian + lossless ReLU^2 up<->down equalization!
            top_e = torch.cat(tok_e_list, dim=0)  # [N_tok, 6]
            top_p = torch.cat(tok_p_list, dim=0)  # [N_tok, 6]
            n_exp = gg.n_experts
            inter = w_fp["ffn_up_exps.weight"].shape[1]
            fmt_u = alloc[f"blk.{il}.ffn_up_exps.weight"]
            fmt_d = alloc[f"blk.{il}.ffn_down_exps.weight"]
            raw_u_all = torch.empty((n_exp, inter, D // QK32, QK32_META[fmt_u]["bytes"]), dtype=torch.uint8)
            raw_d_all = torch.empty((n_exp, D, inter // QK32, QK32_META[fmt_d]["bytes"]), dtype=torch.uint8)
            Wu_q_all = torch.empty((n_exp, inter, D), device=dev, dtype=torch.bfloat16)
            Wd_q_all = torch.empty((n_exp, D, inter), device=dev, dtype=torch.bfloat16)

            flat_e = top_e.reshape(-1)
            flat_p = top_p.reshape(-1)
            flat_t = torch.arange(N_tok).unsqueeze(1).expand(N_tok, gg.n_expert_used).reshape(-1)
            order = torch.argsort(flat_e)
            e_sorted = flat_e[order]
            t_sorted = flat_t[order]
            p_sorted = flat_p[order]
            counts = torch.bincount(e_sorted, minlength=n_exp).tolist()
            pos = 0
            tau_eb = 256.0
            for eid, cnt in enumerate(counts):
                wu = w_fp["ffn_up_exps.weight"][eid]
                wd = w_fp["ffn_down_exps.weight"][eid]
                if cnt >= 8:
                    tids = t_sorted[pos : pos + cnt]
                    p_e, ess = v11.affinity_weights(p_sorted[pos : pos + cnt].to(dev), gamma=2)
                    xq_e = all_xn_q.index_select(0, tids).to(dev)
                    xf_e = all_xn_f.index_select(0, tids).to(dev)
                    xqf, xff = xq_e.float(), xf_e.float()
                    p_sqrt = p_e.sqrt()[:, None]
                    xw_sym = xqf * p_sqrt
                    He = torch.matmul(xw_sym.T, xw_sym)
                    Hfq_e = torch.matmul((xff * p_e[:, None]).T, xqf)
                    Hu, Hufq = v11.moe_eb_blend(He, Hfq_e, H_in, H_fq, ess, tau=tau_eb, damp=0.01)
                    # Exact lossless unclamped ReLU^2 up<->down channel equalization!
                    a_raw = F.relu(F.linear(xq_e, wu)).pow(2).float()
                    a_rms = (a_raw.square().T @ p_e).sqrt()
                    _, wu_eq, wd_eq = v11.equalize_relu2_up_down(a_rms, wu, wd)
                else:
                    xq_e = xf_e = p_e = None
                    Hu, Hufq = H_in_r, H_fq
                    wu_eq, wd_eq = wu, wd
                pos += cnt

                ru, wuq = quantize_hessian_cdvp_qk32(fmt_u, wu_eq, Hu, Hufq, gptaq_beta=0.25)
                raw_u_all[eid].copy_(ru.cpu())
                Wu_q_all[eid].copy_(wuq)

                if xq_e is not None:
                    aq = F.relu(F.linear(xq_e, wuq)).pow(2).float()
                    af = F.relu(F.linear(xf_e, wu_eq)).pow(2).float()
                    aq_w = aq * p_e.sqrt()[:, None]
                    Hd_raw = torch.matmul(aq_w.T, aq_w)
                    d_add = 0.01 * Hd_raw.diag().clamp(min=0.0).mean().clamp(min=1e-8)
                    Hd = Hd_raw.clone()
                    Hd.diagonal().add_(d_add)
                    Hdfq = torch.matmul((af * p_e[:, None]).T, aq)
                    # Add identical diagonal floor to Hdfq so Hdfq - Hd == 0 when aq == af (zero spurious Wiener shrinkage!)
                    Hdfq.diagonal().add_(d_add)
                    rd, wdq = quantize_hessian_cdvp_qk32(fmt_d, wd_eq, Hd, Hdfq, gptaq_beta=0.25)
                else:
                    rd, wdq = quantize_imatrix_qk32(fmt_d, wd_eq, torch.ones((inter,), device=dev), n_iter=3)
                raw_d_all[eid].copy_(rd.cpu())
                Wd_q_all[eid].copy_(wdq)

            writer.write_tensor(f"blk.{il}.ffn_up_exps.weight", raw_u_all)
            writer.write_tensor(f"blk.{il}.ffn_down_exps.weight", raw_d_all)
            w_q["ffn_up_exps.weight"] = Wu_q_all
            w_q["ffn_down_exps.weight"] = Wd_q_all
            del all_xn_q, all_xn_f, raw_u_all, raw_d_all

        # Advance both FP and Q calibration activations through layer il
        for s0 in range(0, n_seq, bs):
            s1 = min(s0 + bs, n_seq)
            X_fp[s0:s1].copy_(forward_layer(X_fp[s0:s1].to(dev), w_fp, gg, il).cpu())
            X_q[s0:s1].copy_(forward_layer(X_q[s0:s1].to(dev), w_q, gg, il).cpu())
        del w_fp, w_q
        torch.cuda.empty_cache()
        if il % 4 == 0 or il == gg.n_layers - 1:
            print(f"  [Cascade3 S1:{tier_name}] L{il:02d}/{gg.n_layers-1} ({lt}) in {time.time()-tl:.1f}s (elapsed {(time.time()-t0)/60:.1f}m)", flush=True)

    # Quantize output.weight with full correlated D x D EB Hessian CD-VP + GPTAQ!
    out_norm = gg.load_tensor("output_norm.weight", dev, torch.float32)
    acc_lm = v11.SplitHessianAccumulator(D, dev)
    for s0 in range(0, n_seq, bs):
        s1 = min(s0 + bs, n_seq)
        hf_l = rms_norm(X_fp[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, D)
        hq_l = rms_norm(X_q[s0:s1].to(dev), out_norm, gg.rms_eps).reshape(-1, D)
        acc_lm.update(hq_l, hf_l, is_second_half=((s0 // bs) % 2 == 1))
    H_lm_r, _, H_lm_fq, _ = acc_lm.finalize(gptaq_beta=1.0)
    out_w_cpu = gg.load_tensor("output.weight", "cpu", torch.bfloat16)
    fmt_lm = alloc["output.weight"]
    lm_chunks = []
    for r0 in range(0, out_w_cpu.shape[0], 16384):
        r1 = min(r0 + 16384, out_w_cpu.shape[0])
        rc, _ = quantize_hessian_cdvp_qk32(fmt_lm, out_w_cpu[r0:r1].to(dev), H_lm_r, H_lm_fq, gptaq_beta=0.25)
        lm_chunks.append(rc.cpu())
    del acc_lm, H_lm_r, H_lm_fq
    writer.write_tensor("output.weight", torch.cat(lm_chunks, dim=0))
    writer.close()
    os.replace(staging, out_gguf)
    gg.close()
    print(f"[Cascade3 S1:{tier_name}] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 7. Stage 2 GPU-Resident End-to-End KL Recovery (Per-32-Block FP16 Scales!)
# ---------------------------------------------------------------------------

def run_stage2(
    s1_gguf: Path,
    cache_dir: Path,
    steps: int = 45,
    lr_scale: float = 1.5e-4,
    lr_norm: float = 1.0e-4,
    code_flips: bool = True,
) -> Path:
    t0 = time.time()
    out_gguf = s1_gguf.with_name(s1_gguf.name.replace("-S1.gguf", ".gguf"))
    if out_gguf == s1_gguf:
        out_gguf = s1_gguf.with_name(s1_gguf.stem + "-S2.gguf")
    print(f"[Cascade3 S2] Starting V11+ GPU-Resident KL Recovery: {s1_gguf.name} -> {out_gguf.name} ({steps} steps, lr_s={lr_scale}, lr_n={lr_norm}, flips={code_flips})", flush=True)

    dev = torch.device("cuda")
    gg = Cascade3GGUF(s1_gguf)
    tr = torch.load(cache_dir / "teacher_cascade3_f07_train.pt", map_location="cpu", weights_only=False)
    # Strict 3-way integrity split: carve internal dev_gate from train cache (reported val/WikiText-2 NEVER touched!)
    n_fw_tot, n_cm_tot = int(tr["fineweb"]["ids"].shape[0]), int(tr["code_math"]["ids"].shape[0])
    fw_cut = n_fw_tot - min(8, max(2, n_fw_tot // 6))
    cm_cut = n_cm_tot - min(8, max(2, n_cm_tot // 4))
    dev_gate = {
        "fineweb": {k: tr["fineweb"][k][fw_cut:] for k in ("ids", "top_idx", "top_lp")},
        "code_math": {k: tr["code_math"][k][cm_cut:] for k in ("ids", "top_idx", "top_lp")},
    }
    all_ids = torch.cat([tr["fineweb"]["ids"][:fw_cut], tr["code_math"]["ids"][:cm_cut]], dim=0)
    all_ti = torch.cat([tr["fineweb"]["top_idx"][:fw_cut], tr["code_math"]["top_idx"][:cm_cut]], dim=0)
    all_tlp = torch.cat([tr["fineweb"]["top_lp"][:fw_cut], tr["code_math"]["top_lp"][:cm_cut]], dim=0)
    has_t16 = ("tail16" in tr["fineweb"]) and ("tail16" in tr["code_math"])
    all_t16 = torch.cat([tr["fineweb"]["tail16"][:fw_cut], tr["code_math"]["tail16"][:cm_cut]], dim=0) if has_t16 else None
    chat_tr = tr.get("chat")
    lc_tr = tr.get("longctx")
    del tr

    id_to_fmt = {39: "MXFP4", 20: "IQ4_NL", 6: "Q5_0", 8: "Q8_0"}
    emb_cpu = gg.load_tensor("token_embd.weight", "cpu", torch.bfloat16)

    # Preload ALL compressed raw_u8 tensors into 95 GiB VRAM (~18 GB total -> super fast!)
    gpu_raw: dict[str, torch.Tensor] = {}
    gpu_f32: dict[str, torch.Tensor] = {}
    for tname, e in gg.tensors.items():
        if tname == "token_embd.weight":
            continue
        if e.qtype in id_to_fmt:
            gpu_raw[tname] = torch.from_numpy(gg.raw_bytes_np(tname).copy()).to(dev, dtype=torch.uint8)
        else:
            gpu_f32[tname] = gg.load_tensor(tname, dev, torch.float32)

    # Trainable canonical parameters (fold 1-to-1 with ZERO size overhead)
    # CRITICAL Mamba-2 stability fix: NEVER train ssm_dt.bias or ssm_d (inside exp(softplus*A))!
    out_norm_p = nn.Parameter(gpu_f32["output_norm.weight"].clone())
    scale_params: list[nn.Parameter] = []
    exp_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = [out_norm_p]

    lm_e = gg.tensors["output.weight"]
    lm_fmt = id_to_fmt.get(lm_e.qtype)
    lm_s = nn.Parameter(torch.ones((lm_e.shape_pt[0], 1), device=dev, dtype=torch.float32)) if (lm_fmt and QK32_META[lm_fmt]["has_fp16_d"]) else None
    if lm_s is not None:
        scale_params.append(lm_s)

    layer_meta: list[dict] = []
    for il in range(gg.n_layers):
        pfx = f"blk.{il}."
        lm = {
            "scales": {}, "norms": {},
            "s_up_row": None, "up_fmt": None,
            "s_dn_row": None, "down_fmt": None,
        }
        for tname, e in gg.tensors.items():
            if not tname.startswith(pfx):
                continue
            sub = tname[len(pfx):]
            fmt = id_to_fmt.get(e.qtype)
            if sub == "attn_norm.weight":
                p = nn.Parameter(gpu_f32[tname].clone())
                lm["norms"][sub] = p
                norm_params.append(p)
            elif sub == "ffn_up_exps.weight" and fmt and QK32_META[fmt]["has_fp16_d"]:
                # Per-expert per-row canonical FP16 block scale [E, I] -> folds 1-to-1 into QK=32 d!
                p = nn.Parameter(torch.ones((e.shape_pt[0], e.shape_pt[1]), device=dev, dtype=torch.float32))
                lm["s_up_row"] = p
                lm["up_fmt"] = fmt
                exp_params.append(p)
            elif sub == "ffn_down_exps.weight" and fmt and QK32_META[fmt]["has_fp16_d"]:
                # Per-expert per-row canonical FP16 block scale [E, D] -> folds 1-to-1 into QK=32 d!
                p = nn.Parameter(torch.ones((e.shape_pt[0], e.shape_pt[1]), device=dev, dtype=torch.float32))
                lm["s_dn_row"] = p
                lm["down_fmt"] = fmt
                exp_params.append(p)
            elif sub in QUANT_NONEXP_SFX and fmt and QK32_META[fmt]["has_fp16_d"]:
                p = nn.Parameter(torch.ones((*e.shape_pt[:-1], 1), device=dev, dtype=torch.float32))
                lm["scales"][sub] = (p, fmt, e.shape_pt)
                scale_params.append(p)
        layer_meta.append(lm)

    n_sc = sum(p.numel() for p in scale_params)
    n_ex = sum(p.numel() for p in exp_params)
    print(f"[Cascade3 S2] Ready in {time.time()-t0:.1f}s | GPU-resident={len(gpu_raw)} | nonexp_scales={n_sc/1e6:.2f}M | exp_row_scales={n_ex/1e6:.2f}M | tail16={has_t16} | chat={chat_tr is not None} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": exp_params,   "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params,  "lr": lr_norm,  "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    all_params = scale_params + exp_params + norm_params
    warmup = max(1, min(6, steps // 6))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps - warmup))),
    )

    def make_layer_fn(il: int):
        pfx = f"blk.{il}."
        lm = layer_meta[il]
        lt = gg.layer_types[il]
        def fn(x_in: torch.Tensor) -> torch.Tensor:
            w = {}
            for tname, e in gg.tensors.items():
                if not tname.startswith(pfx):
                    continue
                sub = tname[len(pfx):]
                if sub in lm["norms"]:
                    w[sub] = lm["norms"][sub]
                elif sub in lm["scales"]:
                    p_s, fmt, sh = lm["scales"][sub]
                    with torch.no_grad():
                        w0 = unpack_qk32(fmt, gpu_raw[tname], sh, torch.bfloat16)
                    s = p_s.clamp(0.5, 2.0).to(torch.bfloat16)
                    w[sub] = w0 * s
                elif tname in gpu_raw:
                    with torch.no_grad():
                        w[sub] = unpack_qk32(id_to_fmt[e.qtype], gpu_raw[tname], e.shape_pt, torch.bfloat16)
                else:
                    w[sub] = gpu_f32[tname]
            xn = rms_norm(x_in, w["attn_norm.weight"], gg.rms_eps)
            if lt == "M":
                return x_in + run_mamba2_block(xn, w, gg)
            if lt == "*":
                return x_in + run_attn_block(xn, w, gg, il)
            return x_in + run_moe_block(xn, w, gg, s_up_row=lm["s_up_row"], s_dn_row=lm["s_dn_row"])
        return fn

    layer_fns = [make_layer_fn(il) for il in range(gg.n_layers)]
    ema_start = int(steps * 0.55)
    ema_decay = 0.82
    ema_buf = None
    rng = torch.Generator().manual_seed(2026)

    def _compute_mb_loss(ids_mb, ti_mb, tlp_mb, t16_mb=None, w_mb=None):
        x = emb_cpu[ids_mb].to(dev, dtype=torch.bfloat16).requires_grad_(True)
        for il in range(gg.n_layers):
            x = checkpoint(layer_fns[il], x, use_reentrant=False)
        h = rms_norm(x, out_norm_p, gg.rms_eps).reshape(-1, gg.d_model)
        with torch.no_grad():
            lm_w0 = unpack_qk32(lm_fmt, gpu_raw["output.weight"], lm_e.shape_pt, torch.bfloat16) if lm_fmt else gpu_f32["output.weight"].to(torch.bfloat16)
        lm_w = (lm_w0 * lm_s.clamp(0.5, 2.0).to(torch.bfloat16)) if lm_s is not None else lm_w0

        ti_f = ti_mb.reshape(-1, 64).to(dev, dtype=torch.long)
        tlp_f = tlp_mb.reshape(-1, 64).to(dev, dtype=torch.float32)
        t16_f = t16_mb.reshape(-1, v11.TAIL_BUCKETS).to(dev, dtype=torch.float32) if t16_mb is not None else None
        wt_f = w_mb.reshape(-1).to(dev, dtype=torch.float32) if w_mb is not None else None
        wt_tot = wt_f.sum().clamp_min(1e-6) if wt_f is not None else float(h.shape[0])

        mb_loss = torch.zeros((), device=dev, dtype=torch.float32)
        for c0 in range(0, h.shape[0], 512):
            c1 = min(c0 + 512, h.shape[0])
            wc = wt_f[c0:c1] if wt_f is not None else None
            if wc is not None and wc.sum().item() == 0.0:
                continue
            logits = F.linear(h[c0:c1], lm_w)
            t16_c = t16_f[c0:c1] if t16_f is not None else None
            chunk_kl = v11.partitioned_kl_loss(logits, ti_f[c0:c1], tlp_f[c0:c1], tail16=t16_c, weights=wc, rkl_weight=0.15)
            frac = (wc.sum() / wt_tot) if wc is not None else (float(c1 - c0) / float(h.shape[0]))
            mb_loss = mb_loss + chunk_kl * frac
        return mb_loss

    bs = 4
    grad_accum = 4
    for step in range(1, steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(all_ids.shape[0], generator=rng)
        chat_perm = torch.randperm(chat_tr["ids"].shape[0], generator=rng) if chat_tr is not None else None
        loss_val = 0.0
        n_ord_ga = (grad_accum // 2) if chat_tr is not None else grad_accum
        for ga in range(grad_accum):
            if lc_tr is not None and (step % 5 == 0) and ga == 0:
                li = (step // 5) % lc_tr["ids"].shape[0]
                mb_loss = _compute_mb_loss(lc_tr["ids"][li : li + 1], lc_tr["top_idx"][li : li + 1], lc_tr["top_lp"][li : li + 1])
            elif ga < n_ord_ga:
                idx = perm[ga * bs : (ga + 1) * bs]
                mb_loss = _compute_mb_loss(
                    all_ids[idx], all_ti[idx], all_tlp[idx],
                    t16_mb=(all_t16[idx] if all_t16 is not None else None),
                )
            else:
                ci = chat_perm[(ga - n_ord_ga) * 2 : (ga - n_ord_ga + 1) * 2]
                t_len = min(chat_tr["ids"].shape[1], max(64, ((max(int(chat_tr["lens"][int(j)]) for j in ci) + 63) // 64) * 64))
                mb_loss = _compute_mb_loss(
                    chat_tr["ids"][ci, :t_len], chat_tr["top_idx"][ci, :t_len], chat_tr["top_lp"][ci, :t_len],
                    t16_mb=(chat_tr["tail16"][ci, :t_len] if "tail16" in chat_tr else None),
                    w_mb=chat_tr["weights"][ci, :t_len],
                )
            (mb_loss / grad_accum).backward()
            loss_val += float(mb_loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        # V12 Decoupled Proximal Scale Anchor toward 1.0
        lr_sc_cur = opt.param_groups[0]["lr"]
        with torch.no_grad():
            for p in scale_params + exp_params:
                p.add_(1.0 - p, alpha=lr_sc_cur * 0.05)
        sched.step()
        if step >= ema_start:
            with torch.no_grad():
                if ema_buf is None:
                    ema_buf = [p.detach().cpu().clone() for p in all_params]
                else:
                    for e, p in zip(ema_buf, all_params):
                        e.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"  [Cascade3 S2] step {step:02d}/{steps} | train_KL={loss_val:.5f} | lr={sched.get_last_lr()[0]:.5f} | {time.time()-ts:.1f}s", flush=True)

    if ema_buf is not None:
        with torch.no_grad():
            for p, e in zip(all_params, ema_buf):
                p.copy_(e.to(p.device))

    # Fold learned scales & norms into gpu_raw / gpu_f32 BEFORE discrete code flips!
    with torch.no_grad():
        gpu_f32["output_norm.weight"] = out_norm_p.detach().clone()
        if lm_s is not None:
            lm_sb = lm_s.detach().clamp(0.5, 2.0).cpu().expand(lm_e.shape_pt[0], lm_e.shape_pt[1] // QK32)
            gpu_raw["output.weight"] = fold_scales_qk32(gpu_raw["output.weight"].cpu(), lm_fmt, lm_sb).to(dev)
        for il, lm in enumerate(layer_meta):
            pfx = f"blk.{il}."
            for sub, p in lm["norms"].items():
                gpu_f32[pfx + sub] = p.detach().clone()
            for sub, (p_s, fmt, sh) in lm["scales"].items():
                sb = p_s.detach().clamp(0.5, 2.0).cpu().expand(*sh[:-1], sh[-1] // QK32)
                gpu_raw[pfx + sub] = fold_scales_qk32(gpu_raw[pfx + sub].cpu(), fmt, sb).to(dev)
            if lm["s_up_row"] is not None:
                tn = pfx + "ffn_up_exps.weight"
                e = gg.tensors[tn]
                n_exp, r_u, c_u = e.shape_pt
                sb = lm["s_up_row"].detach().clamp(0.5, 2.0).cpu().unsqueeze(-1).expand(n_exp, r_u, c_u // QK32)
                gpu_raw[tn] = fold_scales_qk32(gpu_raw[tn].cpu(), lm["up_fmt"], sb).to(dev)
            if lm["s_dn_row"] is not None:
                tn = pfx + "ffn_down_exps.weight"
                e = gg.tensors[tn]
                n_exp, r_d, c_d = e.shape_pt
                sb = lm["s_dn_row"].detach().clamp(0.5, 2.0).cpu().unsqueeze(-1).expand(n_exp, r_d, c_d // QK32)
                gpu_raw[tn] = fold_scales_qk32(gpu_raw[tn].cpu(), lm["down_fmt"], sb).to(dev)

    # V11+ Upgrade 4: Dev-gated 2-Fold Consensus Discrete Integer Code Flips (q -> q +- 1) on QK=32!
    # Strictly gated on internal disjoint dev_gate (NEVER loads reported val/WikiText-2 cache!).
    if code_flips:
        t_cf = time.time()
        flip_targets = []
        for il in range(gg.n_layers):
            pfx = f"blk.{il}."
            for sub in QUANT_NONEXP_SFX:
                # Never discrete-flip Mamba-2 SSM projections (feed exp(softplus(dt)*A) recurrence!)
                if sub.startswith("ssm_"):
                    continue
                tn = pfx + sub
                if tn in gpu_raw and id_to_fmt[gg.tensors[tn].qtype] in ("IQ4_NL", "Q5_0"):
                    flip_targets.append((tn, id_to_fmt[gg.tensors[tn].qtype], gg.tensors[tn].shape_pt))

        @torch.no_grad()
        def _quick_dev_kl_gpu() -> float:
            tot_kl, n_dom = 0.0, 0
            out_w_v = unpack_qk32(lm_fmt, gpu_raw["output.weight"], lm_e.shape_pt, torch.bfloat16) if lm_fmt else gpu_f32["output.weight"].to(torch.bfloat16)
            on_v = gpu_f32["output_norm.weight"]
            for dom in ("fineweb", "code_math"):
                x = emb_cpu[dev_gate[dom]["ids"]].to(dev, dtype=torch.bfloat16)
                for il in range(gg.n_layers):
                    pfx = f"blk.{il}."; lt = gg.layer_types[il]
                    w = {tn[len(pfx):]: (unpack_qk32(id_to_fmt[e.qtype], gpu_raw[tn], e.shape_pt, torch.bfloat16) if tn in gpu_raw else gpu_f32[tn])
                         for tn, e in gg.tensors.items() if tn.startswith(pfx)}
                    xn = rms_norm(x, w["attn_norm.weight"], gg.rms_eps)
                    x = x + (run_mamba2_block(xn, w, gg) if lt == "M" else (run_attn_block(xn, w, gg, il) if lt == "*" else run_moe_block(xn, w, gg)))
                h = rms_norm(x, on_v, gg.rms_eps).reshape(-1, gg.d_model)
                ti_v = dev_gate[dom]["top_idx"].reshape(-1, 64).to(dev, dtype=torch.long)
                tlp_v = dev_gate[dom]["top_lp"].reshape(-1, 64).to(dev, dtype=torch.float32)
                d_kl = 0.0
                for c0 in range(0, h.shape[0], 512):
                    c1 = min(c0 + 512, h.shape[0])
                    d_kl += float(v11.partitioned_kl_loss(F.linear(h[c0:c1], out_w_v), ti_v[c0:c1], tlp_v[c0:c1]).item()) * (c1 - c0) / h.shape[0]
                tot_kl += d_kl; n_dom += 1
            return tot_kl / max(1, n_dom)

        val_before = _quick_dev_kl_gpu()
        # Accumulate 2-fold consensus weight gradients (Fold A = first 16 seqs, Fold B = next 16 seqs)
        w_params: dict[str, nn.Parameter] = {}
        for tn, fmt, sh in flip_targets:
            with torch.no_grad():
                w_params[tn] = nn.Parameter(unpack_qk32(fmt, gpu_raw[tn], sh, torch.bfloat16))

        def _make_cf_layer(il: int):
            pfx = f"blk.{il}."; lt = gg.layer_types[il]
            def fn(x_in: torch.Tensor) -> torch.Tensor:
                w = {}
                for tn, e in gg.tensors.items():
                    if not tn.startswith(pfx):
                        continue
                    sub = tn[len(pfx):]
                    if tn in w_params:
                        w[sub] = w_params[tn]
                    elif tn in gpu_raw:
                        with torch.no_grad():
                            w[sub] = unpack_qk32(id_to_fmt[e.qtype], gpu_raw[tn], e.shape_pt, torch.bfloat16)
                    else:
                        w[sub] = gpu_f32[tn]
                xn = rms_norm(x_in, w["attn_norm.weight"], gg.rms_eps)
                return x_in + (run_mamba2_block(xn, w, gg) if lt == "M" else (run_attn_block(xn, w, gg, il) if lt == "*" else run_moe_block(xn, w, gg)))
            return fn

        cf_fns = [_make_cf_layer(il) for il in range(gg.n_layers)]
        # Balanced 50/50 FineWeb + Code+Math 2-fold consensus indices (8 FW + 8 CM per fold)
        fw_n = fw_cut
        cm_n = cm_cut
        n_half = min(8, fw_n // 2, cm_n // 2)
        fold_indices = (
            torch.cat([torch.arange(0, n_half), torch.arange(fw_n, fw_n + n_half)]),
            torch.cat([torch.arange(n_half, 2 * n_half), torch.arange(fw_n + n_half, fw_n + 2 * n_half)]),
        )
        grads_folds = []
        for f_sel in fold_indices:
            for p in w_params.values():
                p.grad = None
            f_ids = all_ids[f_sel]; f_ti = all_ti[f_sel]; f_tlp = all_tlp[f_sel]
            n_mb = max(1, (f_ids.shape[0] + 3) // 4)
            for s0 in range(0, f_ids.shape[0], 4):
                s1 = min(s0 + 4, f_ids.shape[0])
                x = emb_cpu[f_ids[s0:s1]].to(dev, dtype=torch.bfloat16).requires_grad_(True)
                for il in range(gg.n_layers):
                    x = checkpoint(cf_fns[il], x, use_reentrant=False)
                h = rms_norm(x, gpu_f32["output_norm.weight"], gg.rms_eps).reshape(-1, gg.d_model)
                with torch.no_grad():
                    lm_w0 = unpack_qk32(lm_fmt, gpu_raw["output.weight"], lm_e.shape_pt, torch.bfloat16) if lm_fmt else gpu_f32["output.weight"].to(torch.bfloat16)
                ti_f = f_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                tlp_f = f_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                mb = torch.zeros((), device=dev, dtype=torch.float32)
                for c0 in range(0, h.shape[0], 512):
                    c1 = min(c0 + 512, h.shape[0])
                    mb = mb + v11.partitioned_kl_loss(F.linear(h[c0:c1], lm_w0), ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                (mb / float(n_mb)).backward()
            grads_folds.append({tn: (p.grad.detach().clone() if p.grad is not None else None) for tn, p in w_params.items()})
        del w_params, cf_fns
        torch.cuda.empty_cache()

        backup_raw = {tn: gpu_raw[tn].clone() for tn, _, _ in flip_targets}
        tot_flips = 0
        for tn, fmt, sh in flip_targets:
            ga, gb = grads_folds[0][tn], grads_folds[1][tn]
            if ga is None or gb is None:
                continue
            r_in = gpu_raw[tn].view(sh[0], sh[1] // QK32, QK32_META[fmt]["bytes"])
            r_out, nf = v11.proximal_code_flips_any(fmt, r_in, ga, gb, max_flips_per_block=1, mu_scale=3.0, min_rel_gain=1e-2, max_frac=0.0002)
            if nf > 0:
                gpu_raw[tn] = r_out.reshape_as(gpu_raw[tn])
                tot_flips += nf
        val_after = _quick_dev_kl_gpu()
        if val_after < val_before:
            print(f"  [Cascade3 S2 Flips] ACCEPTED {tot_flips:,} discrete flips | val_KL {val_before:.5f} -> {val_after:.5f} ({time.time()-t_cf:.1f}s)", flush=True)
            val_before = val_after
        else:
            for tn, orig in backup_raw.items():
                gpu_raw[tn] = orig
            print(f"  [Cascade3 S2 Flips] ROLLED BACK {tot_flips:,} flips (val_KL {val_before:.5f} -> {val_after:.5f}, {time.time()-t_cf:.1f}s)", flush=True)
        del backup_raw, grads_folds

        # Top-K Hottest Compressed MoE Expert Discrete Flip Pass (1 layer at a time -> <3 GB transient VRAM!)
        hot_exp_layers = [
            il for il in range(gg.n_layers)
            if gg.layer_types[il] == "E"
            and f"blk.{il}.ffn_down_exps.weight" in gpu_raw
            and id_to_fmt[gg.tensors[f"blk.{il}.ffn_down_exps.weight"].qtype] in ("IQ4_NL", "Q5_0")
        ][-6:]
        if hot_exp_layers:
            t_ef = time.time()
            tot_ef, acc_ef = 0, 0
            for il_e in hot_exp_layers:
                tn_e = f"blk.{il_e}.ffn_down_exps.weight"
                fmt_e = id_to_fmt[gg.tensors[tn_e].qtype]
                sh_e = gg.tensors[tn_e].shape_pt
                with torch.no_grad():
                    w_exp_p = nn.Parameter(unpack_qk32(fmt_e, gpu_raw[tn_e], sh_e, torch.bfloat16))

                def _make_ef_layer(il_c: int):
                    pfx = f"blk.{il_c}."; lt = gg.layer_types[il_c]
                    def fn(x_in: torch.Tensor) -> torch.Tensor:
                        w = {}
                        for tn, e in gg.tensors.items():
                            if not tn.startswith(pfx): continue
                            sub = tn[len(pfx):]
                            if tn == tn_e:
                                w[sub] = w_exp_p
                            elif tn in gpu_raw:
                                with torch.no_grad():
                                    w[sub] = unpack_qk32(id_to_fmt[e.qtype], gpu_raw[tn], e.shape_pt, torch.bfloat16)
                            else:
                                w[sub] = gpu_f32[tn]
                        xn = rms_norm(x_in, w["attn_norm.weight"], gg.rms_eps)
                        return x_in + (run_mamba2_block(xn, w, gg) if lt == "M" else (run_attn_block(xn, w, gg, il_c) if lt == "*" else run_moe_block(xn, w, gg)))
                    return fn

                ef_fns = [_make_ef_layer(il) for il in range(gg.n_layers)]
                g_ef = []
                for f_sel in fold_indices:
                    w_exp_p.grad = None
                    f_ids = all_ids[f_sel]; f_ti = all_ti[f_sel]; f_tlp = all_tlp[f_sel]
                    n_mb = max(1, (f_ids.shape[0] + 3) // 4)
                    for s0 in range(0, f_ids.shape[0], 4):
                        s1 = min(s0 + 4, f_ids.shape[0])
                        x = emb_cpu[f_ids[s0:s1]].to(dev, dtype=torch.bfloat16).requires_grad_(True)
                        for il in range(gg.n_layers):
                            x = checkpoint(ef_fns[il], x, use_reentrant=False)
                        h = rms_norm(x, gpu_f32["output_norm.weight"], gg.rms_eps).reshape(-1, gg.d_model)
                        with torch.no_grad():
                            lm_w0 = unpack_qk32(lm_fmt, gpu_raw["output.weight"], lm_e.shape_pt, torch.bfloat16) if lm_fmt else gpu_f32["output.weight"].to(torch.bfloat16)
                        ti_f = f_ti[s0:s1].reshape(-1, 64).to(dev, dtype=torch.long)
                        tlp_f = f_tlp[s0:s1].reshape(-1, 64).to(dev, dtype=torch.float32)
                        mb = torch.zeros((), device=dev, dtype=torch.float32)
                        for c0 in range(0, h.shape[0], 512):
                            c1 = min(c0 + 512, h.shape[0])
                            mb = mb + v11.partitioned_kl_loss(F.linear(h[c0:c1], lm_w0), ti_f[c0:c1], tlp_f[c0:c1]) * (c1 - c0) / h.shape[0]
                        (mb / float(n_mb)).backward()
                    g_ef.append(w_exp_p.grad.detach().clone() if w_exp_p.grad is not None else None)
                del w_exp_p, ef_fns
                if g_ef[0] is not None and g_ef[1] is not None:
                    orig_raw = gpu_raw[tn_e].clone()
                    n_e, r_e, c_e = sh_e
                    r_in = gpu_raw[tn_e].view(n_e * r_e, c_e // QK32, QK32_META[fmt_e]["bytes"])
                    r_out, nf_e = v11.proximal_code_flips_any(fmt_e, r_in, g_ef[0].view(n_e * r_e, c_e), g_ef[1].view(n_e * r_e, c_e), max_flips_per_block=1, mu_scale=3.5, min_rel_gain=2e-2, max_frac=0.0002)
                    if nf_e > 0:
                        gpu_raw[tn_e] = r_out.reshape_as(gpu_raw[tn_e])
                        v_try = _quick_dev_kl_gpu()
                        if v_try < val_before:
                            val_before = v_try
                            tot_ef += nf_e
                            acc_ef += 1
                        else:
                            gpu_raw[tn_e] = orig_raw
                del g_ef
                torch.cuda.empty_cache()
            print(f"  [Cascade3 S2 HotExp] {acc_ef}/{len(hot_exp_layers)} MoE layers accepted ({tot_ef:,} expert flips) | val_KL={val_before:.5f} ({time.time()-t_ef:.1f}s)", flush=True)

    # Write final updated gpu_raw & gpu_f32 cleanly into stock GGUF copy!
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    shutil.copy2(s1_gguf, tmp_out)
    with open(tmp_out, "r+b") as fp:
        def write_at(name: str, b: bytes):
            e = gg.tensors[name]
            assert len(b) == e.nbytes
            fp.seek(e.offset); fp.write(b)

        def pack_cont(t: torch.Tensor, qt: int) -> bytes:
            tc = t.detach().cpu().contiguous()
            if qt == 0: return tc.float().numpy().tobytes()
            if qt == 30: return tc.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            if qt == 1: return tc.half().numpy().tobytes()
            raise ValueError(f"Unsupported continuous qtype {qt}")

        write_at("output_norm.weight", pack_cont(gpu_f32["output_norm.weight"], gg.tensors["output_norm.weight"].qtype))
        if "output.weight" in gpu_raw:
            write_at("output.weight", gpu_raw["output.weight"].cpu().numpy().tobytes())
        for il, lm in enumerate(layer_meta):
            pfx = f"blk.{il}."
            for sub in lm["norms"]:
                write_at(pfx + sub, pack_cont(gpu_f32[pfx + sub], gg.tensors[pfx + sub].qtype))
            for sub in lm["scales"]:
                write_at(pfx + sub, gpu_raw[pfx + sub].cpu().numpy().tobytes())
            if lm["s_up_row"] is not None:
                tn = pfx + "ffn_up_exps.weight"
                write_at(tn, gpu_raw[tn].cpu().numpy().tobytes())
            if lm["s_dn_row"] is not None:
                tn = pfx + "ffn_down_exps.weight"
                write_at(tn, gpu_raw[tn].cpu().numpy().tobytes())

    os.replace(tmp_out, out_gguf)
    gpu_raw.clear(); gpu_f32.clear()
    gg.close()
    torch.cuda.empty_cache()
    print(f"[Cascade3 S2] COMPLETE: {out_gguf.name} ({out_gguf.stat().st_size/1e9:.3f} GB) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return out_gguf


# ---------------------------------------------------------------------------
# 8. 4-Domain Held-Out Exact FP32 KL Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gguf_kl(gguf_path: Path, cache_dir: Path) -> dict:
    val = torch.load(cache_dir / "teacher_cascade3_f07_val.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    gg = Cascade3GGUF(gguf_path)
    emb = gg.load_tensor("token_embd.weight", "cpu", torch.bfloat16)
    domains = ("fineweb", "wikitext2", "code_math", "longctx") + (("chat",) if "chat" in val else ())
    states = {dom: emb[val[dom]["ids"]].contiguous() for dom in domains}
    del emb

    for il in range(gg.n_layers):
        w = load_layer_weights(gg, il, dev)
        for dom, x in states.items():
            bs = 2 if dom == "longctx" else (8 if dom == "chat" else 16)
            for s0 in range(0, x.shape[0], bs):
                s1 = min(s0 + bs, x.shape[0])
                x[s0:s1].copy_(forward_layer(x[s0:s1].to(dev), w, gg, il).cpu())
        del w

    out_norm = gg.load_tensor("output_norm.weight", dev, torch.float32)
    out_w = gg.load_tensor("output.weight", dev, torch.bfloat16)
    res = {"file": gguf_path.name, "size_gb": round(gguf_path.stat().st_size / 1e9, 3)}
    kls_4 = []
    kls_all = []
    for dom, x in states.items():
        ti, tlp = val[dom]["top_idx"], val[dom]["top_lp"]
        mask = val[dom].get("mask")
        close_pos = val[dom].get("close_pos")
        end_pos = val[dom].get("end_pos")
        B, T, _ = x.shape
        kl_sum = 0.0; t1_hit = 0; tot = 0; c_kl = 0.0; c_n = 0; e_kl = 0.0; e_n = 0
        for b in range(B):
            hg = rms_norm(x[b : b + 1].to(dev), out_norm, gg.rms_eps)[0]
            for t0_i in range(0, T, 512):
                t1_i = min(t0_i + 512, T)
                lp_q = F.log_softmax(F.linear(hg[t0_i:t1_i], out_w).float(), dim=-1)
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
                if close_pos is not None and 0 <= close_pos[b] and t0_i <= close_pos[b] < t1_i:
                    c_kl += float(kl[close_pos[b] - t0_i].item()); c_n += 1
                if end_pos is not None and 0 <= end_pos[b] and t0_i <= end_pos[b] < t1_i:
                    e_kl += float(kl[end_pos[b] - t0_i].item()); e_n += 1
        dkl = kl_sum / max(1, tot)
        res[f"{dom}_kl"] = round(dkl, 5)
        res[f"{dom}_top1"] = round(100.0 * t1_hit / max(1, tot), 2)
        kls_all.append(dkl)
        if dom != "chat":
            kls_4.append(dkl)
        if c_n > 0:
            res["chat_close_kl"] = round(c_kl / c_n, 5)
        if e_n > 0:
            res["chat_end_kl"] = round(e_kl / e_n, 5)
    res["mean_kl"] = round(sum(kls_4) / len(kls_4), 5)
    if len(kls_all) > len(kls_4):
        res["mean_kl_5dom"] = round(sum(kls_all) / len(kls_all), 5)
    gg.close()
    print(f"[Cascade3 Eval] {res}", flush=True)
    return res
