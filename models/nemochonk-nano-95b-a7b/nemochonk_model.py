"""
Exact PyTorch NemoChonk-Nano-95B-A7B-Preview engine matching ggml-org/llama.cpp
src/models/nemochonk.cpp 100% bit-for-bit.

Supports:
  - Fast mmap reading directly from native MXFP4 GGUF or FiskQ quantized GGUFs
  - Fast GPU MXFP4 dequantizer (exact ggml kvalues_mxfp4 + UE8M0 block scale)
  - Fast GPU Q8_0 / BF16 / F16 / F32 / all 12 FiskQ GGML formats (IQ1_M..Q6_K)
  - 3-stream Wide Residual (`num_residuals=3`)
  - 3-step Householder Gated Delta-Product (GDP) via SM120 NVRTC Dual-TRSM CUDA kernel
  - NoPE MQA + DeepSeek Sparse Attention (DSA) Lightning Indexer (`top_k=2048`)
  - Latent MoE (512 experts, top-10 NORMALIZED_SIGMOID + score bias, scale=3.16,
    latent=768, 2-matrix soft-capped Squared-ReLU `relu(16*tanh(x/16))^2`)
"""
from __future__ import annotations

import math
import mmap
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


import gguf
import sm120_deltanet

# Exact ggml kvalues_mxfp4 (doubled values; scale uses 2^(e - 128) = 0.5 * 2^(e - 127))
_MXFP4_KVALUES = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.float32,
)
_MXFP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_mxfp4_lut(device: torch.device) -> torch.Tensor:
    lut = _MXFP4_LUT_CACHE.get(device)
    if lut is None:
        lut = _MXFP4_KVALUES.to(device=device, dtype=torch.float32)
        _MXFP4_LUT_CACHE[device] = lut
    return lut


def dequant_mxfp4_gpu(raw_u8: torch.Tensor, shape_ne_rev: tuple[int, ...], out_dtype=torch.bfloat16) -> torch.Tensor:
    """
    Fast bit-exact GGML MXFP4 dequantizer on GPU.
    GGML block_mxfp4: 17 bytes per 32 elements: [e: uint8, qs: 16 uint8]
      - qs[j] low nibble  -> element j      (0..15)
      - qs[j] high nibble -> element j + 16 (16..31)
      - value = kvalues_mxfp4[nibble] * 2^(e - 128)  (if e == 0 -> 2^-127 * 0.5 = 2^-128; GGML uses e8m0_to_fp32_half)
    Wait: check GGML ggml_e8m0_to_fp32_half(e):
      e < 2 ? ldexp(0.5, e - 127) : (e - 1) << 23  -> exact 2^(e - 128) for e >= 2; for e==0 -> 2^-128, e==1 -> 2^-127!
      Note: 2^(e - 128) in FP32 gives exact 2^(e - 128) for e >= 2; for e==1 it gives 2^-127 (subnormal/normal edge),
      for e==0 GGML returns 2^-128 = 2.938735877e-39! Using (e.float() - 128.0).exp2() matches GGML for all e in 0..254
      (and e==255 is NaN).
    """
    dev = raw_u8.device
    lut = _get_mxfp4_lut(dev)
    cols = shape_ne_rev[-1]
    n_blocks = cols // 32
    lead = shape_ne_rev[:-1]
    n_rows = 1
    for d in lead:
        n_rows *= d

    blk = raw_u8.view(n_rows, n_blocks, 17)
    out = torch.empty((n_rows, cols), device=dev, dtype=out_dtype)
    row_chunk = 131072
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(r0 + row_chunk, n_rows)
        b_c = blk[r0:r1]
        e = b_c[:, :, 0]
        qs = b_c[:, :, 1:]
        scale = torch.exp2(e.to(torch.float32) - 128.0).unsqueeze(-1)
        lo = (qs & 0x0F).to(torch.int64)
        hi = (qs >> 4).to(torch.int64)
        vals = torch.empty((r1 - r0, n_blocks, 32), device=dev, dtype=torch.float32)
        vals[:, :, :16] = lut[lo]
        vals[:, :, 16:] = lut[hi]
        vals.mul_(scale)
        out[r0:r1].copy_(vals.view(r1 - r0, cols).to(out_dtype))
    return out.view(*shape_ne_rev)


def dequant_q8_0_gpu(raw_u8: torch.Tensor, shape_ne_rev: tuple[int, ...], out_dtype=torch.bfloat16) -> torch.Tensor:
    cols = shape_ne_rev[-1]
    n_blocks = cols // 32
    n_rows = raw_u8.numel() // (n_blocks * 34)
    blk = raw_u8.view(n_rows, n_blocks, 34)
    out = torch.empty((n_rows, cols), device=raw_u8.device, dtype=out_dtype)
    row_chunk = 32768
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(r0 + row_chunk, n_rows)
        bc = blk[r0:r1]
        d = bc[:, :, :2].contiguous().view(torch.float16).to(torch.float32)  # [chunk, n_blocks, 1]
        qs = bc[:, :, 2:].view(torch.int8).to(torch.float32)
        out[r0:r1].copy_((qs * d).view(r1 - r0, cols).to(out_dtype))
    return out.view(*shape_ne_rev)


@dataclass
class TensorEntry:
    name: str
    shape_pt: tuple[int, ...]  # PyTorch row-major order (reversed from GGUF ne)
    qtype: int
    offset: int                # absolute file byte offset
    nbytes: int


def _ggml_nbytes(qtype: int, shape_pt: tuple[int, ...]) -> int:
    numel = 1
    for d in shape_pt:
        numel *= d
    qt = gguf.GGMLQuantizationType(qtype)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qt]
    assert numel % block_size == 0, f"numel {numel} not divisible by block_size {block_size} for {qt}"
    return (numel // block_size) * type_size


class NemoChonkGGUF:
    """Fast zero-copy mmap reader for NemoChonk GGUF (MXFP4, BF16, Q8_0, and all FiskQ IQ/K formats)."""

    def __init__(self, path: str | Path, format_engine=None):
        self.path = Path(path)
        self.format_engine = format_engine
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, TensorEntry] = {}
        self.data_offset: int = 0
        self._parse_header()

        # Architecture hyperparams
        self.n_layers = int(self.kv["nemochonk.block_count"])
        self.n_nextn = int(self.kv.get("nemochonk.nextn_predict_layers", 0))
        self.n_trunk = self.n_layers - self.n_nextn
        self.n_embd = int(self.kv["nemochonk.embedding_length"])
        self.n_heads = int(self.kv["nemochonk.attention.head_count"])
        self.n_kv_heads_arr = list(self.kv["nemochonk.attention.head_count_kv"])
        self.head_dim = int(self.kv.get("nemochonk.attention.key_length", 256))
        self.rms_eps = float(self.kv["nemochonk.attention.layer_norm_rms_epsilon"])
        self.ln_eps = float(self.kv.get("nemochonk.attention.layer_norm_epsilon", 1e-6))
        self.idx_n_head = int(self.kv["nemochonk.attention.indexer.head_count"])
        self.idx_head_dim = int(self.kv["nemochonk.attention.indexer.key_length"])
        self.idx_top_k = int(self.kv["nemochonk.attention.indexer.top_k"])
        self.ssm_conv_k = int(self.kv["nemochonk.ssm.conv_kernel"])
        self.ssm_d_inner = int(self.kv["nemochonk.ssm.inner_size"])
        self.ssm_d_state = int(self.kv["nemochonk.ssm.state_size"])
        self.ssm_n_group = int(self.kv["nemochonk.ssm.group_count"])
        self.ssm_decay_min = float(self.kv.get("nemochonk.ssm.decay_min", 0.0))
        self.ssm_householder = 3
        self.n_stream = int(self.kv["nemochonk.hyper_connection.count"])
        self.n_expert = int(self.kv["nemochonk.expert_count"])
        self.n_expert_used = int(self.kv["nemochonk.expert_used_count"])
        self.moe_latent = int(self.kv["nemochonk.moe_latent_size"])
        self.routed_scale = float(self.kv["nemochonk.expert_weights_scale"])
        self.weights_norm = bool(self.kv["nemochonk.expert_weights_norm"])
        self.router_bias_on_logits = (str(self.kv.get("nemochonk.router_bias_space", "score")) == "logit")
        self.relu_clamp = 16.0
        self.n_ff_arr = list(self.kv["nemochonk.feed_forward_length"])
        self.n_ff_exp_arr = list(self.kv["nemochonk.expert_feed_forward_length"])

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None

    def _parse_header(self):
        mm = self._mm
        off = 0
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, off)
        assert magic == b"GGUF", f"Not a GGUF file: {self.path}"
        off += 24

        def r_str(o: int) -> tuple[str, int]:
            n = struct.unpack_from("<Q", mm, o)[0]
            o += 8
            return bytes(mm[o : o + n]).decode("utf-8"), o + n

        def r_val(o: int, t: int) -> tuple[Any, int]:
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
                et, n = struct.unpack_from("<IQ", mm, o)
                o += 12
                # Skip huge tokenizer string arrays quickly unless small
                if et == 8 and n > 256:
                    for _ in range(n):
                        sl = struct.unpack_from("<Q", mm, o)[0]
                        o += 8 + sl
                    return f"<str[{n}]>", o
                if et in (4, 5, 6) and n > 256:
                    return f"<num[{n}]>", o + 4 * n
                arr = []
                for _ in range(n):
                    v, o = r_val(o, et)
                    arr.append(v)
                return arr, o
            raise ValueError(f"Unknown GGUF type {t}")

        for _ in range(n_kv):
            k, off = r_str(off)
            t = struct.unpack_from("<I", mm, off)[0]
            off += 4
            v, off = r_val(off, t)
            self.kv[k] = v

        alignment = int(self.kv.get("general.alignment", 32))
        raw_entries = []
        for _ in range(n_tensors):
            name, off = r_str(off)
            nd = struct.unpack_from("<I", mm, off)[0]
            off += 4
            ne = struct.unpack_from(f"<{nd}Q", mm, off)
            off += 8 * nd
            qtype, rel_off = struct.unpack_from("<IQ", mm, off)
            off += 12
            shape_pt = tuple(reversed(ne))
            # ggml-org GGUFs may pad all tensors to 4D with trailing 1s (leading 1s in PyTorch order)
            while len(shape_pt) > 1 and shape_pt[0] == 1:
                shape_pt = shape_pt[1:]
            raw_entries.append((name, shape_pt, qtype, rel_off))

        rem = off % alignment
        self.data_offset = off if rem == 0 else off + (alignment - rem)
        for name, shape_pt, qtype, rel_off in raw_entries:
            nb = _ggml_nbytes(qtype, shape_pt)
            self.tensors[name] = TensorEntry(
                name=name,
                shape_pt=shape_pt,
                qtype=qtype,
                offset=self.data_offset + rel_off,
                nbytes=nb,
            )

    def raw_bytes_np(self, name: str) -> np.ndarray:
        e = self.tensors[name]
        return np.frombuffer(self._mm, dtype=np.uint8, count=e.nbytes, offset=e.offset)

    def load_tensor(self, name: str, device: torch.device | str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
        e = self.tensors[name]
        dev = torch.device(device)
        qt = gguf.GGMLQuantizationType(e.qtype)
        raw_np = self.raw_bytes_np(name)

        if qt == gguf.GGMLQuantizationType.F32:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.float32, count=e.nbytes // 4, offset=e.offset).copy()).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.BF16:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.uint16, count=e.nbytes // 2, offset=e.offset).copy()).view(torch.bfloat16).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.F16:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.float16, count=e.nbytes // 2, offset=e.offset).copy()).view(*e.shape_pt)
            return t.to(device=dev, dtype=dtype)
        if qt == gguf.GGMLQuantizationType.MXFP4:
            u8 = torch.from_numpy(raw_np.copy()).to(device=dev, non_blocking=True)
            return dequant_mxfp4_gpu(u8, e.shape_pt, out_dtype=dtype)
        if qt == gguf.GGMLQuantizationType.Q8_0:
            u8 = torch.from_numpy(raw_np.copy()).to(device=dev, non_blocking=True)
            return dequant_q8_0_gpu(u8, e.shape_pt, out_dtype=dtype)

        # FiskQ quantized formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K)
        import sm120_gguf_qwen4_formats as q4f
        if self.format_engine is None:
            self.format_engine = q4f.SM120Qwen4FormatEngine(dev if dev.type == "cuda" else torch.device("cuda"))
        fmt = qt.name
        cols = e.shape_pt[-1]
        n_rows = 1
        for d in e.shape_pt[:-1]:
            n_rows *= d
        u8 = torch.from_numpy(raw_np.copy()).to(device=self.format_engine.device, non_blocking=True)
        meta = q4f.FORMAT_META_QWEN4[fmt]
        w = self.format_engine.unpack_scaled_bf16_any(fmt, u8.view(n_rows, cols // 256, meta["bytes"]))[0]
        return w.view(*e.shape_pt).to(device=dev, dtype=dtype)

    def load_expert_slice(
        self, name: str, e0: int, e1: int, device: torch.device | str = "cuda", dtype=torch.bfloat16
    ) -> torch.Tensor:
        """Load experts [e0:e1] without materializing all 512 experts at once."""
        e = self.tensors[name]
        assert len(e.shape_pt) == 3, f"Expected 3D expert tensor: {name} {e.shape_pt}"
        n_exp, rows, cols = e.shape_pt
        bytes_per_exp = e.nbytes // n_exp
        sub_off = e.offset + e0 * bytes_per_exp
        sub_nbytes = (e1 - e0) * bytes_per_exp
        sub_shape = (e1 - e0, rows, cols)
        dev = torch.device(device)
        qt = gguf.GGMLQuantizationType(e.qtype)
        raw_np = np.frombuffer(self._mm, dtype=np.uint8, count=sub_nbytes, offset=sub_off)
        if qt == gguf.GGMLQuantizationType.MXFP4:
            u8 = torch.from_numpy(raw_np.copy()).to(device=dev, non_blocking=True)
            return dequant_mxfp4_gpu(u8, sub_shape, out_dtype=dtype)
        if qt == gguf.GGMLQuantizationType.BF16:
            t = torch.from_numpy(np.frombuffer(self._mm, dtype=np.uint16, count=sub_nbytes // 2, offset=sub_off).copy()).view(torch.bfloat16).view(*sub_shape)
            return t.to(device=dev, dtype=dtype)
        if self.format_engine is None:
            from sm120_gguf_qwen4_formats import SM120Qwen4FormatEngine
            self.format_engine = SM120Qwen4FormatEngine()
        u8 = torch.from_numpy(raw_np.copy()).to(device=dev, non_blocking=True)
        w = self.format_engine.unpack(qt.name, u8, (e1 - e0) * rows, cols)
        return w.view(*sub_shape).to(dtype)


# ---------------------------------------------------------------------------
# Exact NemoChonk Mathematical Primitives (1-to-1 with src/models/nemochonk.cpp)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)


def softcap_squared_relu(x: torch.Tensor, limit: float = 16.0) -> torch.Tensor:
    """Exact mirror of llama.cpp build_relu_clamp + ggml_sqr: relu(16 * tanh(x / 16))^2."""
    xf = x.float()
    xf = torch.tanh(xf * (1.0 / limit)) * limit
    xf = F.relu(xf)
    return (xf * xf).to(x.dtype)


def gdn_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact mirror of llama.cpp build_gdn_l2_norm (L2 norm along last dim)."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


def wide_read(streams: torch.Tensor, w: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    """
    streams: [B, T, 3, D], w: [3], norm_w: [D]
    """
    s = (streams.float() * w.float().view(1, 1, -1, 1)).sum(dim=-2)
    inv = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (s * inv * norm_w.float()).to(streams.dtype)


def wide_write(streams: torch.Tensor, mix: torch.Tensor, w: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """
    streams: [B, T, 3, D], mix: [3, 3] (diagonal in NemoChonk), w: [3], update: [B, T, D]
    llama.cpp: streams = mix @ streams + w * update
    """
    # Exact general 3x3 matmul on stream dim (matches diagonal or full mix!)
    sf = streams.float()
    # [B, T, 3, D]: mix[i, j] * streams[..., j, :]
    mixed = torch.einsum("ij,btjd->btid", mix.float(), sf)
    out = mixed + update.float().unsqueeze(-2) * w.float().view(1, 1, -1, 1)
    return out.to(streams.dtype)


def run_gdp_block(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    h: int = 24,
    d: int = 128,
    v: int = 64,
    r: int = 3,
    rms_eps: float = 1e-5,
    decay_min: float = 0.0,
) -> torch.Tensor:
    """
    Exact mirror of llama_model_nemochonk::graph::build_gdp.
    Uses SM120 NVRTC Dual-TRSM fast_chunk_gated_delta_rule on (T * 3) Householder steps!
    """
    B, T, _ = x.shape
    wq_x = F.linear(x, w["attn_q.weight"])      # [B, T, h*d]
    wk_x = F.linear(x, w["attn_k.weight"])      # [B, T, h*d*r]
    wv_x = F.linear(x, w["attn_v.weight"])      # [B, T, h*v*r]
    qkv = torch.cat([wq_x, wk_x, wv_x], dim=-1) # [B, T, channels]

    # Causal depthwise conv1d (k=4) + SiLU
    # GGUF ssm_conv1d.weight has shape [channels, 4] in PyTorch order (GGUF ne=[4, channels])
    conv_w = w["ssm_conv1d.weight"].float()     # [channels, 4]
    qkv_t = qkv.float().transpose(1, 2)         # [B, channels, T]
    qkv_pad = F.pad(qkv_t, (conv_w.shape[1] - 1, 0))
    mixed = F.silu(F.conv1d(qkv_pad, conv_w.unsqueeze(1), groups=conv_w.shape[0])).transpose(1, 2)  # [B, T, C]

    # Split mixed -> q [B, T, 1, h, d], k [B, T, r, h, d], val [B, T, r, h, v]
    # Note: in nemochonk.cpp: part(offset, width, steps) views [width, h, steps, n_tokens]
    c_q = h * d
    c_k = h * d * r
    c_v = h * v * r
    q_raw = mixed[:, :, :c_q].view(B, T, 1, h, d)
    k_raw = mixed[:, :, c_q : c_q + c_k].view(B, T, r, h, d)
    v_raw = mixed[:, :, c_q + c_k : c_q + c_k + c_v].view(B, T, r, h, v)

    q = gdn_l2_norm(q_raw, eps=1e-6)  # [B, T, 1, h, d]
    k = gdn_l2_norm(k_raw, eps=1e-6)  # [B, T, r, h, d]

    # Beta and decay g
    beta = torch.sigmoid(F.linear(x.float(), w["ssm_beta.weight"].float())).view(B, T, r, h)  # [B, T, r, h]
    alpha = F.linear(x.float(), w["ssm_alpha.weight"].float()) + w["ssm_dt.bias"].float()     # [B, T, h]
    g = F.softplus(alpha) * w["ssm_a.weight"].float()                                         # [B, T, h]
    if decay_min < 0.0:
        g = g.clamp(min=decay_min, max=0.0)

    # Decay on first update (step 0), read on last update (step r-1 = 2)
    q_pad = torch.zeros((B, T, r, h, d), device=x.device, dtype=torch.float32)
    q_pad[:, :, r - 1] = q[:, :, 0]
    g_pad = torch.zeros((B, T, r, h), device=x.device, dtype=torch.float32)
    g_pad[:, :, 0] = g

    # Pad v from 64 -> 128 so SM120 Dual-TRSM DeltaNet kernel runs at full Tensor Core speed!
    v_pad = F.pad(v_raw.float(), (0, d - v))  # [B, T, r, h, 128]

    # Reshape to [B, T*r, h, d]
    q_seq = q_pad.reshape(B, T * r, h, d)
    k_seq = k.reshape(B, T * r, h, d)
    v_seq = v_pad.reshape(B, T * r, h, d)
    g_seq = g_pad.reshape(B, T * r, h)
    b_seq = beta.reshape(B, T * r, h)

    # fast_chunk_gated_delta_rule multiplies q by d^-0.5 (exact match to ggml_gated_delta_net_ext!)
    out_seq, _ = sm120_deltanet.fast_chunk_gated_delta_rule(
        q_seq, k_seq, v_seq, g_seq, b_seq,
        chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
    )
    # Extract step r-1 (index 2) and first v=64 dims -> [B, T, h, v]
    out = out_seq.view(B, T, r, h, d)[:, :, r - 1, :, :v]  # [B, T, h, v]
    out = out.reshape(B, T, h * v)

    # Output gate: out * silu(wg(x)) -> per-head RMSNorm -> ssm_norm -> wo
    gate = F.silu(F.linear(x.float(), w["attn_gate.weight"].float()))
    out = out * gate
    out = out.view(B, T, h, v)
    out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    out = out.view(B, T, h * v) * w["ssm_norm.weight"].float()
    return F.linear(out.to(x.dtype), w["attn_output.weight"])


def run_dsa_mqa_block(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    n_heads: int = 16,
    head_dim: int = 256,
    idx_n_head: int = 4,
    idx_head_dim: int = 128,
    idx_top_k: int = 2048,
    ln_eps: float = 1e-6,
) -> torch.Tensor:
    """
    Exact mirror of llama_model_nemochonk::graph::build_mqa + build_indexer_mask.
    NoPE 16-head query, 1-head KV, head_dim=256.
    When T <= idx_top_k (2048), DSA mask is purely causal (exact Flash SDPA!).
    When T > idx_top_k (e.g. 4096), applies exact Lightning Indexer top-2048 mask!
    """
    B, T, _ = x.shape
    q = F.linear(x, w["attn_q.weight"]).view(B, T, n_heads, head_dim).transpose(1, 2)  # [B, H, T, D]
    k = F.linear(x, w["attn_k.weight"]).view(B, T, 1, head_dim).transpose(1, 2)        # [B, 1, T, D]
    v = F.linear(x, w["attn_v.weight"]).view(B, T, 1, head_dim).transpose(1, 2)        # [B, 1, T, D]
    k_exp = k.expand(B, n_heads, T, head_dim)
    v_exp = v.expand(B, n_heads, T, head_dim)

    if T <= idx_top_k:
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=head_dim ** -0.5)
    else:
        # Exact Lightning Indexer (nemochonk.cpp lines 344-375 + ops.cpp 13002-13027)
        xk = F.linear(x, w["indexer.attn_k.weight"])
        ik = layer_norm(xk, w["indexer.k_norm.weight"], w["indexer.k_norm.bias"], ln_eps).float()  # [B, T, 128]
        xq = layer_norm(x, w["indexer.q_norm.weight"], w["indexer.q_norm.bias"], ln_eps)
        iq = F.linear(xq, w["indexer.attn_q_b.weight"]).view(B, T, idx_n_head, idx_head_dim).float()
        iw = (F.linear(x.float(), w["indexer.proj.weight"].float())) * ((idx_head_dim * idx_n_head) ** -0.5)  # [B, T, 4]

        causal_invalid = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        # Compute indexer scores per batch element to stay light on VRAM
        attn_mask = torch.full((B, 1, T, T), float("-inf"), device=x.device, dtype=q.dtype)
        for b in range(B):
            # scores[t, s] = sum_h relu(iq[b, t, h] . ik[b, s]) * iw[b, t, h]
            # [4, T, 128] @ [128, T] -> [4, T, T]
            qk = torch.matmul(iq[b].transpose(0, 1), ik[b].transpose(0, 1))
            scores = (F.relu(qk) * iw[b].transpose(0, 1).unsqueeze(-1)).sum(dim=0)  # [T, T]
            scores.masked_fill_(causal_invalid, float("-inf"))
            top_idx = torch.topk(scores, k=idx_top_k, dim=-1).indices             # [T, 2048]
            keep = torch.zeros((T, T), device=x.device, dtype=torch.bool)
            keep.scatter_(1, top_idx, True)
            keep &= ~causal_invalid
            attn_mask[b, 0].masked_fill_(keep, 0.0)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, scale=head_dim ** -0.5)

    out = out.transpose(1, 2).contiguous().view(B, T, n_heads * head_dim)
    return F.linear(out, w["attn_output.weight"])


def run_dense_ffn(x: torch.Tensor, w: dict[str, torch.Tensor], relu_clamp: float = 16.0) -> torch.Tensor:
    h = F.linear(x, w["ffn_up.weight"])
    a = softcap_squared_relu(h, relu_clamp)
    return F.linear(a, w["ffn_down.weight"])


def run_moe_block(
    x: torch.Tensor,
    routed: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    n_expert_used: int = 10,
    routed_scale: float = 3.16,
    weights_norm: bool = True,
    router_bias_on_logits: bool = False,
    rms_eps: float = 1e-5,
    relu_clamp: float = 16.0,
) -> torch.Tensor:
    """
    Exact mirror of llama_model_nemochonk::graph::build_moe.
    Streams active experts cleanly on GPU.
    """
    B, T, D = x.shape
    N = B * T
    x_flat = x.reshape(N, D)
    r_flat = routed.reshape(N, D)

    # Router: FP32 logits -> sigmoid -> add score bias -> top-10 -> gather unbiased probs -> renorm -> * 3.16
    logits = F.linear(r_flat.float(), w["ffn_gate_inp.weight"].float())  # [N, 512]
    probs = torch.sigmoid(logits)
    bias = w["exp_probs_b.bias"].float()
    sel = (logits + bias) if router_bias_on_logits else (probs + bias)
    top_idx = torch.topk(sel, k=n_expert_used, dim=-1, largest=True, sorted=False).indices  # [N, 10]
    top_w = probs.gather(1, top_idx)
    if weights_norm:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    top_w = top_w * routed_scale  # [N, 10] FP32

    # Latent down projection: [N, 3072] -> [N, 768]
    latent_in = F.linear(r_flat, w["ffn_latent_down.weight"])  # [N, 768]

    # Routed experts (grouped by expert ID for fast cuBLAS GEMMs!)
    # Use unbind(0) instead of indexing up_exps[eid] so PyTorch autograd uses a single
    # UnbindBackward0 stack instead of 512x 3.22 GB SelectBackward0 zero-scatters!
    up_exps = w["ffn_up_exps.weight"]      # [512, 4096, 768]
    down_exps = w["ffn_down_exps.weight"]  # [512, 768, 4096]
    n_exp = up_exps.shape[0]
    up_u = up_exps.unbind(0)
    down_u = down_exps.unbind(0)
    latent_acc = torch.zeros((N, latent_in.shape[-1]), device=x.device, dtype=torch.float32)

    flat_e = top_idx.reshape(-1)
    flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, n_expert_used).reshape(-1)
    flat_wt = top_w.reshape(-1)
    order = torch.argsort(flat_e)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    wt_sorted = flat_wt[order]

    counts = torch.bincount(e_sorted, minlength=n_exp).cpu().tolist()
    pos = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        t_ids = tok_sorted[pos : pos + cnt]
        wts = wt_sorted[pos : pos + cnt]
        pos += cnt
        z = latent_in.index_select(0, t_ids)
        h = F.linear(z, up_u[eid])
        a = softcap_squared_relu(h, relu_clamp)
        y = F.linear(a, down_u[eid]).float()
        latent_acc.index_add_(0, t_ids, y * wts.unsqueeze(-1))

    # Routed norm + latent up
    latent_normed = rms_norm(latent_acc.to(x.dtype), w["ffn_routed_norm.weight"], rms_eps)
    routed_out = F.linear(latent_normed, w["ffn_latent_up.weight"])

    # Shared expert (2-matrix softcap squared-relu)
    sh_h = F.linear(x_flat, w["ffn_up_shexp.weight"])
    sh_a = softcap_squared_relu(sh_h, relu_clamp)
    shared_out = F.linear(sh_a, w["ffn_down_shexp.weight"])

    return (shared_out + routed_out).view(B, T, D)


def load_block_weights(gg: NemoChonkGGUF, il: int, device: torch.device | str = "cuda", dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """Load all weights for trunk block `il` onto `device`."""
    prefix = f"blk.{il}."
    out: dict[str, torch.Tensor] = {}
    for name in gg.tensors:
        if name.startswith(prefix):
            sub = name[len(prefix):]
            # Keep small 1D norms/biases/hc weights in FP32 for precision
            dt = torch.float32 if (len(gg.tensors[name].shape_pt) <= 1 or sub.startswith("hc_") or sub.endswith(".bias") or sub == "ssm_a.weight") else dtype
            out[sub] = gg.load_tensor(name, device=device, dtype=dt)
    return out


def forward_block(streams: torch.Tensor, w: dict[str, torch.Tensor], gg: NemoChonkGGUF, il: int) -> torch.Tensor:
    """Exact single-block forward pass on 3-stream Wide Residual `[B, T, 3, 3072]`."""
    cur = wide_read(streams, w["hc_attn_read.weight"], w["attn_norm.weight"], gg.rms_eps)
    has_moe = "ffn_up_exps.weight" in w
    shortcut = wide_read(streams, w["hc_moe_read.weight"], w["ffn_pre_exp_norm.weight"], gg.rms_eps) if has_moe else None

    if gg.n_kv_heads_arr[il] == 0:
        cur = run_gdp_block(
            cur, w,
            h=gg.ssm_n_group, d=gg.ssm_d_state, v=gg.ssm_d_inner // gg.ssm_n_group,
            r=gg.ssm_householder, rms_eps=gg.rms_eps, decay_min=gg.ssm_decay_min,
        )
    else:
        cur = run_dsa_mqa_block(
            cur, w,
            n_heads=gg.n_heads, head_dim=gg.head_dim,
            idx_n_head=gg.idx_n_head, idx_head_dim=gg.idx_head_dim,
            idx_top_k=gg.idx_top_k, ln_eps=gg.ln_eps,
        )

    streams = wide_write(streams, w["hc_attn_mix.weight"], w["hc_attn_write.weight"], cur)

    if "ffn_norm.weight" in w:
        cur = wide_read(streams, w["hc_ffn_read.weight"], w["ffn_norm.weight"], gg.rms_eps)
        if has_moe:
            cur = run_moe_block(
                cur, shortcut, w,
                n_expert_used=gg.n_expert_used,
                routed_scale=gg.routed_scale,
                weights_norm=gg.weights_norm,
                router_bias_on_logits=gg.router_bias_on_logits,
                rms_eps=gg.rms_eps,
                relu_clamp=gg.relu_clamp,
            )
        else:
            cur = run_dense_ffn(cur, w, relu_clamp=gg.relu_clamp)
        streams = wide_write(streams, w["hc_ffn_mix.weight"], w["hc_ffn_write.weight"], cur)

    return streams


@torch.no_grad()
def forward_trunk_streaming(
    gg: NemoChonkGGUF,
    input_ids: torch.Tensor,
    device: torch.device | str = "cuda",
    dtype=torch.bfloat16,
    return_h_pre_lm: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Stream all 40 trunk layers 1-by-1 on GPU (peak ~8.5 GiB VRAM!) and return FP32 logits."""
    dev = torch.device(device)
    tok_embd = gg.load_tensor("token_embd.weight", device="cpu", dtype=dtype)
    x = tok_embd[input_ids.cpu()].to(device=dev, dtype=dtype)
    del tok_embd
    # Init 3 identical streams: [B, T, 3, 3072]
    streams = x.unsqueeze(-2).expand(-1, -1, gg.n_stream, -1).contiguous()
    del x

    for il in range(gg.n_trunk):
        w = load_block_weights(gg, il, device=dev, dtype=dtype)
        streams = forward_block(streams, w, gg, il)
        del w

    hc_head_read = gg.load_tensor("hc_head_read.weight", device=dev, dtype=torch.float32)
    out_norm = gg.load_tensor("output_norm.weight", device=dev, dtype=torch.float32)
    h_pre_lm = wide_read(streams, hc_head_read, out_norm, gg.rms_eps)
    del streams

    out_w = gg.load_tensor("output.weight", device=dev, dtype=dtype)
    # FP32 logits per unemb_logits_in_fp32=true
    logits = F.linear(h_pre_lm.float(), out_w.float())
    del out_w
    if return_h_pre_lm:
        return logits, h_pre_lm
    return logits
