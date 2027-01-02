from contextlib import contextmanager
import ctypes
import json
import os
import re
import sys
import time
import urllib.request
import torch
from safetensors import safe_open

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_formats as base5
import sm120_gguf_formats_v2 as f2
torch.set_float32_matmul_precision("high")
QK_K = 256
SUB_SIZE = 16
FP16_MIN_D = 1e-7  # Safely above FP16 smallest subnormal (5.96e-8) to prevent flush-to-zero


_IEEE_MATMUL_LOCK = __import__("threading").Lock()
_IEEE_MATMUL_DEPTH = 0
_IEEE_MATMUL_SAVED = None


@contextmanager
def _ieee_fp32_matmul(device):
    """Run FP32 GEMMs in full 24-bit IEEE FP32 ('highest'), never 10-bit TF32 (thread-safe for multi-GPU)."""
    global _IEEE_MATMUL_DEPTH, _IEEE_MATMUL_SAVED
    if device.type != "cuda":
        with torch.autocast(device.type, enabled=False):
            yield
        return
    with _IEEE_MATMUL_LOCK:
        if _IEEE_MATMUL_DEPTH == 0:
            try:
                prior = torch.get_float32_matmul_precision()
                _IEEE_MATMUL_SAVED = ("legacy", prior)
                if prior != "highest":
                    torch.set_float32_matmul_precision("highest")
            except RuntimeError:
                if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                    prior_p = torch.backends.cuda.matmul.fp32_precision
                    _IEEE_MATMUL_SAVED = ("fp32_precision", prior_p)
                    if prior_p != "ieee":
                        torch.backends.cuda.matmul.fp32_precision = "ieee"
                else:
                    prior_t = torch.backends.cuda.matmul.allow_tf32
                    _IEEE_MATMUL_SAVED = ("allow_tf32", prior_t)
                    torch.backends.cuda.matmul.allow_tf32 = False
        _IEEE_MATMUL_DEPTH += 1
    with torch.autocast(device.type, enabled=False):
        try:
            yield
        finally:
            with _IEEE_MATMUL_LOCK:
                _IEEE_MATMUL_DEPTH -= 1
                if _IEEE_MATMUL_DEPTH == 0 and _IEEE_MATMUL_SAVED is not None:
                    mode, val = _IEEE_MATMUL_SAVED
                    _IEEE_MATMUL_SAVED = None
                    if mode == "legacy" and val != "highest":
                        torch.set_float32_matmul_precision(val)
                    elif mode == "fp32_precision" and val != "ieee":
                        torch.backends.cuda.matmul.fp32_precision = val
                    elif mode == "allow_tf32":
                        torch.backends.cuda.matmul.allow_tf32 = val

# Upgrade shared format metadata & ladder to 9 formats (adds IQ1_S = 1.5625 bpw bottom rung)
FORMAT_META_V2 = dict(f2.FORMAT_META_V2)
FORMAT_META_V2["IQ1_S"] = {"id": 19, "bytes": 50, "bpw": 50 * 8 / 256}
f2.FORMAT_META_V2["IQ1_S"] = FORMAT_META_V2["IQ1_S"]

LADDER_V2 = ["IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K"]
f2.LADDER_V2 = list(LADDER_V2)

# Full-rank 65,536-token EB-Hessian calibrated post-CD-VP retention ratios (replaces hand-guessed ETA_CD_V2)
ETA_CD_V3 = {
    "IQ1_S":   0.5250,
    "IQ2_XXS": 0.5059,
    "IQ2_XS":  0.5087,
    "IQ2_S":   0.4978,
    "Q2_K":    0.4950,
    "IQ3_XXS": 0.4784,
    "IQ3_S":   0.4735,
    "IQ4_XS":  0.4805,
    "Q4_K":    0.5258,
}


def load_iq1s_grid(cache_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_tables_v3.json")):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if len(data.get("iq1s_grid", [])) == 2048:
            return data["iq1s_grid"]
    else:
        data = {}

    raw_text = None
    local_hdr = ""
    if os.path.exists(local_hdr):
        with open(local_hdr, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
    if raw_text is None:
        url = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h"
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8", errors="ignore")

    vals = f2._extract_c_table(raw_text, "iq1s_grid", 2048)
    if vals is None:
        m = re.search(r"GGML_TABLE_BEGIN\s*\(\s*uint64_t\s*,\s*iq1s_grid\s*,\s*NGRID_IQ1S\s*\)(.*?)GGML_TABLE_END", raw_text, re.S)
        if m is not None:
            vals = [int(t, 0) for t in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", m.group(1))]
    if vals is None or len(vals) != 2048:
        raise RuntimeError("Could not extract iq1s_grid[2048] from llama.cpp ggml-common.h")

    data["iq1s_grid"] = vals
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return vals


@torch.no_grad()
def pack_iq1_s(qidx: torch.Tensor, ls: torch.Tensor, neg_delta: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact ggml block_iq1_s (50 bytes):
      d (2B fp16) | qs (32B uint8 low 8 bits of 11-bit qidx) | qh (8 x uint16: 4x3b qidx_hi | 3b ls<<12 | 1b neg_delta<<15)
    """
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    qi = qidx.to(torch.int32).clamp(0, 2047)
    qs_u8 = (qi & 0xFF).to(torch.uint8).contiguous()
    q_hi = ((qi >> 8) & 7).view(d_out, n_sb, 8, 4)
    qh_u32 = (
        q_hi[..., 0]
        | (q_hi[..., 1] << 3)
        | (q_hi[..., 2] << 6)
        | (q_hi[..., 3] << 9)
        | ((ls.to(torch.int32).clamp(0, 7) & 7) << 12)
        | ((neg_delta.to(torch.int32) & 1) << 15)
    )
    qh_bytes = qh_u32.to(torch.int16).contiguous().view(torch.uint8).view(d_out, n_sb, 16)
    return torch.cat([d_bytes, qs_u8, qh_bytes], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq1_s(raw_bytes: torch.Tensor, grid1s_f32: torch.Tensor) -> torch.Tensor:
    """Bit-exact vectorized port of llama.cpp dequantize_row_iq1_s."""
    d_out, n_sb, bb = raw_bytes.shape
    assert bb == 50, f"Expected 50-byte block_iq1_s, got {bb}"
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    qs = raw_bytes[..., 2:34].to(torch.int32).view(d_out, n_sb, 8, 4)
    qh = raw_bytes[..., 34:50].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF  # (d_out, n_sb, 8)
    hi = torch.stack([(qh >> (3 * l)) & 7 for l in range(4)], dim=-1)
    qidx = (qs | (hi << 8)).long()
    ls = (qh >> 12) & 7
    dl = (d * (2.0 * ls.float() + 1.0)).unsqueeze(-1).unsqueeze(-1)
    delta = torch.where((qh & 0x8000) != 0, -0.125, 0.125).unsqueeze(-1).unsqueeze(-1)
    return (dl * (grid1s_f32[qidx] + delta)).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def _optimal_even_parity_signs_nosync(W8: torch.Tensor, I8: torch.Tensor):
    """Legacy sign initialization for callers without a magnitude codebook."""
    dev = W8.device
    neg = W8 < 0.0
    odd = (neg.sum(dim=-1) & 1).bool()
    flip_idx = (I8 * (W8 * W8)).argmin(dim=-1, keepdim=True)
    flip_mask = torch.zeros_like(neg).scatter_(-1, flip_idx, True) & odd.unsqueeze(-1)
    neg = neg ^ flip_mask
    bit7 = (1 << torch.arange(7, device=dev, dtype=torch.int64)).view(1, 1, 1, 7)
    sidx = (neg[..., :7].to(torch.int64) * bit7).sum(dim=-1).to(torch.uint8)
    sgn = torch.where(neg, -1.0, 1.0)
    return sidx, sgn


# ---------------------------------------------------------------------------
# Blackwell sm_120 NVRTC v3.2 Kernels (16 Kernels: All 9 Formats Fused!)
#   - Fused SMEM imatrix Search: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K
#   -Occupancy-tuned (__launch_bounds__(256, 2) => <=128 regs, 0 spills) CD-VP Kernels
#   - Signed-d IQ4_XS [-32*d .. +31*d] full dynamic range
#   - Final-sweep post-qidx Nibble-LUT sign polish on IQ2_XXS / IQ2_XS / IQ3_XXS
# ---------------------------------------------------------------------------
CUDA_V3_SRC = r'''
#define WARPS 8

__device__ __forceinline__ float round_fp16(float x) {
    unsigned short h;
    float out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_argmin(float &val, int &idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, val, offset);
        int   oi = __shfl_xor_sync(0xffffffff, idx, offset);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void solve_2x2_v3(
    float ga, float gb, float haa, float hbb, float hab, float &da, float &db
) {
    float det = haa * hbb - hab * hab;
    float thresh = fmaxf(1e-24f, 1e-10f * haa * hbb);
    if (det > thresh) {
        float inv_det = 1.0f / det;
        da = (-hbb * ga + hab * gb) * inv_det;
        db = ( hab * ga - haa * gb) * inv_det;
    } else {
        da = (haa > 1e-12f) ? (-ga / haa) : 0.0f;
        db = (hbb > 1e-12f) ? (-gb / hbb) : 0.0f;
    }
}

// =========================================================================
// PART A: Fused SMEM / Register-Resident imatrix Search Kernels (All 9 Formats!)
// =========================================================================

// A0. IQ1_S Fused SMEM imatrix search (evaluates +0.125 and -0.125 across 2048 ternary 8D points in 1 pass!)

// Each thread chooses a lattice point and the optimal legal sign mask for eight weights.
// IQ3_XXS has two independent 4D points sharing one even-parity mask.
// Evaluate legal neighboring scale fields without materializing candidate
// weight matrices. Each thread owns a complete Q5_K or Q6_K subblock.
extern "C" __global__ void fit_packed_fields(
    const float* x, const float* h, const float* d, const float* dm,
    int* scales, int* mins, int groups, int columns) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const bool q5 = mins != nullptr;
    const int len = q5 ? 32 : 16;
    const int sb = g / (256 / len);
    const long long start = (long long)g * len;
    const int col = (int)(start % columns);
    const int orig = scales[g], base_m = q5 ? mins[g] : 0;
    int win_s = orig, win_m = base_m;
    float best = 3.4028234e38f;
    for (int i = 0; i < (q5 ? 9 : 18); ++i) {
        const int pos = q5 ? (i == 0 ? 4 : (i <= 4 ? i-1 : i)) : i/2;
        const int delta = (pos & 1) ? -(pos+1)/2 : pos/2;
        const int s = q5 ? max(0,min(63,orig+pos/3-1))
                         : max(-128,min(127,((i&1) ? -orig : orig)+delta));
        const int m = q5 ? max(0,min(63,base_m+pos%3-1)) : 0;
        const float a = d[sb] * s;
        const float b = q5 ? dm[sb] * m : 0.f;
        float loss = 0.f;
        for (int j = 0; j < len; ++j) {
            const float value = x[start+j];
            const float code = a == 0.f ? 0.f :
                fminf(31.f,fmaxf(q5 ? 0.f : -32.f, rintf(__fdiv_rn(value+b,a))));
            const float e = value - (code*a-b);
            loss = fmaf(h[col+j], e*e, loss);
        }
        if (loss < best) { best = loss; win_s = s; win_m = m; }
    }
    scales[g] = win_s;
    if (q5) mins[g] = win_m;
}

extern "C" __global__ void scale_grad_bf16_k(
    const unsigned short* __restrict__ dW,
    const unsigned short* __restrict__ base_a,
    const unsigned short* __restrict__ base_b,
    const float* __restrict__ s_d,
    const float* __restrict__ s_dm,
    float* __restrict__ g_sd,
    float* __restrict__ g_sm,
    int n_sb_tot, int qk, int has_split, int accumulate
) {
    const int sb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (sb >= n_sb_tot) return;
    const int lane = threadIdx.x & 31;
    const long long off = (long long)sb * qk;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int i = lane; i < qk; i += 32) {
        float dw = __uint_as_float(((unsigned int)dW[off + i]) << 16);
        float ba = __uint_as_float(((unsigned int)base_a[off + i]) << 16);
        acc_a = fmaf(dw, ba, acc_a);
        if (has_split) {
            float bb = __uint_as_float(((unsigned int)base_b[off + i]) << 16);
            acc_b = fmaf(dw, bb, acc_b);
        }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc_a += __shfl_down_sync(0xffffffff, acc_a, m);
        if (has_split) acc_b += __shfl_down_sync(0xffffffff, acc_b, m);
    }
    if (lane == 0) {
        float sd = s_d[sb];
        float va = (sd >= 0.5f && sd <= 2.0f) ? acc_a : 0.0f;
        if (accumulate) g_sd[sb] += va; else g_sd[sb] = va;
        if (has_split) {
            float sm = s_dm[sb];
            float vb = (sm >= 0.5f && sm <= 2.0f) ? acc_b : 0.0f;
            if (accumulate) g_sm[sb] += vb; else g_sm[sb] = vb;
        }
    }
}

extern "C" __global__ void scale_grad_bf16_sub_k(
    const unsigned short* __restrict__ dW,
    const unsigned short* __restrict__ base_a,
    const unsigned short* __restrict__ base_b,
    float* __restrict__ g_sub_a,
    float* __restrict__ g_sub_b,
    int n_sb_tot, int n_sub, int has_b
) {
    // 1 warp per QK_K=256 superblock -> 32 lanes x 1 uint4 (8 BF16 weights) = 256 weights in 1 coalesced LDG.E.128!
    const int sb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (sb >= n_sb_tot) return;
    const int lane = threadIdx.x & 31;
    const long long off4 = ((long long)sb * 256LL + (long long)lane * 8LL) >> 3;
    const uint4 v_dw = reinterpret_cast<const uint4*>(dW)[off4];
    const uint4 v_ba = reinterpret_cast<const uint4*>(base_a)[off4];
    unsigned int dw_u[4] = {v_dw.x, v_dw.y, v_dw.z, v_dw.w};
    unsigned int ba_u[4] = {v_ba.x, v_ba.y, v_ba.z, v_ba.w};
    float acc_a = 0.0f, acc_b = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float dw0 = __uint_as_float((dw_u[k] & 0xFFFFu) << 16);
        float dw1 = __uint_as_float(dw_u[k] & 0xFFFF0000u);
        float a0  = __uint_as_float((ba_u[k] & 0xFFFFu) << 16);
        float a1  = __uint_as_float(ba_u[k] & 0xFFFF0000u);
        acc_a = fmaf(dw0, a0, fmaf(dw1, a1, acc_a));
    }
    if (has_b) {
        const uint4 v_bb = reinterpret_cast<const uint4*>(base_b)[off4];
        unsigned int bb_u[4] = {v_bb.x, v_bb.y, v_bb.z, v_bb.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float dw0 = __uint_as_float((dw_u[k] & 0xFFFFu) << 16);
            float dw1 = __uint_as_float(dw_u[k] & 0xFFFF0000u);
            float b0  = __uint_as_float((bb_u[k] & 0xFFFFu) << 16);
            float b1  = __uint_as_float(bb_u[k] & 0xFFFF0000u);
            acc_b = fmaf(dw0, b0, fmaf(dw1, b1, acc_b));
        }
    }
    // n_sub == 16 -> 2 lanes/subblock (shfl xor 1); n_sub == 8 -> 4 lanes/subblock (shfl xor 1, 2)
    acc_a += __shfl_down_sync(0xffffffffu, acc_a, 1);
    if (has_b) acc_b += __shfl_down_sync(0xffffffffu, acc_b, 1);
    if (n_sub == 8) {
        acc_a += __shfl_down_sync(0xffffffffu, acc_a, 2);
        if (has_b) acc_b += __shfl_down_sync(0xffffffffu, acc_b, 2);
        if ((lane & 3) == 0) {
            int sub = lane >> 2;
            g_sub_a[(long long)sb * 8LL + sub] = acc_a;
            if (has_b) g_sub_b[(long long)sb * 8LL + sub] = acc_b;
        }
    } else {
        if ((lane & 1) == 0) {
            int sub = lane >> 1;
            g_sub_a[(long long)sb * 16LL + sub] = acc_a;
            if (has_b) g_sub_b[(long long)sb * 16LL + sub] = acc_b;
        }
    }
}

extern "C" __global__ void search_even_parity(
    const float* __restrict__ weights, const float* __restrict__ importance, const float* __restrict__ scales,
    const unsigned char* __restrict__ grid, void* indices, unsigned char* signs, float* nums, float* dens,
    int rows, int blocks, int subgroups, int entries, int width) {
    __shared__ unsigned char s_grid[4096];
    const int grid_bytes = entries * width;
    if (grid_bytes <= 4096) {
        for (int idx = threadIdx.x; idx < grid_bytes; idx += blockDim.x) {
            s_grid[idx] = grid[idx];
        }
    }
    __syncthreads();

    const long long group = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= (long long)rows * blocks * 32) return;
    const int offset = (group % (blocks * 32)) * 8;
    const float scale = scales[(group / 32) * subgroups + (group % 32) / (32 / subgroups)];
    const long long wbase = group * 8;

    const float4 w0 = reinterpret_cast<const float4*>(weights + wbase)[0];
    const float4 w1 = reinterpret_cast<const float4*>(weights + wbase)[1];
    const float4 i0 = reinterpret_cast<const float4*>(importance + offset)[0];
    const float4 i1 = reinterpret_cast<const float4*>(importance + offset)[1];

    unsigned int mask =
        ((unsigned)(w0.x < 0.0f) << 0) | ((unsigned)(w0.y < 0.0f) << 1) |
        ((unsigned)(w0.z < 0.0f) << 2) | ((unsigned)(w0.w < 0.0f) << 3) |
        ((unsigned)(w1.x < 0.0f) << 4) | ((unsigned)(w1.y < 0.0f) << 5) |
        ((unsigned)(w1.z < 0.0f) << 6) | ((unsigned)(w1.w < 0.0f) << 7);

    const float iw0 = i0.x * fabsf(w0.x), iw1 = i0.y * fabsf(w0.y), iw2 = i0.z * fabsf(w0.z), iw3 = i0.w * fabsf(w0.w);
    const float iw4 = i1.x * fabsf(w1.x), iw5 = i1.y * fabsf(w1.y), iw6 = i1.z * fabsf(w1.z), iw7 = i1.w * fabsf(w1.w);

    if (width == 8 && grid_bytes <= 4096) {
        const unsigned long long* __restrict__ g64 = reinterpret_cast<const unsigned long long*>(s_grid);
        float best0 = 3.4028234e38f, best1 = 3.4028234e38f;
        float num0 = 0.0f, den0 = 0.0f, num1 = 0.0f, den1 = 0.0f;
        int code0 = 0, code1 = 0, flip1 = 0;
        for (int c = 0; c < entries; ++c) {
            unsigned long long cw = g64[c];
            unsigned int lo = (unsigned int)cw;
            unsigned int hi = (unsigned int)(cw >> 32);
            float num = 0.0f, den = 0.0f, cheapest = 3.4028234e38f;
            int flip = 0;
            unsigned int v;
            float m, t;
            v = lo & 0xFFu;         m = (float)v; t = iw0 * m; num += t; den += i0.x * m * m; if (t < cheapest) { cheapest = t; flip = 1; }
            v = (lo >> 8) & 0xFFu;  m = (float)v; t = iw1 * m; num += t; den += i0.y * m * m; if (t < cheapest) { cheapest = t; flip = 2; }
            v = (lo >> 16) & 0xFFu; m = (float)v; t = iw2 * m; num += t; den += i0.z * m * m; if (t < cheapest) { cheapest = t; flip = 4; }
            v = (lo >> 24);         m = (float)v; t = iw3 * m; num += t; den += i0.w * m * m; if (t < cheapest) { cheapest = t; flip = 8; }
            v = hi & 0xFFu;         m = (float)v; t = iw4 * m; num += t; den += i1.x * m * m; if (t < cheapest) { cheapest = t; flip = 16; }
            v = (hi >> 8) & 0xFFu;  m = (float)v; t = iw5 * m; num += t; den += i1.y * m * m; if (t < cheapest) { cheapest = t; flip = 32; }
            v = (hi >> 16) & 0xFFu; m = (float)v; t = iw6 * m; num += t; den += i1.z * m * m; if (t < cheapest) { cheapest = t; flip = 64; }
            v = (hi >> 24);         m = (float)v; t = iw7 * m; num += t; den += i1.w * m * m; if (t < cheapest) { cheapest = t; flip = 128; }
            float cost0 = scale * (scale * den - 2.0f * num);
            if (cost0 < best0) { best0 = cost0; num0 = num; den0 = den; code0 = c; }
            float adj1 = num - 2.0f * cheapest;
            float cost1 = scale * (scale * den - 2.0f * adj1);
            if (cost1 < best1) { best1 = cost1; num1 = adj1; den1 = den; code1 = c; flip1 = flip; }
        }
        int odd = __popc(mask) & 1;
        int win_code = odd ? code1 : code0;
        if (entries > 256) ((short*)indices)[group] = (short)win_code;
        else ((unsigned char*)indices)[group] = (unsigned char)win_code;
        nums[group] = odd ? num1 : num0;
        dens[group] = odd ? den1 : den0;
        signs[group] = (mask ^ (odd ? flip1 : 0)) & 127;
        return;
    }

    const unsigned char* __restrict__ gptr = (grid_bytes <= 4096) ? s_grid : grid;
    const int parts = 8 / width;
    float best[2][2], numerator[2][2], denominator[2][2];
    int code[2][2], bit[2][2];
    float imp_r[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
    float iw_abs_r[8] = {iw0, iw1, iw2, iw3, iw4, iw5, iw6, iw7};
    for (int part = 0; part < parts; ++part) {
        best[part][0] = best[part][1] = 3.4028234e38f;
        const int pbase = part * width;
        for (int c = 0; c < entries; ++c) {
            float num = 0.0f, den = 0.0f, cheapest = 3.4028234e38f;
            int flip = 0;
            const int cbase = c * width;
            for (int k = 0; k < width; ++k) {
                int j = pbase + k;
                float mag = (float)gptr[cbase + k];
                float term = iw_abs_r[j] * mag;
                num += term;
                den += imp_r[j] * mag * mag;
                if (term < cheapest) { cheapest = term; flip = 1 << j; }
            }
            for (int changed = 0; changed < 2; ++changed) {
                float adjusted = num - (changed ? 2.0f * cheapest : 0.0f);
                float cost = scale * (scale * den - 2.0f * adjusted);
                if (cost < best[part][changed]) {
                    best[part][changed] = cost;
                    numerator[part][changed] = adjusted; denominator[part][changed] = den;
                    code[part][changed] = c; bit[part][changed] = changed ? flip : 0;
                }
            }
        }
    }
    int odd = __popc(mask) & 1;
    int choice = odd;
    if (parts == 2) choice = best[0][1]+best[1][1^odd] < best[0][0]+best[1][odd];
    for (int part = 0; part < parts; ++part) {
        int p = part == 0 ? choice : (choice ^ odd);
        long long i = group * parts + part;
        if (entries > 256) ((short*)indices)[i] = (short)code[part][p];
        else ((unsigned char*)indices)[i] = (unsigned char)code[part][p];
        nums[i] = numerator[part][p]; dens[i] = denominator[part][p];
        mask ^= bit[part][p];
    }
    signs[group] = mask & 127;
}

// V8.4 optional initializer. One warp owns one group of eight. Each lane
// scores an ordered subsequence of the *entire* codebook. Never reduce the
// coordinate sums across lanes: their original FP32 order is significant.
struct ParityWinner84 {
    float cost, num, den;
    int code, flip;

    __device__ void reset() {
        cost = 3.4028234e38f;
        code = 0;
        num = den = 0.f;
        flip = 0;
    }
    __device__ void visit(float scale, float n, float d, int c, int toggle) {
        float score = scale * (scale * d - 2.0f * n);
        if (score < cost) {
            cost = score;
            code = c;
            num = n;
            den = d;
            flip = toggle;
        }
    }
    __device__ void finish() {
        // First code in the original traversal wins exact ties.
        warp_argmin(cost, code);
        int source = code & 31;
        num = __shfl_sync(0xffffffff, num, source);
        den = __shfl_sync(0xffffffff, den, source);
        flip = __shfl_sync(0xffffffff, flip, source);
    }
};

template<int Width, int Entries, int Subgroups>
__device__ __forceinline__ void parity_group84(
    const float* weights, const float* importance, const float* scales,
    const unsigned char* grid, void* indices, unsigned char* signs, float* nums, float* dens,
    int rows, int blocks, const float* previous) {
    const int lane = threadIdx.x & 31;
    const long long group = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (group >= (long long)rows * blocks * 32) return;
    const int offset = (group % (blocks * 32)) * 8;
    const long long sf = group / (32/Subgroups);
    const float scale = scales[sf];
    // previous is valid only for successive iterations on immutable W, h
    // and codebook, reusing the same output buffers. The entire warp agrees.
    if (previous && __float_as_uint(previous[sf]) == __float_as_uint(scale)) return;

    const int Parts = 8/Width;
    int mask = 0;
    float iw[8], iw_abs[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float w = weights[group*8+j];
        mask |= (int)(w < 0.f) << j;
        iw[j] = importance[offset+j];
        iw_abs[j] = iw[j] * fabsf(w);
    }
    const int odd = __popc(mask) & 1;
    ParityWinner84 winner[Parts][2];
    #pragma unroll
    for (int part = 0; part < Parts; ++part) {
        winner[part][0].reset();
        winner[part][1].reset();
        #pragma unroll 2
        for (int c = lane; c < Entries; c += 32) {
            unsigned long long word;
            if (Width == 8) word = reinterpret_cast<const unsigned long long*>(grid)[c];
            else word = reinterpret_cast<const unsigned int*>(grid)[c];
            float num = 0.f, den = 0.f, cheapest = 3.4028234e38f;
            int flip = 0;
            #pragma unroll
            for (int k = 0; k < Width; ++k) {
                int j = part * Width + k;
                float mag = (float)((word >> (8*k)) & 255u);
                float term = iw_abs[j] * mag;
                num += term;
                den += iw[j] * mag * mag;
                if (term < cheapest) { cheapest = term; flip = 1 << j; }
            }
            if (Parts == 1) {
                // For a single 8D word the input sign parity fixes the choice.
                winner[0][0].visit(scale, num - (odd ? 2.f*cheapest : 0.f),
                                   den, c, odd ? flip : 0);
            } else {
                winner[part][0].visit(scale, num, den, c, 0);
                winner[part][1].visit(scale, num-2.f*cheapest, den, c, flip);
            }
        }
        winner[part][0].finish();
        if (Parts == 2) winner[part][1].finish();
    }
    if (lane != 0) return;
    int choice = 0;
    if (Parts == 2) {
        choice = winner[0][1].cost + winner[1][1^odd].cost <
                 winner[0][0].cost + winner[1][odd].cost;
    }
    #pragma unroll
    for (int part = 0; part < Parts; ++part) {
        int p = (part == 0) ? choice : (choice ^ odd);
        const ParityWinner84 &r = winner[part][p];
        long long i = group * Parts + part;
        if (Entries > 256) ((short*)indices)[i] = (short)r.code;
        else ((unsigned char*)indices)[i] = (unsigned char)r.code;
        nums[i] = r.num;
        dens[i] = r.den;
        mask ^= r.flip;
    }
    signs[group] = mask & 127;
}

extern "C" __global__ void search_even_parity84(
    const float* weights, const float* importance, const float* scales,
    const unsigned char* grid, void* indices, unsigned char* signs, float* nums, float* dens,
    int rows, int blocks, int subgroups, int entries, int width, const float* previous) {
    #define RUN84(W,E,S) parity_group84<W,E,S>(weights,importance,scales,grid,indices,signs,nums,dens,rows,blocks,previous)
    if (width == 4) RUN84(4,256,8);
    else if (entries == 512) RUN84(8,512,16);
    else RUN84(8,256,8);
    #undef RUN84
}

extern "C" __global__ void imatrix_search_iq1s(
    const float* __restrict__ W_all,              // (d_out, d_in)
    const float* __restrict__ H_diag,             // (d_in,)
    const float* __restrict__ dl_all,             // (d_out, n_sb, 8)
    const unsigned long long* __restrict__ d_grid,// (2048,) packed int8x8
    short* __restrict__ qidx_p_out,               // (d_out, n_sb, 32)
    short* __restrict__ qidx_m_out,               // (d_out, n_sb, 32)
    float* __restrict__ num_p_out,                // (d_out, n_sb, 32)
    float* __restrict__ den_p_out,                // (d_out, n_sb, 32)
    float* __restrict__ num_m_out,                // (d_out, n_sb, 32)
    float* __restrict__ den_m_out,                // (d_out, n_sb, 32)
    int d_out, int n_sb
) {
    __shared__ signed char s_grid_soa[8][2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        unsigned long long v = d_grid[i];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid_soa[b][i] = (signed char)((v >> (8 * b)) & 0xFFULL);
        }
    }
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 32;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 32 + g_in_sb) * 8;

    const float dl = fmaxf(dl_all[sb_flat * 8 + (g_in_sb >> 2)], 1e-8f);
    const float dl2 = dl * dl;
    const float4 w0 = reinterpret_cast<const float4*>(W_all + gid * 8)[0];
    const float4 w1 = reinterpret_cast<const float4*>(W_all + gid * 8)[1];
    const float4 i0 = reinterpret_cast<const float4*>(H_diag + col_off)[0];
    const float4 i1 = reinterpret_cast<const float4*>(H_diag + col_off)[1];

    float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float is[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
    // For g in {-1,0,+1}, (dl*(g + delta) - w)^2 - (dl*delta - w)^2 = g^2*(I*dl^2) + g*(2*I*dl*(dl*delta - w))
    // When g == +1: cost_pos = I*dl^2 + 2*I*dl*(dl*delta - w)
    // When g == -1: cost_neg = I*dl^2 - 2*I*dl*(dl*delta - w)
    float pp[8], pn[8], mp[8], mn[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float b = is[j] * dl2;
        float ap = 2.0f * is[j] * dl * (0.125f * dl - ws[j]);
        float am = 2.0f * is[j] * dl * (-0.125f * dl - ws[j]);
        pp[j] = b + ap; pn[j] = b - ap;
        mp[j] = b + am; mn[j] = b - am;
    }

    float best_sp = 1e38f, best_sm = 1e38f;
    int best_cp = 0, best_cm = 0;

    for (int c = 0; c < 2048; ++c) {
        float sp = 0.0f, sm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gv = (int)s_grid_soa[j][c];
            if (gv > 0)      { sp += pp[j]; sm += mp[j]; }
            else if (gv < 0) { sp += pn[j]; sm += mn[j]; }
        }
        if (sp < best_sp) { best_sp = sp; best_cp = c; }
        if (sm < best_sm) { best_sm = sm; best_cm = c; }
    }

    qidx_p_out[gid] = (short)best_cp;
    qidx_m_out[gid] = (short)best_cm;
    float np = 0.0f, dp = 0.0f, nm = 0.0f, dm = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float yp = (float)s_grid_soa[j][best_cp] + 0.125f;
        float ym = (float)s_grid_soa[j][best_cm] - 0.125f;
        float iw = is[j] * ws[j];
        np = fmaf(iw, yp, np); dp = fmaf(is[j] * yp, yp, dp);
        nm = fmaf(iw, ym, nm); dm = fmaf(is[j] * ym, ym, dm);
    }
    num_p_out[gid] = np; den_p_out[gid] = dp;
    num_m_out[gid] = nm; den_m_out[gid] = dm;
}

// Blackwell Warp-Cooperative 4+4 Meet-in-the-Middle LUT IQ1_S Search (float2 LDS.64, 1-cycle uint4 LUT load, exact FP32!)
extern "C" __global__ void imatrix_search_iq1s_lut(
    const float* __restrict__ W_all,              // (d_out, d_in)
    const float* __restrict__ H_diag,             // (d_in,)
    const float* __restrict__ dl_all,             // (d_out, n_sb, 8)
    const unsigned long long* __restrict__ d_grid,// (2048,) packed int8x8
    const unsigned short* __restrict__ d_pairs,   // (2048,) precomputed lo|(hi<<8)
    short* __restrict__ qidx_p_out,               // (d_out, n_sb, 32)
    short* __restrict__ qidx_m_out,               // (d_out, n_sb, 32)
    float* __restrict__ num_p_out,                // (d_out, n_sb, 32)
    float* __restrict__ den_p_out,                // (d_out, n_sb, 32)
    float* __restrict__ num_m_out,                // (d_out, n_sb, 32)
    float* __restrict__ den_m_out,                // (d_out, n_sb, 32)
    int d_out, int n_sb
) {
    __shared__ __align__(16) unsigned short s_pairs[2048];
    __shared__ float2 s_c[8][8][3];
    __shared__ float2 s_lut_lo[8][81];
    __shared__ float2 s_lut_hi[8][81];

    // 256 threads * 16 bytes (uint4) = 4096 bytes = all 2048 pairs in ONE LDG.E.128!
    reinterpret_cast<uint4*>(s_pairs)[threadIdx.x] = reinterpret_cast<const uint4*>(d_pairs)[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long total_groups = (long long)d_out * n_sb * 32;
    const long long gid0 = (long long)blockIdx.x * 32 + warp;

    for (long long gid = gid0; gid < total_groups && gid < (long long)(blockIdx.x + 1) * 32; gid += 8) {
        const int g_in_sb = (int)(gid & 31);
        const long long sb_flat = gid >> 5;
        const int sb_in_row = (int)(sb_flat % n_sb);
        const int col_off = (sb_in_row * 32 + g_in_sb) * 8;

        const float dl = fmaxf(dl_all[sb_flat * 8 + (g_in_sb >> 2)], 1e-8f);
        const float dl2 = dl * dl;

        float wj = 0.0f, ij = 0.0f;
        if (lane < 8) {
            wj = W_all[gid * 8 + lane];
            ij = H_diag[col_off + lane];
            float b = ij * dl2;
            float ap = 2.0f * ij * dl * (0.125f * dl - wj);
            float am = 2.0f * ij * dl * (-0.125f * dl - wj);
            s_c[warp][lane][0] = make_float2(b - ap, b - am);
            s_c[warp][lane][1] = make_float2(0.0f, 0.0f);
            s_c[warp][lane][2] = make_float2(b + ap, b + am);
        }
        __syncwarp();

        for (int k = lane; k < 81; k += 32) {
            int d0 = k % 3; int t = k / 3;
            int d1 = t % 3; t /= 3;
            int d2 = t % 3; int d3 = t / 3;
            float2 a0 = s_c[warp][0][d0], a1 = s_c[warp][1][d1], a2 = s_c[warp][2][d2], a3 = s_c[warp][3][d3];
            float2 b0 = s_c[warp][4][d0], b1 = s_c[warp][5][d1], b2 = s_c[warp][6][d2], b3 = s_c[warp][7][d3];
            s_lut_lo[warp][k] = make_float2((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y));
            s_lut_hi[warp][k] = make_float2((b0.x + b1.x) + (b2.x + b3.x), (b0.y + b1.y) + (b2.y + b3.y));
        }
        __syncwarp();

        const float2* lut_lo = s_lut_lo[warp];
        const float2* lut_hi = s_lut_hi[warp];

        float best_sp = 1e38f, best_sm = 1e38f;
        int best_cp = 0, best_cm = 0;
        #pragma unroll 4
        for (int c = lane; c < 2048; c += 32) {
            unsigned short pr = s_pairs[c];
            float2 vl = lut_lo[pr & 0xFFu];
            float2 vh = lut_hi[pr >> 8];
            float sp = vl.x + vh.x;
            float sm = vl.y + vh.y;
            if (sp < best_sp) { best_sp = sp; best_cp = c; }
            if (sm < best_sm) { best_sm = sm; best_cm = c; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ovp = __shfl_xor_sync(0xffffffff, best_sp, off);
            int   oip = __shfl_xor_sync(0xffffffff, best_cp, off);
            if (ovp < best_sp || (ovp == best_sp && oip < best_cp)) { best_sp = ovp; best_cp = oip; }
            float ovm = __shfl_xor_sync(0xffffffff, best_sm, off);
            int   oim = __shfl_xor_sync(0xffffffff, best_cm, off);
            if (ovm < best_sm || (ovm == best_sm && oim < best_cm)) { best_sm = ovm; best_cm = oim; }
        }

        float np = 0.0f, dp = 0.0f, nm = 0.0f, dm = 0.0f;
        if (lane < 8) {
            unsigned long long gp = d_grid[best_cp];
            unsigned long long gm = d_grid[best_cm];
            float yp = (float)(signed char)((gp >> (8 * lane)) & 0xFFULL) + 0.125f;
            float ym = (float)(signed char)((gm >> (8 * lane)) & 0xFFULL) - 0.125f;
            float iw = ij * wj;
            np = iw * yp; dp = ij * yp * yp;
            nm = iw * ym; dm = ij * ym * ym;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            np += __shfl_xor_sync(0xffffffff, np, off);
            dp += __shfl_xor_sync(0xffffffff, dp, off);
            nm += __shfl_xor_sync(0xffffffff, nm, off);
            dm += __shfl_xor_sync(0xffffffff, dm, off);
        }
        if (lane == 0) {
            qidx_p_out[gid] = (short)best_cp;
            qidx_m_out[gid] = (short)best_cm;
            num_p_out[gid] = np; den_p_out[gid] = dp;
            num_m_out[gid] = nm; den_m_out[gid] = dm;
        }
    }
}

// A1. Register-Resident Fused Q2_K Lloyd-Max imatrix Kernel (1 thread = 16 weights, all iters in registers!)
extern "C" __global__ void imatrix_q2k_subblocks(
    const float* __restrict__ W_all,      // (d_out, d_in)
    const float* __restrict__ H_diag,     // (d_in,)
    float* __restrict__ Q_out,            // (d_out, d_in)
    float* __restrict__ s_out,            // (d_out, n_sb, 16)
    float* __restrict__ mu_out,           // (d_out, n_sb, 16)
    float* __restrict__ stats_out,        // (5, d_out, n_sb, 16): a, b, c, r1, r2
    int d_out, int n_sb, int iters
) {
    const long long total_sub = (long long)d_out * n_sb * 16;
    const long long sid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= total_sub) return;

    const int sub_in_row = (int)(sid % (n_sb * 16));
    const int col_off = sub_in_row * 16;
    const float* wp = W_all + sid * 16;
    const float* ip = H_diag + col_off;

    float w[16], iv[16], q[16];
    float w_min = 1e30f, w_max = -1e30f;
    float c_mat = 0.0f, r2_base = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float4 wv = reinterpret_cast<const float4*>(wp)[k];
        float4 iv4 = reinterpret_cast<const float4*>(ip)[k];
        w[4*k+0] = wv.x; w[4*k+1] = wv.y; w[4*k+2] = wv.z; w[4*k+3] = wv.w;
        iv[4*k+0] = fmaxf(iv4.x, 1e-12f); iv[4*k+1] = fmaxf(iv4.y, 1e-12f);
        iv[4*k+2] = fmaxf(iv4.z, 1e-12f); iv[4*k+3] = fmaxf(iv4.w, 1e-12f);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        w_min = fminf(w_min, w[j]);
        w_max = fmaxf(w_max, w[j]);
        c_mat += iv[j];
        r2_base -= iv[j] * w[j];
    }
    float mu = fmaxf(-w_min, 0.0f);
    float s  = fmaxf((w_max + mu) * (1.0f / 3.0f), 1e-8f);
    float a_mat = 0.0f, b_mat = 0.0f, r1 = 0.0f;

    for (int it = 0; it < iters; ++it) {
        float inv_s = 1.0f / fmaxf(s, 1e-12f);
        a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float qj = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
            q[j] = qj;
            float iq = iv[j] * qj;
            a_mat = fmaf(iq, qj, a_mat);
            b_mat -= iq;
            r1 = fmaf(iq, w[j], r1);
        }
        float det = a_mat * c_mat - b_mat * b_mat;
        float thresh = fmaxf(1e-24f, 1e-10f * a_mat * c_mat);
        if (det > thresh) {
            float inv_d = 1.0f / det;
            float sn = (c_mat * r1 - b_mat * r2_base) * inv_d;
            float mn = (-b_mat * r1 + a_mat * r2_base) * inv_d;
            if (mn < 0.0f) {
                mu = 0.0f;
                s = fmaxf(r1 / fmaxf(a_mat, 1e-20f), 1e-8f);
            } else {
                mu = mn;
                s = fmaxf(sn, 1e-8f);
            }
        }
    }
    // Final q refresh at converged (s, mu)
    float inv_s = 1.0f / fmaxf(s, 1e-12f);
    a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float qj = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
        q[j] = qj;
        float iq = iv[j] * qj;
        a_mat = fmaf(iq, qj, a_mat);
        b_mat -= iq;
        r1 = fmaf(iq, w[j], r1);
    }
    float* qp = Q_out + sid * 16;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        reinterpret_cast<float4*>(qp)[k] = make_float4(q[4*k+0], q[4*k+1], q[4*k+2], q[4*k+3]);
    }
    s_out[sid]  = s;
    mu_out[sid] = mu;
    stats_out[0 * total_sub + sid] = a_mat;
    stats_out[1 * total_sub + sid] = b_mat;
    stats_out[2 * total_sub + sid] = c_mat;
    stats_out[3 * total_sub + sid] = r1;
    stats_out[4 * total_sub + sid] = r2_base;
}

// A2. Register-Resident Fused Q4_K Lloyd-Max imatrix Kernel (1 thread = 32 weights, all iters in registers!)
extern "C" __global__ void imatrix_q4k_subblocks(
    const float* __restrict__ W_all,      // (d_out, d_in)
    const float* __restrict__ H_diag,     // (d_in,)
    unsigned char* __restrict__ Q_out,    // (d_out, n_sb, 256)
    float* __restrict__ s_out,            // (d_out, n_sb, 8)
    float* __restrict__ mu_out,           // (d_out, n_sb, 8)
    float* __restrict__ stats_out,        // (6, d_out, n_sb, 8): a, b, c, r1, r2, w2
    int d_out, int n_sb, int iters
) {
    const long long total_sub = (long long)d_out * n_sb * 8;
    const long long sid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= total_sub) return;

    const int sub_in_row = (int)(sid % (n_sb * 8));
    const int col_off = sub_in_row * 32;
    const float* wp = W_all + sid * 32;
    const float* ip = H_diag + col_off;

    float w[32], iv[32];
    unsigned char q[32];
    float w_min = 1e30f, w_max = -1e30f;
    float c_mat = 0.0f, r2_base = 0.0f, w2_sub = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 wv = reinterpret_cast<const float4*>(wp)[k];
        float4 iv4 = reinterpret_cast<const float4*>(ip)[k];
        w[4*k+0] = wv.x; w[4*k+1] = wv.y; w[4*k+2] = wv.z; w[4*k+3] = wv.w;
        iv[4*k+0] = fmaxf(iv4.x, 1e-12f); iv[4*k+1] = fmaxf(iv4.y, 1e-12f);
        iv[4*k+2] = fmaxf(iv4.z, 1e-12f); iv[4*k+3] = fmaxf(iv4.w, 1e-12f);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        w_min = fminf(w_min, w[j]);
        w_max = fmaxf(w_max, w[j]);
        c_mat += iv[j];
        r2_base -= iv[j] * w[j];
        w2_sub = fmaf(iv[j] * w[j], w[j], w2_sub);
    }
    float mu = fmaxf(-w_min, 0.0f);
    float s  = fmaxf((w_max + mu) * (1.0f / 15.0f), 1e-8f);
    float a_mat = 0.0f, b_mat = 0.0f, r1 = 0.0f;

    for (int it = 0; it < iters; ++it) {
        float inv_s = 1.0f / fmaxf(s, 1e-12f);
        a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float qj = fminf(15.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
            float iq = iv[j] * qj;
            a_mat = fmaf(iq, qj, a_mat);
            b_mat -= iq;
            r1 = fmaf(iq, w[j], r1);
        }
        float det = a_mat * c_mat - b_mat * b_mat;
        float thresh = fmaxf(1e-24f, 1e-10f * a_mat * c_mat);
        if (det > thresh) {
            float inv_d = 1.0f / det;
            float sn = (c_mat * r1 - b_mat * r2_base) * inv_d;
            float mn = (-b_mat * r1 + a_mat * r2_base) * inv_d;
            if (mn < 0.0f) {
                mu = 0.0f;
                s = fmaxf(r1 / fmaxf(a_mat, 1e-20f), 1e-8f);
            } else {
                mu = mn;
                s = fmaxf(sn, 1e-8f);
            }
        }
    }
    float inv_s = 1.0f / fmaxf(s, 1e-12f);
    a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float qj = fminf(15.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
        q[j] = (unsigned char)((int)qj);
        float iq = iv[j] * qj;
        a_mat = fmaf(iq, qj, a_mat);
        b_mat -= iq;
        r1 = fmaf(iq, w[j], r1);
    }
    unsigned char* qp = Q_out + sid * 32;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        reinterpret_cast<uchar4*>(qp)[k] = make_uchar4(q[4*k+0], q[4*k+1], q[4*k+2], q[4*k+3]);
    }
    s_out[sid]  = s;
    mu_out[sid] = mu;
    stats_out[0 * total_sub + sid] = a_mat;
    stats_out[1 * total_sub + sid] = b_mat;
    stats_out[2 * total_sub + sid] = c_mat;
    stats_out[3 * total_sub + sid] = r1;
    stats_out[4 * total_sub + sid] = r2_base;
    stats_out[5 * total_sub + sid] = w2_sub;
}

// A2b. Register-Resident Final Re-Snap & Exact Weighted Squared Error at Quantized (d*sc, dm*m)
extern "C" __global__ void imatrix_resnap_q2k(
    const float* __restrict__ W_all,      // (d_out, d_in)
    const float* __restrict__ H_diag,     // (d_in,)
    const float* __restrict__ sf_all,     // (d_out, n_sb, 16) = d * sc
    const float* __restrict__ mf_all,     // (d_out, n_sb, 16) = dm * m
    float* __restrict__ Q_out,            // (d_out, d_in) or NULL if stats_only
    float* __restrict__ err_out,          // (d_out, n_sb, 16) or NULL
    int d_out, int n_sb, int write_q
) {
    const long long total_sub = (long long)d_out * n_sb * 16;
    const long long sid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= total_sub) return;
    const int sub_in_row = (int)(sid % (n_sb * 16));
    const float* wp = W_all + sid * 16;
    const float* ip = H_diag + sub_in_row * 16;
    const float sf = sf_all[sid];
    const float mf = mf_all[sid];
    const float inv_sf = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
    float err = 0.0f;
    float q[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float4 wv = reinterpret_cast<const float4*>(wp)[k];
        float4 iv = reinterpret_cast<const float4*>(ip)[k];
        float ws[4] = {wv.x, wv.y, wv.z, wv.w};
        float is[4] = {fmaxf(iv.x, 1e-12f), fmaxf(iv.y, 1e-12f), fmaxf(iv.z, 1e-12f), fmaxf(iv.w, 1e-12f)};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qj = (sf > 1e-12f) ? fminf(3.0f, fmaxf(0.0f, rintf((ws[j] + mf) * inv_sf))) : 0.0f;
            q[4*k+j] = qj;
            float diff = (sf * qj - mf) - ws[j];
            err = fmaf(is[j] * diff, diff, err);
        }
    }
    if (write_q) {
        float* qp = Q_out + sid * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            reinterpret_cast<float4*>(qp)[k] = make_float4(q[4*k+0], q[4*k+1], q[4*k+2], q[4*k+3]);
        }
    } else {
        err_out[sid] = err;
    }
}

extern "C" __global__ void imatrix_resnap_q4k(
    const float* __restrict__ W_all,      // (d_out, d_in)
    const float* __restrict__ H_diag,     // (d_in,)
    const float* __restrict__ sf_all,     // (d_out, n_sb, 8) = d * sc
    const float* __restrict__ mf_all,     // (d_out, n_sb, 8) = dm * m
    unsigned char* __restrict__ Q_out,    // (d_out, n_sb, 256) or NULL
    float* __restrict__ err_out,          // (d_out, n_sb, 8) or NULL
    int d_out, int n_sb, int write_q
) {
    const long long total_sub = (long long)d_out * n_sb * 8;
    const long long sid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= total_sub) return;
    const int sub_in_row = (int)(sid % (n_sb * 8));
    const float* wp = W_all + sid * 32;
    const float* ip = H_diag + sub_in_row * 32;
    const float sf = sf_all[sid];
    const float mf = mf_all[sid];
    const float inv_sf = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
    float err = 0.0f;
    unsigned char q[32];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 wv = reinterpret_cast<const float4*>(wp)[k];
        float4 iv = reinterpret_cast<const float4*>(ip)[k];
        float ws[4] = {wv.x, wv.y, wv.z, wv.w};
        float is[4] = {fmaxf(iv.x, 1e-12f), fmaxf(iv.y, 1e-12f), fmaxf(iv.z, 1e-12f), fmaxf(iv.w, 1e-12f)};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qj = (sf > 1e-12f) ? fminf(15.0f, fmaxf(0.0f, rintf((ws[j] + mf) * inv_sf))) : 0.0f;
            q[4*k+j] = (unsigned char)((int)qj);
            float diff = (sf * qj - mf) - ws[j];
            err = fmaf(is[j] * diff, diff, err);
        }
    }
    if (write_q) {
        // When sf <= 1e-12f (sc == 0), preserve fn_im_q4k's non-zero direction in Q_out
        // so q4k_superblock_cd_v3 can escape sc == 0 (w = 0*q - mf is invariant to q).
        if (sf > 1e-12f) {
            unsigned char* qp = Q_out + sid * 32;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                reinterpret_cast<uchar4*>(qp)[k] = make_uchar4(q[4*k+0], q[4*k+1], q[4*k+2], q[4*k+3]);
            }
        }
    } else {
        err_out[sid] = err;
    }
}

extern "C" __global__ void imatrix_search_8d_u8(
    const float* __restrict__ W_pos,
    const float* __restrict__ H_diag,
    const float* __restrict__ db_all,
    const unsigned long long* __restrict__ d_grid,
    unsigned char* __restrict__ qidx_out,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int d_out, int n_sb, int n_sub, int sub_shift, int N_grid
) {
    __shared__ unsigned long long s_grid[256];
    for (int i = threadIdx.x; i < N_grid; i += blockDim.x) s_grid[i] = d_grid[i];
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 32;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 32 + g_in_sb) * 8;

    const float db = db_all[sb_flat * n_sub + (g_in_sb >> sub_shift)];
    const float db2 = db * db;
    const float m2db = -2.0f * db;

    const float4 w0 = reinterpret_cast<const float4*>(W_pos + gid * 8)[0];
    const float4 w1 = reinterpret_cast<const float4*>(W_pos + gid * 8)[1];
    const float4 i0 = reinterpret_cast<const float4*>(H_diag + col_off)[0];
    const float4 i1 = reinterpret_cast<const float4*>(H_diag + col_off)[1];

    float iw0 = i0.x * w0.x, iw1 = i0.y * w0.y, iw2 = i0.z * w0.z, iw3 = i0.w * w0.w;
    float iw4 = i1.x * w1.x, iw5 = i1.y * w1.y, iw6 = i1.z * w1.z, iw7 = i1.w * w1.w;

    float a0 = iw0 * m2db, b0 = i0.x * db2;
    float a1 = iw1 * m2db, b1 = i0.y * db2;
    float a2 = iw2 * m2db, b2 = i0.z * db2;
    float a3 = iw3 * m2db, b3 = i0.w * db2;
    float a4 = iw4 * m2db, b4 = i1.x * db2;
    float a5 = iw5 * m2db, b5 = i1.y * db2;
    float a6 = iw6 * m2db, b6 = i1.z * db2;
    float a7 = iw7 * m2db, b7 = i1.w * db2;

    float best_sc = 1e38f;
    int best_c = 0;

    for (int c = 0; c < N_grid; ++c) {
        unsigned long long cw = s_grid[c];
        unsigned int lo = (unsigned int)cw;
        unsigned int hi = (unsigned int)(cw >> 32);
        float sc = 0.0f;
        unsigned int v;
        if ((v = (lo & 0xFFu)) != 0u)        { float f = (float)v; sc = fmaf(f, fmaf(b0, f, a0), sc); }
        if ((v = ((lo >> 8) & 0xFFu)) != 0u) { float f = (float)v; sc = fmaf(f, fmaf(b1, f, a1), sc); }
        if ((v = ((lo >> 16) & 0xFFu)) != 0u){ float f = (float)v; sc = fmaf(f, fmaf(b2, f, a2), sc); }
        if ((v = (lo >> 24)) != 0u)          { float f = (float)v; sc = fmaf(f, fmaf(b3, f, a3), sc); }
        if ((v = (hi & 0xFFu)) != 0u)        { float f = (float)v; sc = fmaf(f, fmaf(b4, f, a4), sc); }
        if ((v = ((hi >> 8) & 0xFFu)) != 0u) { float f = (float)v; sc = fmaf(f, fmaf(b5, f, a5), sc); }
        if ((v = ((hi >> 16) & 0xFFu)) != 0u){ float f = (float)v; sc = fmaf(f, fmaf(b6, f, a6), sc); }
        if ((v = (hi >> 24)) != 0u)          { float f = (float)v; sc = fmaf(f, fmaf(b7, f, a7), sc); }
        if (sc < best_sc) { best_sc = sc; best_c = c; }
    }
    qidx_out[gid] = (unsigned char)best_c;
    unsigned long long bcw = s_grid[best_c];
    unsigned int blo = (unsigned int)bcw, bhi = (unsigned int)(bcw >> 32);
    float f0 = (float)(blo & 0xFFu), f1 = (float)((blo >> 8) & 0xFFu), f2 = (float)((blo >> 16) & 0xFFu), f3 = (float)(blo >> 24);
    float f4 = (float)(bhi & 0xFFu), f5 = (float)((bhi >> 8) & 0xFFu), f6 = (float)((bhi >> 16) & 0xFFu), f7 = (float)(bhi >> 24);
    num_out[gid] = iw0*f0 + iw1*f1 + iw2*f2 + iw3*f3 + iw4*f4 + iw5*f5 + iw6*f6 + iw7*f7;
    den_out[gid] = i0.x*f0*f0 + i0.y*f1*f1 + i0.z*f2*f2 + i0.w*f3*f3 + i1.x*f4*f4 + i1.y*f5*f5 + i1.z*f6*f6 + i1.w*f7*f7;
}

extern "C" __global__ void imatrix_search_8d_i16(
    const float* __restrict__ W_pos,
    const float* __restrict__ H_diag,
    const float* __restrict__ db_all,
    const unsigned long long* __restrict__ d_grid,
    short* __restrict__ qidx_out,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int d_out, int n_sb, int n_sub, int sub_shift, int N_grid
) {
    __shared__ unsigned long long s_grid[1024];
    for (int i = threadIdx.x; i < N_grid; i += blockDim.x) s_grid[i] = d_grid[i];
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 32;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 32 + g_in_sb) * 8;

    const float db = db_all[sb_flat * n_sub + (g_in_sb >> sub_shift)];
    const float db2 = db * db;
    const float m2db = -2.0f * db;

    const float4 w0 = reinterpret_cast<const float4*>(W_pos + gid * 8)[0];
    const float4 w1 = reinterpret_cast<const float4*>(W_pos + gid * 8)[1];
    const float4 i0 = reinterpret_cast<const float4*>(H_diag + col_off)[0];
    const float4 i1 = reinterpret_cast<const float4*>(H_diag + col_off)[1];

    float iw0 = i0.x * w0.x, iw1 = i0.y * w0.y, iw2 = i0.z * w0.z, iw3 = i0.w * w0.w;
    float iw4 = i1.x * w1.x, iw5 = i1.y * w1.y, iw6 = i1.z * w1.z, iw7 = i1.w * w1.w;

    float a0 = iw0 * m2db, b0 = i0.x * db2;
    float a1 = iw1 * m2db, b1 = i0.y * db2;
    float a2 = iw2 * m2db, b2 = i0.z * db2;
    float a3 = iw3 * m2db, b3 = i0.w * db2;
    float a4 = iw4 * m2db, b4 = i1.x * db2;
    float a5 = iw5 * m2db, b5 = i1.y * db2;
    float a6 = iw6 * m2db, b6 = i1.z * db2;
    float a7 = iw7 * m2db, b7 = i1.w * db2;

    float best_sc = 1e38f;
    int best_c = 0;

    for (int c = 0; c < N_grid; ++c) {
        unsigned long long cw = s_grid[c];
        unsigned int lo = (unsigned int)cw;
        unsigned int hi = (unsigned int)(cw >> 32);
        float sc = 0.0f;
        unsigned int v;
        if ((v = (lo & 0xFFu)) != 0u)        { float f = (float)v; sc = fmaf(f, fmaf(b0, f, a0), sc); }
        if ((v = ((lo >> 8) & 0xFFu)) != 0u) { float f = (float)v; sc = fmaf(f, fmaf(b1, f, a1), sc); }
        if ((v = ((lo >> 16) & 0xFFu)) != 0u){ float f = (float)v; sc = fmaf(f, fmaf(b2, f, a2), sc); }
        if ((v = (lo >> 24)) != 0u)          { float f = (float)v; sc = fmaf(f, fmaf(b3, f, a3), sc); }
        if ((v = (hi & 0xFFu)) != 0u)        { float f = (float)v; sc = fmaf(f, fmaf(b4, f, a4), sc); }
        if ((v = ((hi >> 8) & 0xFFu)) != 0u) { float f = (float)v; sc = fmaf(f, fmaf(b5, f, a5), sc); }
        if ((v = ((hi >> 16) & 0xFFu)) != 0u){ float f = (float)v; sc = fmaf(f, fmaf(b6, f, a6), sc); }
        if ((v = (hi >> 24)) != 0u)          { float f = (float)v; sc = fmaf(f, fmaf(b7, f, a7), sc); }
        if (sc < best_sc) { best_sc = sc; best_c = c; }
    }
    qidx_out[gid] = (short)best_c;
    unsigned long long bcw = s_grid[best_c];
    unsigned int blo = (unsigned int)bcw, bhi = (unsigned int)(bcw >> 32);
    float f0 = (float)(blo & 0xFFu), f1 = (float)((blo >> 8) & 0xFFu), f2 = (float)((blo >> 16) & 0xFFu), f3 = (float)(blo >> 24);
    float f4 = (float)(bhi & 0xFFu), f5 = (float)((bhi >> 8) & 0xFFu), f6 = (float)((bhi >> 16) & 0xFFu), f7 = (float)(bhi >> 24);
    num_out[gid] = iw0*f0 + iw1*f1 + iw2*f2 + iw3*f3 + iw4*f4 + iw5*f5 + iw6*f6 + iw7*f7;
    den_out[gid] = i0.x*f0*f0 + i0.y*f1*f1 + i0.z*f2*f2 + i0.w*f3*f3 + i1.x*f4*f4 + i1.y*f5*f5 + i1.z*f6*f6 + i1.w*f7*f7;
}

extern "C" __global__ void imatrix_search_4d_u8(
    const float* __restrict__ W_pos,
    const float* __restrict__ H_diag,
    const float* __restrict__ db_all,
    const unsigned int* __restrict__ d_grid,
    unsigned char* __restrict__ qidx_out,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int d_out, int n_sb, int N_grid
) {
    __shared__ unsigned int s_grid[256];
    for (int i = threadIdx.x; i < N_grid; i += blockDim.x) s_grid[i] = d_grid[i];
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 64;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 63);
    const long long sb_flat = gid >> 6;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 64 + g_in_sb) * 4;

    const float db = db_all[sb_flat * 8 + (g_in_sb >> 3)];
    const float db2 = db * db;
    const float m2db = -2.0f * db;

    const float4 w = reinterpret_cast<const float4*>(W_pos + gid * 4)[0];
    const float4 iv = reinterpret_cast<const float4*>(H_diag + col_off)[0];

    float iw0 = iv.x * w.x, iw1 = iv.y * w.y, iw2 = iv.z * w.z, iw3 = iv.w * w.w;
    float a0 = iw0 * m2db, b0 = iv.x * db2;
    float a1 = iw1 * m2db, b1 = iv.y * db2;
    float a2 = iw2 * m2db, b2 = iv.z * db2;
    float a3 = iw3 * m2db, b3 = iv.w * db2;

    float best_sc = 1e38f;
    int best_c = 0;

    #pragma unroll 4
    for (int c = 0; c < N_grid; ++c) {
        unsigned int cw = s_grid[c];
        float f0 = (float)(cw & 0xFFu);
        float f1 = (float)((cw >> 8) & 0xFFu);
        float f2 = (float)((cw >> 16) & 0xFFu);
        float f3 = (float)(cw >> 24);
        float sc = fmaf(f0, fmaf(b0, f0, a0),
                   fmaf(f1, fmaf(b1, f1, a1),
                   fmaf(f2, fmaf(b2, f2, a2),
                        f3 * fmaf(b3, f3, a3))));
        if (sc < best_sc) { best_sc = sc; best_c = c; }
    }
    qidx_out[gid] = (unsigned char)best_c;
    unsigned int bcw = s_grid[best_c];
    float f0 = (float)(bcw & 0xFFu), f1 = (float)((bcw >> 8) & 0xFFu), f2 = (float)((bcw >> 16) & 0xFFu), f3 = (float)(bcw >> 24);
    num_out[gid] = iw0*f0 + iw1*f1 + iw2*f2 + iw3*f3;
    den_out[gid] = iv.x*f0*f0 + iv.y*f1*f1 + iv.z*f2*f2 + iv.w*f3*f3;
}


// F(c) = c'Qc + a'c. The six off-diagonal entries store 2*Qij.
// For a provisional center x, omitted codewords are at least r from x.
// F(c)-F(x) >= r*(lambda*r-||grad F(x)||) whenever the RHS is positive.
// Gershgorin gives a conservative lambda. Bad conditioning, cancellation,
// ties at the bound or roundoff-scale gaps trigger exhaustive enumeration.
struct IQ3Metric {
    float4 a, d;
    float q01, q02, q03, q12, q13, q23;

    __device__ float score(float x, float y, float z, float w) const {
        return x*(a.x+d.x*x+q01*y+q02*z+q03*w)
             + y*(a.y+d.y*y+q12*z+q13*w)
             + z*(a.z+d.z*z+q23*w) + w*(a.w+d.w*w);
    }
    __device__ float packed(unsigned cw) const {
        return score(cw&255u, (cw>>8)&255u, (cw>>16)&255u, cw>>24);
    }
    __device__ float4 gradient(float4 t) const {
        return make_float4(
            a.x + 2*d.x*t.x + q01*t.y + q02*t.z + q03*t.w,
            a.y + 2*d.y*t.y + q01*t.x + q12*t.z + q13*t.w,
            a.z + 2*d.z*t.z + q02*t.x + q12*t.y + q23*t.w,
            a.w + 2*d.w*t.w + q03*t.x + q13*t.y + q23*t.z);
    }
    __device__ float lower_eigenvalue() const {
        return fminf(fminf(d.x-.5f*(fabsf(q01)+fabsf(q02)+fabsf(q03)),
                           d.y-.5f*(fabsf(q01)+fabsf(q12)+fabsf(q13))),
                     fminf(d.z-.5f*(fabsf(q02)+fabsf(q12)+fabsf(q23)),
                           d.w-.5f*(fabsf(q03)+fabsf(q13)+fabsf(q23))));
    }
    __device__ static int cell(float x) {
        return (int)fminf(7.f, fmaxf(0.f, floorf(x*.5f)));
    }
    __device__ int locate(float4& x, float& distance) const {
        x = make_float4(-.5f*a.x/d.x,-.5f*a.y/d.y,-.5f*a.z/d.z,-.5f*a.w/d.w);
        // One Jacobi correction for the signed, correlated CD subproblem.
        const float4 g = gradient(x);
        x.x -= .5f*g.x/d.x; x.y -= .5f*g.y/d.y;
        x.z -= .5f*g.z/d.z; x.w -= .5f*g.w/d.w;
        const int i=cell(x.x), j=cell(x.y), k=cell(x.z), l=cell(x.w);
        const float dx=x.x-(2*i+1), dy=x.y-(2*j+1), dz=x.z-(2*k+1), dw=x.w-(2*l+1);
        distance = sqrtf(dx*dx+dy*dy+dz*dz+dw*dw);
        return ((i*8+j)*8+k)*8+l;
    }
    __device__ bool certified(float4 x, float radius, float best) const {
        if (!(radius > 1.e-4f)) return false;
        const float lambda = lower_eigenvalue();
        if (!(lambda > 0.f)) return false;
        float4 g = gradient(x);
        float norm = sqrtf(g.x*g.x+g.y*g.y+g.z*g.z+g.w*g.w);
        float gap = radius*(lambda*radius-norm);
        // 15 is the largest IQ3_S magnitude. Bound round-off using the
        // absolute coefficient sum, even if the quadratic score is near zero.
        float size = 16.f*(fabsf(a.x)+fabsf(a.y)+fabsf(a.z)+fabsf(a.w)) +
            256.f*(d.x+d.y+d.z+d.w+fabsf(q01)+fabsf(q02)+fabsf(q03)+fabsf(q12)+fabsf(q13)+fabsf(q23));
        float lower = score(x.x,x.y,x.z,x.w)+gap;
        return gap > 0 && isfinite(lower) && lower-best > 0.0002f*size+1.e-19f;
    }
};

// A dominated word can never win a strictly positive diagonal metric in
// exact arithmetic. The smallest possible nonzero single-axis score gap is
// bounded below by 2*abs(a + 2*d*k) at the closest integer midpoint k.
// Reject near ties conservatively before pruning, including fast division
// rounding near a boundary. The correlated CD kernel uses its own certificate.
__device__ __forceinline__ int iq3_rank_bin(float a, float d, float &margin) {
    if (!(d > 0.f) || !isfinite(d) || !isfinite(a)) return -1;
    float x = (-0.5f*a)/d;
    if (!isfinite(x)) return -1;
    float k = fminf(14.f, fmaxf(2.f, nearbyintf(x)));
    margin = fminf(margin, 2.f*fabsf(fmaf(2.f*k, d, a)));
    return (int)fminf(13.f, fmaxf(0.f, floorf(x)-1.f));
}

extern "C" __global__ void imatrix_search_4d_i16(
    const float* __restrict__ W_pos,
    const float* __restrict__ H_diag,
    const float* __restrict__ db_all,
    const unsigned int* __restrict__ d_grid,
    short* __restrict__ qidx_out,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int d_out, int n_sb, int N_grid,
    const int* offsets, const unsigned short* words
) {
    __shared__ unsigned int s_grid[512];
    for (int i = threadIdx.x; i < N_grid; i += blockDim.x) s_grid[i] = d_grid[i];
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 64;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 63);
    const long long sb_flat = gid >> 6;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 64 + g_in_sb) * 4;

    const float db = db_all[sb_flat * 8 + (g_in_sb >> 3)];
    const float db2 = db * db;
    const float m2db = -2.0f * db;

    const float4 w = reinterpret_cast<const float4*>(W_pos + gid * 4)[0];
    const float4 iv = reinterpret_cast<const float4*>(H_diag + col_off)[0];

    float iw0 = iv.x * w.x, iw1 = iv.y * w.y, iw2 = iv.z * w.z, iw3 = iv.w * w.w;
    float a0 = iw0 * m2db, b0 = iv.x * db2;
    float a1 = iw1 * m2db, b1 = iv.y * db2;
    float a2 = iw2 * m2db, b2 = iv.z * db2;
    float a3 = iw3 * m2db, b3 = iv.w * db2;

    float best_sc = 1e38f;
    int best_c = 0;

    IQ3Metric metric = {make_float4(a0,a1,a2,a3), make_float4(b0,b1,b2,b3),0,0,0,0,0,0};
    bool done = false;
    if (offsets && words && db > 1.e-12f && N_grid == 512) {
        float margin = 3.4e38f;
        int i = iq3_rank_bin(a0, b0, margin);
        int j = iq3_rank_bin(a1, b1, margin);
        int k = iq3_rank_bin(a2, b2, margin);
        int l = iq3_rank_bin(a3, b3, margin);
        float size = 15.f*(fabsf(a0)+fabsf(a1)+fabsf(a2)+fabsf(a3)) +
                     225.f*(b0+b1+b2+b3);
        if ((i|j|k|l) >= 0 && isfinite(size) &&
            margin > 1.9073486328125e-6f*size + 1.e-30f) {
            int cell = ((i*14+j)*14+k)*14+l;
            int lo = offsets[cell], hi = offsets[cell+1];
            for (int t=lo; t<hi; ++t) {
                int c = words[t];
                float score = metric.packed(s_grid[c]);
                if (score < best_sc || (score == best_sc && c < best_c)) {
                    best_c = c;
                    best_sc = score;
                }
            }
            done = hi > lo && isfinite(best_sc) && best_sc < 1.e38f;
        }
    }
    if (!done) {
        #pragma unroll 4
        for (int c = 0; c < N_grid; ++c) {
            float score = metric.packed(s_grid[c]);
            if (score < best_sc || (score == best_sc && c < best_c)) { best_c=c; best_sc=score; }
        }
    }
    qidx_out[gid] = (short)best_c;
    unsigned int bcw = s_grid[best_c];
    float f0 = (float)(bcw & 0xFFu), f1 = (float)((bcw >> 8) & 0xFFu), f2 = (float)((bcw >> 16) & 0xFFu), f3 = (float)(bcw >> 24);
    num_out[gid] = iw0*f0 + iw1*f1 + iw2*f2 + iw3*f3;
    den_out[gid] = iv.x*f0*f0 + iv.y*f1*f1 + iv.z*f2*f2 + iv.w*f3*f3;
}

extern "C" __global__ void imatrix_search_iq4xs(
    const float* __restrict__ W_all,
    const float* __restrict__ H_diag,
    const float* __restrict__ dl_all,
    const float* __restrict__ d_kv4,
    unsigned char* __restrict__ qidx_out,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int d_out, int n_sb
) {
    __shared__ float s_kv[16];
    if (threadIdx.x < 16) s_kv[threadIdx.x] = d_kv4[threadIdx.x];
    __syncthreads();

    const long long total_groups = (long long)d_out * n_sb * 64;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const int g_in_sb = (int)(gid & 63);
    const long long sb_flat = gid >> 6;
    const int sb_in_row = (int)(sb_flat % n_sb);
    const int col_off = (sb_in_row * 64 + g_in_sb) * 4;

    const float dl = dl_all[sb_flat * 8 + (g_in_sb >> 3)];
    const float4 w = reinterpret_cast<const float4*>(W_all + gid * 4)[0];
    const float4 iv = reinterpret_cast<const float4*>(H_diag + col_off)[0];

    float ws[4] = {w.x, w.y, w.z, w.w};
    float is[4] = {iv.x, iv.y, iv.z, iv.w};
    unsigned char qs[4];
    float ng = 0.0f, dg = 0.0f;

    if (fabsf(dl) > 1e-12f) {
        const float inv_dl = 1.0f / dl;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float target = ws[j] * inv_dl;
            int best_c = 0;
            float best_e = fabsf(s_kv[0] - target);
            #pragma unroll
            for (int c = 1; c < 16; ++c) {
                float e = fabsf(s_kv[c] - target);
                if (e < best_e) { best_e = e; best_c = c; }
            }
            qs[j] = (unsigned char)best_c;
            float kv = s_kv[best_c];
            ng = fmaf(is[j] * ws[j], kv, ng);
            dg = fmaf(is[j] * kv, kv, dg);
        }
    } else {
        // Escape ls == 32 zero-scale trap: probe with local scale so dl_opt = ng/dg recovers
        // the true sub-block scale and CD-VP receives a meaningful code direction instead of -127.
        float max_w = fmaxf(fmaxf(fabsf(ws[0]), fabsf(ws[1])), fmaxf(fabsf(ws[2]), fabsf(ws[3])));
        if (max_w > 1e-12f) {
            const float inv_probe = 113.0f / max_w;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float target = ws[j] * inv_probe;
                int best_c = 0;
                float best_e = fabsf(s_kv[0] - target);
                #pragma unroll
                for (int c = 1; c < 16; ++c) {
                    float e = fabsf(s_kv[c] - target);
                    if (e < best_e) { best_e = e; best_c = c; }
                }
                qs[j] = (unsigned char)best_c;
                float kv = s_kv[best_c];
                ng = fmaf(is[j] * ws[j], kv, ng);
                dg = fmaf(is[j] * kv, kv, dg);
            }
        } else {
            float kv8 = s_kv[8]; // +1 (smallest magnitude in kvalues_iq4nl)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qs[j] = 8;
                ng = fmaf(is[j] * ws[j], kv8, ng);
                dg = fmaf(is[j] * kv8, kv8, dg);
            }
        }
    }
    reinterpret_cast<uchar4*>(qidx_out)[gid] = make_uchar4(qs[0], qs[1], qs[2], qs[3]);
    num_out[gid] = ng;
    den_out[gid] = dg;
}

// =========================================================================
// Helper Macro: 4-Bit Nibble LUT Even-Parity Sign Search (Exact!)
// =========================================================================
#define BUILD_AND_SEARCH_NIBBLE_SIGN_LUT(BEST_SSC, BEST_SIDX, MY_OLD_SSC, OLD_SIDX) \
    do { \
        if (valid_r && db_grp > 1e-12f) { \
            if (lane < 16) { \
                float sv0 = (lane & 1) ? -1.0f : 1.0f; \
                float sv1 = (lane & 2) ? -1.0f : 1.0f; \
                float sv2 = (lane & 4) ? -1.0f : 1.0f; \
                float sv3 = (lane & 8) ? -1.0f : 1.0f; \
                float el = sv0 * (s_bufA[warp_id][0] + s_Q8[warp_id][0][1]*sv1 + s_Q8[warp_id][0][2]*sv2 + s_Q8[warp_id][0][3]*sv3) \
                         + sv1 * (s_bufA[warp_id][1] + s_Q8[warp_id][1][2]*sv2 + s_Q8[warp_id][1][3]*sv3) \
                         + sv2 * (s_bufA[warp_id][2] + s_Q8[warp_id][2][3]*sv3) \
                         + sv3 *  s_bufA[warp_id][3]; \
                s_EL[warp_id][lane] = el; \
            } else { \
                int m = lane - 16; \
                float sv4 = (m & 1) ? -1.0f : 1.0f; \
                float sv5 = (m & 2) ? -1.0f : 1.0f; \
                float sv6 = (m & 4) ? -1.0f : 1.0f; \
                float sv7 = (m & 8) ? -1.0f : 1.0f; \
                float eh = sv4 * (s_bufA[warp_id][4] + s_Q8[warp_id][4][5]*sv5 + s_Q8[warp_id][4][6]*sv6 + s_Q8[warp_id][4][7]*sv7) \
                         + sv5 * (s_bufA[warp_id][5] + s_Q8[warp_id][5][6]*sv6 + s_Q8[warp_id][5][7]*sv7) \
                         + sv6 * (s_bufA[warp_id][6] + s_Q8[warp_id][6][7]*sv7) \
                         + sv7 *  s_bufA[warp_id][7]; \
                s_EH[warp_id][m] = eh; \
                _Pragma("unroll") \
                for (int i = 0; i < 4; ++i) { \
                    s_CH[warp_id][i][m] = s_Q8[warp_id][i][4]*sv4 + s_Q8[warp_id][i][5]*sv5 \
                                        + s_Q8[warp_id][i][6]*sv6 + s_Q8[warp_id][i][7]*sv7; \
                } \
            } \
        } \
        __syncwarp(); \
        if (valid_r && db_grp > 1e-12f) { \
            _Pragma("unroll") \
            for (int t = 0; t < 4; ++t) { \
                int cand = t * 32 + lane; \
                unsigned char sm = s_ksigns[cand]; \
                int lo = (int)(sm & 15u); \
                int hi = (int)(sm >> 4); \
                float sc = s_EL[warp_id][lo] + s_EH[warp_id][hi]; \
                sc += (lo & 1) ? -s_CH[warp_id][0][hi] : s_CH[warp_id][0][hi]; \
                sc += (lo & 2) ? -s_CH[warp_id][1][hi] : s_CH[warp_id][1][hi]; \
                sc += (lo & 4) ? -s_CH[warp_id][2][hi] : s_CH[warp_id][2][hi]; \
                sc += (lo & 8) ? -s_CH[warp_id][3][hi] : s_CH[warp_id][3][hi]; \
                if (cand == OLD_SIDX) MY_OLD_SSC = sc; \
                if (sc < BEST_SSC) { BEST_SSC = sc; BEST_SIDX = cand; } \
            } \
        } \
    } while (0)

// =========================================================================
// PART B0: IQ1_S v3 CD Kernel (SoA 2048x8 ternary + Exact 16-state (ls, delta) 2D solve!)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq1s_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    short* __restrict__ qidx_all,                 // (d_out, n_sb, 32) in 0..2047
    unsigned char* __restrict__ ls_all,           // (d_out, n_sb, 8)  in 0..7
    unsigned char* __restrict__ neg_all,          // (d_out, n_sb, 8)  in {0, 1}
    float* __restrict__ d_all,                    // (d_out, n_sb)
    float* __restrict__ D_out,                    // (d_out, 256)
    const unsigned long long* __restrict__ d_grid,// (2048,)
    int d_out, int d_in, int sb_idx, int n_sb,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ __align__(16) unsigned short s_pairs[2048];
    __shared__ __align__(16) float4 s_c4[81];
    __shared__ float s_L[WARPS][81];
    __shared__ float s_R[WARPS][81];
    __shared__ union {
        float u[WARPS][256];
        float4 V[WARPS][81];
    } smem_uv;
    #define s_u smem_uv.u
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_a8[WARPS][8];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    // Precompute 4+4 ternary pair table s_pairs[2048] & 81-entry float4 basis s_c4[81] (saves 12 KB SMEM!)
    if (tid < 81) {
        int p0 = tid;
        int d0 = p0 % 3; p0 /= 3;
        int d1 = p0 % 3; p0 /= 3;
        int d2 = p0 % 3; p0 /= 3;
        int d3 = p0;
        s_c4[tid] = make_float4((float)(d0 - 1), (float)(d1 - 1), (float)(d2 - 1), (float)(d3 - 1));
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int idx = t * 256 + tid;
        unsigned long long v = d_grid[idx];
        int c0 = (int)(signed char)(v & 0xFFULL) + 1;
        int c1 = (int)(signed char)((v >> 8) & 0xFFULL) + 1;
        int c2 = (int)(signed char)((v >> 16) & 0xFFULL) + 1;
        int c3 = (int)(signed char)((v >> 24) & 0xFFULL) + 1;
        int c4 = (int)(signed char)((v >> 32) & 0xFFULL) + 1;
        int c5 = (int)(signed char)((v >> 40) & 0xFFULL) + 1;
        int c6 = (int)(signed char)((v >> 48) & 0xFFULL) + 1;
        int c7 = (int)(signed char)((v >> 56) & 0xFFULL) + 1;
        int plo = c0 + 3 * (c1 + 3 * (c2 + 3 * c3));
        int phi = c4 + 3 * (c5 + 3 * (c6 + 3 * c7));
        s_pairs[idx] = (unsigned short)(plo | (phi << 8));
    }
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cg[8];
    int qidx = 0, ls_lane = 0, neg_lane = 0;
    float d_r = 0.0f, dl_lane = 0.0f, delta_lane = 0.125f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        const long long l_off = (r64 * n_sb + sb_idx) * 8 + sb32;
        qidx     = (int)qidx_all[g_off];
        ls_lane  = (int)ls_all[l_off];
        neg_lane = (int)neg_all[l_off];
        d_r      = d_all[r64 * n_sb + sb_idx];
        dl_lane  = d_r * (2.0f * (float)ls_lane + 1.0f);
        delta_lane = neg_lane ? -0.125f : 0.125f;
        unsigned long long gv0 = d_grid[qidx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            g[c]  = g_ptr[c];
            cg[c] = (float)(signed char)((gv0 >> (8 * c)) & 0xFFULL);
            w[c]  = dl_lane * (cg[c] + delta_lane);
            dw[c] = 0.0f;
        }
    }

    // Step 1: Exact 4+4 Quadratic Meet-in-the-Middle 2048-entry 8D ternary lattice search!
    // Decomposes c^T Q c + a^T c = L[p_lo] + R[p_hi] + c_lo . (Q_01 c_hi): ~6x fewer ops, 0 branches, exact!
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int rloc  = g_loc * 8;
            const int base  = owner * 8;
            const float dl_grp = __shfl_sync(0xffffffff, dl_lane, owner);
            const int old_qidx = __shfl_sync(0xffffffff, qidx, owner);

            if (valid_r && lane == owner) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_bufA[warp_id][j] = g[j];
                    s_bufB[warp_id][j] = dl_lane * cg[j];  // w[j] - w_base
                }
            }
            __syncwarp();

            if (valid_r && lane < 8 && dl_grp > 1e-12f) {
                float hw = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) hw = fmaf(s_H16[rloc + lane][base + m], s_bufB[warp_id][m], hw);
                float g0 = s_bufA[warp_id][lane] - hw;
                float dl2 = dl_grp * dl_grp;
                s_a8[warp_id][lane] = 2.0f * dl_grp * g0;
                s_Q8[warp_id][lane][lane] = dl2 * s_H16[rloc + lane][base + lane];
                #pragma unroll
                for (int m = lane + 1; m < 8; ++m) {
                    s_Q8[warp_id][lane][m] = 2.0f * dl2 * s_H16[rloc + lane][base + m];
                }
            }
            __syncwarp();

            float best_qsc = 1e30f;
            int best_qidx = old_qidx;
            float my_old_qsc = 1e30f;
            if (valid_r && dl_grp > 1e-12f) {
                // Collaboratively build 81-entry exact 4D quadratic tables L, R, and cross-vector V = Q_01 c_hi
                for (int p = lane; p < 81; p += 32) {
                    float4 cv = s_c4[p];
                    float c0 = cv.x, c1 = cv.y, c2 = cv.z, c3 = cv.w;
                    float lv = fmaf(c0, fmaf(c0, s_Q8[warp_id][0][0], fmaf(c1, s_Q8[warp_id][0][1], fmaf(c2, s_Q8[warp_id][0][2], fmaf(c3, s_Q8[warp_id][0][3], s_a8[warp_id][0])))),
                               fmaf(c1, fmaf(c1, s_Q8[warp_id][1][1], fmaf(c2, s_Q8[warp_id][1][2], fmaf(c3, s_Q8[warp_id][1][3], s_a8[warp_id][1]))),
                               fmaf(c2, fmaf(c2, s_Q8[warp_id][2][2], fmaf(c3, s_Q8[warp_id][2][3], s_a8[warp_id][2])),
                                    c3 * fmaf(c3, s_Q8[warp_id][3][3], s_a8[warp_id][3]))));
                    float rv = fmaf(c0, fmaf(c0, s_Q8[warp_id][4][4], fmaf(c1, s_Q8[warp_id][4][5], fmaf(c2, s_Q8[warp_id][4][6], fmaf(c3, s_Q8[warp_id][4][7], s_a8[warp_id][4])))),
                               fmaf(c1, fmaf(c1, s_Q8[warp_id][5][5], fmaf(c2, s_Q8[warp_id][5][6], fmaf(c3, s_Q8[warp_id][5][7], s_a8[warp_id][5]))),
                               fmaf(c2, fmaf(c2, s_Q8[warp_id][6][6], fmaf(c3, s_Q8[warp_id][6][7], s_a8[warp_id][6])),
                                    c3 * fmaf(c3, s_Q8[warp_id][7][7], s_a8[warp_id][7]))));
                    float v0 = fmaf(c0, s_Q8[warp_id][0][4], fmaf(c1, s_Q8[warp_id][0][5], fmaf(c2, s_Q8[warp_id][0][6], c3 * s_Q8[warp_id][0][7])));
                    float v1 = fmaf(c0, s_Q8[warp_id][1][4], fmaf(c1, s_Q8[warp_id][1][5], fmaf(c2, s_Q8[warp_id][1][6], c3 * s_Q8[warp_id][1][7])));
                    float v2 = fmaf(c0, s_Q8[warp_id][2][4], fmaf(c1, s_Q8[warp_id][2][5], fmaf(c2, s_Q8[warp_id][2][6], c3 * s_Q8[warp_id][2][7])));
                    float v3 = fmaf(c0, s_Q8[warp_id][3][4], fmaf(c1, s_Q8[warp_id][3][5], fmaf(c2, s_Q8[warp_id][3][6], c3 * s_Q8[warp_id][3][7])));
                    s_L[warp_id][p] = lv;
                    s_R[warp_id][p] = rv;
                    smem_uv.V[warp_id][p] = make_float4(v0, v1, v2, v3);
                }
                __syncwarp();
                for (int t = 0; t < 64; ++t) {
                    int idx = t * 32 + lane;
                    unsigned short pr = s_pairs[idx];
                    int plo = pr & 0xFFu;
                    int phi = pr >> 8;
                    float4 cl = s_c4[plo];
                    float4 vv = smem_uv.V[warp_id][phi];
                    float sc = s_L[warp_id][plo] + s_R[warp_id][phi]
                             + fmaf(cl.x, vv.x, fmaf(cl.y, vv.y, fmaf(cl.z, vv.z, cl.w * vv.w)));
                    if (idx == old_qidx) my_old_qsc = sc;
                    if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                }
            }
            const float old_qsc = __shfl_sync(0xffffffff, my_old_qsc, old_qidx & 31);
            warp_argmin(best_qsc, best_qidx);

            int q_changed = 0;
            if (valid_r && lane == owner && dl_grp > 1e-12f && best_qidx != qidx && best_qsc < old_qsc - 1e-12f) {
                qidx = best_qidx;
                unsigned long long gvn = d_grid[best_qidx];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float nc = (float)(signed char)((gvn >> (8 * j)) & 0xFFULL);
                    float nw = dl_lane * (nc + delta_lane);
                    float dl = nw - w[j];
                    cg[j] = nc; w[j] = nw; dw[j] += dl;
                    s_bufB[warp_id][j] = dl;
                }
                q_changed = 1;
            }
            q_changed = __shfl_sync(0xffffffff, q_changed, owner);
            if (valid_r && q_changed) {
                __syncwarp();
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Step 2: Joint exact 16-state search over (ls in 0..7) x (neg_delta in {0, 1}) on 32x32 Hessian!
    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;
        float ga_p = 0.0f, gb_p = 0.0f;
        if (valid_r && sb32 == sb) {
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = d_r * cg[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
                gb_p = fmaf(d_r * 0.125f, g[c], gb_p);
            }
        }
        float ga = warp_sum(ga_p);
        float gb = warp_sum(gb_p);
        __syncwarp();

        float haa = 0.0f, hbb = 0.0f, hab = 0.0f;
        const float b_const = d_r * 0.125f;
        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            for (int i = 0; i < 16; ++i) {
                float h_val = valid_r ? s_H16[i][c0 + lane] : 0.0f;
                float hu = warp_sum(h_val * (valid_r ? s_u[warp_id][lane] : 0.0f));
                float h1 = warp_sum(h_val * b_const);
                if (valid_r && lane == 0) {
                    float ui = s_u[warp_id][half * 16 + i];
                    haa = fmaf(ui, hu, haa);
                    hbb = fmaf(b_const, h1, hbb);
                    hab = fmaf(ui, h1, hab);
                }
            }
            __syncthreads();
        }

        const int ls_old  = __shfl_sync(0xffffffff, ls_lane,  l_start);
        const int neg_old = __shfl_sync(0xffffffff, neg_lane, l_start);
        int best_ls = ls_old, best_neg = neg_old, changed = 0;
        float da_best = 0.0f, db_best = 0.0f;
        if (valid_r && lane == 0 && (haa + hbb) > 1e-14f) {
            float a_old = 2.0f * (float)ls_old + 1.0f;
            float b_old = neg_old ? -a_old : a_old;
            float best_dL = -1e-12f;
            for (int nd = 0; nd < 2; ++nd) {
                for (int cand_ls = 0; cand_ls < 8; ++cand_ls) {
                    float a_n = 2.0f * (float)cand_ls + 1.0f;
                    float b_n = nd ? -a_n : a_n;
                    float da = a_n - a_old;
                    float db = b_n - b_old;
                    float dL = 2.0f * (da * ga + db * gb) + da * da * haa + 2.0f * da * db * hab + db * db * hbb;
                    if (dL < best_dL) {
                        best_dL = dL; best_ls = cand_ls; best_neg = nd;
                        da_best = da; db_best = db; changed = 1;
                    }
                }
            }
        }
        changed  = __shfl_sync(0xffffffff, changed,  0);
        best_ls  = __shfl_sync(0xffffffff, best_ls,  0);
        best_neg = __shfl_sync(0xffffffff, best_neg, 0);
        da_best  = __shfl_sync(0xffffffff, da_best,  0);
        db_best  = __shfl_sync(0xffffffff, db_best,  0);

        if (valid_r && changed && sb32 == sb) {
            ls_lane = best_ls;
            neg_lane = best_neg;
            dl_lane = d_r * (2.0f * (float)ls_lane + 1.0f);
            delta_lane = neg_lane ? -0.125f : 0.125f;
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = da_best * s_u[warp_id][loc + c] + db_best * b_const;
                s_u[warp_id][loc + c] = dl;
                w[c] += dl; dw[c] += dl;
            }
        }
        __syncwarp();
        if (__syncthreads_or(valid_r && changed)) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && changed) {
                    for (int i = 0; i < 16; ++i) {
                        float dl = s_u[warp_id][half * 16 + i];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 3: Exact FP16 super-block d update
    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        const float sc_f = 2.0f * (float)ls_lane + 1.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * (cg[c] + delta_lane);
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) d_ptr[c] = dw[c] + u_sb[c] * dd;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx_all[g_off] = (short)qidx;
        if ((lane & 3) == 0) {
            const long long l_off = (r64 * n_sb + sb_idx) * 8 + sb32;
            ls_all[l_off]  = (unsigned char)ls_lane;
            neg_all[l_off] = (unsigned char)neg_lane;
        }
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}
#undef s_u

// =========================================================================
// PART B1: IQ2_XXS v3.2 CD Kernel (__launch_bounds__(256, 2) fixes 129->128 reg cliff!)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq2xxs_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned char* __restrict__ qidx_all,
    unsigned char* __restrict__ sidx_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const unsigned long long* __restrict__ d_grid,
    const unsigned char* __restrict__ d_ksigns,
    int d_out, int d_in, int sb_idx, int n_sb, int polish_signs,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid_soa[8][256];
    __shared__ unsigned char s_ksigns[128];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_EL[WARPS][16];
    __shared__ float s_EH[WARPS][16];
    __shared__ float s_CH[WARPS][4][16];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    {
        unsigned long long v = d_grid[tid];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid_soa[b][tid] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
        if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    }
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cmag[8], sgn[8];
    int qidx = 0, sidx = 0, ls_lane = 0;
    float d_r = 0.0f, db_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx    = (int)qidx_all[g_off];
        sidx    = (int)sidx_all[g_off];
        ls_lane = (int)ls_all[(r64 * n_sb + sb_idx) * 8 + sb32];
        d_r     = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (0.5f + (float)ls_lane) * 0.25f;
        unsigned char smask = s_ksigns[sidx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            g[c]    = g_ptr[c];
            cmag[c] = (float)s_grid_soa[c][qidx];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            dw[c]   = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int rloc  = g_loc * 8;
            const int base  = owner * 8;
            const float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            for (int spass = 0; spass < 2; ++spass) {
                const int old_sidx = __shfl_sync(0xffffffff, sidx, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_bufA[warp_id][j] = g[j];
                        s_bufB[warp_id][j] = w[j];
                        s_bufC[warp_id][j] = cmag[j];
                    }
                }
                __syncwarp();

                if (valid_r && lane < 8 && db_grp > 1e-12f) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) hw = fmaf(s_H16[rloc + lane][base + n], s_bufB[warp_id][n], hw);
                    float g0 = s_bufA[warp_id][lane] - hw;
                    float ui = db_grp * s_bufC[warp_id][lane];
                    s_bufA[warp_id][lane] = 2.0f * g0 * ui;
                    #pragma unroll
                    for (int j = lane + 1; j < 8; ++j) {
                        float uj = db_grp * s_bufC[warp_id][j];
                        s_Q8[warp_id][lane][j] = 2.0f * ui * uj * s_H16[rloc + lane][base + j];
                    }
                }
                __syncwarp();

                float best_ssc = 1e30f;
                int best_sidx  = old_sidx;
                float my_old_ssc = 1e30f;
                BUILD_AND_SEARCH_NIBBLE_SIGN_LUT(best_ssc, best_sidx, my_old_ssc, old_sidx);

                const float old_ssc = __shfl_sync(0xffffffff, my_old_ssc, old_sidx & 31);
                warp_argmin(best_ssc, best_sidx);

                int s_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_sidx != sidx && best_ssc < old_ssc - 1e-12f) {
                    sidx = best_sidx;
                    unsigned char sm = s_ksigns[best_sidx];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float ns = ((sm >> j) & 1) ? -1.0f : 1.0f;
                        float nw = db_lane * cmag[j] * ns;
                        float dl = nw - w[j];
                        sgn[j] = ns; w[j] = nw; dw[j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    s_changed = 1;
                }
                s_changed = __shfl_sync(0xffffffff, s_changed, owner);
                __syncwarp();
                if (valid_r && s_changed) {
                    for (int j = 0; j < 8; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
                if (spass == 1) break;

                const int old_qidx = __shfl_sync(0xffffffff, qidx, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_bufA[warp_id][j] = g[j];
                        s_bufB[warp_id][j] = w[j];
                        s_bufC[warp_id][j] = sgn[j];
                    }
                }
                __syncwarp();

                if (valid_r && lane < 8 && db_grp > 1e-12f) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) hw = fmaf(s_H16[rloc + lane][base + n], s_bufB[warp_id][n], hw);
                    float g0 = s_bufA[warp_id][lane] - hw;
                    float sl = s_bufC[warp_id][lane];
                    s_bufA[warp_id][lane] = 2.0f * db_grp * g0 * sl;
                    float db2 = db_grp * db_grp;
                    s_Q8[warp_id][lane][lane] = db2 * s_H16[rloc + lane][base + lane];
                    #pragma unroll
                    for (int j = lane + 1; j < 8; ++j) {
                        s_Q8[warp_id][lane][j] = 2.0f * db2 * sl * s_bufC[warp_id][j] * s_H16[rloc + lane][base + j];
                    }
                }
                __syncwarp();

                float best_qsc = 1e30f;
                int best_qidx  = old_qidx;
                float my_old_qsc = 1e30f;
                if (valid_r && db_grp > 1e-12f) {
                    float a0 = s_bufA[warp_id][0], a1 = s_bufA[warp_id][1], a2 = s_bufA[warp_id][2], a3 = s_bufA[warp_id][3];
                    float a4 = s_bufA[warp_id][4], a5 = s_bufA[warp_id][5], a6 = s_bufA[warp_id][6], a7 = s_bufA[warp_id][7];
                    for (int t = 0; t < 8; ++t) {
                        int idx = t * 32 + lane;
                        float c0 = (float)s_grid_soa[0][idx], c1 = (float)s_grid_soa[1][idx];
                        float c2 = (float)s_grid_soa[2][idx], c3 = (float)s_grid_soa[3][idx];
                        float c4 = (float)s_grid_soa[4][idx], c5 = (float)s_grid_soa[5][idx];
                        float c6 = (float)s_grid_soa[6][idx], c7 = (float)s_grid_soa[7][idx];
                        float sc = 0.0f;
                        if (c0 != 0.0f) sc = fmaf(c0, a0 + s_Q8[warp_id][0][0]*c0 + s_Q8[warp_id][0][1]*c1 + s_Q8[warp_id][0][2]*c2 + s_Q8[warp_id][0][3]*c3 + s_Q8[warp_id][0][4]*c4 + s_Q8[warp_id][0][5]*c5 + s_Q8[warp_id][0][6]*c6 + s_Q8[warp_id][0][7]*c7, sc);
                        if (c1 != 0.0f) sc = fmaf(c1, a1 + s_Q8[warp_id][1][1]*c1 + s_Q8[warp_id][1][2]*c2 + s_Q8[warp_id][1][3]*c3 + s_Q8[warp_id][1][4]*c4 + s_Q8[warp_id][1][5]*c5 + s_Q8[warp_id][1][6]*c6 + s_Q8[warp_id][1][7]*c7, sc);
                        if (c2 != 0.0f) sc = fmaf(c2, a2 + s_Q8[warp_id][2][2]*c2 + s_Q8[warp_id][2][3]*c3 + s_Q8[warp_id][2][4]*c4 + s_Q8[warp_id][2][5]*c5 + s_Q8[warp_id][2][6]*c6 + s_Q8[warp_id][2][7]*c7, sc);
                        if (c3 != 0.0f) sc = fmaf(c3, a3 + s_Q8[warp_id][3][3]*c3 + s_Q8[warp_id][3][4]*c4 + s_Q8[warp_id][3][5]*c5 + s_Q8[warp_id][3][6]*c6 + s_Q8[warp_id][3][7]*c7, sc);
                        if (c4 != 0.0f) sc = fmaf(c4, a4 + s_Q8[warp_id][4][4]*c4 + s_Q8[warp_id][4][5]*c5 + s_Q8[warp_id][4][6]*c6 + s_Q8[warp_id][4][7]*c7, sc);
                        if (c5 != 0.0f) sc = fmaf(c5, a5 + s_Q8[warp_id][5][5]*c5 + s_Q8[warp_id][5][6]*c6 + s_Q8[warp_id][5][7]*c7, sc);
                        if (c6 != 0.0f) sc = fmaf(c6, a6 + s_Q8[warp_id][6][6]*c6 + s_Q8[warp_id][6][7]*c7, sc);
                        if (c7 != 0.0f) sc = fmaf(c7, a7 + s_Q8[warp_id][7][7]*c7, sc);
                        if (idx == old_qidx) my_old_qsc = sc;
                        if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                    }
                }
                const float old_qsc = __shfl_sync(0xffffffff, my_old_qsc, old_qidx & 31);
                warp_argmin(best_qsc, best_qidx);

                int q_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != qidx && best_qsc < old_qsc - 1e-12f) {
                    qidx = best_qidx;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float nc = (float)s_grid_soa[j][best_qidx];
                        float nw = db_lane * nc * sgn[j];
                        float dl = nw - w[j];
                        cmag[j] = nc; w[j] = nw; dw[j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    q_changed = 1;
                }
                q_changed = __shfl_sync(0xffffffff, q_changed, owner);
                __syncwarp();
                if (valid_r && q_changed) {
                    for (int j = 0; j < 8; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
                if (!polish_signs || !q_changed) break;
            }
        }
        __syncthreads();
    }

    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;
        float ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = 0.25f * d_r * cmag[c] * sgn[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        // Part 1 #8: Stage only the 32x32 diagonal Hessian tile (1024 floats vs 8192 floats)
        float* s_H32 = &s_H16[0][0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row32 = k * 8 + warp_id;
            s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
        }
        __syncthreads();
        float hu_lane = 0.0f;
        if (valid_r) {
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) hu_lane = fmaf(s_H32[i * 32 + lane], s_u[warp_id][i], hu_lane);
        }
        float haa = warp_sum(valid_r ? (s_u[warp_id][lane] * hu_lane) : 0.0f);
        __syncthreads();

        const int ls_old = __shfl_sync(0xffffffff, ls_lane, l_start);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0 && sb32 == sb) {
            ls_lane += dls;
            db_lane  = d_r * (0.5f + (float)ls_lane) * 0.25f;
            const int loc = (lane & 3) * 8;
            const float fd = (float)dls;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fd * s_u[warp_id][loc + c];
                w[c] += dl; dw[c] += dl;
            }
        }
        if (__syncthreads_or(valid_r && dls != 0)) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && dls != 0) {
                    const float fd = (float)dls;
                    for (int i = 0; i < 16; ++i) {
                        float dl = fd * s_u[warp_id][half * 16 + i];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        const float sc_f = (0.5f + (float)ls_lane) * 0.25f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * cmag[c] * sgn[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) d_ptr[c] = dw[c] + u_sb[c] * dd;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx_all[g_off] = (unsigned char)qidx;
        sidx_all[g_off] = (unsigned char)sidx;
        if ((lane & 3) == 0) ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// =========================================================================
// PART B2: IQ2_XS v3.2 CD Kernel (__launch_bounds__(256, 2) + sign polish)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq2xs_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned short* __restrict__ qidx_all,
    unsigned char* __restrict__ sidx_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const unsigned long long* __restrict__ d_grid,
    const unsigned char* __restrict__ d_ksigns,
    int d_out, int d_in, int sb_idx, int n_sb, int polish_signs,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid_soa[8][512];
    __shared__ unsigned char s_ksigns[128];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_EL[WARPS][16];
    __shared__ float s_EH[WARPS][16];
    __shared__ float s_CH[WARPS][4][16];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        int idx = t * 256 + tid;
        unsigned long long v = d_grid[idx];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid_soa[b][idx] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
    }
    if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    __syncthreads();

    const int sb16 = lane >> 1;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cmag[8], sgn[8];
    int qidx = 0, sidx = 0, ls_lane = 0;
    float d_r = 0.0f, db_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx    = (int)qidx_all[g_off];
        sidx    = (int)sidx_all[g_off];
        ls_lane = (int)ls_all[(r64 * n_sb + sb_idx) * 16 + sb16];
        d_r     = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (0.5f + (float)ls_lane) * 0.25f;
        unsigned char smask = s_ksigns[sidx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            g[c]    = g_ptr[c];
            cmag[c] = (float)s_grid_soa[c][qidx];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            dw[c]   = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int rloc  = g_loc * 8;
            const int base  = owner * 8;
            const float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            for (int spass = 0; spass < 2; ++spass) {
                const int old_sidx = __shfl_sync(0xffffffff, sidx, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_bufA[warp_id][j] = g[j];
                        s_bufB[warp_id][j] = w[j];
                        s_bufC[warp_id][j] = cmag[j];
                    }
                }
                __syncwarp();

                if (valid_r && lane < 8 && db_grp > 1e-12f) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) hw = fmaf(s_H16[rloc + lane][base + n], s_bufB[warp_id][n], hw);
                    float g0 = s_bufA[warp_id][lane] - hw;
                    float ui = db_grp * s_bufC[warp_id][lane];
                    s_bufA[warp_id][lane] = 2.0f * g0 * ui;
                    #pragma unroll
                    for (int j = lane + 1; j < 8; ++j) {
                        float uj = db_grp * s_bufC[warp_id][j];
                        s_Q8[warp_id][lane][j] = 2.0f * ui * uj * s_H16[rloc + lane][base + j];
                    }
                }
                __syncwarp();

                float best_ssc = 1e30f;
                int best_sidx  = old_sidx;
                float my_old_ssc = 1e30f;
                BUILD_AND_SEARCH_NIBBLE_SIGN_LUT(best_ssc, best_sidx, my_old_ssc, old_sidx);

                const float old_ssc = __shfl_sync(0xffffffff, my_old_ssc, old_sidx & 31);
                warp_argmin(best_ssc, best_sidx);

                int s_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_sidx != sidx && best_ssc < old_ssc - 1e-12f) {
                    sidx = best_sidx;
                    unsigned char sm = s_ksigns[best_sidx];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float ns = ((sm >> j) & 1) ? -1.0f : 1.0f;
                        float nw = db_lane * cmag[j] * ns;
                        float dl = nw - w[j];
                        sgn[j] = ns; w[j] = nw; dw[j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    s_changed = 1;
                }
                s_changed = __shfl_sync(0xffffffff, s_changed, owner);
                __syncwarp();
                if (valid_r && s_changed) {
                    for (int j = 0; j < 8; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
                if (spass == 1) break;

                const int old_qidx = __shfl_sync(0xffffffff, qidx, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_bufA[warp_id][j] = g[j];
                        s_bufB[warp_id][j] = w[j];
                        s_bufC[warp_id][j] = sgn[j];
                    }
                }
                __syncwarp();

                if (valid_r && lane < 8 && db_grp > 1e-12f) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) hw = fmaf(s_H16[rloc + lane][base + n], s_bufB[warp_id][n], hw);
                    float g0 = s_bufA[warp_id][lane] - hw;
                    float sl = s_bufC[warp_id][lane];
                    s_bufA[warp_id][lane] = 2.0f * db_grp * g0 * sl;
                    float db2 = db_grp * db_grp;
                    s_Q8[warp_id][lane][lane] = db2 * s_H16[rloc + lane][base + lane];
                    #pragma unroll
                    for (int j = lane + 1; j < 8; ++j) {
                        s_Q8[warp_id][lane][j] = 2.0f * db2 * sl * s_bufC[warp_id][j] * s_H16[rloc + lane][base + j];
                    }
                }
                __syncwarp();

                float best_qsc = 1e30f;
                int best_qidx  = old_qidx;
                float my_old_qsc = 1e30f;
                if (valid_r && db_grp > 1e-12f) {
                    const float a0 = s_bufA[warp_id][0], a1 = s_bufA[warp_id][1], a2 = s_bufA[warp_id][2], a3 = s_bufA[warp_id][3];
                    const float a4 = s_bufA[warp_id][4], a5 = s_bufA[warp_id][5], a6 = s_bufA[warp_id][6], a7 = s_bufA[warp_id][7];
                    #pragma unroll 4
                    for (int t = 0; t < 16; ++t) {
                        int idx = t * 32 + lane;
                        float c0 = (float)s_grid_soa[0][idx], c1 = (float)s_grid_soa[1][idx];
                        float c2 = (float)s_grid_soa[2][idx], c3 = (float)s_grid_soa[3][idx];
                        float c4 = (float)s_grid_soa[4][idx], c5 = (float)s_grid_soa[5][idx];
                        float c6 = (float)s_grid_soa[6][idx], c7 = (float)s_grid_soa[7][idx];
                        float sc = fmaf(c0, a0 + s_Q8[warp_id][0][0]*c0 + s_Q8[warp_id][0][1]*c1 + s_Q8[warp_id][0][2]*c2 + s_Q8[warp_id][0][3]*c3 + s_Q8[warp_id][0][4]*c4 + s_Q8[warp_id][0][5]*c5 + s_Q8[warp_id][0][6]*c6 + s_Q8[warp_id][0][7]*c7,
                                   fmaf(c1, a1 + s_Q8[warp_id][1][1]*c1 + s_Q8[warp_id][1][2]*c2 + s_Q8[warp_id][1][3]*c3 + s_Q8[warp_id][1][4]*c4 + s_Q8[warp_id][1][5]*c5 + s_Q8[warp_id][1][6]*c6 + s_Q8[warp_id][1][7]*c7,
                                   fmaf(c2, a2 + s_Q8[warp_id][2][2]*c2 + s_Q8[warp_id][2][3]*c3 + s_Q8[warp_id][2][4]*c4 + s_Q8[warp_id][2][5]*c5 + s_Q8[warp_id][2][6]*c6 + s_Q8[warp_id][2][7]*c7,
                                   fmaf(c3, a3 + s_Q8[warp_id][3][3]*c3 + s_Q8[warp_id][3][4]*c4 + s_Q8[warp_id][3][5]*c5 + s_Q8[warp_id][3][6]*c6 + s_Q8[warp_id][3][7]*c7,
                                   fmaf(c4, a4 + s_Q8[warp_id][4][4]*c4 + s_Q8[warp_id][4][5]*c5 + s_Q8[warp_id][4][6]*c6 + s_Q8[warp_id][4][7]*c7,
                                   fmaf(c5, a5 + s_Q8[warp_id][5][5]*c5 + s_Q8[warp_id][5][6]*c6 + s_Q8[warp_id][5][7]*c7,
                                   fmaf(c6, a6 + s_Q8[warp_id][6][6]*c6 + s_Q8[warp_id][6][7]*c7,
                                        c7 * (a7 + s_Q8[warp_id][7][7]*c7))))))));
                        if (idx == old_qidx) my_old_qsc = sc;
                        if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                    }
                }
                const float old_qsc = __shfl_sync(0xffffffff, my_old_qsc, old_qidx & 31);
                warp_argmin(best_qsc, best_qidx);

                int q_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != qidx && best_qsc < old_qsc - 1e-12f) {
                    qidx = best_qidx;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float nc = (float)s_grid_soa[j][best_qidx];
                        float nw = db_lane * nc * sgn[j];
                        float dl = nw - w[j];
                        cmag[j] = nc; w[j] = nw; dw[j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    q_changed = 1;
                }
                q_changed = __shfl_sync(0xffffffff, q_changed, owner);
                __syncwarp();
                if (valid_r && q_changed) {
                    for (int j = 0; j < 8; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
                if (!polish_signs || !q_changed) break;
            }
        }
        __syncthreads();
    }

    for (int sb = 0; sb < 16; ++sb) {
        const int c0 = sb * 16;
        const int l0 = sb * 2;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(c0 + i) * 256 + tid];
        __syncthreads();

        float ga_p = 0.0f;
        if (valid_r && (lane == l0 || lane == l0 + 1)) {
            const int loc = (lane & 1) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = 0.25f * d_r * cmag[c] * sgn[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        float haa_p = 0.0f;
        if (valid_r && lane < 16) {
            float ui = s_u[warp_id][lane];
            float hui = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) hui = fmaf(s_H16[lane][c0 + m], s_u[warp_id][m], hui);
            haa_p = ui * hui;
        }
        float haa = warp_sum(haa_p);

        const int ls_old = __shfl_sync(0xffffffff, ls_lane, l0);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0) {
            const float fd = (float)dls;
            if (lane == l0 || lane == l0 + 1) {
                ls_lane += dls;
                db_lane  = d_r * (0.5f + (float)ls_lane) * 0.25f;
                const int loc = (lane & 1) * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float dl = fd * s_u[warp_id][loc + c];
                    w[c] += dl; dw[c] += dl;
                }
            }
            for (int i = 0; i < 16; ++i) {
                float dl = fd * s_u[warp_id][i];
                if (dl != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                }
            }
        }
        __syncthreads();
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        const float sc_f = (0.5f + (float)ls_lane) * 0.25f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * cmag[c] * sgn[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) d_ptr[c] = dw[c] + u_sb[c] * dd;
        const long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx_all[g_off] = (unsigned short)qidx;
        sidx_all[g_off] = (unsigned char)sidx;
        if ((lane & 1) == 0) ls_all[(r64 * n_sb + sb_idx) * 16 + sb16] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// =========================================================================
// PART B3: IQ2_S v3.2 CD Kernel (__launch_bounds__(256, 2) + branchless quadratic!)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq2s_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned short* __restrict__ qidx_all,
    unsigned char* __restrict__ signs_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const unsigned long long* __restrict__ d_grid,
    int d_out, int d_in, int sb_idx, int n_sb,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid_soa[8][1024];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_a8[WARPS][8];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int idx = tid + t * 256;
        unsigned long long v = d_grid[idx];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid_soa[b][idx] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
    }
    __syncthreads();

    const int sb16 = lane >> 1;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cmag[8], sgn[8];
    int qidx = 0, ls_lane = 0;
    float d_r = 0.0f, db_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        long long l_off = (r64 * n_sb + sb_idx) * 16 + sb16;
        qidx = (int)qidx_all[g_off];
        unsigned char smask = signs_all[g_off];
        ls_lane = (int)ls_all[l_off];
        d_r = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (0.5f + (float)ls_lane) * 0.25f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            cmag[c] = (float)s_grid_soa[c][qidx];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            g[c]    = g_ptr[c];
            dw[c]   = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int base  = owner * 8;
            const int rloc  = g_loc * 8;
            float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            int s_changed = 0;
            if (valid_r && lane == owner && db_grp > 1e-12f) {
                float dl_acc[8] = {0,0,0,0,0,0,0,0};
                for (int pass = 0; pass < 2; ++pass) {
                    int any_p = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float dl = -2.0f * w[j];
                        float dL = dl * (2.0f * g[j] + dl * s_H16[rloc + j][base + j]);
                        if (dL < 0.0f) {
                            sgn[j] = -sgn[j]; w[j] = -w[j];
                            dw[j] += dl; dl_acc[j] += dl;
                            s_changed = 1; any_p = 1;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) g[m] = fmaf(s_H16[rloc + j][base + m], dl, g[m]);
                        }
                    }
                    if (!any_p) break;
                }
                if (s_changed) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_bufB[warp_id][j] = dl_acc[j];
                }
            }
            s_changed = __shfl_sync(0xffffffff, s_changed, owner);
            __syncwarp();
            if (valid_r && s_changed && lane != owner) {
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();

            const int old_qidx = __shfl_sync(0xffffffff, qidx, owner);
            if (valid_r && lane == owner) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_bufA[warp_id][j] = g[j];
                    s_bufB[warp_id][j] = w[j];
                    s_bufC[warp_id][j] = sgn[j];
                }
            }
            __syncwarp();

            float g0_lane = 0.0f;
            if (valid_r && lane < 8 && db_grp > 1e-12f) {
                float hw = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) hw = fmaf(s_H16[rloc + lane][base + m], s_bufB[warp_id][m], hw);
                g0_lane = s_bufA[warp_id][lane] - hw;
                if (s_bufB[warp_id][lane] == 0.0f) {
                    s_bufC[warp_id][lane] = (g0_lane > 0.0f) ? -1.0f : 1.0f;
                }
            }
            __syncwarp();

            if (valid_r && lane < 8 && db_grp > 1e-12f) {
                float si = s_bufC[warp_id][lane];
                float db2 = db_grp * db_grp;
                s_a8[warp_id][lane] = 2.0f * db_grp * si * g0_lane;
                s_Q8[warp_id][lane][lane] = db2 * s_H16[rloc + lane][base + lane];
                #pragma unroll
                for (int m = lane + 1; m < 8; ++m) {
                    s_Q8[warp_id][lane][m] = 2.0f * db2 * si * s_bufC[warp_id][m] * s_H16[rloc + lane][base + m];
                }
            }
            __syncwarp();

            float best_qsc = 1e30f;
            int best_qidx = old_qidx;
            float my_old_qsc = 1e30f;
            if (valid_r && db_grp > 1e-12f) {
                const float a0 = s_a8[warp_id][0], a1 = s_a8[warp_id][1], a2 = s_a8[warp_id][2], a3 = s_a8[warp_id][3];
                const float a4 = s_a8[warp_id][4], a5 = s_a8[warp_id][5], a6 = s_a8[warp_id][6], a7 = s_a8[warp_id][7];
                #pragma unroll 4
                for (int t = 0; t < 32; ++t) {
                    int idx = t * 32 + lane;
                    float c0 = (float)s_grid_soa[0][idx], c1 = (float)s_grid_soa[1][idx];
                    float c2 = (float)s_grid_soa[2][idx], c3 = (float)s_grid_soa[3][idx];
                    float c4 = (float)s_grid_soa[4][idx], c5 = (float)s_grid_soa[5][idx];
                    float c6 = (float)s_grid_soa[6][idx], c7 = (float)s_grid_soa[7][idx];
                    float sc = fmaf(c0, a0 + s_Q8[warp_id][0][0]*c0 + s_Q8[warp_id][0][1]*c1 + s_Q8[warp_id][0][2]*c2 + s_Q8[warp_id][0][3]*c3 + s_Q8[warp_id][0][4]*c4 + s_Q8[warp_id][0][5]*c5 + s_Q8[warp_id][0][6]*c6 + s_Q8[warp_id][0][7]*c7,
                               fmaf(c1, a1 + s_Q8[warp_id][1][1]*c1 + s_Q8[warp_id][1][2]*c2 + s_Q8[warp_id][1][3]*c3 + s_Q8[warp_id][1][4]*c4 + s_Q8[warp_id][1][5]*c5 + s_Q8[warp_id][1][6]*c6 + s_Q8[warp_id][1][7]*c7,
                               fmaf(c2, a2 + s_Q8[warp_id][2][2]*c2 + s_Q8[warp_id][2][3]*c3 + s_Q8[warp_id][2][4]*c4 + s_Q8[warp_id][2][5]*c5 + s_Q8[warp_id][2][6]*c6 + s_Q8[warp_id][2][7]*c7,
                               fmaf(c3, a3 + s_Q8[warp_id][3][3]*c3 + s_Q8[warp_id][3][4]*c4 + s_Q8[warp_id][3][5]*c5 + s_Q8[warp_id][3][6]*c6 + s_Q8[warp_id][3][7]*c7,
                               fmaf(c4, a4 + s_Q8[warp_id][4][4]*c4 + s_Q8[warp_id][4][5]*c5 + s_Q8[warp_id][4][6]*c6 + s_Q8[warp_id][4][7]*c7,
                               fmaf(c5, a5 + s_Q8[warp_id][5][5]*c5 + s_Q8[warp_id][5][6]*c6 + s_Q8[warp_id][5][7]*c7,
                               fmaf(c6, a6 + s_Q8[warp_id][6][6]*c6 + s_Q8[warp_id][6][7]*c7,
                                    c7 * (a7 + s_Q8[warp_id][7][7]*c7))))))));
                    if (idx == old_qidx) my_old_qsc = sc;
                    if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                }
            }
            const float old_qsc = __shfl_sync(0xffffffff, my_old_qsc, old_qidx & 31);
            warp_argmin(best_qsc, best_qidx);

            int q_changed = 0;
            if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != qidx && best_qsc < old_qsc - 1e-12f) {
                qidx = best_qidx;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float ns = s_bufC[warp_id][j];
                    float nc = (float)s_grid_soa[j][best_qidx];
                    float nw = db_lane * nc * ns;
                    float dl = nw - w[j];
                    sgn[j] = ns; cmag[j] = nc; w[j] = nw; dw[j] += dl;
                    s_bufB[warp_id][j] = dl;
                }
                q_changed = 1;
            }
            q_changed = __shfl_sync(0xffffffff, q_changed, owner);
            if (valid_r && q_changed) {
                __syncwarp();
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    for (int sj = 0; sj < 16; ++sj) {
        const int c0 = sj * 16;
        const int l0 = sj * 2;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(c0 + i) * 256 + tid];
        __syncthreads();

        float ga_p = 0.0f;
        if (valid_r && (lane == l0 || lane == l0 + 1)) {
            int loc = (lane & 1) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = 0.25f * d_r * cmag[c] * sgn[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        float haa_p = 0.0f;
        if (valid_r && lane < 16) {
            float ui = s_u[warp_id][lane];
            float hui = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) hui = fmaf(s_H16[lane][c0 + m], s_u[warp_id][m], hui);
            haa_p = ui * hui;
        }
        float haa = warp_sum(haa_p);

        int ls_old = __shfl_sync(0xffffffff, ls_lane, l0);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0) {
            float fd = (float)dls;
            if (lane == l0 || lane == l0 + 1) {
                ls_lane += dls;
                db_lane = d_r * (0.5f + (float)ls_lane) * 0.25f;
                int loc = (lane & 1) * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float dl = fd * s_u[warp_id][loc + c];
                    w[c] += dl; dw[c] += dl;
                }
            }
            for (int i = 0; i < 16; ++i) {
                float dl = fd * s_u[warp_id][i];
                if (dl != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                }
            }
        }
        __syncthreads();
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        float sc_f = (0.5f + (float)ls_lane) * 0.25f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * cmag[c] * sgn[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        unsigned char sbits = 0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + u_sb[c] * dd;
            if (sgn[c] < 0.0f) sbits |= (unsigned char)(1u << c);
        }
        long long g_off = (r64 * n_sb + sb_idx) * 32 + lane;
        qidx_all[g_off]  = (unsigned short)qidx;
        signs_all[g_off] = sbits;
        if ((lane & 1) == 0) ls_all[(r64 * n_sb + sb_idx) * 16 + sb16] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// =========================================================================
// PART B4: IQ3_XXS v3.2 CD Kernel (__launch_bounds__(256, 2) + sign polish)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq3xxs_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned char* __restrict__ qidx_all,
    unsigned char* __restrict__ sidx_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const unsigned int* __restrict__ d_grid,
    const unsigned char* __restrict__ d_ksigns,
    int d_out, int d_in, int sb_idx, int n_sb, int polish_signs,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid_soa[4][256];
    __shared__ unsigned char s_ksigns[128];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_EL[WARPS][16];
    __shared__ float s_EH[WARPS][16];
    __shared__ float s_CH[WARPS][4][16];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    {
        unsigned int v = d_grid[tid];
        s_grid_soa[0][tid] = (unsigned char)(v & 0xFFu);
        s_grid_soa[1][tid] = (unsigned char)((v >> 8) & 0xFFu);
        s_grid_soa[2][tid] = (unsigned char)((v >> 16) & 0xFFu);
        s_grid_soa[3][tid] = (unsigned char)(v >> 24);
        if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    }
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cmag[8], sgn[8];
    int q0 = 0, q1 = 0, sidx = 0, ls_lane = 0;
    float d_r = 0.0f, db_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        long long q_off = (r64 * n_sb + sb_idx) * 64 + lane * 2;
        long long s_off = (r64 * n_sb + sb_idx) * 32 + lane;
        long long l_off = (r64 * n_sb + sb_idx) * 8  + sb32;

        q0 = (int)qidx_all[q_off];
        q1 = (int)qidx_all[q_off + 1];
        sidx = (int)sidx_all[s_off];
        ls_lane = (int)ls_all[l_off];
        d_r = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (0.5f + (float)ls_lane) * 0.5f;

        unsigned char smask = s_ksigns[sidx];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            cmag[c]     = (float)s_grid_soa[c][q0];
            cmag[c + 4] = (float)s_grid_soa[c][q1];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sgn[c] = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]   = db_lane * cmag[c] * sgn[c];
            g[c]   = g_ptr[c];
            dw[c]  = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int base  = owner * 8;
            const int rloc  = g_loc * 8;
            const float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            for (int spass = 0; spass < 2; ++spass) {
                const int old_sidx = __shfl_sync(0xffffffff, sidx, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_bufA[warp_id][j] = g[j];
                        s_bufB[warp_id][j] = w[j];
                        s_bufC[warp_id][j] = cmag[j];
                    }
                }
                __syncwarp();

                if (valid_r && lane < 8 && db_grp > 1e-12f) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) hw = fmaf(s_H16[rloc + lane][base + n], s_bufB[warp_id][n], hw);
                    float g0 = s_bufA[warp_id][lane] - hw;
                    float ui = db_grp * s_bufC[warp_id][lane];
                    s_bufA[warp_id][lane] = 2.0f * g0 * ui;
                    #pragma unroll
                    for (int j = lane + 1; j < 8; ++j) {
                        float uj = db_grp * s_bufC[warp_id][j];
                        s_Q8[warp_id][lane][j] = 2.0f * ui * uj * s_H16[rloc + lane][base + j];
                    }
                }
                __syncwarp();

                float best_ssc = 1e30f;
                int best_sidx  = old_sidx;
                float my_old_ssc = 1e30f;
                BUILD_AND_SEARCH_NIBBLE_SIGN_LUT(best_ssc, best_sidx, my_old_ssc, old_sidx);

                const float old_ssc = __shfl_sync(0xffffffff, my_old_ssc, old_sidx & 31);
                warp_argmin(best_ssc, best_sidx);

                int s_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_sidx != sidx && best_ssc < old_ssc - 1e-12f) {
                    sidx = best_sidx;
                    unsigned char mask = s_ksigns[sidx];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float ns = ((mask >> j) & 1) ? -1.0f : 1.0f;
                        float nw = db_lane * cmag[j] * ns;
                        float dl = nw - w[j];
                        sgn[j] = ns; w[j] = nw; dw[j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    s_changed = 1;
                }
                s_changed = __shfl_sync(0xffffffff, s_changed, owner);
                if (valid_r && s_changed) {
                    __syncwarp();
                    for (int j = 0; j < 8; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
                if (spass == 1) break;

                int any_q_changed = 0;
                #pragma unroll
            for (int qhalf = 0; qhalf < 2; ++qhalf) {
                    const int qoff = qhalf * 4;
                    const int old_q = __shfl_sync(0xffffffff, qhalf == 0 ? q0 : q1, owner);
                    if (valid_r && lane == owner) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s_bufA[warp_id][j] = g[qoff + j];
                            s_bufB[warp_id][j] = w[qoff + j];
                            s_bufC[warp_id][j] = sgn[qoff + j];
                        }
                    }
                    __syncwarp();

                    float g0q = 0.0f;
                    if (valid_r && lane < 4) {
                        float hw = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) hw = fmaf(s_H16[rloc + qoff + lane][base + qoff + m], s_bufB[warp_id][m], hw);
                        g0q = s_bufA[warp_id][lane] - hw;
                    }
                    __syncwarp();
                    if (valid_r && lane < 4) s_bufA[warp_id][4 + lane] = g0q;
                    __syncwarp();

                    float best_qsc = 1e30f;
                    int best_qidx = old_q;
                    float my_old_qsc = 1e30f;
                    if (valid_r && db_grp > 1e-12f) {
                        float s0 = s_bufC[warp_id][0], s1 = s_bufC[warp_id][1];
                        float s2 = s_bufC[warp_id][2], s3 = s_bufC[warp_id][3];
                        float db2 = db_grp * db_grp;
                        float a0 = 2.0f * db_grp * s0 * s_bufA[warp_id][4];
                        float a1 = 2.0f * db_grp * s1 * s_bufA[warp_id][5];
                        float a2 = 2.0f * db_grp * s2 * s_bufA[warp_id][6];
                        float a3 = 2.0f * db_grp * s3 * s_bufA[warp_id][7];

                        int r_0 = rloc + qoff, c_0 = base + qoff;
                        float q00 = db2 * s_H16[r_0 + 0][c_0 + 0];
                        float q11 = db2 * s_H16[r_0 + 1][c_0 + 1];
                        float q22 = db2 * s_H16[r_0 + 2][c_0 + 2];
                        float q33 = db2 * s_H16[r_0 + 3][c_0 + 3];
                        float q01 = 2.0f * db2 * s0 * s1 * s_H16[r_0 + 0][c_0 + 1];
                        float q02 = 2.0f * db2 * s0 * s2 * s_H16[r_0 + 0][c_0 + 2];
                        float q03 = 2.0f * db2 * s0 * s3 * s_H16[r_0 + 0][c_0 + 3];
                        float q12 = 2.0f * db2 * s1 * s2 * s_H16[r_0 + 1][c_0 + 2];
                        float q13 = 2.0f * db2 * s1 * s3 * s_H16[r_0 + 1][c_0 + 3];
                        float q23 = 2.0f * db2 * s2 * s3 * s_H16[r_0 + 2][c_0 + 3];

                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            int idx = t * 32 + lane;
                            float c0 = (float)s_grid_soa[0][idx];
                            float c1 = (float)s_grid_soa[1][idx];
                            float c2 = (float)s_grid_soa[2][idx];
                            float c3 = (float)s_grid_soa[3][idx];
                            float sc = c0 * (a0 + q00 * c0 + q01 * c1 + q02 * c2 + q03 * c3)
                                     + c1 * (a1 + q11 * c1 + q12 * c2 + q13 * c3)
                                     + c2 * (a2 + q22 * c2 + q23 * c3)
                                     + c3 * (a3 + q33 * c3);
                            if (idx == old_q) my_old_qsc = sc;
                            if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                        }
                    }
                    const float old_qsc = __shfl_sync(0xffffffff, my_old_qsc, old_q & 31);
                    warp_argmin(best_qsc, best_qidx);

                    int q_changed = 0;
                    if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != old_q && best_qsc < old_qsc - 1e-12f) {
                        if (qhalf == 0) q0 = best_qidx; else q1 = best_qidx;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float nc = (float)s_grid_soa[j][best_qidx];
                            float nw = db_lane * nc * sgn[qoff + j];
                            float dl = nw - w[qoff + j];
                            cmag[qoff + j] = nc; w[qoff + j] = nw; dw[qoff + j] += dl;
                            s_bufB[warp_id][j] = dl;
                        }
                        q_changed = 1;
                    }
                    q_changed = __shfl_sync(0xffffffff, q_changed, owner);
                    if (valid_r && q_changed) {
                        __syncwarp();
                        for (int j = 0; j < 4; ++j) {
                            float dl = s_bufB[warp_id][j];
                            if (dl != 0.0f) {
                                #pragma unroll
                                for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + qoff + j][col_base + c], dl, g[c]);
                            }
                        }
                    }
                    __syncwarp();
                    any_q_changed |= q_changed;
                }
                if (!polish_signs || !any_q_changed) break;
            }
        }
        __syncthreads();
    }

    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;
        float ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = 0.5f * d_r * cmag[c] * sgn[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        // Part 1 #8: Stage only the 32x32 diagonal Hessian tile (1024 floats vs 8192 floats)
        float* s_H32 = &s_H16[0][0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row32 = k * 8 + warp_id;
            s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
        }
        __syncthreads();
        float hu_lane = 0.0f;
        if (valid_r) {
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) hu_lane = fmaf(s_H32[i * 32 + lane], s_u[warp_id][i], hu_lane);
        }
        float haa = warp_sum(valid_r ? (s_u[warp_id][lane] * hu_lane) : 0.0f);
        __syncthreads();

        int ls_old = __shfl_sync(0xffffffff, ls_lane, l_start);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0 && sb32 == sb) {
            ls_lane += dls;
            db_lane = d_r * (0.5f + (float)ls_lane) * 0.5f;
            int loc = (lane & 3) * 8;
            float fd = (float)dls;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fd * s_u[warp_id][loc + c];
                w[c] += dl; dw[c] += dl;
            }
        }
        if (__syncthreads_or(valid_r && dls != 0)) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && dls != 0) {
                    float fd = (float)dls;
                    for (int i = 0; i < 16; ++i) {
                        float dl = fd * s_u[warp_id][half * 16 + i];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        float sc_f = (0.5f + (float)ls_lane) * 0.5f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * cmag[c] * sgn[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) d_ptr[c] = dw[c] + u_sb[c] * dd;
        long long q_off = (r64 * n_sb + sb_idx) * 64 + lane * 2;
        qidx_all[q_off]     = (unsigned char)q0;
        qidx_all[q_off + 1] = (unsigned char)q1;
        sidx_all[(r64 * n_sb + sb_idx) * 32 + lane] = (unsigned char)sidx;
        if ((lane & 3) == 0) ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// =========================================================================
// PART B5: IQ3_S v3.2 CD Kernel (__launch_bounds__(256, 2) -> 0 spills!)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq3s_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned short* __restrict__ qidx_all,
    unsigned char* __restrict__ signs_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const unsigned int* __restrict__ d_grid,
    int d_out, int d_in, int sb_idx, int n_sb,
    const unsigned short* shortlist, const float* radii,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid_soa[4][512];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        int idx = tid + t * 256;
        unsigned int v = d_grid[idx];
        s_grid_soa[0][idx] = (unsigned char)(v & 0xFFu);
        s_grid_soa[1][idx] = (unsigned char)((v >> 8) & 0xFFu);
        s_grid_soa[2][idx] = (unsigned char)((v >> 16) & 0xFFu);
        s_grid_soa[3][idx] = (unsigned char)(v >> 24);
    }
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8], cmag[8], sgn[8];
    int q0 = 0, q1 = 0, ls_lane = 0;
    float d_r = 0.0f, db_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        long long q_off = (r64 * n_sb + sb_idx) * 64 + lane * 2;
        q0 = (int)qidx_all[q_off];
        q1 = (int)qidx_all[q_off + 1];
        unsigned char smask = signs_all[(r64 * n_sb + sb_idx) * 32 + lane];
        ls_lane = (int)ls_all[(r64 * n_sb + sb_idx) * 8 + sb32];
        d_r = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (1.0f + 2.0f * (float)ls_lane);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            cmag[c]     = (float)s_grid_soa[c][q0];
            cmag[c + 4] = (float)s_grid_soa[c][q1];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sgn[c] = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]   = db_lane * cmag[c] * sgn[c];
            g[c]   = g_ptr[c];
            dw[c]  = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int base  = owner * 8;
            const int rloc  = g_loc * 8;
            float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            int s_changed = 0;
            if (valid_r && lane == owner && db_grp > 1e-12f) {
                float dl_acc[8] = {0,0,0,0,0,0,0,0};
                for (int pass = 0; pass < 2; ++pass) {
                    int any_p = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float dl = -2.0f * w[j];
                        float dL = dl * (2.0f * g[j] + dl * s_H16[rloc + j][base + j]);
                        if (dL < 0.0f) {
                            sgn[j] = -sgn[j]; w[j] = -w[j];
                            dw[j] += dl; dl_acc[j] += dl;
                            s_changed = 1; any_p = 1;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) g[m] = fmaf(s_H16[rloc + j][base + m], dl, g[m]);
                        }
                    }
                    if (!any_p) break;
                }
                if (s_changed) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_bufB[warp_id][j] = dl_acc[j];
                }
            }
            s_changed = __shfl_sync(0xffffffff, s_changed, owner);
            __syncwarp();
            if (valid_r && s_changed && lane != owner) {
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();

            #pragma unroll
            for (int qhalf = 0; qhalf < 2; ++qhalf) {
                const int qoff = qhalf * 4;
                const int old_q = __shfl_sync(0xffffffff, qhalf == 0 ? q0 : q1, owner);
                if (valid_r && lane == owner) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s_bufA[warp_id][j] = g[qoff + j];
                        s_bufB[warp_id][j] = w[qoff + j];
                        s_bufC[warp_id][j] = sgn[qoff + j];
                    }
                }
                __syncwarp();

                float g0q = 0.0f;
                if (valid_r && lane < 4) {
                    float hw = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) hw = fmaf(s_H16[rloc + qoff + lane][base + qoff + m], s_bufB[warp_id][m], hw);
                    g0q = s_bufA[warp_id][lane] - hw;
                }
                __syncwarp();
                if (valid_r && lane < 4) s_bufA[warp_id][4 + lane] = g0q;
                __syncwarp();

                float best_qsc = 1e30f;
                int best_qidx = old_q;
                float my_old_qsc = 1e30f;
                if (valid_r && db_grp > 1e-12f) {
                    float s0 = s_bufC[warp_id][0], s1 = s_bufC[warp_id][1];
                    float s2 = s_bufC[warp_id][2], s3 = s_bufC[warp_id][3];
                    float db2 = db_grp * db_grp;
                    float a0 = 2.0f * db_grp * s0 * s_bufA[warp_id][4];
                    float a1 = 2.0f * db_grp * s1 * s_bufA[warp_id][5];
                    float a2 = 2.0f * db_grp * s2 * s_bufA[warp_id][6];
                    float a3 = 2.0f * db_grp * s3 * s_bufA[warp_id][7];

                    int r_0 = rloc + qoff, c_0 = base + qoff;
                    float q00 = db2 * s_H16[r_0 + 0][c_0 + 0];
                    float q11 = db2 * s_H16[r_0 + 1][c_0 + 1];
                    float q22 = db2 * s_H16[r_0 + 2][c_0 + 2];
                    float q33 = db2 * s_H16[r_0 + 3][c_0 + 3];
                    float q01 = 2.0f * db2 * s0 * s1 * s_H16[r_0 + 0][c_0 + 1];
                    float q02 = 2.0f * db2 * s0 * s2 * s_H16[r_0 + 0][c_0 + 2];
                    float q03 = 2.0f * db2 * s0 * s3 * s_H16[r_0 + 0][c_0 + 3];
                    float q12 = 2.0f * db2 * s1 * s2 * s_H16[r_0 + 1][c_0 + 2];
                    float q13 = 2.0f * db2 * s1 * s3 * s_H16[r_0 + 1][c_0 + 3];
                    float q23 = 2.0f * db2 * s2 * s3 * s_H16[r_0 + 2][c_0 + 3];

                    IQ3Metric metric = {make_float4(a0,a1,a2,a3),make_float4(q00,q11,q22,q33),
                                         q01,q02,q03,q12,q13,q23};
                    my_old_qsc = metric.packed(d_grid[old_q]);
                    bool done = false;
                    if (shortlist) {
                        float4 x;
                        float distance;
                        int bucket = metric.locate(x,distance);
                        best_qidx = shortlist[bucket*32+lane];
                        best_qsc = metric.packed(d_grid[best_qidx]);
                        warp_argmin(best_qsc,best_qidx);
                        done = metric.certified(x,radii[bucket]-distance,best_qsc);
                    }
                    if (!done) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) {
                            int idx = t*32+lane;
                            float score = metric.score(s_grid_soa[0][idx],s_grid_soa[1][idx],
                                                       s_grid_soa[2][idx],s_grid_soa[3][idx]);
                            if (score < best_qsc || (score == best_qsc && idx < best_qidx)) {
                                best_qsc=score;
                                best_qidx=idx;
                            }
                        }
                        warp_argmin(best_qsc,best_qidx);
                    }
                }
                const float old_qsc = my_old_qsc;

                int q_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != old_q && best_qsc < old_qsc - 1e-12f) {
                    if (qhalf == 0) q0 = best_qidx; else q1 = best_qidx;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float nc = (float)s_grid_soa[j][best_qidx];
                        float nw = db_lane * nc * sgn[qoff + j];
                        float dl = nw - w[qoff + j];
                        cmag[qoff + j] = nc; w[qoff + j] = nw; dw[qoff + j] += dl;
                        s_bufB[warp_id][j] = dl;
                    }
                    q_changed = 1;
                }
                q_changed = __shfl_sync(0xffffffff, q_changed, owner);
                if (valid_r && q_changed) {
                    __syncwarp();
                    for (int j = 0; j < 4; ++j) {
                        float dl = s_bufB[warp_id][j];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + qoff + j][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;
        float ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = 2.0f * d_r * cmag[c] * sgn[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        // Part 1 #8: Stage only the 32x32 diagonal Hessian tile (1024 floats vs 8192 floats)
        float* s_H32 = &s_H16[0][0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row32 = k * 8 + warp_id;
            s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
        }
        __syncthreads();
        float hu_lane = 0.0f;
        if (valid_r) {
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) hu_lane = fmaf(s_H32[i * 32 + lane], s_u[warp_id][i], hu_lane);
        }
        float haa = warp_sum(valid_r ? (s_u[warp_id][lane] * hu_lane) : 0.0f);
        __syncthreads();

        int ls_old = __shfl_sync(0xffffffff, ls_lane, l_start);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0 && sb32 == sb) {
            ls_lane += dls;
            db_lane = d_r * (1.0f + 2.0f * (float)ls_lane);
            int loc = (lane & 3) * 8;
            float fd = (float)dls;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fd * s_u[warp_id][loc + c];
                w[c] += dl; dw[c] += dl;
            }
        }
        if (__syncthreads_or(valid_r && dls != 0)) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && dls != 0) {
                    float fd = (float)dls;
                    for (int i = 0; i < 16; ++i) {
                        float dl = fd * s_u[warp_id][half * 16 + i];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        float sc_f = 1.0f + 2.0f * (float)ls_lane;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * cmag[c] * sgn[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        unsigned char sbits = 0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + u_sb[c] * dd;
            if (sgn[c] < 0.0f) sbits |= (unsigned char)(1u << c);
        }
        long long q_off = (r64 * n_sb + sb_idx) * 64 + lane * 2;
        qidx_all[q_off]     = (unsigned short)q0;
        qidx_all[q_off + 1] = (unsigned short)q1;
        signs_all[(r64 * n_sb + sb_idx) * 32 + lane] = sbits;
        if ((lane & 3) == 0) ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// =========================================================================
// PART B6: IQ4_XS v3.2 CD Kernel (Signed-d [-65504, +65504] + strict descent + skip)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void iq4xs_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned char* __restrict__ qidx_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    float* __restrict__ D_out,
    const float* __restrict__ d_kv4,
    int d_out, int d_in, int sb_idx, int n_sb,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ float s_kv[16];
    __shared__ float s_mid[15];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    if (tid < 16) s_kv[tid] = d_kv4[tid];
    __syncthreads();
    if (tid < 15) s_mid[tid] = 0.5f * (s_kv[tid] + s_kv[tid + 1]);
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8];
    int qi[8];
    int ls_lane = 32;
    float d_r = 0.0f, dl_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        ls_lane = (int)ls_all[(r64 * n_sb + sb_idx) * 8 + sb32];
        d_r = d_all[r64 * n_sb + sb_idx];
        dl_lane = d_r * (float)(ls_lane - 32);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            qi[c] = (int)q_ptr[c];
            w[c]  = dl_lane * s_kv[qi[c]];
            g[c]  = g_ptr[c];
            dw[c] = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            #pragma unroll
            for (int off = 0; off < 8; ++off) {
                const int i = g_loc * 8 + off;
                const int k = r0 + i;
                float delta = 0.0f;

                if (valid_r && lane == owner && fabsf(dl_lane) > 1e-12f) {
                    float h_kk = s_H16[i][k];
                    if (h_kk > 1e-12f) {
                        float w_opt = w[off] - g[off] / h_kk;
                        float t = w_opt / dl_lane;
                        int best_q = 0;
                        if (t > s_mid[7])          best_q += 8;
                        if (t > s_mid[best_q + 3]) best_q += 4;
                        if (t > s_mid[best_q + 1]) best_q += 2;
                        if (t > s_mid[best_q])     best_q += 1;
                        if (best_q != qi[off]) {
                            float w_new = dl_lane * s_kv[best_q];
                            float cand_d = w_new - w[off];
                            if (cand_d * (2.0f * g[off] + cand_d * h_kk) < 0.0f) {
                                delta = cand_d;
                                qi[off] = best_q;
                                w[off]  = w_new;
                                dw[off] += delta;
                            }
                        }
                    }
                }
                delta = __shfl_sync(0xffffffff, delta, owner);
                if (valid_r && delta != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], delta, g[c]);
                }
            }
        }
        __syncthreads();
    }

    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;
        float ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = d_r * s_kv[qi[c]];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        float* s_H32 = &s_H16[0][0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row32 = k * 8 + warp_id;
            s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
        }
        __syncthreads();
        float hu_lane = 0.0f;
        if (valid_r) {
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) hu_lane = fmaf(s_H32[i * 32 + lane], s_u[warp_id][i], hu_lane);
        }
        float haa = warp_sum(valid_r ? (s_u[warp_id][lane] * hu_lane) : 0.0f);
        __syncthreads();

        int ls_old = __shfl_sync(0xffffffff, ls_lane, l_start);
        int dls = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int ls_new = (int)fminf(63.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
            float fd = (float)(ls_new - ls_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
        }
        dls = __shfl_sync(0xffffffff, dls, 0);

        if (valid_r && dls != 0 && sb32 == sb) {
            ls_lane += dls;
            dl_lane = d_r * (float)(ls_lane - 32);
            int loc = (lane & 3) * 8;
            float fd = (float)dls;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fd * s_u[warp_id][loc + c];
                w[c] += dl; dw[c] += dl;
            }
        }
        if (__syncthreads_or(valid_r && dls != 0)) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && dls != 0) {
                    float fd = (float)dls;
                    for (int i = 0; i < 16; ++i) {
                        float dl = fd * s_u[warp_id][half * 16 + i];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        float sc_f = (float)(ls_lane - 32);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * s_kv[qi[c]];
            s_u[warp_id][col_base + c] = u_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
        }
    }
    float ga = warp_sum(ga_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ui = s_u[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
    }
    float haa = warp_sum(haa_p);

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(-65504.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + u_sb[c] * dd;
            q_ptr[c] = (unsigned char)qi[c];
        }
        if ((lane & 3) == 0) ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// Fused Multi-Sweep Single-Superblock (H24) IQ4_XS Kernel (zero-spill 1-reg ls_lane/dl_lane!):
// Runs ALL `n_sweeps` in ONE launch with 0 baddbmm_, 0 clones, 0 .item() syncs, and in-register early exit!
extern "C" __global__ __launch_bounds__(256, 2) void iq4xs_single_sb_multisweep_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned char* __restrict__ qidx_all,
    unsigned char* __restrict__ ls_all,
    float* __restrict__ d_all,
    const float* __restrict__ d_kv4,
    int d_out, int n_sweeps,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ float s_kv[16];
    __shared__ float s_mid[15];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (!__syncthreads_or(valid_r)) return;

    if (tid < 16) s_kv[tid] = d_kv4[tid];
    __syncthreads();
    if (tid < 15) s_mid[tid] = 0.5f * (s_kv[tid] + s_kv[tid + 1]);
    __syncthreads();

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8];
    int qi[8];
    int ls_lane = 32;
    float d_r = 0.0f, dl_lane = 0.0f;
    const bool init_valid = valid_r;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * 256 + col_base;
        const unsigned char* q_ptr = qidx_all + r64 * 256 + col_base;
        ls_lane = (int)ls_all[r64 * 8 + sb32];
        d_r = d_all[r64];
        dl_lane = d_r * (float)(ls_lane - 32);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            qi[c] = (int)q_ptr[c];
            w[c]  = dl_lane * s_kv[qi[c]];
            g[c]  = g_ptr[c];
        }
    }

    for (int sw = 0; sw < n_sweeps; ++sw) {
        int moved = 0;
        for (int tile = 0; tile < 16; ++tile) {
            const int r0 = tile * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();

            for (int g_loc = 0; g_loc < 2; ++g_loc) {
                const int owner = tile * 2 + g_loc;
                #pragma unroll
                for (int off = 0; off < 8; ++off) {
                    const int i = g_loc * 8 + off;
                    const int k = r0 + i;
                    float delta = 0.0f;

                    if (valid_r && lane == owner && fabsf(dl_lane) > 1e-12f) {
                        float h_kk = s_H16[i][k];
                        if (h_kk > 1e-12f) {
                            float w_opt = w[off] - g[off] / h_kk;
                            float t = w_opt / dl_lane;
                            int best_q = 0;
                            if (t > s_mid[7])          best_q += 8;
                            if (t > s_mid[best_q + 3]) best_q += 4;
                            if (t > s_mid[best_q + 1]) best_q += 2;
                            if (t > s_mid[best_q])     best_q += 1;
                            if (best_q != qi[off]) {
                                float w_new = dl_lane * s_kv[best_q];
                                float cand_d = w_new - w[off];
                                if (cand_d * (2.0f * g[off] + cand_d * h_kk) < 0.0f) {
                                    delta = cand_d;
                                    qi[off] = best_q;
                                    w[off]  = w_new;
                                    moved = 1;
                                }
                            }
                        }
                    }
                    delta = __shfl_sync(0xffffffff, delta, owner);
                    if (valid_r && delta != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], delta, g[c]);
                    }
                }
            }
            __syncthreads();
        }

        for (int sb = 0; sb < 8; ++sb) {
            const int c0 = sb * 32;
            const int l_start = sb * 4;
            float ga_p = 0.0f;
            if (valid_r && sb32 == sb) {
                int loc = (lane & 3) * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float uj = d_r * s_kv[qi[c]];
                    s_u[warp_id][loc + c] = uj;
                    ga_p = fmaf(uj, g[c], ga_p);
                }
            }
            float ga = warp_sum(ga_p);
            __syncwarp();

            float* s_H32 = &s_H16[0][0];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int row32 = k * 8 + warp_id;
                s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
            }
            __syncthreads();
            float hu_lane = 0.0f;
            if (valid_r) {
                #pragma unroll 8
                for (int i = 0; i < 32; ++i) hu_lane = fmaf(s_H32[i * 32 + lane], s_u[warp_id][i], hu_lane);
            }
            float haa = warp_sum(valid_r ? (s_u[warp_id][lane] * hu_lane) : 0.0f);
            __syncthreads();

            int ls_old = __shfl_sync(0xffffffff, ls_lane, l_start);
            int dls = 0;
            if (valid_r && lane == 0 && haa > 1e-12f) {
                int ls_new = (int)fminf(63.0f, fmaxf(0.0f, rintf((float)ls_old - ga / haa)));
                float fd = (float)(ls_new - ls_old);
                if (2.0f * fd * ga + fd * fd * haa < 0.0f) dls = ls_new - ls_old;
            }
            dls = __shfl_sync(0xffffffff, dls, 0);

            if (valid_r && dls != 0) {
                moved = 1;
                if (sb32 == sb) {
                    ls_lane += dls;
                    dl_lane = d_r * (float)(ls_lane - 32);
                    int loc = (lane & 3) * 8;
                    float fd = (float)dls;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) w[c] += fd * s_u[warp_id][loc + c];
                }
            }
            if (__syncthreads_or(valid_r && dls != 0)) {
                for (int half = 0; half < 2; ++half) {
                    const int r0 = c0 + half * 16;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                    __syncthreads();
                    if (valid_r && dls != 0) {
                        float fd = (float)dls;
                        for (int i = 0; i < 16; ++i) {
                            float dl = fd * s_u[warp_id][half * 16 + i];
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        float u_sb[8];
        float ga_p = 0.0f;
        if (valid_r) {
            float sc_f = (float)(ls_lane - 32);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                u_sb[c] = sc_f * s_kv[qi[c]];
                s_u[warp_id][col_base + c] = u_sb[c];
                ga_p = fmaf(u_sb[c], g[c], ga_p);
            }
        }
        float ga = warp_sum(ga_p);
        __syncwarp();

        float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int tile = 0; tile < 16; ++tile) {
            const int r0 = tile * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            if (valid_r) {
                for (int i = 0; i < 16; ++i) {
                    float ui = s_u[warp_id][r0 + i];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) hu_c[c] = fmaf(s_H16[i][col_base + c], ui, hu_c[c]);
                }
            }
            __syncthreads();
        }
        float haa_p = 0.0f;
        if (valid_r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
        }
        float haa = warp_sum(haa_p);

        float dd = 0.0f;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            float d_cand = round_fp16(fminf(65504.0f, fmaxf(-65504.0f, d_r - ga / haa)));
            float td = d_cand - d_r;
            if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; moved = 1; }
        }
        dd = __shfl_sync(0xffffffff, dd, 0);
        if (valid_r && dd != 0.0f) {
            dl_lane = d_r * (float)(ls_lane - 32);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                w[c] += u_sb[c] * dd;
                g[c] = fmaf(hu_c[c], dd, g[c]);
            }
        }

        if (sw + 1 < n_sweeps) {
            bool warp_moved = (__any_sync(0xffffffff, moved) != 0);
            valid_r = valid_r && warp_moved;
            if (!__syncthreads_or(valid_r)) break;
        }
    }

    if (init_valid) {
        unsigned char* q_ptr = qidx_all + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) q_ptr[c] = (unsigned char)qi[c];
        if ((lane & 3) == 0) ls_all[r64 * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64] = d_r;
    }
}

// =========================================================================
// PART B7: Q4_K v3.2 CD Kernel (__launch_bounds__(256, 2) -> 0 spills!)
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void q4k_superblock_cd_v3(
    const float* __restrict__ H_sb,
    const float* __restrict__ G_all,
    unsigned char* __restrict__ qidx_all,
    unsigned char* __restrict__ sc_all,
    unsigned char* __restrict__ m_all,
    float* __restrict__ d_all,
    float* __restrict__ dm_all,
    float* __restrict__ D_out,
    int d_out, int d_in, int sb_idx, int n_sb,
    const unsigned char* __restrict__ active_rows
) {
    __shared__ float s_H16[16][260];
    __shared__ float s_u[WARPS][256];
    __shared__ float s_v[WARPS][256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool in_bounds = (r < d_out);
    H_sb += (long long)blockIdx.y * 256 * 256;
    const long long r64 = (long long)blockIdx.y * d_out + r;
    const bool valid_r = in_bounds && (!active_rows || active_rows[r64] != 0);
    if (active_rows) {
        if (in_bounds && !valid_r) {
            float* d_ptr = D_out + r64 * 256 + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) d_ptr[c] = 0.0f;
        }
        if (!__syncthreads_or(valid_r)) return;
    }
    const long long col_off = (long long)sb_idx * 256;

    const int sb32 = lane >> 2;
    const int col_base = lane * 8;
    float g[8], w[8], dw[8];
    int qi[8];
    int sc_lane = 0, m_lane = 0;
    float d_r = 0.0f, dm_r = 0.0f, dl_lane = 0.0f, ml_lane = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        sc_lane = (int)sc_all[(r64 * n_sb + sb_idx) * 8 + sb32];
        m_lane  = (int)m_all[(r64 * n_sb + sb_idx) * 8 + sb32];
        d_r     = d_all[r64 * n_sb + sb_idx];
        dm_r    = dm_all[r64 * n_sb + sb_idx];
        dl_lane = d_r * (float)sc_lane;
        ml_lane = dm_r * (float)m_lane;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            g[c]  = g_ptr[c];
            qi[c] = (int)q_ptr[c];
            w[c]  = dl_lane * (float)qi[c] - ml_lane;
            dw[c] = 0.0f;
        }
    }

    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            #pragma unroll
            for (int off = 0; off < 8; ++off) {
                const int i = g_loc * 8 + off;
                const int k = r0 + i;
                float delta = 0.0f;
                if (valid_r && lane == owner && dl_lane > 1e-12f) {
                    float hkk = s_H16[i][k];
                    if (hkk > 1e-12f) {
                        float w_opt = w[off] - g[off] / hkk;
                        int q_new = (int)fminf(15.0f, fmaxf(0.0f, rintf((w_opt + ml_lane) / dl_lane)));
                        if (q_new != qi[off]) {
                            float w_new = dl_lane * (float)q_new - ml_lane;
                            float cand_d = w_new - w[off];
                            if (cand_d * (2.0f * g[off] + cand_d * hkk) < 0.0f) {
                                delta = cand_d; qi[off] = q_new; w[off] = w_new; dw[off] += delta;
                            }
                        }
                    }
                }
                delta = __shfl_sync(0xffffffff, delta, owner);
                if (valid_r && delta != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], delta, g[c]);
                }
            }
        }
        __syncthreads();
    }

    // Step 2: Exact 2x2 joint 6-bit (sc, m) in {0..63} solve per 32-weight sub-block
    for (int sb = 0; sb < 8; ++sb) {
        const int c0 = sb * 32;
        const int l_start = sb * 4;

        float ga_p = 0.0f, gb_p = 0.0f;
        if (valid_r && sb32 == sb) {
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = d_r * (float)qi[c];
                s_u[warp_id][loc + c] = uj;
                ga_p = fmaf(uj, g[c], ga_p);
                gb_p = fmaf(-dm_r, g[c], gb_p);
            }
        }
        float ga = warp_sum(ga_p);
        float gb = warp_sum(gb_p);
        __syncwarp();

        float* s_H32 = &s_H16[0][0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row32 = k * 8 + warp_id;
            s_H32[row32 * 32 + lane] = H_sb[(c0 + row32) * 256 + (c0 + lane)];
        }
        __syncthreads();
        float hu_lane = 0.0f, h1_lane = 0.0f;
        if (valid_r) {
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                float h_entry = s_H32[i * 32 + lane];
                hu_lane = fmaf(h_entry, s_u[warp_id][i], hu_lane);
                h1_lane += h_entry;
            }
        }
        float u_lane = valid_r ? s_u[warp_id][lane] : 0.0f;
        float haa = warp_sum(u_lane * hu_lane);
        float hab = warp_sum((-dm_r * u_lane) * h1_lane);
        float hbb = warp_sum(valid_r ? (dm_r * dm_r * h1_lane) : 0.0f);
        __syncthreads();

        const int sc_old = __shfl_sync(0xffffffff, sc_lane, l_start);
        const int m_old  = __shfl_sync(0xffffffff, m_lane,  l_start);
        int best_dsc = 0, best_dm = 0;
        if (valid_r && lane == 0) {
            float da_c, db_c;
            solve_2x2_v3(ga, gb, haa, hbb, hab, da_c, db_c);
            float sc_u = (float)sc_old + da_c;
            float m_u  = (float)m_old  + db_c;
            float sc_t = fminf(63.0f, fmaxf(0.0f, sc_u));
            float m_t  = fminf(63.0f, fmaxf(0.0f, m_u));
            int sc_cands[2] = { (int)floorf(sc_t), (int)ceilf(sc_t) };
            int m_cands[2]  = { (int)floorf(m_t),  (int)ceilf(m_t)  };
            float best_dL = 0.0f;
            auto eval_sm = [&](int sc_c, int m_c) {
                float da = (float)(sc_c - sc_old);
                float db = (float)(m_c - m_old);
                float dL = 2.0f * (da * ga + db * gb) + da * da * haa + 2.0f * da * db * hab + db * db * hbb;
                if (dL < best_dL) { best_dL = dL; best_dsc = sc_c - sc_old; best_dm = m_c - m_old; }
            };
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    eval_sm(sc_cands[a], m_cands[b]);
            if (sc_u != sc_t && hbb > 1e-12f) {
                int sc_b = (int)sc_t;
                float da = (float)(sc_b - sc_old);
                float m_b = fminf(63.0f, fmaxf(0.0f, (float)m_old - (gb + hab * da) / hbb));
                eval_sm(sc_b, (int)floorf(m_b));
                eval_sm(sc_b, (int)ceilf(m_b));
            }
            if (m_u != m_t && haa > 1e-12f) {
                int m_b = (int)m_t;
                float db = (float)(m_b - m_old);
                float sc_b = fminf(63.0f, fmaxf(0.0f, (float)sc_old - (ga + hab * db) / haa));
                eval_sm((int)floorf(sc_b), m_b);
                eval_sm((int)ceilf(sc_b), m_b);
            }
        }
        best_dsc = __shfl_sync(0xffffffff, best_dsc, 0);
        best_dm  = __shfl_sync(0xffffffff, best_dm,  0);

        if (valid_r && (best_dsc != 0 || best_dm != 0) && sb32 == sb) {
            sc_lane += best_dsc; dl_lane = d_r * (float)sc_lane;
            m_lane  += best_dm;  ml_lane = dm_r * (float)m_lane;
            const int loc = (lane & 3) * 8;
            const float fsc = (float)best_dsc;
            const float fdm = (float)best_dm * (-dm_r);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fmaf(fsc, s_u[warp_id][loc + c], fdm);
                s_u[warp_id][loc + c] = dl;
                w[c] += dl; dw[c] += dl;
            }
        }
        if (__syncthreads_or(valid_r && (best_dsc != 0 || best_dm != 0))) {
            for (int half = 0; half < 2; ++half) {
                const int r0 = c0 + half * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
                __syncthreads();
                if (valid_r && (best_dsc != 0 || best_dm != 0)) {
                    for (int i = 0; i < 16; ++i) {
                        float dl = s_u[warp_id][half * 16 + i];
                        if (dl != 0.0f) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 3: Exact 2x2 joint FP16 super-block (d, dm) solve
    float u_sb[8];
    float v_sb = (float)m_lane;
    float ga_p = 0.0f, gb_p = 0.0f;
    if (valid_r) {
        const float sc_f = (float)sc_lane;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * (float)qi[c];
            s_u[warp_id][col_base + c] = u_sb[c];
            s_v[warp_id][col_base + c] = v_sb;
            ga_p = fmaf(u_sb[c], g[c], ga_p);
            gb_p = fmaf(-v_sb, g[c], gb_p);
        }
    }
    float ga = warp_sum(ga_p);
    float gb = warp_sum(gb_p);
    __syncwarp();

    float hu_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float hv_c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r) {
            for (int i = 0; i < 16; ++i) {
                float ur = s_u[warp_id][r0 + i];
                float vr = s_v[warp_id][r0 + i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float h = s_H16[i][col_base + c];
                    hu_c[c] = fmaf(h, ur, hu_c[c]);
                    hv_c[c] = fmaf(h, vr, hv_c[c]);
                }
            }
        }
        __syncthreads();
    }
    float haa_p = 0.0f, hbb_p = 0.0f, hab_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            haa_p = fmaf(u_sb[c], hu_c[c], haa_p);
            hbb_p = fmaf(v_sb, hv_c[c], hbb_p);
            hab_p = fmaf(-u_sb[c], hv_c[c], hab_p);
        }
    }
    float haa = warp_sum(haa_p);
    float hbb = warp_sum(hbb_p);
    float hab = warp_sum(hab_p);

    float dd = 0.0f, ddm = 0.0f;
    if (valid_r && lane == 0) {
        float dd_c, ddm_c;
        solve_2x2_v3(ga, gb, haa, hbb, hab, dd_c, ddm_c);
        float d_u = d_r + dd_c;
        float m_u = dm_r + ddm_c;
        float d_cl = fminf(65504.0f, fmaxf(0.0f, d_u));
        float m_cl = fminf(65504.0f, fmaxf(0.0f, m_u));
        float best_dL = 0.0f;
        float best_d = d_r, best_m = dm_r;
        auto eval_dm = [&](float dc, float mc) {
            float d_q = round_fp16(fminf(65504.0f, fmaxf(0.0f, dc)));
            float m_q = round_fp16(fminf(65504.0f, fmaxf(0.0f, mc)));
            float td = d_q - d_r, tdm = m_q - dm_r;
            float dL = 2.0f * (td * ga + tdm * gb) + td * td * haa + 2.0f * td * tdm * hab + tdm * tdm * hbb;
            if (dL < best_dL) { best_dL = dL; best_d = d_q; best_m = m_q; }
        };
        eval_dm(d_cl, m_cl);
        if (d_u != d_cl && hbb > 1e-12f) {
            float td = d_cl - d_r;
            eval_dm(d_cl, dm_r - (gb + hab * td) / hbb);
        }
        if (m_u != m_cl && haa > 1e-12f) {
            float tdm = m_cl - dm_r;
            eval_dm(d_r - (ga + hab * tdm) / haa, m_cl);
        }
        if (haa > 1e-12f) eval_dm(d_r - ga / haa, dm_r);
        if (hbb > 1e-12f) eval_dm(d_r, dm_r - gb / hbb);
        if (best_dL < 0.0f) { dd = best_d - d_r; ddm = best_m - dm_r; d_r = best_d; dm_r = best_m; }
    }
    dd  = __shfl_sync(0xffffffff, dd,  0);
    ddm = __shfl_sync(0xffffffff, ddm, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + u_sb[c] * dd - v_sb * ddm;
            q_ptr[c] = (unsigned char)qi[c];
        }
        if ((lane & 3) == 0) {
            sc_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)sc_lane;
            m_all[(r64 * n_sb + sb_idx) * 8 + sb32]  = (unsigned char)m_lane;
        }
        if (lane == 0) {
            d_all[r64 * n_sb + sb_idx]  = d_r;
            dm_all[r64 * n_sb + sb_idx] = dm_r;
        }
    }
}
'''


# ---------------------------------------------------------------------------
# Fast v3.2 Nine-Format Engine (Backward-compatible class name SM120FastEightFormatEngine)
# ---------------------------------------------------------------------------
def iq3_pareto_table(grid):
    """CSR of all coordinatewise nondominated codes for the diagonal initializer.

    For odd levels 1..15 the only distance ties occur at integers 2..14.
    Within each of 14 open intervals per axis, the eight distances have
    a fixed strict ordering. At boundaries the device takes the full search.
    Entry i*14**3 + j*14**2 + k*14 + l follows the CUDA coordinate order.
    """
    import numpy as np
    grid = np.asarray(grid)
    if (grid.shape != (512, 4) or not np.isin(grid, np.arange(1, 16, 2)).all()
            or len(np.unique(grid, axis=0)) != 512):
        raise ValueError("Expected the 512 distinct IQ3_S words on the odd grid")
    levels = np.arange(1, 16, 2)
    mid = np.arange(14) + 1.5  # also represents both unbounded outer intervals
    ranks = np.abs(mid[:, None] - levels).argsort(1).argsort(1)
    axes = grid.astype(np.int32) // 2
    cells = np.stack(np.unravel_index(np.arange(14**4), (14,)*4), axis=1)
    offsets = np.empty(len(cells)+1, dtype=np.int32)
    offsets[0] = 0
    words = []
    for start in range(0, len(cells), 256):
        bins = cells[start:start+256]
        pos = 0
        for axis in range(4):
            pos = 8*pos + ranks[bins[:, axis, None], axes[None, :, axis]]
        # Cumulative counts in rank space count all dominators including self.
        counts = np.zeros((len(bins), 4096), dtype=np.uint16)
        np.put_along_axis(counts, pos, 1, axis=1)
        cube = counts.reshape(-1, 8, 8, 8, 8)
        for dim in range(1, 5):
            np.cumsum(cube, axis=dim, out=cube, dtype=np.uint16)
        kept = np.take_along_axis(counts, pos, axis=1) == 1
        sizes = kept.sum(axis=1)
        if np.any(sizes == 0):
            raise RuntimeError("Empty IQ3_S frontier")
        offsets[start+1:start+len(bins)+1] = offsets[start] + sizes.cumsum()
        words.append(np.nonzero(kept)[1].astype(np.int16))
    return offsets, np.concatenate(words)


class SM120FastEightFormatEngine(f2.SM120EightFormatEngine):
    def __init__(self, device=torch.device("cuda")):
        super().__init__(device=device)
        iq1s_vals = load_iq1s_grid()
        i64_cpu = torch.tensor([x if x < (1 << 63) else x - (1 << 64) for x in iq1s_vals], dtype=torch.int64)
        self.d_grid1s_u64 = i64_cpu.to(device).contiguous()
        self.grid1s_f32 = i64_cpu.view(torch.int8).reshape(2048, 8).float().to(device).contiguous()
        _t1s = i64_cpu.view(torch.int8).reshape(2048, 8).to(torch.int32) + 1
        _lo_p = _t1s[:, 0] + 3 * (_t1s[:, 1] + 3 * (_t1s[:, 2] + 3 * _t1s[:, 3]))
        _hi_p = _t1s[:, 4] + 3 * (_t1s[:, 5] + 3 * (_t1s[:, 6] + 3 * _t1s[:, 7]))
        self.d_grid1s_pairs_u16 = (_lo_p | (_hi_p << 8)).to(torch.uint16).to(device).contiguous()

        self._grms_1s   = float((self.grid1s_f32 * self.grid1s_f32 + 0.125 * 0.125).mean().sqrt().item())
        self._grms_2xxs = float((self.grid2xxs_f32 * self.grid2xxs_f32).mean().sqrt().item())
        self._grms_2xs  = float((self.grid2xs_f32 * self.grid2xs_f32).mean().sqrt().item())
        self._grms_2s   = float((self.grid2s_f32 * self.grid2s_f32).mean().sqrt().item())
        self._grms_3xxs = float((self.grid3xxs_f32 * self.grid3xxs_f32).mean().sqrt().item())
        self._grms_3s   = float((self.grid3s_f32 * self.grid3s_f32).mean().sqrt().item())
        self._compile_v3_cubin()
        self.iq3_shortlist_enabled = True
        self._iq3_frontier = None
        # Distances are exact small integers. Store the radius to the first
        # excluded word, rounded conservatively downward.
        import numpy as np
        grid = self.grid3s_f32.cpu().numpy().astype(np.int32)
        odd = np.arange(1, 16, 2, dtype=np.int32)
        centers = np.stack(np.meshgrid(odd, odd, odd, odd, indexing="ij"), -1).reshape(-1,4)
        dist = (centers**2).sum(1)[:,None] + (grid**2).sum(1) - 2*(centers @ grid.T)
        order = np.argsort(dist, axis=1, kind="stable")
        nearest = np.ascontiguousarray(order[:,:32], dtype=np.int16)
        radii = np.sqrt(dist[np.arange(4096),order[:,32]]).astype(np.float32) - 1e-4
        self.iq3_indices = torch.from_numpy(nearest).to(device)
        self.iq3_radii = torch.from_numpy(radii).to(device)

    def _iq3_init_lookup_args(self):
        # Build once on first use. Stage 2 only unpacks and needs no table.
        if not self.iq3_shortlist_enabled:
            return [ctypes.c_uint64(0), ctypes.c_uint64(0)]
        if self._iq3_frontier is None:
            offsets, words = iq3_pareto_table(self.grid3s_f32.detach().cpu().numpy())
            self._iq3_frontier = tuple(torch.from_numpy(x).to(self.grid3s_f32.device)
                                       for x in (offsets, words))
        return [ctypes.c_uint64(x.data_ptr()) for x in self._iq3_frontier]

    def _iq3_lookup_args(self):
        return [ctypes.c_uint64(t.data_ptr() if self.iq3_shortlist_enabled else 0)
                for t in (self.iq3_indices, self.iq3_radii)]

    def _compile_v3_cubin(self):
        t0 = time.perf_counter()
        nvrtc = self.base_kernels.nvrtc
        cuda = self.base_kernels.cuda
        maj, minor = torch.cuda.get_device_capability(self.device)
        prog = ctypes.c_void_p()
        if not (nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), CUDA_V3_SRC.encode("utf-8"), b"gguf_v32.cu", 0, None, None
        ) == 0):
            raise RuntimeError("nvrtcCreateProgram failed")
        opts = (ctypes.c_char_p * 2)(f"--gpu-architecture=sm_{maj}{minor}".encode(), b"--use_fast_math")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            nvrtc.nvrtcGetProgramLog(prog, lbuf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC v3.2 compile error:\n{lbuf.value.decode('utf-8', 'replace')}")
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetCUBIN(prog, cbuf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.v3_mod = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            if not (cuda.cuModuleLoadData(ctypes.byref(self.v3_mod), ctypes.cast(cbuf, ctypes.c_void_p)) == 0):
                raise RuntimeError("cuModuleLoadData failed")
            names = [
                ("fn_fit_fields", b"fit_packed_fields"),
                ("fn_even_parity", b"search_even_parity"),
                ("fn_even_parity84", b"search_even_parity84"),
                ("fn_im_iq1s",   b"imatrix_search_iq1s"),
                ("fn_im_iq1s_lut", b"imatrix_search_iq1s_lut"),
                ("fn_im_q2k",    b"imatrix_q2k_subblocks"),
                ("fn_im_q4k",    b"imatrix_q4k_subblocks"),
                ("fn_rs_q2k",    b"imatrix_resnap_q2k"),
                ("fn_rs_q4k",    b"imatrix_resnap_q4k"),
                ("fn_im_8d_u8",  b"imatrix_search_8d_u8"),
                ("fn_im_8d_i16", b"imatrix_search_8d_i16"),
                ("fn_im_4d_u8",  b"imatrix_search_4d_u8"),
                ("fn_im_4d_i16", b"imatrix_search_4d_i16"),
                ("fn_im_iq4xs",  b"imatrix_search_iq4xs"),
                ("fn_iq1s_v3",   b"iq1s_superblock_cd_v3"),
                ("fn_iq2xxs_v3", b"iq2xxs_superblock_cd_v3"),
                ("fn_iq2xs_v3",  b"iq2xs_superblock_cd_v3"),
                ("fn_iq2s_v3",   b"iq2s_superblock_cd_v3"),
                ("fn_iq3xxs_v3", b"iq3xxs_superblock_cd_v3"),
                ("fn_iq3s_v3",   b"iq3s_superblock_cd_v3"),
                ("fn_iq4xs_v3",  b"iq4xs_superblock_cd_v3"),
                ("fn_iq4xs_ms_v3", b"iq4xs_single_sb_multisweep_v3"),
                ("fn_q4k_v3",    b"q4k_superblock_cd_v3"),
                ("fn_scale_grad_bf16", b"scale_grad_bf16_k"),
                ("fn_scale_grad_bf16_sub", b"scale_grad_bf16_sub_k"),
            ]
            for attr, sym in names:
                fn = ctypes.c_void_p()
                if not (cuda.cuModuleGetFunction(ctypes.byref(fn), self.v3_mod, sym) == 0):
                    raise RuntimeError("cuModuleGetFunction failed")
                setattr(self, attr, fn)
        print(f"[Kernel] NVRTC compiled V8.5 packed fields, IQ3_S Pareto initialization and expert CD sm_{maj}{minor} CUBIN in {time.perf_counter() - t0:.2f}s")

    def _launch_1d(self, fn, total_threads: int, args, block: int = 256):
        grid = (total_threads + block - 1) // block
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.base_kernels.cuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"v3.2 1D cuLaunchKernel failed: {rc}")

    @torch.no_grad()
    def unpack(self, fmt: str, raw_bytes: torch.Tensor) -> torch.Tensor:
        if fmt == "IQ1_S":
            return unpack_iq1_s(raw_bytes, self.grid1s_f32)
        return super().unpack(fmt, raw_bytes)

    # ---- Fused SMEM / Register-Resident imatrix initializers (All 9 formats!) ----
    @torch.no_grad()
    def scale_grad_bf16_sub(self, dW: torch.Tensor, base_a: torch.Tensor, n_sub: int, base_b: torch.Tensor | None = None):
        """1-pass uint4 LDG.E.128 BF16 sub-block dot product -> (g_sub_a, g_sub_b_or_None) of shape (nr, n_sb, n_sub)."""
        assert n_sub in (8, 16) and dW.dtype == torch.bfloat16 and base_a.dtype == torch.bfloat16
        dW_c = dW.contiguous()
        ba_c = base_a.contiguous()
        has_b = 1 if base_b is not None else 0
        bb_c = base_b.contiguous() if base_b is not None else ba_c
        nr, d_in = dW_c.shape
        n_sb = d_in // QK_K
        n_sb_tot = nr * n_sb
        g_a = torch.empty((nr, n_sb, n_sub), device=dW_c.device, dtype=torch.float32)
        g_b = torch.empty((nr, n_sb, n_sub), device=dW_c.device, dtype=torch.float32) if has_b else None
        warps_per_blk = 8
        grid = ((n_sb_tot + warps_per_blk - 1) // warps_per_blk, 1, 1)
        block = (warps_per_blk * 32, 1, 1)
        args = [
            ctypes.c_uint64(dW_c.data_ptr()),
            ctypes.c_uint64(ba_c.data_ptr()),
            ctypes.c_uint64(bb_c.data_ptr()),
            ctypes.c_uint64(g_a.data_ptr()),
            ctypes.c_uint64(g_b.data_ptr() if g_b is not None else 0),
            ctypes.c_int(n_sb_tot),
            ctypes.c_int(n_sub),
            ctypes.c_int(has_b),
        ]
        c_args = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.base_kernels.cuda.cuLaunchKernel(self.fn_scale_grad_bf16_sub, grid[0], 1, 1, block[0], 1, 1, 0, stream, c_args, None)
        if rc != 0:
            raise RuntimeError(f"scale_grad_bf16_sub_k failed rc={rc}")
        return g_a, g_b

    def _imatrix_iq1s_v3(self, W_fp32, H_diag, iters=3, return_stats=False, use_lut=True):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        W_c = W_fp32.contiguous()
        I_vec = H_diag.clamp(min=1e-12).contiguous()

        W32 = W_c.view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        w2_sub = (I32 * W32 * W32).sum(dim=-1)
        rms32 = (w2_sub / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
        dl_target = (rms32 / self._grms_1s).clamp(min=FP16_MIN_D)
        d = (dl_target.amax(dim=-1) / 15.0).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = (((dl_target / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 7.0)

        qp = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        qm = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        np_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        dp_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        nm_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        dm_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        total_groups = d_out * n_sb * 32
        gsq_cu = None
        if use_lut and dev.type == "cuda" and hasattr(self, "base_kernels"):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            gsq_cu = NVRTCGSQEngine.get(dev, self)

        for _ in range(iters):
            dl = (d.unsqueeze(-1) * (2.0 * ls + 1.0)).contiguous()
            if gsq_cu is not None:
                gsq_cu.iq1_imatrix_search_lut8(
                    self, W_c, I_vec, dl, qp, np_g, dp_g,
                    is_iq1m=False, out_qm=qm, out_nm=nm_g, out_dm=dm_g,
                )
            elif use_lut:
                self._launch_1d(
                    self.fn_im_iq1s_lut,
                    ((total_groups + 31) // 32) * 256,
                    [
                        ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                        ctypes.c_uint64(dl.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                        ctypes.c_uint64(self.d_grid1s_pairs_u16.data_ptr()),
                        ctypes.c_uint64(qp.data_ptr()), ctypes.c_uint64(qm.data_ptr()),
                        ctypes.c_uint64(np_g.data_ptr()), ctypes.c_uint64(dp_g.data_ptr()),
                        ctypes.c_uint64(nm_g.data_ptr()), ctypes.c_uint64(dm_g.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(n_sb),
                    ],
                )
            else:
                self._launch_1d(
                    self.fn_im_iq1s,
                    total_groups,
                    [
                        ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                        ctypes.c_uint64(dl.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                        ctypes.c_uint64(qp.data_ptr()), ctypes.c_uint64(qm.data_ptr()),
                        ctypes.c_uint64(np_g.data_ptr()), ctypes.c_uint64(dp_g.data_ptr()),
                        ctypes.c_uint64(nm_g.data_ptr()), ctypes.c_uint64(dm_g.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(n_sb),
                    ],
                )
            num_p = np_g.view(d_out, n_sb, 8, 4).sum(dim=-1)
            den_p = dp_g.view(d_out, n_sb, 8, 4).sum(dim=-1).clamp(min=1e-20)
            num_m = nm_g.view(d_out, n_sb, 8, 4).sum(dim=-1)
            den_m = dm_g.view(d_out, n_sb, 8, 4).sum(dim=-1).clamp(min=1e-20)

            dlp_opt = (num_p / den_p).clamp(min=0.0)
            dlm_opt = (num_m / den_m).clamp(min=0.0)
            # Optimal sub-block reduction energy: num^2 / den (pick sign with strictly larger energy reduction!)
            ep = dlp_opt * num_p
            em = dlm_opt * num_m
            use_neg = em > ep
            num32 = torch.where(use_neg, num_m, num_p)
            den32 = torch.where(use_neg, den_m, den_p)
            dl_opt = torch.where(use_neg, dlm_opt, dlp_opt)

            d = (dl_opt.amax(dim=-1) / 15.0).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = (((dl_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 7.0)
                sf = 2.0 * ls + 1.0
                d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = (((dl_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 7.0)

        # Final exact delta sign pick at quantized FP16 d & 3-bit ls
        dl_fin = d.unsqueeze(-1) * (2.0 * ls + 1.0)
        err_p = w2_sub - 2.0 * dl_fin * num_p + (dl_fin * dl_fin) * den_p
        err_m = w2_sub - 2.0 * dl_fin * num_m + (dl_fin * dl_fin) * den_m
        use_neg = err_m < err_p
        if return_stats:
            return torch.where(use_neg, err_m, err_p).clamp(min=0.0).sum(dim=(-1, -2))

        qidx = torch.where(use_neg.unsqueeze(-1), qm.view(d_out, n_sb, 8, 4), qp.view(d_out, n_sb, 8, 4)).reshape(d_out, n_sb, 32)
        return qidx, ls.to(torch.uint8), use_neg.to(torch.uint8), d

    @torch.no_grad()
    def _imatrix_q2k_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        if dev.type == "cuda" and hasattr(self, "base_kernels"):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            return NVRTCGSQEngine.get(dev, self).quantize_q2_k_imatrix_fused(
                W_fp32, H_diag, iters=iters, mode=(2 if return_stats else 0),
            )
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        W_c = W_fp32.contiguous()
        I_c = H_diag.clamp(min=1e-12).contiguous()
        total_sub = d_out * n_sb * 16

        Q = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
        s_opt = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
        mu_opt = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
        stats = torch.empty((5, d_out, n_sb, 16), device=dev, dtype=torch.float32)

        self._launch_1d(self.fn_im_q2k, total_sub, [
            ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
            ctypes.c_uint64(Q.data_ptr()), ctypes.c_uint64(s_opt.data_ptr()),
            ctypes.c_uint64(mu_opt.data_ptr()), ctypes.c_uint64(stats.data_ptr()),
            ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(iters),
        ])
        a_mat, b_mat, c_mat, r1, r2 = stats[0], stats[1], stats[2], stats[3], stats[4]

        # 2-step weighted least-squares (d, dmin) + 4-bit (sc, m) refinement (eliminates single-outlier bottleneck!)
        d = (s_opt.amax(dim=-1) / 15.0).clamp(min=FP16_MIN_D, max=65504.0)
        dm = (mu_opt.amax(dim=-1) / 15.0).clamp(min=0.0, max=65504.0)
        for _ in range(2):
            sc = (s_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0)
            m = torch.where(dm.unsqueeze(-1) > 1e-12, (mu_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(mu_opt))
            # Joint 2x2 super-block LS for (d, dm) holding integer (sc, m) fixed
            haa = (a_mat * sc * sc).sum(dim=-1)
            hbb = (c_mat * m * m).sum(dim=-1)
            hab = (b_mat * sc * m).sum(dim=-1)
            ga_r = (r1 * sc).sum(dim=-1)
            gb_r = (r2 * m).sum(dim=-1)
            det = haa * hbb - hab * hab
            valid = det > (1e-10 * haa * hbb).clamp(min=1e-24)
            d_ls = torch.where(valid, (hbb * ga_r - hab * gb_r) / det.clamp(min=1e-24), ga_r / haa.clamp(min=1e-20))
            dm_ls = torch.where(valid, (-hab * ga_r + haa * gb_r) / det.clamp(min=1e-24), gb_r / hbb.clamp(min=1e-20))
            neg_dm = dm_ls < 0.0
            dm = torch.where(neg_dm, torch.zeros_like(dm_ls), dm_ls).clamp(min=0.0, max=65504.0)
            d = torch.where(neg_dm, ga_r / haa.clamp(min=1e-20), d_ls).clamp(min=FP16_MIN_D, max=65504.0)

        d = d.to(torch.float16).float()
        dm = dm.to(torch.float16).float()
        sc = (s_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0)
        m = torch.where(dm.unsqueeze(-1) > 1e-12, (mu_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(mu_opt))

        sf = (d.unsqueeze(-1) * sc).contiguous()
        mf = (dm.unsqueeze(-1) * m).contiguous()
        if return_stats:
            err_sub = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
            self._launch_1d(self.fn_rs_q2k, total_sub, [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
                ctypes.c_uint64(sf.data_ptr()), ctypes.c_uint64(mf.data_ptr()),
                ctypes.c_uint64(0), ctypes.c_uint64(err_sub.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(0),
            ])
            return err_sub.sum(dim=(-1, -2))

        self._launch_1d(self.fn_rs_q2k, total_sub, [
            ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
            ctypes.c_uint64(sf.data_ptr()), ctypes.c_uint64(mf.data_ptr()),
            ctypes.c_uint64(Q.data_ptr()), ctypes.c_uint64(0),
            ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(1),
        ])
        return Q, sc, m, d, dm

    @torch.no_grad()
    def _imatrix_q4k_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        if dev.type == "cuda" and hasattr(self, "base_kernels"):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            return NVRTCGSQEngine.get(dev, self).quantize_q4_k_imatrix_fused(
                W_fp32, H_diag, iters=iters, mode=(2 if return_stats else 0),
            )
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        W_c = W_fp32.contiguous()
        I_c = H_diag.clamp(min=1e-12).contiguous()
        total_sub = d_out * n_sb * 8

        q = torch.empty((d_out, n_sb, 256), device=dev, dtype=torch.uint8)
        s_opt = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32)
        mu_opt = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32)
        stats = torch.empty((6, d_out, n_sb, 8), device=dev, dtype=torch.float32)

        self._launch_1d(self.fn_im_q4k, total_sub, [
            ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
            ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s_opt.data_ptr()),
            ctypes.c_uint64(mu_opt.data_ptr()), ctypes.c_uint64(stats.data_ptr()),
            ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(iters),
        ])
        a_mat, b_mat, c_mat, r1, r2, w2_sub = stats[0], stats[1], stats[2], stats[3], stats[4], stats[5]

        d = (s_opt.amax(dim=-1) / 63.0).clamp(min=FP16_MIN_D, max=65504.0)
        dm = (mu_opt.amax(dim=-1) / 63.0).clamp(min=0.0, max=65504.0)
        for _ in range(2):
            sc = (s_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0)
            m = torch.where(dm.unsqueeze(-1) > 1e-12, (mu_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0), torch.zeros_like(mu_opt))
            haa = (a_mat * sc * sc).sum(dim=-1)
            hbb = (c_mat * m * m).sum(dim=-1)
            hab = (b_mat * sc * m).sum(dim=-1)
            ga_r = (r1 * sc).sum(dim=-1)
            gb_r = (r2 * m).sum(dim=-1)
            det = haa * hbb - hab * hab
            valid = det > (1e-10 * haa * hbb).clamp(min=1e-24)
            d_ls = torch.where(valid, (hbb * ga_r - hab * gb_r) / det.clamp(min=1e-24), ga_r / haa.clamp(min=1e-20))
            dm_ls = torch.where(valid, (-hab * ga_r + haa * gb_r) / det.clamp(min=1e-24), gb_r / hbb.clamp(min=1e-20))
            neg_dm = dm_ls < 0.0
            dm = torch.where(neg_dm, torch.zeros_like(dm_ls), dm_ls).clamp(min=0.0, max=65504.0)
            d = torch.where(neg_dm, ga_r / haa.clamp(min=1e-20), d_ls).clamp(min=FP16_MIN_D, max=65504.0)

        d = d.to(torch.float16).float()
        dm = dm.to(torch.float16).float()
        sc = (s_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0)
        m = torch.where(dm.unsqueeze(-1) > 1e-12, (mu_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0), torch.zeros_like(mu_opt))

        sf = (d.unsqueeze(-1) * sc).contiguous()
        mf = (dm.unsqueeze(-1) * m).contiguous()
        if return_stats:
            err_sub = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.float32)
            self._launch_1d(self.fn_rs_q4k, total_sub, [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
                ctypes.c_uint64(sf.data_ptr()), ctypes.c_uint64(mf.data_ptr()),
                ctypes.c_uint64(0), ctypes.c_uint64(err_sub.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(0),
            ])
            return err_sub.sum(dim=(-1, -2))

        self._launch_1d(self.fn_rs_q4k, total_sub, [
            ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_c.data_ptr()),
            ctypes.c_uint64(sf.data_ptr()), ctypes.c_uint64(mf.data_ptr()),
            ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(0),
            ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(1),
        ])
        # Post-resnap exact 2x2 FP16 (d, dm) LS refit on actual snapped codes (strictly monotonic)
        W32 = W_c.view(d_out, n_sb, 8, 32)
        I32 = I_c.view(1, n_sb, 8, 32)
        u = q.float().view(d_out, n_sb, 8, 32) * sc.unsqueeze(-1)
        v = -m.unsqueeze(-1).expand_as(u)
        r0 = W32 - (d.unsqueeze(-1).unsqueeze(-1) * u + dm.unsqueeze(-1).unsqueeze(-1) * v)
        uu = (I32 * u * u).sum(dim=(-1, -2))
        uv = (I32 * u * v).sum(dim=(-1, -2))
        vv = (I32 * v * v).sum(dim=(-1, -2))
        ur = (I32 * u * r0).sum(dim=(-1, -2))
        vr = (I32 * v * r0).sum(dim=(-1, -2))
        det_r = uu * vv - uv * uv
        ok2 = det_r > (1e-10 * uu * vv).clamp(min=1e-24)
        dd_r = torch.where(ok2, (vv * ur - uv * vr) / det_r.clamp(min=1e-24), torch.where(uu > 1e-12, ur / uu.clamp(min=1e-20), 0.0))
        dm_r = torch.where(ok2, (uu * vr - uv * ur) / det_r.clamp(min=1e-24), torch.where(vv > 1e-12, vr / vv.clamp(min=1e-20), 0.0))
        d1 = (d + dd_r).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        dm1 = (dm + dm_r).clamp(min=0.0, max=65504.0).to(torch.float16).float()
        td, tdm = d1 - d, dm1 - dm
        dL = -2.0 * (td * ur + tdm * vr) + td * td * uu + 2.0 * td * tdm * uv + tdm * tdm * vv
        keep = dL < 0.0
        d = torch.where(keep, d1, d)
        dm = torch.where(keep, dm1, dm)
        return q, sc.to(torch.uint8), m.to(torch.uint8), d, dm

    @torch.no_grad()
    def _imatrix_iq2xxs_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        W_input = W8.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W32 = W8.abs().view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        w2_sub = (I32 * W32 * W32).sum(dim=-1)
        rms32 = (w2_sub / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
        db_target = (rms32 / self._grms_2xxs).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)

        for _ in range(iters):
            db = (d.unsqueeze(-1) * (0.5 + ls) * 0.25).contiguous()
            self._launch_1d(self.fn_even_parity, d_out * n_sb * 32, [
                ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2xxs_u64.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(8),
                ctypes.c_int(256), ctypes.c_int(8),
            ])
            num32 = num_g.view(d_out, n_sb, 8, 4).sum(dim=-1)
            den32 = den_g.view(d_out, n_sb, 8, 4).sum(dim=-1).clamp(min=1e-20)
            db_opt = (num32 / den32).clamp(min=0.0)
            d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf = 0.25 * (0.5 + ls)
                d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

        if return_stats:
            db_fin = d.unsqueeze(-1) * (0.5 + ls) * 0.25
            return (w2_sub - 2.0 * db_fin * num32 + (db_fin * db_fin) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls.to(torch.uint8), d

    @torch.no_grad()
    def _imatrix_iq2xs_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        W_input = W8.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W16 = W8.abs().view(d_out, n_sb, 16, 16)
        I16 = I_vec.view(1, n_sb, 16, 16)
        w2_sub = (I16 * W16 * W16).sum(dim=-1)
        rms16 = (w2_sub / I16.sum(dim=-1).clamp(min=1e-12)).sqrt()
        db_target = (rms16 / self._grms_2xs).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)

        for _ in range(iters):
            db = (d.unsqueeze(-1) * (0.5 + ls) * 0.25).contiguous()
            self._launch_1d(self.fn_even_parity, d_out * n_sb * 32, [
                ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2xs_u64.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(16),
                ctypes.c_int(512), ctypes.c_int(8),
            ])
            num16 = num_g.view(d_out, n_sb, 16, 2).sum(dim=-1)
            den16 = den_g.view(d_out, n_sb, 16, 2).sum(dim=-1).clamp(min=1e-20)
            db_opt = (num16 / den16).clamp(min=0.0)
            d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf = 0.25 * (0.5 + ls)
                d = ((num16 * sf).sum(dim=-1) / (den16 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

        if return_stats:
            db_fin = d.unsqueeze(-1) * (0.5 + ls) * 0.25
            return (w2_sub - 2.0 * db_fin * num16 + (db_fin * db_fin) * den16).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls.to(torch.uint8), d

    @staticmethod
    @torch.no_grad()
    def _diophantine_odd_scale_opt(
        num: torch.Tensor,
        den: torch.Tensor,
        db_opt: torch.Tensor,
        d_cur: torch.Tensor,
        ls_cur: torch.Tensor,
        mult_scale: float,
        add_const: float,
        mul_const: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized 7-pt Diophantine odd-integer superblock scale resonance (strictly monotonic!)."""
        d_base = (db_opt.amax(dim=-1) / (mult_scale * (add_const + mul_const * 15.0))).clamp(min=FP16_MIN_D, max=65504.0)
        mults = torch.tensor((0.70, 0.80, 0.90, 1.00, 1.12, 1.25, 1.40), device=num.device, dtype=torch.float32)
        # Evaluate all 7 candidates in one batched broadcast: (7, d_out, n_sb[, n_sub])
        dc = (d_base.unsqueeze(0) * mults.view(-1, 1, 1)).clamp(min=FP16_MIN_D, max=65504.0)
        db_u = db_opt.unsqueeze(0)
        num_u = num.unsqueeze(0)
        den_u = den.unsqueeze(0)
        inv_mc = 1.0 / mul_const
        for _ in range(2):
            lsc = ((db_u / (mult_scale * dc.unsqueeze(-1)).clamp(min=1e-12) - add_const) * inv_mc).round().clamp(0.0, 15.0)
            sfc = mult_scale * (add_const + mul_const * lsc)
            dc = ((num_u * sfc).sum(dim=-1) / (den_u * sfc * sfc).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
        dc = dc.to(torch.float16).float()
        lsc = ((db_u / (mult_scale * dc.unsqueeze(-1)).clamp(min=1e-12) - add_const) * inv_mc).round().clamp(0.0, 15.0)
        sfc = mult_scale * (add_const + mul_const * lsc)
        dbc = dc.unsqueeze(-1) * sfc
        errs = (dbc * dbc * den_u - 2.0 * dbc * num_u).sum(dim=-1)  # (7, d_out, n_sb)
        best_err, best_k = errs.min(dim=0)
        # Strict monotonic check against baseline (d_cur, ls_cur)
        sf0 = mult_scale * (add_const + mul_const * ls_cur)
        db0 = d_cur.unsqueeze(-1) * sf0
        err0 = (db0 * db0 * den - 2.0 * db0 * num).sum(dim=-1)
        win = best_err < err0
        d_best = dc.gather(0, best_k.unsqueeze(0)).squeeze(0)
        ls_best = lsc.gather(0, best_k.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, ls_cur.shape[-1])).squeeze(0)
        return torch.where(win, d_best, d_cur), torch.where(win.unsqueeze(-1), ls_best, ls_cur)

    @torch.no_grad()
    def _imatrix_iq2s_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        neg = W8 < 0.0
        bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
        signs = (neg.to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8)
        W_abs = W8.abs().contiguous()

        W16 = W_abs.view(d_out, n_sb, 16, 16)
        I16 = I_vec.view(1, n_sb, 16, 16)
        w2_sub = (I16 * W16 * W16).sum(dim=-1)
        rms16 = (w2_sub / I16.sum(dim=-1).clamp(min=1e-12)).sqrt()
        db_target = (rms16 / self._grms_2s).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        qidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.int16)
        num_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.float32)
        total_groups = d_out * n_sb * 32

        for it in range(iters):
            db = (d.unsqueeze(-1) * (0.5 + ls) * 0.25).contiguous()
            self._launch_1d(self.fn_im_8d_i16, total_groups, [
                ctypes.c_uint64(W_abs.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid2s_u64.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(16), ctypes.c_int(1), ctypes.c_int(1024),
            ])
            num16 = num_g.view(d_out, n_sb, 16, 2).sum(dim=-1)
            den16 = den_g.view(d_out, n_sb, 16, 2).sum(dim=-1).clamp(min=1e-20)
            db_opt = (num16 / den16).clamp(min=0.0)
            d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf = 0.25 * (0.5 + ls)
                d = ((num16 * sf).sum(dim=-1) / (den16 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
            if it == iters - 1:
                d, ls = self._diophantine_odd_scale_opt(num16, den16, db_opt, d, ls, 0.25, 0.5, 1.0)

        if return_stats:
            db_fin = d.unsqueeze(-1) * (0.5 + ls) * 0.25
            return (w2_sub - 2.0 * db_fin * num16 + (db_fin * db_fin) * den16).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, signs, ls.to(torch.uint8), d

    @torch.no_grad()
    def _imatrix_iq3xxs_v3(self, W_fp32, H_diag, iters=5, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        W_input = W8.contiguous()
        sidx = torch.empty((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
        W32 = W8.abs().view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        w2_sub = (I32 * W32 * W32).sum(dim=-1)
        rms32 = (w2_sub / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
        db_target = (rms32 / self._grms_3xxs).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / (0.5 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = ((db_target / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
        qidx = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)

        for _ in range(iters):
            db = (d.unsqueeze(-1) * (0.5 + ls) * 0.5).contiguous()
            self._launch_1d(self.fn_even_parity, d_out * n_sb * 32, [
                ctypes.c_uint64(W_input.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid3xxs_u32.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(sidx.data_ptr()),
                ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(8),
                ctypes.c_int(256), ctypes.c_int(4),
            ])
            num32 = num_g.view(d_out, n_sb, 8, 8).sum(dim=-1)
            den32 = den_g.view(d_out, n_sb, 8, 8).sum(dim=-1).clamp(min=1e-20)
            db_opt = (num32 / den32).clamp(min=0.0)
            d = (db_opt.amax(dim=-1) / (0.5 * 15.5)).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
                sf = 0.5 * (0.5 + ls)
                d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

        if return_stats:
            db_fin = d.unsqueeze(-1) * (0.5 + ls) * 0.5
            return (w2_sub - 2.0 * db_fin * num32 + (db_fin * db_fin) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, sidx, ls.to(torch.uint8), d

    @torch.no_grad()
    def _imatrix_iq3s_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W8 = W_fp32.view(d_out, n_sb, 32, 8)
        neg = W8 < 0.0
        bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
        signs = (neg.to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8)
        W_abs = W8.abs().contiguous()

        W32 = W_abs.view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        w2_sub = (I32 * W32 * W32).sum(dim=-1)
        rms32 = (w2_sub / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
        db_target = (rms32 / self._grms_3s).clamp(min=FP16_MIN_D)
        d = (db_target.amax(dim=-1) / 31.0).clamp(min=FP16_MIN_D, max=65504.0).to(torch.float16).float()
        ls = (((db_target / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
        qidx = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.int16)
        num_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        total_groups = d_out * n_sb * 64

        for it in range(iters):
            db = (d.unsqueeze(-1) * (1.0 + 2.0 * ls)).contiguous()
            self._launch_1d(self.fn_im_4d_i16, total_groups, [
                ctypes.c_uint64(W_abs.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(db.data_ptr()), ctypes.c_uint64(self.d_grid3s_u32.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb), ctypes.c_int(512),
                *self._iq3_init_lookup_args(),
            ])
            num32 = num_g.view(d_out, n_sb, 8, 8).sum(dim=-1)
            den32 = den_g.view(d_out, n_sb, 8, 8).sum(dim=-1).clamp(min=1e-20)
            db_opt = (num32 / den32).clamp(min=0.0)
            d = (db_opt.amax(dim=-1) / 31.0).clamp(min=FP16_MIN_D, max=65504.0)
            for _ in range(2):
                ls = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
                sf = 1.0 + 2.0 * ls
                d = ((num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)).clamp(min=FP16_MIN_D, max=65504.0)
            d = d.to(torch.float16).float()
            ls = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
            if it == iters - 1:
                d, ls = self._diophantine_odd_scale_opt(num32, den32, db_opt, d, ls, 1.0, 1.0, 2.0)

        if return_stats:
            db_fin = d.unsqueeze(-1) * (1.0 + 2.0 * ls)
            return (w2_sub - 2.0 * db_fin * num32 + (db_fin * db_fin) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, signs, ls.to(torch.uint8), d

    @torch.no_grad()
    def _imatrix_iq4xs_v3(self, W_fp32, H_diag, iters=4, return_stats=False):
        """Signed-d IQ4_XS imatrix: uses d < 0 whenever positive sub-block dominates so ls=0 -> -32*d (+3.2% range)."""
        dev = W_fp32.device
        if dev.type == "cuda" and hasattr(self, "base_kernels"):
            from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
            return NVRTCGSQEngine.get(dev, self).quantize_iq4_xs_imatrix_fused(
                W_fp32, H_diag, iters=iters, mode=(2 if return_stats else 0),
            )
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        W_c = W_fp32.contiguous()
        I_vec = H_diag.clamp(min=1e-12).contiguous()
        W32 = W_c.view(d_out, n_sb, 8, 32)
        I32 = I_vec.view(1, n_sb, 8, 32)
        w2_sub = (I32 * W32 * W32).sum(dim=-1)

        def _safe_signed_div(num, den_d):
            d_safe = torch.where(den_d >= 0.0, den_d.clamp(min=FP16_MIN_D), den_d.clamp(max=-FP16_MIN_D))
            return num / d_safe.unsqueeze(-1)

        # Signed initial d: negative d maps +amax32/127 to ls=0 (multiplier -32)
        amax32 = W32.abs().amax(dim=-1).clamp(min=FP16_MIN_D)
        dl_init = amax32 / 127.0
        d = (-dl_init.amax(dim=-1) / 32.0).clamp(min=-65504.0, max=-FP16_MIN_D).to(torch.float16).float()
        ls = (_safe_signed_div(dl_init, d) + 32.0).round().clamp(0.0, 63.0)

        qidx = torch.empty((d_out, n_sb, 256), device=dev, dtype=torch.uint8)
        num_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        den_g = torch.empty((d_out, n_sb, 64), device=dev, dtype=torch.float32)
        total_groups = d_out * n_sb * 64

        for _ in range(iters):
            dl = (d.unsqueeze(-1) * (ls - 32.0)).contiguous()
            self._launch_1d(self.fn_im_iq4xs, total_groups, [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(I_vec.data_ptr()),
                ctypes.c_uint64(dl.data_ptr()), ctypes.c_uint64(self.kv4_f32.data_ptr()),
                ctypes.c_uint64(qidx.data_ptr()), ctypes.c_uint64(num_g.data_ptr()), ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_int(d_out), ctypes.c_int(n_sb),
            ])
            num32 = num_g.view(d_out, n_sb, 8, 8).sum(dim=-1)
            den32 = den_g.view(d_out, n_sb, 8, 8).sum(dim=-1).clamp(min=1e-20)
            dl_opt = num32 / den32
            p_max = dl_opt.amax(dim=-1)
            n_max = (-dl_opt).amax(dim=-1)
            use_neg_d = p_max >= n_max
            d_mag = torch.where(use_neg_d, p_max / 32.0, n_max / 32.0).clamp(min=FP16_MIN_D, max=65504.0)
            d = torch.where(use_neg_d, -d_mag, d_mag)
            for _ in range(2):
                ls = (_safe_signed_div(dl_opt, d) + 32.0).round().clamp(0.0, 63.0)
                sf = ls - 32.0
                d_raw = (num32 * sf).sum(dim=-1) / (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)
                d = torch.where(
                    d_raw >= 0.0,
                    d_raw.clamp(min=FP16_MIN_D, max=65504.0),
                    d_raw.clamp(min=-65504.0, max=-FP16_MIN_D),
                )
            d = d.to(torch.float16).float()
            d = torch.where(d == 0.0, torch.full_like(d, FP16_MIN_D).to(torch.float16).float(), d)
            ls = (_safe_signed_div(dl_opt, d) + 32.0).round().clamp(0.0, 63.0)

        if return_stats:
            dl_fin = d.unsqueeze(-1) * (ls - 32.0)
            return (w2_sub - 2.0 * dl_fin * num32 + (dl_fin * dl_fin) * den32).clamp(min=0.0).sum(dim=(-1, -2))
        return qidx, ls.to(torch.uint8), d

    @torch.no_grad()
    def imatrix_row_err_fast(self, fmt: str, W_fp32: torch.Tensor, H_diag: torch.Tensor, iters: int = None) -> torch.Tensor:
        """Exact analytic row-wise weighted squared error ((W_q - W)^2 @ H_diag) across ALL 9 formats!"""
        n_it = (3 if fmt == "IQ1_S" else (5 if fmt == "IQ3_XXS" else 4)) if iters is None else iters
        if fmt == "IQ1_S":   return self._imatrix_iq1s_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ2_XXS": return self._imatrix_iq2xxs_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ2_XS":  return self._imatrix_iq2xs_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ2_S":   return self._imatrix_iq2s_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "Q2_K":    return self._imatrix_q2k_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ3_XXS": return self._imatrix_iq3xxs_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ3_S":   return self._imatrix_iq3s_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "IQ4_XS":  return self._imatrix_iq4xs_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        if fmt == "Q4_K":    return self._imatrix_q4k_v3(W_fp32, H_diag, iters=n_it, return_stats=True)
        raise ValueError(f"Unsupported format: {fmt}")

    @torch.no_grad()
    def quantize_imatrix_pack_only(self, fmt: str, W_fp32: torch.Tensor, H_diag: torch.Tensor, iters: int = None) -> torch.Tensor:
        n_it = (3 if fmt == "IQ1_S" else (5 if fmt == "IQ3_XXS" else 4)) if iters is None else iters
        if fmt == "IQ1_S":   return pack_iq1_s(*self._imatrix_iq1s_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ2_XXS": return f2.pack_iq2_xxs(*self._imatrix_iq2xxs_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ2_XS":  return f2.pack_iq2_xs(*self._imatrix_iq2xs_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ2_S":   return base5.pack_iq2_s(*self._imatrix_iq2s_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "Q2_K":    return core.pack_q2_k(*self._imatrix_q2k_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ3_XXS": return core.pack_iq3_xxs(*self._imatrix_iq3xxs_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ3_S":   return base5.pack_iq3_s(*self._imatrix_iq3s_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "IQ4_XS":  return base5.pack_iq4_xs(*self._imatrix_iq4xs_v3(W_fp32, H_diag, iters=n_it))
        if fmt == "Q4_K":    return f2.pack_q4_k(*self._imatrix_q4k_v3(W_fp32, H_diag, iters=n_it))
        raise ValueError(f"Unsupported format: {fmt}")

    @torch.no_grad()
    def quantize_imatrix_fast(self, fmt: str, W_fp32: torch.Tensor, H_diag: torch.Tensor, iters: int = None):
        n_it = (3 if fmt == "IQ1_S" else (5 if fmt == "IQ3_XXS" else 4)) if iters is None else iters
        if W_fp32.is_cuda and hasattr(self, "base_kernels"):
            if fmt == "Q4_K":
                from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
                return NVRTCGSQEngine.get(W_fp32.device, self).quantize_q4_k_imatrix_fused(W_fp32, H_diag, iters=n_it, mode=1)
            if fmt == "IQ4_XS":
                from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
                return NVRTCGSQEngine.get(W_fp32.device, self).quantize_iq4_xs_imatrix_fused(W_fp32, H_diag, iters=n_it, mode=1)
            if fmt == "Q2_K":
                from fiskq.engine.nvrtc_gsq_sm120 import NVRTCGSQEngine
                return NVRTCGSQEngine.get(W_fp32.device, self).quantize_q2_k_imatrix_fused(W_fp32, H_diag, iters=n_it, mode=1)
        raw = self.quantize_imatrix_pack_only(fmt, W_fp32, H_diag, iters=iters)
        return raw, self.unpack(fmt, raw)

    # V8.4: the layout belongs to one ordered batch, never to a layer or a
    # global cache. Gate and up may borrow it until the down statistics begin.
    stage1_reuse = False
    stage1_experimental = False
    _stage1_formats = frozenset(("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"))

    @staticmethod
    def prepare_expert_layout(caches):
        count = len(caches[0]["H_sb_list"])
        hp = torch.stack([c["H_p"] for c in caches])
        slabs = [torch.stack([c["H_sb_list"][b] for c in caches]) for b in range(count)]
        return hp, slabs

    @staticmethod
    def _batch_orders(caches, rows):
        # Stacked initial columns are [row, expert, block]. The CD grid
        # consumes [expert, row, sorted block] and packs back in native order.
        order = torch.stack([c["sb_order"] for c in caches])
        inv = torch.stack([c["inv_sb_order"] for c in caches])
        batch, blocks = order.shape
        e = torch.arange(batch, device=order.device)[:,None,None]
        r = torch.arange(rows, device=order.device)[None,:,None]
        return (((r*batch+e)*blocks + order[:,None,:]).reshape(-1),
                ((e*rows+r)*blocks + inv[:,None,:]).reshape(-1))

    @staticmethod
    def _gather_fields(field, indices, blocks):
        inner = field.shape[2:]
        flat = field.reshape(-1, *inner)
        return flat.index_select(0, indices).reshape(-1, blocks, *inner)

    def _initial_fields84(self, fmt, weights, diagonals, caches, initialize):
        rows, cols = weights[0].shape
        blocks = cols // QK_K
        iterations = 5 if fmt == "IQ3_XXS" else 4
        def reference():
            fields = []
            for w, diag, cache in zip(weights, diagonals, caches):
                seed = initialize(w.contiguous(), diag, iters=iterations)
                fields.append([field.index_select(1, cache["sb_order"]) for field in seed])
            return tuple(torch.cat(group, dim=0).contiguous() for group in zip(*fields))

        if not self.stage1_experimental:
            return reference(), None
        if not hasattr(self, "_initial_checks84"):
            self._initial_checks84 = {}
        key = (fmt, len(weights), rows, cols, self.iq3_shortlist_enabled)
        status = self._initial_checks84.get(key)
        if status is False:
            return reference(), None

        # Concatenate on the column axis so each 256-block still has its own
        # matching diagonal in the existing kernels, including partial batches.
        ids, restore = self._batch_orders(caches, rows)
        x = torch.stack(tuple(weights), dim=1).reshape(rows, -1)
        h = torch.cat(tuple(diagonals))
        use_gsq = hasattr(self, "_get_gsq_cu") and (self._get_gsq_cu(weights[0].device) is not None)
        extra = {"warp_search": True} if (fmt in ("IQ2_XXS","IQ2_XS","IQ3_XXS") and not use_gsq) else {}
        seed = initialize(x, h, iters=iterations, **extra)
        joint = tuple(self._gather_fields(a, ids, blocks) for a in seed)
        if status is None:
            # Compare every discrete field plus every FP16 base of the first
            # real batch for this format/shape on this engine. Never accept a
            # mismatching seed. Subsequent batches reuse the device check.
            gold = reference()
            same = all(torch.equal(a, b) for a, b in zip(joint, gold))
            self._initial_checks84[key] = same
            mode = "enabled" if same else "mismatch, using reference"
            print(f"[Stage 1] {fmt} batch={len(weights)} {rows}x{cols}: {mode}", flush=True)
            if not same:
                return gold, None
        return joint, restore

    @staticmethod
    def _row_changed_u8(cur_tensors, prev_tensors, n_rows: int) -> torch.Tensor:
        """Part 2 #9: Exact bitwise row-change certificate across discrete fields + FP32 scale bits."""
        same = None
        for cur_t, prev_t in zip(cur_tensors, prev_tensors):
            if cur_t.dtype == torch.float32:
                eq = (cur_t.view(torch.int32) == prev_t.view(torch.int32))
            else:
                eq = (cur_t == prev_t)
            eq_r = eq.reshape(n_rows, -1).all(dim=1)
            same = eq_r if same is None else (same & eq_r)
        return (~same).to(torch.uint8).contiguous()

    @torch.no_grad()
    def accumulate_scale_grad_bf16(
        self,
        dW_bf16: torch.Tensor,
        base_a_bf16: torch.Tensor,
        base_b_bf16: torch.Tensor | None,
        s_d: torch.nn.Parameter,
        s_dm: torch.nn.Parameter | None,
        qk: int,
    ) -> None:
        """Fused NVRTC BF16->FP32 superblock scale gradient dot-product with exact clamp(0.5, 2.0) mask."""
        has_split = (s_dm is not None and base_b_bf16 is not None)
        n_sb_tot = int(s_d.numel())
        dW_c = dW_bf16.contiguous()
        ba_c = base_a_bf16.contiguous()
        bb_c = base_b_bf16.contiguous() if has_split else None
        acc_flag = 1 if (s_d.grad is not None) else 0
        if s_d.grad is None:
            s_d.grad = torch.empty_like(s_d)
        if has_split:
            if s_dm.grad is None:
                s_dm.grad = torch.zeros_like(s_dm) if acc_flag else torch.empty_like(s_dm)
        args = [
            ctypes.c_uint64(dW_c.data_ptr()),
            ctypes.c_uint64(ba_c.data_ptr()),
            ctypes.c_uint64(bb_c.data_ptr() if bb_c is not None else 0),
            ctypes.c_uint64(s_d.data_ptr()),
            ctypes.c_uint64(s_dm.data_ptr() if has_split else 0),
            ctypes.c_uint64(s_d.grad.data_ptr()),
            ctypes.c_uint64(s_dm.grad.data_ptr() if has_split else 0),
            ctypes.c_int(n_sb_tot),
            ctypes.c_int(int(qk)),
            ctypes.c_int(1 if has_split else 0),
            ctypes.c_int(acc_flag),
        ]
        argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        warps_per_blk = 8
        grid_x = (n_sb_tot + warps_per_blk - 1) // warps_per_blk
        with torch.cuda.device(self.device):
            rc = self.base_kernels.cuda.cuLaunchKernel(
                self.fn_scale_grad_bf16, grid_x, 1, 1, warps_per_blk * 32, 1, 1, 0, stream, argv, None
            )
        if rc:
            raise RuntimeError(f"scale_grad_bf16_k launch failed: {rc}")

    def _initial_fields84_single_sb(self, fmt, weights_3d, diagonals_2d, initialize):
        """Part 1 #4: Dedicated 1-superblock batched initializer (zero sb_order / col_perm / gather)."""
        batch, rows, _ = weights_3d.shape
        iterations = 5 if fmt == "IQ3_XXS" else 4
        def reference():
            fields = [initialize(weights_3d[bi].contiguous(), diagonals_2d[bi].contiguous(), iters=iterations)
                      for bi in range(batch)]
            return tuple(torch.cat(group, dim=0).contiguous() for group in zip(*fields))

        if not self.stage1_experimental:
            return reference()
        if not hasattr(self, "_initial_checks84"):
            self._initial_checks84 = {}
        key = (fmt, batch, rows, QK_K, self.iq3_shortlist_enabled)
        status = self._initial_checks84.get(key)
        if status is False:
            return reference()

        x = weights_3d.transpose(0, 1).contiguous().reshape(rows, -1)
        h = diagonals_2d.reshape(-1).contiguous()
        use_gsq = hasattr(self, "_get_gsq_cu") and (self._get_gsq_cu(weights_3d.device) is not None)
        extra = {"warp_search": True} if (fmt in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS") and not use_gsq) else {}
        seed = initialize(x, h, iters=iterations, **extra)
        joint = tuple(a.transpose(0, 1).contiguous().reshape(batch * rows, 1, *a.shape[2:]) for a in seed)
        if status is None:
            gold = reference()
            same = all(torch.equal(a, b) for a, b in zip(joint, gold))
            self._initial_checks84[key] = same
            mode = "enabled" if same else "mismatch, using reference"
            print(f"[Stage 1] {fmt} batch={batch} {rows}x{QK_K}: {mode}", flush=True)
            if not same:
                return gold
        return joint

    @torch.no_grad()
    def quantize_expert_batch_single_sb(
        self, fmt: str, weights_3d: torch.Tensor, H_sb_3d: torch.Tensor,
        H_diag_2d: torch.Tensor, rhs_3d: torch.Tensor, sweeps: int = 4,
        active_rows: torch.Tensor = None,
    ):
        """Part 1 #4 + Part 2 #9 + V22.6: Dedicated 1-superblock batched CD-VP path (zero cache/perm/baddbmm)."""
        batch, rows, cols = weights_3d.shape
        if cols != QK_K:
            raise ValueError(f"Expected single-superblock cols=={QK_K}, got {cols}")
        dev = weights_3d.device

        # V22.6: Native 2D-batched single-SB paths for IQ4_XS, Q4_K, and IQ1_S (4.5x-6x faster H24 refinement!)
        if batch > 1 and fmt in ("IQ4_XS", "Q4_K", "IQ1_S"):
            H_sb_3d = H_sb_3d.contiguous()
            rhs_3d = rhs_3d.contiguous()
            x_cat = weights_3d.transpose(0, 1).contiguous().reshape(rows, batch * QK_K)
            h_cat = H_diag_2d.reshape(-1).contiguous()
            n_rows_tot = batch * rows
            ord_active = active_rows.contiguous().view(-1).to(torch.uint8).clone() if active_rows is not None else None
            cuda = self.base_kernels.cuda
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

            with _ieee_fp32_matmul(dev):
                change = torch.empty((batch, rows, QK_K), device=dev, dtype=torch.float32)
                if fmt == "IQ4_XS":
                    q0, l0, d0 = self._imatrix_iq4xs_v3(x_cat, h_cat, iters=4)
                    q = q0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 256)
                    l = l0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 8)
                    d = d0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1).to(torch.float16).float().contiguous()
                    del q0, l0, d0
                    # Direct dequant without pack/unpack overhead + single-launch fused multi-sweep kernel!
                    cur = (self.kv4_f32[q.long()].view(batch, rows, 8, 32) * (d.view(batch, rows, 1) * (l.view(batch, rows, 8).float() - 32.0)).unsqueeze(-1)).reshape(batch, rows, QK_K)
                    grad = torch.bmm(cur, H_sb_3d).sub_(rhs_3d)
                    del cur
                    args = [
                        ctypes.c_uint64(H_sb_3d.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(d.data_ptr()), ctypes.c_uint64(self.kv4_f32.data_ptr()),
                        ctypes.c_int(rows), ctypes.c_int(sweeps),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ]
                    argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                    with torch.cuda.device(self.device):
                        rc = cuda.cuLaunchKernel(self.fn_iq4xs_ms_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                    if rc:
                        raise RuntimeError(f"IQ4_XS single-sb multisweep CUDA launch failed: {rc}")
                    packed = base5.pack_iq4_xs(q, l, d)
                    dec = (self.kv4_f32[q.long()].view(batch, rows, 8, 32) * (d.view(batch, rows, 1) * (l.view(batch, rows, 8).float() - 32.0)).unsqueeze(-1)).reshape(batch, rows, QK_K)
                    return packed.reshape(batch, rows, 1, -1), dec

                if fmt == "Q4_K":
                    q0, sc0, m0, d0, dm0 = self._imatrix_q4k_v3(x_cat, h_cat, iters=4)
                    q = q0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 256)
                    sc = sc0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 8)
                    m = m0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 8)
                    d = d0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1).to(torch.float16).float().contiguous()
                    dm = dm0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1).to(torch.float16).float().contiguous()
                    del q0, sc0, m0, d0, dm0
                    cur = self.unpack("Q4_K", f2.pack_q4_k(q, sc, m, d, dm)).reshape(batch, rows, QK_K)
                    grad = torch.bmm(cur, H_sb_3d).sub_(rhs_3d)
                    del cur
                    for sweep in range(sweeps):
                        if ord_active is not None and not bool(ord_active.any().item()):
                            break
                        prev_state = (q.clone(), sc.clone(), m.clone(), d.clone(), dm.clone()) if sweep < sweeps - 1 else None
                        args = [
                            ctypes.c_uint64(H_sb_3d.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                            ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(sc.data_ptr()),
                            ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                            ctypes.c_uint64(dm.data_ptr()), ctypes.c_uint64(change.data_ptr()),
                            ctypes.c_int(rows), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1),
                            ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                        ]
                        argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                        with torch.cuda.device(self.device):
                            rc = cuda.cuLaunchKernel(self.fn_q4k_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                        if rc:
                            raise RuntimeError(f"Q4_K single-sb batched CUDA launch failed: {rc}")
                        if prev_state is not None:
                            ch_u8 = self._row_changed_u8((q, sc, m, d, dm), prev_state, n_rows_tot)
                            ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                            if bool(ch_u8.any().item()):
                                grad.baddbmm_(change, H_sb_3d)
                    packed = f2.pack_q4_k(q, sc, m, d, dm)
                    return packed.reshape(batch, rows, 1, -1), self.unpack("Q4_K", packed).reshape(batch, rows, QK_K)

                # IQ1_S
                q0, l0, neg0, d0 = self._imatrix_iq1s_v3(x_cat, h_cat, iters=3)
                q = q0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 32)
                l = l0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 8)
                neg = neg0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1, 8)
                d = d0.transpose(0, 1).contiguous().reshape(n_rows_tot, 1).to(torch.float16).float().contiguous()
                del q0, l0, neg0, d0
                cur = self.unpack("IQ1_S", pack_iq1_s(q, l, neg, d)).reshape(batch, rows, QK_K)
                grad = torch.bmm(cur, H_sb_3d).sub_(rhs_3d)
                del cur
                for sweep in range(sweeps):
                    if ord_active is not None and not bool(ord_active.any().item()):
                        break
                    prev_state = (q.clone(), l.clone(), neg.clone(), d.clone()) if sweep < sweeps - 1 else None
                    args = [
                        ctypes.c_uint64(H_sb_3d.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(neg.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(change.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                        ctypes.c_int(rows), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ]
                    argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                    with torch.cuda.device(self.device):
                        rc = cuda.cuLaunchKernel(self.fn_iq1s_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                    if rc:
                        raise RuntimeError(f"IQ1_S single-sb batched CUDA launch failed: {rc}")
                    if prev_state is not None:
                        ch_u8 = self._row_changed_u8((q, l, neg, d), prev_state, n_rows_tot)
                        ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                        if bool(ch_u8.any().item()):
                            grad.baddbmm_(change, H_sb_3d)
                packed = pack_iq1_s(q, l, neg, d)
                return packed.reshape(batch, rows, 1, -1), self.unpack("IQ1_S", packed).reshape(batch, rows, QK_K)

        if batch == 1 or fmt not in self._stage1_formats:
            raws, decs = [], []
            for bi in range(batch):
                ar_b = active_rows[bi] if active_rows is not None else None
                if fmt in ("Q2_K", "Q3_K", "Q5_K", "Q6_K", "IQ1_M"):
                    r_b, q_b = self.quantize_cd_vp(fmt, weights_3d[bi], H_sb_3d[bi], H_diag_2d[bi], sweeps=sweeps, HW_target=rhs_3d[bi])
                else:
                    r_b, q_b = self.quantize_cd_vp_single_sb(fmt, weights_3d[bi], H_sb_3d[bi], H_diag_2d[bi], sweeps=sweeps, HW_target=rhs_3d[bi], active_rows=ar_b)
                raws.append(r_b); decs.append(q_b)
            return torch.stack(raws), torch.stack(decs)

        dev = weights_3d.device
        key = fmt.lower().replace("_", "")
        grid = getattr(self, "d_grid" + key[2:] + ("_u32" if key.startswith("iq3") else "_u64"))
        kernel = getattr(self, "fn_" + key + "_v3")
        initialize = getattr(self, "_imatrix_" + key + "_v3")
        pack = {"IQ2_XXS": f2.pack_iq2_xxs, "IQ2_XS": f2.pack_iq2_xs,
                "IQ2_S": base5.pack_iq2_s, "IQ3_XXS": core.pack_iq3_xxs,
                "IQ3_S": base5.pack_iq3_s}[fmt]
        parity = fmt in ("IQ3_XXS", "IQ2_XS", "IQ2_XXS")
        H_sb_3d = H_sb_3d.contiguous()
        rhs_3d = rhs_3d.contiguous()
        q, signs, ls, d = self._initial_fields84_single_sb(fmt, weights_3d, H_diag_2d, initialize)
        d = d.half().float().contiguous()
        n_rows_tot = batch * rows
        base_active = active_rows.contiguous().view(-1).to(torch.uint8) if active_rows is not None else None
        ord_active = base_active.clone() if base_active is not None else None

        with _ieee_fp32_matmul(dev):
            change = torch.empty((batch, rows, QK_K), device=dev, dtype=torch.float32)
            cuda = self.base_kernels.cuda
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            grad = None
            for sweep in range(sweeps):
                last = (sweep == sweeps - 1)
                cur_active = base_active if (parity and last) else ord_active
                if cur_active is not None and not bool(cur_active.any().item()):
                    if parity and not last:
                        continue
                    break
                if grad is None:
                    cur = self.unpack(fmt, pack(q, signs, ls, d)).reshape(batch, rows, QK_K)
                    grad = torch.bmm(cur, H_sb_3d).sub_(rhs_3d)
                    del cur
                track_conv = (not last) if parity else (sweep < sweeps - 1)
                prev_state = (q.clone(), signs.clone(), ls.clone(), d.clone()) if track_conv else None
                pointers = [H_sb_3d, grad, q, signs, ls, d, change, grid]
                if parity:
                    pointers.append(self.d_ksigns_u8)
                args = [ctypes.c_uint64(t.data_ptr()) for t in pointers]
                args.extend(ctypes.c_int(v) for v in (rows, QK_K, 0, 1))
                if parity:
                    args.append(ctypes.c_int(int(last)))
                if fmt == "IQ3_S":
                    args.extend(self._iq3_lookup_args())
                args.append(ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0))
                argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                with torch.cuda.device(self.device):
                    rc = cuda.cuLaunchKernel(kernel, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                if rc:
                    raise RuntimeError(f"{fmt} single-sb batched CUDA launch failed: {rc}")
                if track_conv:
                    ch_u8 = self._row_changed_u8((q, signs, ls, d), prev_state, n_rows_tot)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                    if bool(ch_u8.any().item()):
                        grad.baddbmm_(change, H_sb_3d)
        packed = pack(q, signs, ls, d)
        return packed.reshape(batch, rows, 1, -1), self.unpack(fmt, packed).reshape(batch, rows, QK_K)

    @torch.no_grad()
    def quantize_cd_vp_single_sb(
        self, fmt: str, W_fp32: torch.Tensor, H_sb: torch.Tensor, H_diag: torch.Tensor,
        sweeps: int = 4, HW_target: torch.Tensor = None, active_rows: torch.Tensor = None,
    ):
        """Part 1 #4 + Part 2 #9: Dedicated 1-superblock CD-VP path (zero perm/cache/addmm)."""
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        if d_in != QK_K:
            raise ValueError(f"Expected single-superblock d_in=={QK_K}, got {d_in}")
        if fmt in ("Q2_K", "Q3_K", "Q5_K", "Q6_K", "IQ1_M"):
            return self.quantize_cd_vp(fmt, W_fp32, H_sb, H_diag, sweeps=sweeps, HW_target=HW_target)
        with _ieee_fp32_matmul(dev):
            H_p = H_sb.contiguous()
            HW_p = HW_target.contiguous() if HW_target is not None else (W_fp32.contiguous() @ H_p)
            D_sb = torch.empty((d_out, QK_K), device=dev, dtype=torch.float32)
            base_active = active_rows.contiguous().view(-1).to(torch.uint8) if active_rows is not None else None
            ord_active = base_active.clone() if base_active is not None else None

            if fmt == "IQ1_S":
                q, l, neg, d = self._imatrix_iq1s_v3(W_fp32, H_diag, iters=3)
                d = d.to(torch.float16).float().contiguous()
                G_all = None
                for sw in range(sweeps):
                    if ord_active is not None and not bool(ord_active.any().item()):
                        break
                    if G_all is None:
                        W_cur = unpack_iq1_s(pack_iq1_s(q, l, neg, d), self.grid1s_f32)
                        G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                        del W_cur
                    prev_state = (q.clone(), l.clone(), neg.clone(), d.clone()) if sw < sweeps - 1 else None
                    self._launch(self.fn_iq1s_v3, d_out, [
                        ctypes.c_uint64(H_p.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(neg.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if prev_state is not None:
                        G_all.addmm_(D_sb, H_p)
                        ch_u8 = self._row_changed_u8((q, l, neg, d), prev_state, d_out)
                        ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                raw = pack_iq1_s(q, l, neg, d)
                return raw, unpack_iq1_s(raw, self.grid1s_f32)

            if fmt in ("IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S"):
                key = fmt.lower().replace("_", "")
                grid = getattr(self, "d_grid" + key[2:] + ("_u32" if key.startswith("iq3") else "_u64"))
                fn = getattr(self, "fn_" + key + "_v3")
                init_fn = getattr(self, "_imatrix_" + key + "_v3")
                parity = fmt in ("IQ3_XXS", "IQ2_XXS", "IQ2_XS")
                iters = 5 if fmt == "IQ3_XXS" else 4
                q, s, l, d = init_fn(W_fp32, H_diag, iters=iters)
                d = d.to(torch.float16).float().contiguous()
                def _deq():
                    if fmt == "IQ3_XXS":
                        return core.dequant_iq3xxs_params(q, s, l, d, self.grid3xxs_f32, self.ksigns_sgn)
                    if fmt == "IQ2_XXS":
                        return f2.unpack_iq2_xxs(f2.pack_iq2_xxs(q, s, l, d), self.grid2xxs_f32, self.ksigns_sgn)
                    if fmt == "IQ2_XS":
                        return f2.unpack_iq2_xs(f2.pack_iq2_xs(q, s, l, d), self.grid2xs_f32, self.ksigns_sgn)
                    if fmt == "IQ2_S":
                        return base5.unpack_iq2_s(base5.pack_iq2_s(q, s, l, d), self.grid2s_f32)
                    return base5.unpack_iq3_s(base5.pack_iq3_s(q, s, l, d), self.grid3s_f32)
                G_all = None
                for sw in range(sweeps):
                    is_last = (sw == sweeps - 1)
                    cur_active = base_active if (parity and is_last) else ord_active
                    if cur_active is not None and not bool(cur_active.any().item()):
                        if parity and not is_last:
                            continue
                        break
                    if G_all is None:
                        W_cur = _deq()
                        G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                        del W_cur
                    prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if sw < sweeps - 1 else None
                    kargs = [
                        ctypes.c_uint64(H_p.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(grid.data_ptr()),
                    ]
                    if parity:
                        kargs.append(ctypes.c_uint64(self.d_ksigns_u8.data_ptr()))
                    kargs.extend([ctypes.c_int(d_out), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1)])
                    if parity:
                        kargs.append(ctypes.c_int(1 if is_last else 0))
                    if fmt == "IQ3_S":
                        kargs.extend(self._iq3_lookup_args())
                    kargs.append(ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0))
                    self._launch(fn, d_out, kargs)
                    if prev_state is not None:
                        ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                        ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                        if bool(ch_u8.any().item()):
                            G_all.addmm_(D_sb, H_p)
                if fmt == "IQ3_XXS":
                    raw = core.pack_iq3_xxs(q, s, l, d)
                    return raw, core.unpack_iq3_xxs(raw, self.grid3xxs_f32, self.ksigns_sgn)
                if fmt == "IQ2_XXS":
                    raw = f2.pack_iq2_xxs(q, s, l, d)
                    return raw, f2.unpack_iq2_xxs(raw, self.grid2xxs_f32, self.ksigns_sgn)
                if fmt == "IQ2_XS":
                    raw = f2.pack_iq2_xs(q, s, l, d)
                    return raw, f2.unpack_iq2_xs(raw, self.grid2xs_f32, self.ksigns_sgn)
                if fmt == "IQ2_S":
                    raw = base5.pack_iq2_s(q, s, l, d)
                    return raw, base5.unpack_iq2_s(raw, self.grid2s_f32)
                raw = base5.pack_iq3_s(q, s, l, d)
                return raw, base5.unpack_iq3_s(raw, self.grid3s_f32)

            if fmt == "IQ4_XS":
                q, l, d = self._imatrix_iq4xs_v3(W_fp32, H_diag, iters=4)
                d = d.to(torch.float16).float().contiguous()
                G_all = None
                for sw in range(sweeps):
                    if ord_active is not None and not bool(ord_active.any().item()):
                        break
                    if G_all is None:
                        W_cur = base5.unpack_iq4_xs(base5.pack_iq4_xs(q, l, d), self.kv4_f32)
                        G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                        del W_cur
                    prev_state = (q.clone(), l.clone(), d.clone()) if sw < sweeps - 1 else None
                    self._launch(self.fn_iq4xs_v3, d_out, [
                        ctypes.c_uint64(H_p.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(d.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_uint64(self.kv4_f32.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if prev_state is not None:
                        ch_u8 = self._row_changed_u8((q, l, d), prev_state, d_out)
                        ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                        if bool(ch_u8.any().item()):
                            G_all.addmm_(D_sb, H_p)
                raw = base5.pack_iq4_xs(q, l, d)
                return raw, base5.unpack_iq4_xs(raw, self.kv4_f32)

            if fmt == "Q4_K":
                q, sc, m, d, dm = self._imatrix_q4k_v3(W_fp32, H_diag, iters=4)
                d = d.to(torch.float16).float().contiguous()
                dm = dm.to(torch.float16).float().contiguous()
                G_all = None
                for sw in range(sweeps):
                    if ord_active is not None and not bool(ord_active.any().item()):
                        break
                    if G_all is None:
                        W_cur = f2.unpack_q4_k(f2.pack_q4_k(q, sc, m, d, dm))
                        G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                        del W_cur
                    prev_state = (q.clone(), sc.clone(), m.clone(), d.clone(), dm.clone()) if sw < sweeps - 1 else None
                    self._launch(self.fn_q4k_v3, d_out, [
                        ctypes.c_uint64(H_p.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(sc.data_ptr()),
                        ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(dm.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(QK_K), ctypes.c_int(0), ctypes.c_int(1),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if prev_state is not None:
                        ch_u8 = self._row_changed_u8((q, sc, m, d, dm), prev_state, d_out)
                        ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                        if bool(ch_u8.any().item()):
                            G_all.addmm_(D_sb, H_p)
                raw = f2.pack_q4_k(q, sc, m, d, dm)
                return raw, f2.unpack_q4_k(raw)

            raise ValueError(f"Unsupported format: {fmt}")

    @torch.no_grad()
    def quantize_expert_batch(self, fmt, weights, hessians, diagonals, targets, caches, sweeps, *, layout=None):
        """One CUDA grid and one batched residual update per CD block.

        Row indexing uses the expert's true row count even for a partial last
        warp group. Each expert retains its own ordering, target and curvature.
        """
        batch = len(weights)
        if not batch or not all(len(x) == batch for x in (hessians, diagonals, targets, caches)):
            raise ValueError("Mismatched expert batch")
        supported = self._stage1_formats
        if batch > 1 and fmt in ("Q4_K", "IQ4_XS", "IQ1_S"):
            rows, cols = weights[0].shape
            if cols % QK_K or any(w.shape != (rows, cols) for w in weights):
                raise ValueError("Expected equal expert shapes and complete GGUF blocks")
            n_sb = cols // QK_K
            dev = weights[0].device
            same_hd = all(d.data_ptr() == diagonals[0].data_ptr() for d in diagonals)
            with _ieee_fp32_matmul(dev):
                rhs = [
                    (t.index_select(1, c["col_perm"]) if t is not None else w.index_select(1, c["col_perm"]) @ c["H_p"])
                    for w, t, c in zip(weights, targets, caches)
                ]
                hp, slabs = layout if layout is not None else self.prepare_expert_layout(caches)
                rhs_stack = torch.stack(rhs)
                del rhs
                change = torch.empty((batch, rows, QK_K), device=dev, dtype=torch.float32)
                cuda = self.base_kernels.cuda
                stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
                n_rows_tot = batch * rows

                def _restore_b(field):
                    grouped = field.view(batch, rows, *field.shape[1:])
                    return torch.cat([part.index_select(1, c["inv_sb_order"]) for part, c in zip(grouped.unbind(), caches)], dim=0)

                if fmt == "Q4_K":
                    if same_hd:
                        q0, sc0, m0, d0, dm0 = self._imatrix_q4k_v3(torch.cat(weights, dim=0), diagonals[0], iters=4)
                        q = torch.cat([q0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        sc = torch.cat([sc0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        m = torch.cat([m0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        d = torch.cat([d0[e*rows:(e+1)*rows, c["sb_order"]] for e, c in enumerate(caches)], dim=0).to(torch.float16).float().contiguous()
                        dm = torch.cat([dm0[e*rows:(e+1)*rows, c["sb_order"]] for e, c in enumerate(caches)], dim=0).to(torch.float16).float().contiguous()
                    else:
                        ids, _ = self._batch_orders(caches, rows)
                        x_cat = torch.stack(tuple(weights), dim=1).reshape(rows, batch * cols).contiguous()
                        h_cat = torch.cat(tuple(diagonals), dim=0).contiguous()
                        q0, sc0, m0, d0, dm0 = self._imatrix_q4k_v3(x_cat, h_cat, iters=4)
                        del x_cat, h_cat
                        q = self._gather_fields(q0, ids, n_sb).contiguous()
                        sc = self._gather_fields(sc0, ids, n_sb).contiguous()
                        m = self._gather_fields(m0, ids, n_sb).contiguous()
                        d = self._gather_fields(d0, ids, n_sb).to(torch.float16).float().contiguous()
                        dm = self._gather_fields(dm0, ids, n_sb).to(torch.float16).float().contiguous()
                        del q0, sc0, m0, d0, dm0
                    start = self.unpack("Q4_K", f2.pack_q4_k(q, sc, m, d, dm)).reshape(batch, rows, cols)
                    grad = torch.bmm(start, hp).sub_(rhs_stack)
                    del start
                    ord_active = None
                    for sweep in range(sweeps):
                        if ord_active is not None and not bool(ord_active.any().item()):
                            break
                        if sweep > 0:
                            cur = self.unpack("Q4_K", f2.pack_q4_k(q, sc, m, d, dm)).reshape(batch, rows, cols)
                            grad = torch.bmm(cur, hp).sub_(rhs_stack)
                            del cur
                        prev_state = (q.clone(), sc.clone(), m.clone(), d.clone(), dm.clone()) if sweep < sweeps - 1 else None
                        for b, slab in enumerate(slabs):
                            args = [
                                ctypes.c_uint64(slab.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                                ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(sc.data_ptr()),
                                ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                                ctypes.c_uint64(dm.data_ptr()), ctypes.c_uint64(change.data_ptr()),
                                ctypes.c_int(rows), ctypes.c_int(cols), ctypes.c_int(b), ctypes.c_int(n_sb),
                                ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                            ]
                            argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                            with torch.cuda.device(self.device):
                                rc = cuda.cuLaunchKernel(self.fn_q4k_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                            if rc:
                                raise RuntimeError(f"Q4_K batched CUDA launch failed: {rc}")
                            j0, j1 = b * QK_K, (b + 1) * QK_K
                            if j1 < cols:
                                grad[:, :, j1:].baddbmm_(change, hp[:, j0:j1, j1:])
                        if prev_state is not None:
                            ch_u8 = self._row_changed_u8((q, sc, m, d, dm), prev_state, n_rows_tot)
                            ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                    del rhs_stack
                    packed = f2.pack_q4_k(_restore_b(q), _restore_b(sc), _restore_b(m), _restore_b(d), _restore_b(dm))
                    return packed.reshape(batch, rows, n_sb, -1), self.unpack("Q4_K", packed).reshape(batch, rows, cols)

                if fmt == "IQ4_XS":
                    if same_hd:
                        q0, l0, d0 = self._imatrix_iq4xs_v3(torch.cat(weights, dim=0), diagonals[0], iters=4)
                        q = torch.cat([q0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        l = torch.cat([l0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        d = torch.cat([d0[e*rows:(e+1)*rows, c["sb_order"]] for e, c in enumerate(caches)], dim=0).to(torch.float16).float().contiguous()
                    else:
                        ids, _ = self._batch_orders(caches, rows)
                        x_cat = torch.stack(tuple(weights), dim=1).reshape(rows, batch * cols).contiguous()
                        h_cat = torch.cat(tuple(diagonals), dim=0).contiguous()
                        q0, l0, d0 = self._imatrix_iq4xs_v3(x_cat, h_cat, iters=4)
                        del x_cat, h_cat
                        q = self._gather_fields(q0, ids, n_sb).contiguous()
                        l = self._gather_fields(l0, ids, n_sb).contiguous()
                        d = self._gather_fields(d0, ids, n_sb).to(torch.float16).float().contiguous()
                        del q0, l0, d0
                    start = (self.kv4_f32[q.long()].view(batch, rows, n_sb, 8, 32) * (d.view(batch, rows, n_sb, 1) * (l.view(batch, rows, n_sb, 8).float() - 32.0)).unsqueeze(-1)).reshape(batch, rows, cols)
                    grad = torch.bmm(start, hp).sub_(rhs_stack)
                    del start
                    ord_active = None
                    for sweep in range(sweeps):
                        if ord_active is not None and not bool(ord_active.any().item()):
                            break
                        prev_state = (q.clone(), l.clone(), d.clone()) if sweep < sweeps - 1 else None
                        is_last_sw = (sweep == sweeps - 1)
                        for b, slab in enumerate(slabs):
                            args = [
                                ctypes.c_uint64(slab.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                                ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                                ctypes.c_uint64(d.data_ptr()), ctypes.c_uint64(change.data_ptr()),
                                ctypes.c_uint64(self.kv4_f32.data_ptr()),
                                ctypes.c_int(rows), ctypes.c_int(cols), ctypes.c_int(b), ctypes.c_int(n_sb),
                                ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                            ]
                            argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                            with torch.cuda.device(self.device):
                                rc = cuda.cuLaunchKernel(self.fn_iq4xs_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                            if rc:
                                raise RuntimeError(f"IQ4_XS batched CUDA launch failed: {rc}")
                            j0, j1 = b * QK_K, (b + 1) * QK_K
                            if not is_last_sw:
                                # Keep full grad exact across sweeps -> eliminates 3x pack+unpack+full bmm!
                                grad.baddbmm_(change, hp[:, j0:j1, :])
                            elif j1 < cols:
                                grad[:, :, j1:].baddbmm_(change, hp[:, j0:j1, j1:])
                        if prev_state is not None:
                            ch_u8 = self._row_changed_u8((q, l, d), prev_state, n_rows_tot)
                            ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                    del rhs_stack
                    rq, rl, rd = _restore_b(q), _restore_b(l), _restore_b(d)
                    packed = base5.pack_iq4_xs(rq, rl, rd)
                    dec = (self.kv4_f32[rq.long()].view(batch, rows, n_sb, 8, 32) * (rd.view(batch, rows, n_sb, 1) * (rl.view(batch, rows, n_sb, 8).float() - 32.0)).unsqueeze(-1)).reshape(batch, rows, cols)
                    return packed.reshape(batch, rows, n_sb, -1), dec

                if fmt == "IQ1_S":
                    if same_hd:
                        q0, l0, n0, d0 = self._imatrix_iq1s_v3(torch.cat(weights, dim=0), diagonals[0], iters=3)
                        q = torch.cat([q0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        l = torch.cat([l0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        neg = torch.cat([n0[e*rows:(e+1)*rows, c["sb_order"], :] for e, c in enumerate(caches)], dim=0).contiguous()
                        d = torch.cat([d0[e*rows:(e+1)*rows, c["sb_order"]] for e, c in enumerate(caches)], dim=0).to(torch.float16).float().contiguous()
                    else:
                        ids, _ = self._batch_orders(caches, rows)
                        x_cat = torch.stack(tuple(weights), dim=1).reshape(rows, batch * cols).contiguous()
                        h_cat = torch.cat(tuple(diagonals), dim=0).contiguous()
                        q0, l0, n0, d0 = self._imatrix_iq1s_v3(x_cat, h_cat, iters=3)
                        del x_cat, h_cat
                        q = self._gather_fields(q0, ids, n_sb).contiguous()
                        l = self._gather_fields(l0, ids, n_sb).contiguous()
                        neg = self._gather_fields(n0, ids, n_sb).contiguous()
                        d = self._gather_fields(d0, ids, n_sb).to(torch.float16).float().contiguous()
                        del q0, l0, n0, d0
                    start = self.unpack("IQ1_S", pack_iq1_s(q, l, neg, d)).reshape(batch, rows, cols)
                    grad = torch.bmm(start, hp).sub_(rhs_stack)
                    del start
                    ord_active = None
                    for sweep in range(sweeps):
                        if ord_active is not None and not bool(ord_active.any().item()):
                            break
                        if sweep > 0:
                            cur = self.unpack("IQ1_S", pack_iq1_s(q, l, neg, d)).reshape(batch, rows, cols)
                            grad = torch.bmm(cur, hp).sub_(rhs_stack)
                            del cur
                        prev_state = (q.clone(), l.clone(), neg.clone(), d.clone()) if sweep < sweeps - 1 else None
                        for b, slab in enumerate(slabs):
                            args = [
                                ctypes.c_uint64(slab.data_ptr()), ctypes.c_uint64(grad.data_ptr()),
                                ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                                ctypes.c_uint64(neg.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                                ctypes.c_uint64(change.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                                ctypes.c_int(rows), ctypes.c_int(cols), ctypes.c_int(b), ctypes.c_int(n_sb),
                                ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                            ]
                            argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                            with torch.cuda.device(self.device):
                                rc = cuda.cuLaunchKernel(self.fn_iq1s_v3, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                            if rc:
                                raise RuntimeError(f"IQ1_S batched CUDA launch failed: {rc}")
                            j0, j1 = b * QK_K, (b + 1) * QK_K
                            if j1 < cols:
                                grad[:, :, j1:].baddbmm_(change, hp[:, j0:j1, j1:])
                        if prev_state is not None:
                            ch_u8 = self._row_changed_u8((q, l, neg, d), prev_state, n_rows_tot)
                            ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
                    del rhs_stack
                    packed = pack_iq1_s(_restore_b(q), _restore_b(l), _restore_b(neg), _restore_b(d))
                    return packed.reshape(batch, rows, n_sb, -1), self.unpack("IQ1_S", packed).reshape(batch, rows, cols)

        if batch == 1 or fmt not in supported:
            results = [self.quantize_cd_vp(fmt, w, h, diag, sweeps=sweeps, HW_target=t, h_cache=c)
                       for w, h, diag, t, c in zip(weights, hessians, diagonals, targets, caches)]
            raw, decoded = zip(*results)
            return torch.stack(raw), torch.stack(decoded)
        rows, cols = weights[0].shape
        if cols % QK_K or any(w.shape != (rows, cols) for w in weights):
            raise ValueError("Expected equal expert shapes and complete GGUF blocks")
        n_sb = cols // QK_K
        if n_sb == 1:
            w3 = torch.stack(weights)
            h3 = torch.stack([h.contiguous() for h in hessians])
            d2 = torch.stack(diagonals)
            r3 = torch.stack([t if t is not None else (w @ h) for w, h, t in zip(weights, hessians, targets)])
            return self.quantize_expert_batch_single_sb(fmt, w3, h3, d2, r3, sweeps=sweeps)
        dev = weights[0].device
        key = fmt.lower().replace("_", "")
        grid = getattr(self, "d_grid" + key[2:] + ("_u32" if key.startswith("iq3") else "_u64"))
        kernel = getattr(self, "fn_" + key + "_v3")
        initialize = getattr(self, "_imatrix_" + key + "_v3")
        pack = {"IQ2_XXS": f2.pack_iq2_xxs, "IQ2_XS": f2.pack_iq2_xs,
                "IQ2_S": base5.pack_iq2_s, "IQ3_XXS": core.pack_iq3_xxs,
                "IQ3_S": base5.pack_iq3_s}[fmt]
        parity = fmt in ("IQ3_XXS", "IQ2_XS", "IQ2_XXS")
        (q, signs, ls, d), native = self._initial_fields84(fmt, weights, diagonals, caches, initialize)
        d = d.half().float()
        n_rows_tot = batch * rows
        ord_active = None
        with _ieee_fp32_matmul(dev):
            rhs = []
            for w, target, cache in zip(weights, targets, caches):
                perm = cache["col_perm"]
                rhs.append(target.index_select(1, perm) if target is not None
                           else w.index_select(1, perm) @ cache["H_p"])
            hp, slabs = layout if layout is not None else self.prepare_expert_layout(caches)
            rhs_stack = torch.stack(rhs)
            del rhs
            start = self.unpack(fmt, pack(q, signs, ls, d)).reshape(batch, rows, cols)
            grad = torch.bmm(start, hp).sub_(rhs_stack)
            del start
            change = torch.empty((batch, rows, QK_K), device=dev, dtype=torch.float32)
            cuda = self.base_kernels.cuda
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            for sweep in range(sweeps):
                last = (sweep == sweeps - 1)
                cur_active = None if (parity and last) else ord_active
                if cur_active is not None and not bool(cur_active.any().item()):
                    if parity and not last:
                        continue
                    break
                prev_state = (q.clone(), signs.clone(), ls.clone(), d.clone()) if sweep < sweeps - 1 else None
                for b, slab in enumerate(slabs):
                    pointers = [slab, grad, q, signs, ls, d, change, grid]
                    if parity:
                        pointers.append(self.d_ksigns_u8)
                    args = [ctypes.c_uint64(t.data_ptr()) for t in pointers]
                    args.extend(ctypes.c_int(v) for v in (rows, cols, b, n_sb))
                    if parity:
                        args.append(ctypes.c_int(int(last)))
                    if fmt == "IQ3_S":
                        args.extend(self._iq3_lookup_args())
                    args.append(ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0))
                    argv = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
                    with torch.cuda.device(self.device):
                        rc = cuda.cuLaunchKernel(kernel, (rows + 7) // 8, batch, 1, 256, 1, 1, 0, stream, argv, None)
                    if rc:
                        raise RuntimeError(f"{fmt} batched CUDA launch failed: {rc}")
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    if not last:
                        # Keep full grad exact across sweeps -> eliminates 4x pack+unpack+full bmm!
                        grad.baddbmm_(change, hp[:, j0:j1, :])
                    elif j1 < cols:
                        grad[:, :, j1:].baddbmm_(change, hp[:, j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, signs, ls, d), prev_state, n_rows_tot)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            del rhs_stack
        def restore(field):
            if native is not None:
                return self._gather_fields(field, native, n_sb)
            grouped = field.view(batch, rows, *field.shape[1:])
            return torch.cat([part.index_select(1, c["inv_sb_order"])
                              for part, c in zip(grouped.unbind(), caches)], dim=0)
        packed = pack(*(restore(x) for x in (q, signs, ls, d)))
        return packed.reshape(batch, rows, n_sb, -1), self.unpack(fmt, packed).reshape(batch, rows, cols)

    @torch.no_grad()
    def prepare_hessian_cache(self, H_reg: torch.Tensor) -> dict:
        """Pre-sort and slice H_reg once for reuse across shared-Hessian projection groups (q,k,v / gate,up)."""
        dev = H_reg.device
        d_in = H_reg.shape[0]
        n_sb = d_in // QK_K
        sb_order = torch.argsort(H_reg.diagonal().view(n_sb, QK_K).sum(dim=-1), descending=True)
        inv_sb_order = torch.argsort(sb_order)
        col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)
        H_p = (H_reg.index_select(0, col_perm).index_select(1, col_perm)
               if self.stage1_reuse else H_reg[col_perm][:, col_perm].contiguous())
        H_sb_list = [H_p[b * QK_K:(b + 1) * QK_K, b * QK_K:(b + 1) * QK_K].contiguous() for b in range(n_sb)]
        return {
            "sb_order": sb_order, "inv_sb_order": inv_sb_order,
            "col_perm": col_perm, "H_p": H_p, "H_sb_list": H_sb_list,
        }

    @torch.no_grad()
    def prepare_hessian_cache_batch(self, H_stack: torch.Tensor) -> tuple[list[dict], tuple[torch.Tensor, list[torch.Tensor]]]:
        """V22.6 Batched Hessian cache + layout prep: 1 batched sort + 2 batched gathers for all B experts!"""
        dev = H_stack.device
        B, d_in, _ = H_stack.shape
        n_sb = d_in // QK_K
        sb_order = torch.argsort(
            H_stack.diagonal(dim1=1, dim2=2).view(B, n_sb, QK_K).sum(dim=-1), dim=-1, descending=True,
        )
        inv_sb_order = torch.argsort(sb_order, dim=-1)
        col_perm = (sb_order.unsqueeze(-1) * QK_K + torch.arange(QK_K, device=dev).view(1, 1, QK_K)).reshape(B, d_in)
        H_p_r = torch.gather(H_stack, 1, col_perm.unsqueeze(2).expand(B, d_in, d_in))
        H_p = torch.gather(H_p_r, 2, col_perm.unsqueeze(1).expand(B, d_in, d_in)).contiguous()
        del H_p_r
        slabs = [H_p[:, b * QK_K:(b + 1) * QK_K, b * QK_K:(b + 1) * QK_K].contiguous() for b in range(n_sb)]
        caches = [
            {
                "sb_order": sb_order[e],
                "inv_sb_order": inv_sb_order[e],
                "col_perm": col_perm[e],
                "H_p": H_p[e],
                "H_sb_list": [slabs[b][e] for b in range(n_sb)],
            }
            for e in range(B)
        ]
        return caches, (H_p, slabs)

    @torch.no_grad()
    def quantize_cd_vp(self, fmt: str, W_fp32: torch.Tensor, H_reg: torch.Tensor, H_diag: torch.Tensor,
                       sweeps: int = 4, HW_target: torch.Tensor = None, h_cache: dict = None):
        with _ieee_fp32_matmul(W_fp32.device):
            return self._quantize_cd_vp_impl(fmt, W_fp32, H_reg, H_diag, sweeps=sweeps, HW_target=HW_target, h_cache=h_cache)

    @torch.no_grad()
    def _quantize_cd_vp_impl(self, fmt: str, W_fp32: torch.Tensor, H_reg: torch.Tensor, H_diag: torch.Tensor,
                             sweeps: int = 4, HW_target: torch.Tensor = None, h_cache: dict = None):
        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K

        if fmt == "Q2_K":
            Q0, sc0, m0, d0, dm0 = self._imatrix_q2k_v3(W_fp32, H_diag, iters=4)
            H_d = H_reg.diagonal()
            sub_perm = (
                torch.arange(0, d_in, SUB_SIZE, device=dev).unsqueeze(1)
                + torch.argsort(H_d.view(d_in // SUB_SIZE, SUB_SIZE), dim=-1, descending=True)
            ).reshape(-1)
            sb_order = torch.argsort(H_d.view(n_sb, QK_K).sum(dim=-1), descending=True)
            inv_sb_order = torch.argsort(sb_order)
            col_perm = sub_perm.view(n_sb, QK_K)[sb_order].reshape(-1)
            inv_col_perm = torch.argsort(col_perm)

            H_p = H_reg[col_perm][:, col_perm].contiguous()
            HW_p = HW_target[:, col_perm].contiguous() if HW_target is not None else (W_fp32[:, col_perm].contiguous() @ H_p)
            Q_all = Q0[:, col_perm].contiguous()
            sc = sc0[:, sb_order, :].contiguous()
            m = m0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            dmin = dm0[:, sb_order].to(torch.float16).float().contiguous()

            H_sb_list = [H_p[b * QK_K:(b + 1) * QK_K, b * QK_K:(b + 1) * QK_K].contiguous() for b in range(n_sb)]
            D_sb = torch.empty((d_out, QK_K), device=dev, dtype=torch.float32)

            s_eff = (d.unsqueeze(-1) * sc).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
            mu_eff = (dmin.unsqueeze(-1) * m).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
            G_all = torch.mm(Q_all * s_eff - mu_eff, H_p).sub_(HW_p)
            del s_eff, mu_eff

            for sw in range(sweeps):
                if sw > 0:
                    s_eff = (d.unsqueeze(-1) * sc).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
                    mu_eff = (dmin.unsqueeze(-1) * m).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
                    G_all = torch.mm(Q_all * s_eff - mu_eff, H_p).sub_(HW_p)
                    del s_eff, mu_eff
                prev_state = (Q_all.clone(), sc.clone(), m.clone(), d.clone(), dmin.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self.base_kernels.launch_q2k(H_sb_list[b], G_all, Q_all, sc, m, d, dmin, D_sb, b)
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None and not bool(self._row_changed_u8((Q_all, sc, m, d, dmin), prev_state, d_out).any().item()):
                    break
            del HW_p

            raw = core.pack_q2_k(
                Q_all[:, inv_col_perm].contiguous(), sc[:, inv_sb_order, :].contiguous(),
                m[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
                dmin[:, inv_sb_order].contiguous(),
            )
            return raw, core.unpack_q2_k(raw)

        if n_sb == 1:
            return self.quantize_cd_vp_single_sb(fmt, W_fp32, H_reg, H_diag, sweeps=sweeps, HW_target=HW_target)

        if h_cache is not None:
            sb_order = h_cache["sb_order"]
            inv_sb_order = h_cache["inv_sb_order"]
            col_perm = h_cache["col_perm"]
            H_p = h_cache["H_p"]
            H_sb_list = h_cache["H_sb_list"]
        else:
            sb_order = torch.argsort(H_reg.diagonal().view(n_sb, QK_K).sum(dim=-1), descending=True)
            inv_sb_order = torch.argsort(sb_order)
            col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)
            H_p = H_reg[col_perm][:, col_perm].contiguous()
            H_sb_list = [H_p[b * QK_K:(b + 1) * QK_K, b * QK_K:(b + 1) * QK_K].contiguous() for b in range(n_sb)]

        HW_p = HW_target[:, col_perm].contiguous() if HW_target is not None else (W_fp32[:, col_perm].contiguous() @ H_p)
        D_sb = torch.empty((d_out, QK_K), device=dev, dtype=torch.float32)

        if fmt == "IQ1_S":
            q0, l0, neg0, d0 = self._imatrix_iq1s_v3(W_fp32, H_diag, iters=3)
            q = q0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            neg = neg0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = unpack_iq1_s(pack_iq1_s(q, l, neg, d), self.grid1s_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                if ord_active is not None and not bool(ord_active.any().item()):
                    break
                if sw > 0:
                    W_cur = unpack_iq1_s(pack_iq1_s(q, l, neg, d), self.grid1s_f32)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                prev_state = (q.clone(), l.clone(), neg.clone(), d.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq1s_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(neg.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid1s_u64.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, l, neg, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = pack_iq1_s(
                q[:, inv_sb_order, :].contiguous(), l[:, inv_sb_order, :].contiguous(),
                neg[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_iq1_s(raw, self.grid1s_f32)

        if fmt == "IQ3_XXS":
            q0, s0, l0, d0 = self._imatrix_iq3xxs_v3(W_fp32, H_diag, iters=5)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = core.dequant_iq3xxs_params(q, s, l, d, self.grid3xxs_f32, self.ksigns_sgn)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                cur_active = None if is_last else ord_active
                if cur_active is not None and not bool(cur_active.any().item()):
                    continue
                if sw > 0:
                    W_cur = core.dequant_iq3xxs_params(q, s, l, d, self.grid3xxs_f32, self.ksigns_sgn)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                polish = 1 if is_last else 0
                prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if not is_last else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq3xxs_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid3xxs_u32.data_ptr()),
                        ctypes.c_uint64(self.d_ksigns_u8.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb), ctypes.c_int(polish),
                        ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = core.pack_iq3_xxs(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, core.unpack_iq3_xxs(raw, self.grid3xxs_f32, self.ksigns_sgn)

        if fmt == "IQ2_XXS":
            q0, s0, l0, d0 = self._imatrix_iq2xxs_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = f2.unpack_iq2_xxs(f2.pack_iq2_xxs(q, s, l, d), self.grid2xxs_f32, self.ksigns_sgn)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                cur_active = None if is_last else ord_active
                if cur_active is not None and not bool(cur_active.any().item()):
                    continue
                if sw > 0:
                    W_cur = f2.unpack_iq2_xxs(f2.pack_iq2_xxs(q, s, l, d), self.grid2xxs_f32, self.ksigns_sgn)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                polish = 1 if is_last else 0
                prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if not is_last else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2xxs_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2xxs_u64.data_ptr()),
                        ctypes.c_uint64(self.d_ksigns_u8.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb), ctypes.c_int(polish),
                        ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = f2.pack_iq2_xxs(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, f2.unpack_iq2_xxs(raw, self.grid2xxs_f32, self.ksigns_sgn)

        if fmt == "IQ2_XS":
            q0, s0, l0, d0 = self._imatrix_iq2xs_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = f2.unpack_iq2_xs(f2.pack_iq2_xs(q, s, l, d), self.grid2xs_f32, self.ksigns_sgn)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                cur_active = None if is_last else ord_active
                if cur_active is not None and not bool(cur_active.any().item()):
                    continue
                if sw > 0:
                    W_cur = f2.unpack_iq2_xs(f2.pack_iq2_xs(q, s, l, d), self.grid2xs_f32, self.ksigns_sgn)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                polish = 1 if is_last else 0
                prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if not is_last else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2xs_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2xs_u64.data_ptr()),
                        ctypes.c_uint64(self.d_ksigns_u8.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb), ctypes.c_int(polish),
                        ctypes.c_uint64(cur_active.data_ptr() if cur_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = f2.pack_iq2_xs(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, f2.unpack_iq2_xs(raw, self.grid2xs_f32, self.ksigns_sgn)

        if fmt == "IQ2_S":
            q0, s0, l0, d0 = self._imatrix_iq2s_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq2_s(base5.pack_iq2_s(q, s, l, d), self.grid2s_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                if ord_active is not None and not bool(ord_active.any().item()):
                    break
                if sw > 0:
                    W_cur = base5.unpack_iq2_s(base5.pack_iq2_s(q, s, l, d), self.grid2s_f32)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2s_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2s_u64.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = base5.pack_iq2_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, base5.unpack_iq2_s(raw, self.grid2s_f32)

        if fmt == "IQ3_S":
            q0, s0, l0, d0 = self._imatrix_iq3s_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq3_s(base5.pack_iq3_s(q, s, l, d), self.grid3s_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                if ord_active is not None and not bool(ord_active.any().item()):
                    break
                if sw > 0:
                    W_cur = base5.unpack_iq3_s(base5.pack_iq3_s(q, s, l, d), self.grid3s_f32)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                prev_state = (q.clone(), s.clone(), l.clone(), d.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq3s_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid3s_u32.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                        *self._iq3_lookup_args(),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, s, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = base5.pack_iq3_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, base5.unpack_iq3_s(raw, self.grid3s_f32)

        if fmt == "IQ4_XS":
            q0, l0, d0 = self._imatrix_iq4xs_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq4_xs(base5.pack_iq4_xs(q, l, d), self.kv4_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                if ord_active is not None and not bool(ord_active.any().item()):
                    break
                if sw > 0:
                    W_cur = base5.unpack_iq4_xs(base5.pack_iq4_xs(q, l, d), self.kv4_f32)
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                prev_state = (q.clone(), l.clone(), d.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq4xs_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(d.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_uint64(self.kv4_f32.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, l, d), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = base5.pack_iq4_xs(
                q[:, inv_sb_order, :].contiguous(), l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous()
            )
            return raw, base5.unpack_iq4_xs(raw, self.kv4_f32)

        if fmt == "Q4_K":
            q0, sc0, m0, d0, dm0 = self._imatrix_q4k_v3(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            sc = sc0[:, sb_order, :].contiguous()
            m = m0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            dm = dm0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = f2.unpack_q4_k(f2.pack_q4_k(q, sc, m, d, dm))
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0
            ord_active = None
            for sw in range(sweeps):
                if ord_active is not None and not bool(ord_active.any().item()):
                    break
                if sw > 0:
                    W_cur = f2.unpack_q4_k(f2.pack_q4_k(q, sc, m, d, dm))
                    G_all = torch.mm(W_cur, H_p).sub_(HW_p)
                    del W_cur
                prev_state = (q.clone(), sc.clone(), m.clone(), d.clone(), dm.clone()) if sw < sweeps - 1 else None
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_q4k_v3, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(sc.data_ptr()),
                        ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(dm.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                        ctypes.c_uint64(ord_active.data_ptr() if ord_active is not None else 0),
                    ])
                    if j1 < d_in:
                        G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                if prev_state is not None:
                    ch_u8 = self._row_changed_u8((q, sc, m, d, dm), prev_state, d_out)
                    ord_active = ch_u8 if ord_active is None else (ord_active & ch_u8)
            raw = f2.pack_q4_k(
                q[:, inv_sb_order, :].contiguous(), sc[:, inv_sb_order, :].contiguous(),
                m[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
                dm[:, inv_sb_order].contiguous(),
            )
            return raw, f2.unpack_q4_k(raw)

        raise ValueError(f"Unsupported format: {fmt}")


def self_test():
    dev = torch.device("cuda")
    eng_v3 = SM120FastEightFormatEngine(dev)
    eng_v2 = f2.SM120EightFormatEngine(dev)

    model_dir = ""
    wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json"), "r", encoding="utf-8"))["weight_map"]
    hname = "model.language_model.layers.4.mlp.down_proj.weight"
    with safe_open(os.path.join(model_dir, wm[hname]), framework="pt", device="cpu") as f:
        W = f.get_tensor(hname).to(dev, dtype=torch.float32).contiguous()

    d_out, d_in = W.shape
    g = torch.Generator(device=dev).manual_seed(7)
    U = torch.randn(d_in, 64, device=dev, generator=g) / (64.0 ** 0.5)
    H_syn = torch.eye(d_in, device=dev, dtype=torch.float32) + 0.5 * (U @ U.T)
    H_diag = H_syn.diagonal().contiguous()
    HW_shift = (W @ (H_syn + 0.05 * (U @ U.T))).contiguous()
    h_cache = eng_v3.prepare_hessian_cache(H_syn)

    print(f"\n=== v3.2 9-Format Audit Kernel Benchmark & Parity on {hname} ({d_out}x{d_in}) ===")
    print(f"{'Format':8s} | {'Imat v2':>8s} | {'RowErr v32':>10s} | {'Spd':>5s} | {'dRowErr':>8s} | {'CD v32':>7s} | {'dObj_vs_v2':>10s}")
    print("-" * 78)

    for fmt in LADDER_V2:
        _ = eng_v3.imatrix_row_err_fast(fmt, W[:256], H_diag)

        core.sync(dev)
        t0 = time.perf_counter()
        row_err_v3 = eng_v3.imatrix_row_err_fast(fmt, W, H_diag)
        core.sync(dev)
        dt_re3 = (time.perf_counter() - t0) * 1000.0

        _, W_im3 = eng_v3.quantize_imatrix_fast(fmt, W, H_diag)
        row_err_v3_exact = (W_im3 - W).pow(2) @ H_diag
        re_diff = ((row_err_v3 - row_err_v3_exact).norm() / (row_err_v3_exact.norm() + 1e-12)).item()
        assert re_diff < 2e-4, f"{fmt} imatrix_row_err_fast analytic mismatch: rel_err={re_diff:.2e}"

        if fmt != "IQ1_S":
            core.sync(dev)
            t0 = time.perf_counter()
            _, W_im2 = eng_v2.quantize_imatrix_fast(fmt, W, H_diag)
            core.sync(dev)
            dt_im2 = (time.perf_counter() - t0) * 1000.0
            row_err_v2 = (W_im2 - W).pow(2) @ H_diag
            assert row_err_v3.sum().item() <= row_err_v2.sum().item() * 1.002, (
                f"{fmt} imatrix v3.2 regressed vs v2: {row_err_v3.sum().item():.4f} > {row_err_v2.sum().item():.4f}"
            )
            del W_im2, row_err_v2
        else:
            dt_im2 = float("nan")
        del W_im3, row_err_v3_exact

        core.sync(dev)
        t0 = time.perf_counter()
        raw_cd3, W_cd3 = eng_v3.quantize_cd_vp(fmt, W, H_syn, H_diag, sweeps=3, HW_target=HW_shift, h_cache=h_cache)
        core.sync(dev)
        dt_cd3 = time.perf_counter() - t0

        assert (eng_v3.unpack(fmt, raw_cd3) - W_cd3).abs().max().item() == 0.0, f"{fmt} pack/unpack roundtrip mismatch!"
        obj3 = ((W_cd3 * (W_cd3 @ H_syn)).sum() - 2.0 * (W_cd3 * HW_shift).sum()).item()

        if fmt != "IQ1_S":
            _, W_cd2 = eng_v2.quantize_cd_vp(fmt, W, H_syn, H_diag, sweeps=3, HW_target=HW_shift)
            obj2 = ((W_cd2 * (W_cd2 @ H_syn)).sum() - 2.0 * (W_cd2 * HW_shift).sum()).item()
            rel_obj_diff = (obj3 - obj2) / (abs(obj2) + 1e-12)
            tol = 2e-3 if fmt in ("Q2_K", "IQ3_XXS") else 5e-4
            assert rel_obj_diff < tol, f"{fmt} CD-VP objective regressed: obj3={obj3:.4f} vs obj2={obj2:.4f} (rel={rel_obj_diff:.2e})"
            del W_cd2
            im2_str = f"{dt_im2:6.1f}ms"
            spd_str = f"{dt_im2/dt_re3:4.1f}x"
            obj_str = f"{rel_obj_diff:+10.2e}"
        else:
            # Verify IQ1_S CD strictly improves over imatrix!
            _, W_im1 = eng_v3.quantize_imatrix_fast("IQ1_S", W, H_diag)
            obj_im1 = ((W_im1 * (W_im1 @ H_syn)).sum() - 2.0 * (W_im1 * HW_shift).sum()).item()
            assert obj3 < obj_im1, f"IQ1_S CD did not improve over imatrix: {obj3} >= {obj_im1}"
            del W_im1
            im2_str = "     new"
            spd_str = "  new"
            obj_str = "   CD<imat"

        print(f"{fmt:8s} | {im2_str} | {dt_re3:8.1f}ms | {spd_str} | {re_diff:8.2e} | {dt_cd3:6.2f}s | {obj_str}")
        del row_err_v3, W_cd3, raw_cd3
        torch.cuda.empty_cache()

    print("\nALL 9 v3.2 KERNELS PASSED ANALYTIC ROW-ERR, BIT-EXACT ROUNDTRIP, SIGNED-D IQ4_XS, AND CD-VP CHECKS!")


if __name__ == "__main__":
    self_test()
