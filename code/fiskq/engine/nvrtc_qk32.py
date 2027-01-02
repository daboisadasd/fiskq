"""
Runtime-Compiled NVRTC CUDA C++ QK=32 Quantization, Unpack & Hessian CD-VP Engine (V22.6).

Compiles directly for the host GPU (sm_80 / sm_86 / sm_89 / sm_90 / sm_120) at import time
using `fiskq.runtime.nvrtc_compile_cubin` — ZERO external CMake/Cargo/NVCC build step!

Design:
  - 1 CUDA warp (32 threads) = 1 GGML QK=32 block (1 thread per weight element).
  - 2D `blockIdx.y` expert batching across ALL imatrix & Hessian CD-VP kernels (zero serial Python loops).
  - 4-step branchless SMEM binary search for IQ4_NL + owner-lane-only quantization in CD-VP (32x less work).
  - Bit-exact GGML formats supported:
      * MXFP4  (id=39, 17 B/32, 4.25 bpw)
      * IQ4_NL (id=20, 18 B/32, 4.50 bpw)
      * Q5_0   (id=6,  22 B/32, 5.50 bpw)
      * Q8_0   (id=8,  34 B/32, 8.50 bpw)
"""
from __future__ import annotations

import ctypes
import time
from typing import Any

import torch

from fiskq import runtime as _rt

QK32 = 32
QK32_META = {
    "MXFP4":  {"id": 39, "bytes": 17, "bpw": 4.25, "has_fp16_d": False},
    "IQ4_NL": {"id": 20, "bytes": 18, "bpw": 4.50, "has_fp16_d": True},
    "Q5_0":   {"id": 6,  "bytes": 22, "bpw": 5.50, "has_fp16_d": True},
    "Q8_0":   {"id": 8,  "bytes": 34, "bpw": 8.50, "has_fp16_d": True},
}

CUDA_QK32_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

// Headerless bit-exact IEEE-754 FP32 <-> FP16 & BF16 (zero CUDA SDK header dependencies!)
__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    uint32_t f = __float_as_uint(x);
    uint32_t s = (f >> 16) & 0x8000u;
    int e = (int)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t round_bit = 1u << (sh - 1);
        uint32_t hm = (m + round_bit - 1u + ((m >> sh) & 1u)) >> sh;
        return (uint16_t)(s | hm);
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7BFFu);
    }
    // Round-to-nearest-even
    uint32_t rb = (m >> 13) & 1u;
    uint32_t r = m + 0xFFFu + rb;
    if (r & 0x800000u) { r = 0; ++e; if (e >= 31) return (uint16_t)(s | 0x7BFFu); }
    return (uint16_t)(s | ((uint32_t)e << 10) | (r >> 13));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __constant__ float K_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};
__device__ __constant__ float K_IQ4NL_MID[15] = {
    -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f, -4.5f,
       7.0f,  19.0f,  31.5f,  45.5f,  61.0f,  79.0f, 101.0f
};
__device__ __constant__ float K_MXFP4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// 4-step branchless binary search for strictly ascending IQ4_NL LUT (exact tie-break to lower idx on <)
__device__ __forceinline__ uint8_t nearest_iq4nl_bsearch(float val) {
    int lo = 0;
    if (val > K_IQ4NL_MID[7])      lo += 8;
    if (val > K_IQ4NL_MID[lo + 3]) lo += 4;
    if (val > K_IQ4NL_MID[lo + 1]) lo += 2;
    if (val > K_IQ4NL_MID[lo])     lo += 1;
    return (uint8_t)lo;
}

__device__ __forceinline__ uint8_t nearest_lut16(float val, const float* __restrict__ lut) {
    uint8_t best = 0;
    float best_d = fabsf(val - lut[0]);
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        float d = fabsf(val - lut[i]);
        if (d < best_d) {
            best_d = d;
            best = (uint8_t)i;
        }
    }
    return best;
}

// Each block has 4 warps (128 threads) = 4 GGML QK=32 blocks; blockIdx.y = expert batch index!
extern "C" __global__ void quant_iq4nl_imatrix(
    const float* __restrict__ W,      // [B, R, C]
    const float* __restrict__ h_diag, // [C] (hd_batched=0) or [B, C] (hd_batched=1)
    uint8_t* __restrict__ raw_out,    // [B, R, nb, 18]
    float* __restrict__ wq_out,       // [B, R, C]
    int R, int C, int n_iter, int hd_batched
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

    const int b_exp = blockIdx.y;
    W       += (long long)b_exp * R * C;
    wq_out  += (long long)b_exp * R * C;
    raw_out += (long long)b_exp * total_blks * 18;
    if (hd_batched) h_diag += (long long)b_exp * C;

    const int r = warp_id / nb;
    const int b = warp_id - r * nb;
    const int col = (b << 5) + lane;

    const float wf = W[(long long)r * C + col];
    const float hw = fmaxf(h_diag[col], 1e-12f);
    const float amax = warp_max(fabsf(wf));

    float d = fmaxf(amax / 118.0f, 1e-12f);
    uint8_t idx = 0;
    for (int it = 0; it < n_iter; ++it) {
        idx = nearest_iq4nl_bsearch(wf / d);
        float q = K_IQ4NL[idx];
        float num = warp_sum(hw * wf * q);
        float den = fmaxf(warp_sum(hw * q * q), 1e-12f);
        float dn = fminf(fmaxf(num / den, -65504.0f), 65504.0f);
        if (fabsf(dn) > 1e-12f) d = dn;
    }

    uint16_t d_bits = (amax > 0.0f) ? f32_to_f16(d) : (uint16_t)0;
    float df = f16_to_f32(d_bits);
    float safe_d = (fabsf(df) > 1e-12f) ? df : 1.0f;
    idx = nearest_iq4nl_bsearch(wf / safe_d);
    wq_out[(long long)r * C + col] = K_IQ4NL[idx] * df;

    uint8_t* dst = raw_out + (long long)warp_id * 18;
    if (lane == 0) {
        dst[0] = (uint8_t)(d_bits & 0xFF);
        dst[1] = (uint8_t)(d_bits >> 8);
    }
    uint8_t hi_idx = (uint8_t)__shfl_down_sync(0xffffffffu, (int)idx, 16);
    if (lane < 16) {
        dst[2 + lane] = (idx & 0x0F) | ((hi_idx & 0x0F) << 4);
    }
}

extern "C" __global__ void quant_mxfp4_imatrix(
    const float* __restrict__ W,      // [B, R, C]
    const float* __restrict__ h_diag, // [C] or [B, C]
    uint8_t* __restrict__ raw_out,    // [B, R, nb, 17]
    float* __restrict__ wq_out,       // [B, R, C]
    int R, int C, int hd_batched
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

    const int b_exp = blockIdx.y;
    W       += (long long)b_exp * R * C;
    wq_out  += (long long)b_exp * R * C;
    raw_out += (long long)b_exp * total_blks * 17;
    if (hd_batched) h_diag += (long long)b_exp * C;

    const int r = warp_id / nb;
    const int b = warp_id - r * nb;
    const int col = (b << 5) + lane;

    const float wf = W[(long long)r * C + col];
    const float hw = fmaxf(h_diag[col], 1e-12f);
    const float amax = warp_max(fabsf(wf));

    float e_base = floorf(log2f(fmaxf(amax / 12.0f, ldexpf(1.0f, -127))) + 128.5f);
    e_base = fminf(fmaxf(e_base, 1.0f), 254.0f);

    float best_err = 1e38f;
    uint8_t best_e = (uint8_t)e_base;
    uint8_t best_idx = 0;

    #pragma unroll
    for (int de = -1; de <= 1; ++de) {
        float ec = fminf(fmaxf(e_base + (float)de, 1.0f), 254.0f);
        float df = exp2f(ec - 128.0f);
        uint8_t idx = nearest_lut16(wf / df, K_MXFP4);
        float diff = wf - K_MXFP4[idx] * df;
        float err = warp_sum(hw * diff * diff);
        if (err < best_err) {
            best_err = err;
            best_e = (uint8_t)ec;
            best_idx = idx;
        }
    }
    if (amax == 0.0f) best_e = 0;
    float df_fin = exp2f((float)best_e - 128.0f);
    wq_out[(long long)r * C + col] = K_MXFP4[best_idx] * df_fin;

    uint8_t* dst = raw_out + (long long)warp_id * 17;
    if (lane == 0) dst[0] = best_e;
    uint8_t hi_idx = (uint8_t)__shfl_down_sync(0xffffffffu, (int)best_idx, 16);
    if (lane < 16) {
        dst[1 + lane] = (best_idx & 0x0F) | ((hi_idx & 0x0F) << 4);
    }
}

extern "C" __global__ void quant_q5_0_imatrix(
    const float* __restrict__ W,      // [B, R, C]
    const float* __restrict__ h_diag, // [C] or [B, C]
    uint8_t* __restrict__ raw_out,    // [B, R, nb, 22]
    float* __restrict__ wq_out,       // [B, R, C]
    int R, int C, int n_iter, int hd_batched
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

    const int b_exp = blockIdx.y;
    W       += (long long)b_exp * R * C;
    wq_out  += (long long)b_exp * R * C;
    raw_out += (long long)b_exp * total_blks * 22;
    if (hd_batched) h_diag += (long long)b_exp * C;

    const int r = warp_id / nb;
    const int b = warp_id - r * nb;
    const int col = (b << 5) + lane;

    const float wf = W[(long long)r * C + col];
    const float hw = fmaxf(h_diag[col], 1e-12f);
    const float amax = warp_max(fabsf(wf));

    float d = fmaxf(amax / 15.5f, 1e-12f);
    for (int it = 0; it < n_iter; ++it) {
        float qs = fminf(fmaxf(rintf(wf / d), -16.0f), 15.0f);
        float num = warp_sum(hw * wf * qs);
        float den = fmaxf(warp_sum(hw * qs * qs), 1e-12f);
        if (amax > 0.0f) {
            float dn = fabsf(num / den);
            d = fminf(fmaxf(dn, 1e-12f), 65504.0f);
        }
    }
    uint16_t d_bits = (amax > 0.0f) ? f32_to_f16(d) : (uint16_t)0;
    float df = f16_to_f32(d_bits);
    int qs_i = (df > 0.0f) ? (int)fminf(fmaxf(rintf(wf / df), -16.0f), 15.0f) : 0;
    int q5 = qs_i + 16; // 0..31
    wq_out[(long long)r * C + col] = (float)qs_i * df;

    uint32_t qh = __ballot_sync(0xffffffffu, (q5 & 16) != 0);
    uint8_t* dst = raw_out + (long long)warp_id * 22;
    if (lane == 0) {
        dst[0] = (uint8_t)(d_bits & 0xFF);
        dst[1] = (uint8_t)(d_bits >> 8);
        dst[2] = (uint8_t)(qh & 0xFF);
        dst[3] = (uint8_t)((qh >> 8) & 0xFF);
        dst[4] = (uint8_t)((qh >> 16) & 0xFF);
        dst[5] = (uint8_t)((qh >> 24) & 0xFF);
    }
    int hi_q = __shfl_down_sync(0xffffffffu, q5, 16);
    if (lane < 16) {
        dst[6 + lane] = (uint8_t)((q5 & 0x0F) | ((hi_q & 0x0F) << 4));
    }
}

extern "C" __global__ void quant_q8_0_imatrix(
    const float* __restrict__ W,      // [B, R, C]
    const float* __restrict__ h_diag, // [C] or [B, C]
    uint8_t* __restrict__ raw_out,    // [B, R, nb, 34]
    float* __restrict__ wq_out,       // [B, R, C]
    int R, int C, int hd_batched
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

    const int b_exp = blockIdx.y;
    W       += (long long)b_exp * R * C;
    wq_out  += (long long)b_exp * R * C;
    raw_out += (long long)b_exp * total_blks * 34;
    if (hd_batched) h_diag += (long long)b_exp * C;

    const int r = warp_id / nb;
    const int b = warp_id - r * nb;
    const int col = (b << 5) + lane;

    const float wf = W[(long long)r * C + col];
    const float hw = fmaxf(h_diag[col], 1e-12f);
    const float amax = warp_max(fabsf(wf));

    uint16_t d_bits = f32_to_f16(fmaxf(amax / 127.0f, 1e-12f));
    float df = fmaxf(f16_to_f32(d_bits), 1e-12f);
    float q = fminf(fmaxf(rintf(wf / df), -127.0f), 127.0f);
    float num = warp_sum(hw * wf * q);
    float den = fmaxf(warp_sum(hw * q * q), 1e-12f);
    float d_opt = fminf(fmaxf(num / den, -65504.0f), 65504.0f);
    // Anti-clipping guard: prevent extreme calibration H_diag skew from shrinking Q8_0 scale & clipping OOD weights!
    float d_min_safe = 0.85f * (amax / 127.0f);
    if (d_opt >= 0.0f && d_opt < d_min_safe) d_opt = d_min_safe;
    d_bits = (amax > 0.0f) ? f32_to_f16(d_opt) : (uint16_t)0;
    df = f16_to_f32(d_bits);
    int qi = (fabsf(df) > 1e-12f) ? (int)fminf(fmaxf(rintf(wf / df), -127.0f), 127.0f) : 0;
    wq_out[(long long)r * C + col] = (float)qi * df;

    uint8_t* dst = raw_out + (long long)warp_id * 34;
    if (lane == 0) {
        dst[0] = (uint8_t)(d_bits & 0xFF);
        dst[1] = (uint8_t)(d_bits >> 8);
    }
    dst[2 + lane] = (uint8_t)((int8_t)qi);
}

// Fused Unpack Kernels (raw_u8 -> BF16 or FP32 directly on GPU, optional s_d STE scale!)
__device__ __forceinline__ float decode_qk32_elem(
    const uint8_t* __restrict__ raw, int warp_id, int lane, int fmt_code, const float* __restrict__ s_d
) {
    float val = 0.0f;
    if (fmt_code == 0) {
        const uint8_t* src = raw + (long long)warp_id * 17;
        float d = exp2f((float)src[0] - 128.0f);
        if (s_d != nullptr) d *= s_d[warp_id];
        uint8_t byte_q = src[1 + (lane & 15)];
        int nib = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        val = K_MXFP4[nib] * d;
    } else if (fmt_code == 1) {
        const uint8_t* src = raw + (long long)warp_id * 18;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        if (s_d != nullptr) {
            float cand = fminf(fmaxf(d * s_d[warp_id], -65504.0f), 65504.0f);
            d = f16_to_f32(f32_to_f16(cand));
        }
        uint8_t byte_q = src[2 + (lane & 15)];
        int nib = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        val = K_IQ4NL[nib] * d;
    } else if (fmt_code == 2) {
        const uint8_t* src = raw + (long long)warp_id * 22;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        if (s_d != nullptr) {
            float cand = fminf(fmaxf(d * s_d[warp_id], -65504.0f), 65504.0f);
            d = f16_to_f32(f32_to_f16(cand));
        }
        uint32_t qh = (uint32_t)src[2] | ((uint32_t)src[3] << 8) | ((uint32_t)src[4] << 16) | ((uint32_t)src[5] << 24);
        uint8_t byte_q = src[6 + (lane & 15)];
        int lo4 = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        int hi1 = ((qh >> lane) & 1) << 4;
        val = (float)((lo4 | hi1) - 16) * d;
    } else {
        const uint8_t* src = raw + (long long)warp_id * 34;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        if (s_d != nullptr) {
            float cand = fminf(fmaxf(d * s_d[warp_id], -65504.0f), 65504.0f);
            d = f16_to_f32(f32_to_f16(cand));
        }
        val = (float)((int8_t)src[2 + lane]) * d;
    }
    return val;
}

extern "C" __global__ void unpack_qk32_bf16(
    const uint8_t* __restrict__ raw,
    const float* __restrict__ s_d,
    uint16_t* __restrict__ out,
    int total_blks,
    int fmt_code
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_blks) return;
    out[(long long)warp_id * 32 + lane] = f32_to_bf16(decode_qk32_elem(raw, warp_id, lane, fmt_code, s_d));
}

extern "C" __global__ void unpack_qk32_fp32(
    const uint8_t* __restrict__ raw,
    const float* __restrict__ s_d,
    float* __restrict__ out,
    int total_blks,
    int fmt_code
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_blks) return;
    out[(long long)warp_id * 32 + lane] = decode_qk32_elem(raw, warp_id, lane, fmt_code, s_d);
}

// V22.6 Exact Gauss-Seidel Single-Block Hessian CD-VP Kernel (2D expert batched, zero aliasing UB, 32x less work!)
//   - Single in-place `float* __restrict__ Wq` (fixes prior __restrict__ aliasing UB!).
//   - Owner lane `lane == k` computes nearest_iq4nl_bsearch / quantize and broadcasts `dw` via __shfl_sync!
//   - 2D `blockIdx.y` batches all B experts in a single launch.
extern "C" __global__ void cdvp_block_step_qk32(
    float* __restrict__ Wq,           // [B, R, C] in-place
    const float* __restrict__ EH,     // [B, R, C]
    const float* __restrict__ H_bb,   // [B, 32, 32] exact diagonal block H[b, c0:c1, c0:c1]
    uint8_t* __restrict__ raw_all,    // [B, R, nb, bpb]
    float* __restrict__ dW_block,     // [B, R, 32]
    int R, int C, int b, int fmt_code, int n_inner
) {
    const int b_exp = blockIdx.y;
    const int nb = C >> 5;
    const int bpb = (fmt_code == 1) ? 18 : ((fmt_code == 0) ? 17 : 22);
    Wq       += (long long)b_exp * R * C;
    EH       += (long long)b_exp * R * C;
    H_bb     += (long long)b_exp * 1024;
    raw_all  += (long long)b_exp * R * nb * bpb;
    dW_block += (long long)b_exp * R * 32;

    __shared__ float s_H[32][33];  // +1 padding avoids bank conflicts on column access!
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        s_H[i >> 5][i & 31] = H_bb[i];
    }
    __syncthreads();

    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= R) return;

    const int col = (b << 5) + lane;
    const long long idx_rc = (long long)r * C + col;
    const float w_orig = Wq[idx_rc];
    const float eh_orig = EH[idx_rc];
    const long long warp_blk = (long long)r * nb + b;

    float d_cur = 1.0f;
    uint8_t e_cur = 128;
    if (fmt_code == 1) {
        const uint8_t* src = raw_all + warp_blk * 18;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        d_cur = f16_to_f32(db);
    } else if (fmt_code == 0) {
        const uint8_t* src = raw_all + warp_blk * 17;
        e_cur = src[0];
        d_cur = exp2f((float)e_cur - 128.0f);
    } else {
        const uint8_t* src = raw_all + warp_blk * 22;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        d_cur = f16_to_f32(db);
    }

    float best_w = w_orig;
    float best_delta_loss = 0.0f;
    uint16_t best_d16 = 0;
    uint8_t best_e8 = e_cur;
    uint8_t best_code = 0;
    bool improved = false;

    if (fabsf(d_cur) > 1e-12f) {
        const float inv_d = 1.0f / d_cur;
        float w_gs = w_orig;
        float eh_gs = eh_orig;
        uint8_t code_gs = 0;
        if (fmt_code == 1) code_gs = nearest_iq4nl_bsearch(w_gs * inv_d);
        else if (fmt_code == 0) code_gs = nearest_lut16(w_gs * inv_d, K_MXFP4);
        else code_gs = (uint8_t)((int)fminf(fmaxf(rintf(w_gs * inv_d), -16.0f), 15.0f) + 16);

        for (int it = 0; it < n_inner; ++it) {
            int any_mv = 0;
            for (int k = 0; k < 32; ++k) {
                float dw = 0.0f;
                if (lane == k) {
                    float h_k = fmaxf(s_H[k][k], 1e-12f);
                    float w_tgt = w_gs - eh_gs / h_k;
                    float w_new_k = w_gs;
                    uint8_t c_new_k = code_gs;
                    if (fmt_code == 1) {
                        c_new_k = nearest_iq4nl_bsearch(w_tgt * inv_d);
                        w_new_k = K_IQ4NL[c_new_k] * d_cur;
                    } else if (fmt_code == 0) {
                        c_new_k = nearest_lut16(w_tgt * inv_d, K_MXFP4);
                        w_new_k = K_MXFP4[c_new_k] * d_cur;
                    } else {
                        int qi = (int)fminf(fmaxf(rintf(w_tgt * inv_d), -16.0f), 15.0f);
                        c_new_k = (uint8_t)(qi + 16);
                        w_new_k = (float)qi * d_cur;
                    }
                    dw = w_new_k - w_gs;
                    if (dw != 0.0f) {
                        w_gs = w_new_k;
                        code_gs = c_new_k;
                        any_mv = 1;
                    }
                }
                dw = __shfl_sync(0xffffffffu, dw, k);
                if (dw != 0.0f) {
                    eh_gs = fmaf(dw, s_H[k][lane], eh_gs);
                }
            }
            if (!__any_sync(0xffffffffu, any_mv)) break;
        }
        float dW_gs = w_gs - w_orig;
        float delta_gs = warp_sum(dW_gs * (eh_orig + eh_gs));
        if (delta_gs < best_delta_loss - 1e-12f) {
            best_delta_loss = delta_gs;
            best_w = w_gs;
            best_code = code_gs;
            best_d16 = f32_to_f16(d_cur);
            best_e8 = e_cur;
            improved = true;
        }

        // Step 2: Exact optimal FP16 scale refit on the Gauss-Seidel codes (IQ4_NL / Q5_0)
        if (fmt_code == 1 || fmt_code == 2) {
            float q_val = (fmt_code == 1) ? K_IQ4NL[code_gs] : (float)((int)code_gs - 16);
            float Hq_lane = 0.0f;
            float Hw_lane = 0.0f;
            #pragma unroll 4
            for (int k = 0; k < 32; ++k) {
                float qk = __shfl_sync(0xffffffffu, q_val, k);
                float wk = __shfl_sync(0xffffffffu, w_orig, k);
                float hkl = s_H[k][lane];
                Hq_lane = fmaf(qk, hkl, Hq_lane);
                Hw_lane = fmaf(wk, hkl, Hw_lane);
            }
            float num = warp_sum(q_val * (Hw_lane - eh_orig));
            float den = warp_sum(q_val * Hq_lane);
            if (den > 1e-12f) {
                float d_opt = fminf(fmaxf(num / den, -65504.0f), 65504.0f);
                uint16_t d16_opt = f32_to_f16(d_opt);
                float df_opt = f16_to_f32(d16_opt);
                float w_opt = q_val * df_opt;
                float dW_opt = w_opt - w_orig;
                float eh_opt = eh_orig + (df_opt * Hq_lane - Hw_lane);
                float delta_opt = warp_sum(dW_opt * (eh_orig + eh_opt));
                if (delta_opt < best_delta_loss - 1e-12f) {
                    best_delta_loss = delta_opt;
                    best_w = w_opt;
                    best_code = code_gs;
                    best_d16 = d16_opt;
                    improved = true;
                }
            }
        }
    }

    if (improved) {
        if (fmt_code == 1) {
            uint8_t* dst = raw_all + warp_blk * 18;
            if (lane == 0) {
                dst[0] = (uint8_t)(best_d16 & 0xFF); dst[1] = (uint8_t)(best_d16 >> 8);
            }
            uint8_t hi = (uint8_t)__shfl_down_sync(0xffffffffu, (int)best_code, 16);
            if (lane < 16) dst[2 + lane] = (best_code & 0x0F) | ((hi & 0x0F) << 4);
        } else if (fmt_code == 0) {
            uint8_t* dst = raw_all + warp_blk * 17;
            if (lane == 0) dst[0] = best_e8;
            uint8_t hi = (uint8_t)__shfl_down_sync(0xffffffffu, (int)best_code, 16);
            if (lane < 16) dst[1 + lane] = (best_code & 0x0F) | ((hi & 0x0F) << 4);
        } else {
            uint32_t qh = __ballot_sync(0xffffffffu, (best_code & 16) != 0);
            uint8_t* dst = raw_all + warp_blk * 22;
            if (lane == 0) {
                dst[0] = (uint8_t)(best_d16 & 0xFF); dst[1] = (uint8_t)(best_d16 >> 8);
                dst[2] = (uint8_t)(qh & 0xFF); dst[3] = (uint8_t)((qh >> 8) & 0xFF);
                dst[4] = (uint8_t)((qh >> 16) & 0xFF); dst[5] = (uint8_t)((qh >> 24) & 0xFF);
            }
            int hi = __shfl_down_sync(0xffffffffu, (int)best_code, 16);
            if (lane < 16) dst[6 + lane] = (uint8_t)((best_code & 0x0F) | ((hi & 0x0F) << 4));
        }
        Wq[idx_rc] = best_w;
        dW_block[(long long)r * 32 + lane] = best_w - w_orig;
    } else {
        dW_block[(long long)r * 32 + lane] = 0.0f;
    }
}
"""

_FMT_CODE = {"MXFP4": 0, "IQ4_NL": 1, "Q5_0": 2, "Q8_0": 3}


class NVRTCQK32Engine:
    """Singleton NVRTC-compiled CUDA driver launcher for QK=32 kernels (V22.6 2D-batched)."""

    _instances: dict[int, "NVRTCQK32Engine"] = {}

    def __init__(self, device_index: int = 0):
        t0 = time.perf_counter()
        self.device_index = device_index
        self.cu = _rt.load_cuda_driver()
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cubin, arch = _rt.nvrtc_compile_cubin(
            CUDA_QK32_SRC,
            prog_name="fiskq_qk32.cu",
            device_index=device_index,
        )
        self.mod = ctypes.c_void_p()
        with torch.cuda.device(device_index):
            _ = torch.zeros(1, device=f"cuda:{device_index}")
            rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), cubin)
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData(fiskq_qk32) failed: rc={rc}")

            self.fns: dict[str, ctypes.c_void_p] = {}
            for name in (
                "quant_iq4nl_imatrix",
                "quant_mxfp4_imatrix",
                "quant_q5_0_imatrix",
                "quant_q8_0_imatrix",
                "unpack_qk32_bf16",
                "unpack_qk32_fp32",
                "cdvp_block_step_qk32",
            ):
                fn = ctypes.c_void_p()
                rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8"))
                if rc != 0:
                    raise RuntimeError(f"cuModuleGetFunction({name}) failed: rc={rc}")
                self.fns[name] = fn
        print(f"[Kernel] NVRTC compiled QK=32 V22.6 (IQ4_NL/MXFP4/Q5_0/Q8_0) {arch} CUBIN in {time.perf_counter()-t0:.2f}s", flush=True)

    @classmethod
    def get(cls, device: torch.device) -> "NVRTCQK32Engine":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            with torch.cuda.device(idx):
                inst = cls(idx)
            cls._instances[idx] = inst
        return inst

    def _launch(self, fn_name: str, grid_x: int, block_x: int, args: list[Any], stream: int, grid_y: int = 1):
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device_index):
            rc = self.cu.cuLaunchKernel(
                self.fns[fn_name],
                grid_x, grid_y, 1,
                block_x, 1, 1,
                0, ctypes.c_void_p(stream), arr, None,
            )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({fn_name}) failed: rc={rc}")

    @torch.no_grad()
    def quantize_imatrix(
        self, fmt: str, W: torch.Tensor, h_diag: torch.Tensor, n_iter: int = 3, return_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Wf = W.float().contiguous()
        hf = h_diag.float().contiguous()
        R, C = Wf.shape
        nb = C // QK32
        bpb = QK32_META[fmt]["bytes"]
        raw = torch.empty((R, nb, bpb), device=Wf.device, dtype=torch.uint8)
        wq = torch.empty((R, C), device=Wf.device, dtype=torch.float32)

        total_blks = R * nb
        threads = 128
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(Wf.device).cuda_stream

        pW = ctypes.c_uint64(Wf.data_ptr())
        pH = ctypes.c_uint64(hf.data_ptr())
        pR = ctypes.c_uint64(raw.data_ptr())
        pQ = ctypes.c_uint64(wq.data_ptr())
        cR, cC, cIt, cHb = ctypes.c_int(R), ctypes.c_int(C), ctypes.c_int(n_iter), ctypes.c_int(0)

        if fmt == "IQ4_NL":
            self._launch("quant_iq4nl_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cIt, cHb], stream)
        elif fmt == "MXFP4":
            self._launch("quant_mxfp4_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cHb], stream)
        elif fmt == "Q5_0":
            self._launch("quant_q5_0_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cIt, cHb], stream)
        elif fmt == "Q8_0":
            self._launch("quant_q8_0_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cHb], stream)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return raw, (wq if return_fp32 else wq.to(torch.bfloat16))

    @torch.no_grad()
    def quantize_imatrix_batch(
        self, fmt: str, W_b: torch.Tensor, h_diag_b: torch.Tensor, n_iter: int = 3, return_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """2D-batched QK=32 imatrix quantization for [B, R, C] weights with [B, C] (or [C]) h_diag."""
        Wf = W_b.float().contiguous()
        hf = h_diag_b.float().contiguous()
        B, R, C = Wf.shape
        nb = C // QK32
        bpb = QK32_META[fmt]["bytes"]
        hd_batched = 1 if hf.ndim == 2 else 0
        raw = torch.empty((B, R, nb, bpb), device=Wf.device, dtype=torch.uint8)
        wq = torch.empty((B, R, C), device=Wf.device, dtype=torch.float32)

        total_blks = R * nb
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(Wf.device).cuda_stream

        pW = ctypes.c_uint64(Wf.data_ptr())
        pH = ctypes.c_uint64(hf.data_ptr())
        pR = ctypes.c_uint64(raw.data_ptr())
        pQ = ctypes.c_uint64(wq.data_ptr())
        cR, cC, cIt, cHb = ctypes.c_int(R), ctypes.c_int(C), ctypes.c_int(n_iter), ctypes.c_int(hd_batched)

        if fmt == "IQ4_NL":
            self._launch("quant_iq4nl_imatrix", grid, 128, [pW, pH, pR, pQ, cR, cC, cIt, cHb], stream, grid_y=B)
        elif fmt == "MXFP4":
            self._launch("quant_mxfp4_imatrix", grid, 128, [pW, pH, pR, pQ, cR, cC, cHb], stream, grid_y=B)
        elif fmt == "Q5_0":
            self._launch("quant_q5_0_imatrix", grid, 128, [pW, pH, pR, pQ, cR, cC, cIt, cHb], stream, grid_y=B)
        elif fmt == "Q8_0":
            self._launch("quant_q8_0_imatrix", grid, 128, [pW, pH, pR, pQ, cR, cC, cHb], stream, grid_y=B)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return raw, (wq if return_fp32 else wq.to(torch.bfloat16))

    @torch.no_grad()
    def unpack_bf16(
        self, fmt: str, raw_u8: torch.Tensor, shape_pt: tuple[int, ...], s_d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raw_c = raw_u8.contiguous()
        sd_c = s_d.float().contiguous() if s_d is not None else None
        numel = 1
        for d in shape_pt:
            numel *= d
        total_blks = numel // QK32
        out = torch.empty(shape_pt, device=raw_c.device, dtype=torch.bfloat16)
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(raw_c.device).cuda_stream
        self._launch(
            "unpack_qk32_bf16", grid, 128,
            [
                ctypes.c_uint64(raw_c.data_ptr()),
                ctypes.c_uint64(sd_c.data_ptr() if sd_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int(total_blks),
                ctypes.c_int(_FMT_CODE[fmt]),
            ],
            stream,
        )
        return out

    @torch.no_grad()
    def unpack_fp32(
        self, fmt: str, raw_u8: torch.Tensor, shape_pt: tuple[int, ...], s_d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raw_c = raw_u8.contiguous()
        sd_c = s_d.float().contiguous() if s_d is not None else None
        numel = 1
        for d in shape_pt:
            numel *= d
        total_blks = numel // QK32
        out = torch.empty(shape_pt, device=raw_c.device, dtype=torch.float32)
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(raw_c.device).cuda_stream
        self._launch(
            "unpack_qk32_fp32", grid, 128,
            [
                ctypes.c_uint64(raw_c.data_ptr()),
                ctypes.c_uint64(sd_c.data_ptr() if sd_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int(total_blks),
                ctypes.c_int(_FMT_CODE[fmt]),
            ],
            stream,
        )
        return out

    @staticmethod
    @torch.no_grad()
    def fold_scales_inplace(fmt: str, raw_u8: torch.Tensor, s_d: torch.Tensor) -> torch.Tensor:
        """Exact FP16 scale fold into QK=32 block scale `d` (bytes 0:2) for IQ4_NL / Q5_0 / Q8_0."""
        if not QK32_META[fmt]["has_fp16_d"]:
            raise ValueError(f"{fmt} does not have an FP16 block scale `d`")
        d_old = raw_u8[..., 0:2].contiguous().view(torch.float16).squeeze(-1).float()
        s_f = s_d.to(device=raw_u8.device, dtype=torch.float32).view_as(d_old)
        d_new = (d_old * s_f).clamp(-65504.0, 65504.0).to(torch.float16)
        raw_u8[..., 0:2] = d_new.unsqueeze(-1).contiguous().view(torch.uint8)
        return raw_u8

    @torch.no_grad()
    def _refit_qk32_d_batch_inplace(
        self,
        fmt: str,
        raw_b: torch.Tensor,   # [B, R, nb, bpb]
        Q_b: torch.Tensor,     # [B, R, C] fp32
        H_b: torch.Tensor,     # [B, C, C] fp32
        C_b: torch.Tensor,     # [B, R, C] fp32
        ridge: float = 1e-2,
        clamp_range: tuple[float, float] = (0.70, 1.40),
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Closed-form exact multi-block FP16 `d` refit across ALL nb QK=32 blocks simultaneously."""
        if not QK32_META[fmt]["has_fp16_d"]:
            return raw_b, Q_b, 0
        B, R, C = Q_b.shape
        nb = C // QK32
        dev = Q_b.device
        Q_blk = Q_b.view(B, R, nb, QK32)
        C_blk = C_b.view(B, R, nb, QK32)

        G = torch.empty((B, R, nb, nb), device=dev, dtype=torch.float32)
        for b in range(nb):
            c0, c1 = b * QK32, (b + 1) * QK32
            QbH = torch.bmm(Q_blk[:, :, b, :], H_b[:, c0:c1, c0:]).view(B, R, nb - b, QK32)
            g_col = (Q_blk[:, :, b:, :] * QbH).sum(dim=-1)
            G[:, :, b:, b] = g_col
            if b < nb - 1:
                G[:, :, b, b + 1:] = g_col[:, :, 1:]
        rhs = (Q_blk * C_blk).sum(dim=-1)

        G_flat = G.view(B * R, nb, nb)
        rhs_flat = rhs.view(B * R, nb)
        tr = G_flat.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp_min(1e-8)
        eye = torch.eye(nb, device=dev, dtype=torch.float32)
        sol, info = torch.linalg.solve_ex(
            G_flat + (ridge * tr)[:, None, None] * eye[None, :, :],
            (rhs_flat + (ridge * tr)[:, None]).unsqueeze(-1),
        )
        alpha = sol.squeeze(-1).view(B, R, nb)
        bad = (info.view(B, R) != 0) | (~torch.isfinite(alpha).all(dim=-1))
        alpha = torch.where(bad.unsqueeze(-1), torch.ones_like(alpha), alpha.clamp(clamp_range[0], clamp_range[1]))

        d_old = raw_b[..., 0:2].contiguous().view(torch.float16).squeeze(-1)
        d_old_f = d_old.float()
        nz = (d_old_f.abs() > 0.0) & torch.isfinite(d_old_f)
        d_new = torch.where(nz, (d_old_f * alpha).clamp(-65504.0, 65504.0).to(torch.float16), d_old)
        safe_old = torch.where(nz, d_old_f, torch.ones_like(d_old_f))
        r_real = torch.where(nz, d_new.float() / safe_old, torch.ones_like(d_old_f))

        r_flat = r_real.view(B * R, nb)
        obj_old = G_flat.sum(dim=(1, 2)) - 2.0 * rhs_flat.sum(dim=-1)
        Gr = torch.bmm(G_flat, r_flat.unsqueeze(-1)).squeeze(-1)
        obj_new = (r_flat * Gr).sum(dim=-1) - 2.0 * (r_flat * rhs_flat).sum(dim=-1)
        d_obj = (obj_new - obj_old).view(B, R)
        accept = (d_obj < -1e-9) & torch.isfinite(d_obj) & torch.isfinite(d_new.float()).all(dim=-1) & (~bad)
        n_acc = int(accept.sum().item())
        if n_acc > 0:
            d_new_u8 = d_new.unsqueeze(-1).contiguous().view(torch.uint8)
            raw_b[..., 0:2] = torch.where(accept[:, :, None, None], d_new_u8, raw_b[..., 0:2])
            Q_cand = (Q_blk * r_real.unsqueeze(-1)).view(B, R, C)
            Q_b = torch.where(accept[:, :, None], Q_cand, Q_b)
        return raw_b, Q_b, n_acc

    @torch.no_grad()
    def quantize_hessian_cdvp(
        self,
        fmt: str,
        W: torch.Tensor,
        H: torch.Tensor,
        H_fq: torch.Tensor | None = None,
        gptaq_beta: float = 0.25,
        sweeps: int | None = None,
        hw_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_b, Wq_b = self.quantize_hessian_cdvp_batch(
            fmt,
            W.unsqueeze(0),
            H.unsqueeze(0),
            H_fq_b=(H_fq.unsqueeze(0) if H_fq is not None else None),
            gptaq_beta=gptaq_beta,
            sweeps=sweeps,
            hw_shift_b=(hw_shift.unsqueeze(0) if hw_shift is not None else None),
        )
        return raw_b.squeeze(0), Wq_b.squeeze(0)

    @torch.no_grad()
    def quantize_hessian_cdvp_batch(
        self,
        fmt: str,
        W_b: torch.Tensor,                    # [B, R, C]
        H_b: torch.Tensor,                    # [B, C, C]
        H_fq_b: torch.Tensor | None = None,   # [B, C, C]
        gptaq_beta: float = 0.25,
        sweeps: int | None = None,
        hw_shift_b: torch.Tensor | None = None,
        refit_multi_block_d: bool = True,
        return_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """V22.6 2D-Batched Full-Hessian CD-VP + Batched Multi-Block FP16 `d` Refit across B experts."""
        B, R, C = W_b.shape
        H_f = H_b.float().contiguous()
        h_diag = H_f.diagonal(dim1=1, dim2=2).clamp(min=1e-12).contiguous()

        if fmt == "Q8_0":
            return self.quantize_imatrix_batch(fmt, W_b, h_diag, n_iter=1, return_fp32=return_fp32)

        W_work = W_b.float().clone().contiguous()
        if (H_fq_b is not None and gptaq_beta > 0.0) or (hw_shift_b is not None):
            L, info = torch.linalg.cholesky_ex(H_f)
            ok = (info == 0)
            if bool(ok.any().item()):
                rhs = (
                    torch.bmm(W_work, H_fq_b.float() - H_f) * gptaq_beta
                    if (H_fq_b is not None and gptaq_beta > 0.0)
                    else torch.zeros_like(W_work)
                )
                if hw_shift_b is not None:
                    rhs = rhs + hw_shift_b.float()
                if bool(ok.all().item()):
                    delta = torch.cholesky_solve(rhs.transpose(1, 2), L).transpose(1, 2)
                else:
                    idx_ok = ok.nonzero().flatten()
                    delta = torch.zeros_like(W_work)
                    delta[idx_ok] = torch.cholesky_solve(rhs[idx_ok].transpose(1, 2), L[idx_ok]).transpose(1, 2)
                lim = 0.15 * max(gptaq_beta, 0.25) * W_work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                W_work.add_(delta.clamp(-lim, lim))

        # Curvature-ordered QK=32 block permutation: diffuse quantization error from high-curvature to low-curvature blocks!
        nb = C // QK32
        dev = W_b.device
        blk_e = h_diag.view(B, nb, QK32).sum(dim=-1)
        ord_b = torch.argsort(blk_e, dim=-1, descending=True)
        inv_b = torch.argsort(ord_b, dim=-1)
        col_p = (ord_b.unsqueeze(-1) * QK32 + torch.arange(QK32, device=dev).view(1, 1, QK32)).reshape(B, C)
        inv_c = (inv_b.unsqueeze(-1) * QK32 + torch.arange(QK32, device=dev).view(1, 1, QK32)).reshape(B, C)
        W_work_p = torch.gather(W_work, 2, col_p.unsqueeze(1).expand(B, R, C)).contiguous()
        H_p = torch.gather(
            torch.gather(H_f, 1, col_p.unsqueeze(2).expand(B, C, C)),
            2, col_p.unsqueeze(1).expand(B, C, C),
        ).contiguous()
        h_diag_p = H_p.diagonal(dim1=1, dim2=2).clamp(min=1e-12).contiguous()

        raw, Wq = self.quantize_imatrix_batch(fmt, W_work_p, h_diag_p, n_iter=3, return_fp32=True)
        Wq = Wq.contiguous()
        C_target = torch.bmm(W_work_p, H_p)
        EH = torch.bmm(Wq, H_p).sub_(C_target)
        dW_blk = torch.empty((B, R, QK32), device=dev, dtype=torch.float32)

        n_sw = sweeps if sweeps is not None else (4 if fmt in ("MXFP4", "IQ4_NL") else 2)
        fcode = _FMT_CODE[fmt]
        grid_x = (R + 7) // 8
        stream = torch.cuda.current_stream(dev).cuda_stream

        pWq = ctypes.c_uint64(Wq.data_ptr())
        pEH = ctypes.c_uint64(EH.data_ptr())
        pRaw = ctypes.c_uint64(raw.data_ptr())
        pDw = ctypes.c_uint64(dW_blk.data_ptr())
        cR, cC, cFc, cIt = ctypes.c_int(R), ctypes.c_int(C), ctypes.c_int(fcode), ctypes.c_int(2)

        # Pre-slice contiguous [B, 32, 32] diagonal blocks & [B, 32, C] row slabs of permuted H once!
        H_blks = [H_p[:, b * QK32 : (b + 1) * QK32, b * QK32 : (b + 1) * QK32].contiguous() for b in range(nb)]
        H_rows = [H_p[:, b * QK32 : (b + 1) * QK32, :].contiguous() for b in range(nb)]

        for _ in range(n_sw):
            for b in range(nb):
                pHbb = ctypes.c_uint64(H_blks[b].data_ptr())
                self._launch(
                    "cdvp_block_step_qk32", grid_x, 256,
                    [pWq, pEH, pHbb, pRaw, pDw, cR, cC, ctypes.c_int(b), cFc, cIt],
                    stream, grid_y=B,
                )
                EH.baddbmm_(dW_blk, H_rows[b])

        if refit_multi_block_d and QK32_META[fmt]["has_fp16_d"] and nb > 1 and nb <= 64:
            raw, Wq, n_acc1 = self._refit_qk32_d_batch_inplace(fmt, raw, Wq, H_p, C_target)
            if n_acc1 > 0:
                # Post-d-refit exact-H code polish sweep + final exact multi-block d refit!
                Wq = Wq.contiguous()
                raw = raw.contiguous()
                EH = torch.bmm(Wq, H_p).sub_(C_target)
                pWq = ctypes.c_uint64(Wq.data_ptr())
                pEH = ctypes.c_uint64(EH.data_ptr())
                pRaw = ctypes.c_uint64(raw.data_ptr())
                for b in range(nb):
                    pHbb = ctypes.c_uint64(H_blks[b].data_ptr())
                    self._launch(
                        "cdvp_block_step_qk32", grid_x, 256,
                        [pWq, pEH, pHbb, pRaw, pDw, cR, cC, ctypes.c_int(b), cFc, cIt],
                        stream, grid_y=B,
                    )
                    EH.baddbmm_(dW_blk, H_rows[b])
                raw, Wq, _ = self._refit_qk32_d_batch_inplace(fmt, raw, Wq, H_p, C_target)

        # Un-permute packed QK=32 blocks & decoded weights back to original column order (bit-exact!)
        bpb = QK32_META[fmt]["bytes"]
        raw = torch.gather(raw, 2, inv_b[:, None, :, None].expand(B, R, nb, bpb)).contiguous()
        Wq = torch.gather(Wq, 2, inv_c.unsqueeze(1).expand(B, R, C)).contiguous()

        return raw, (Wq if return_fp32 else Wq.to(torch.bfloat16))
