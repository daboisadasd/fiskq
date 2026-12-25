"""
Runtime-Compiled NVRTC CUDA C++ QK=32 Quantization, Unpack & Hessian CD-VP Engine.

Compiles directly for the host GPU (sm_80 / sm_86 / sm_89 / sm_90 / sm_120) at import time
using `fiskq.runtime.compile_nvrtc_cubin` — ZERO external CMake/Cargo/NVCC build step!

Design:
  - 1 CUDA warp (32 threads) = 1 GGML QK=32 block (1 thread per weight element).
  - All block reductions (amax, weighted scale num/den, E8M0 error search) run in registers
    via `__shfl_xor_sync`, eliminating 100% of intermediate global tensors and Python loops!
  - Full-matrix Hessian CD-VP runs block-sweep updates via fused CUDA warp kernels + cuBLAS GEMM
    residual updates (10x-30x fewer kernel launches than Python per-block loops).

Bit-exact GGML formats supported:
  - MXFP4  (id=39, 17 B/32, 4.25 bpw)
  - IQ4_NL (id=20, 18 B/32, 4.50 bpw)
  - Q5_0   (id=6,  22 B/32, 5.50 bpw)
  - Q8_0   (id=8,  34 B/32, 8.50 bpw)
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

// Each block has 4 warps (128 threads) = 4 GGML QK=32 blocks simultaneously!
extern "C" __global__ void quant_iq4nl_imatrix(
    const float* __restrict__ W,      // [R, C]
    const float* __restrict__ h_diag, // [C]
    uint8_t* __restrict__ raw_out,    // [R, nb, 18]
    float* __restrict__ wq_out,       // [R, C]
    int R, int C, int n_iter
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

    const int r = warp_id / nb;
    const int b = warp_id - r * nb;
    const int col = (b << 5) + lane;

    const float wf = W[(long long)r * C + col];
    const float hw = fmaxf(h_diag[col], 1e-12f);
    const float amax = warp_max(fabsf(wf));

    float d = fmaxf(amax / 118.0f, 1e-12f);
    uint8_t idx = 0;
    for (int it = 0; it < n_iter; ++it) {
        idx = nearest_lut16(wf / d, K_IQ4NL);
        float q = K_IQ4NL[idx];
        float num = warp_sum(hw * wf * q);
        float den = fmaxf(warp_sum(hw * q * q), 1e-12f);
        float dn = fminf(fmaxf(num / den, -65504.0f), 65504.0f);
        if (fabsf(dn) > 1e-12f) d = dn;
    }

    uint16_t d_bits = (amax > 0.0f) ? f32_to_f16(d) : (uint16_t)0;
    float df = f16_to_f32(d_bits);
    float safe_d = (fabsf(df) > 1e-12f) ? df : 1.0f;
    idx = nearest_lut16(wf / safe_d, K_IQ4NL);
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
    const float* __restrict__ W,      // [R, C]
    const float* __restrict__ h_diag, // [C]
    uint8_t* __restrict__ raw_out,    // [R, nb, 17]
    float* __restrict__ wq_out,       // [R, C]
    int R, int C
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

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
    const float* __restrict__ W,      // [R, C]
    const float* __restrict__ h_diag, // [C]
    uint8_t* __restrict__ raw_out,    // [R, nb, 22]
    float* __restrict__ wq_out,       // [R, C]
    int R, int C, int n_iter
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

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
    const float* __restrict__ W,      // [R, C]
    const float* __restrict__ h_diag, // [C]
    uint8_t* __restrict__ raw_out,    // [R, nb, 34]
    float* __restrict__ wq_out,       // [R, C]
    int R, int C
) {
    const int nb = C >> 5;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_blks = R * nb;
    if (warp_id >= total_blks) return;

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
    d_bits = (amax > 0.0f) ? f32_to_f16(fminf(fmaxf(num / den, -65504.0f), 65504.0f)) : (uint16_t)0;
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

// Fused Unpack Kernels (raw_u8 -> BF16 directly on GPU, 1 warp = 1 QK=32 block!)
extern "C" __global__ void unpack_qk32_bf16(
    const uint8_t* __restrict__ raw,
    uint16_t* __restrict__ out,
    int total_blks,
    int fmt_code // 0=MXFP4, 1=IQ4_NL, 2=Q5_0, 3=Q8_0
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_blks) return;

    float val = 0.0f;
    if (fmt_code == 0) {
        const uint8_t* src = raw + (long long)warp_id * 17;
        float d = exp2f((float)src[0] - 128.0f);
        uint8_t byte_q = src[1 + (lane & 15)];
        int nib = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        val = K_MXFP4[nib] * d;
    } else if (fmt_code == 1) {
        const uint8_t* src = raw + (long long)warp_id * 18;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        uint8_t byte_q = src[2 + (lane & 15)];
        int nib = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        val = K_IQ4NL[nib] * d;
    } else if (fmt_code == 2) {
        const uint8_t* src = raw + (long long)warp_id * 22;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        uint32_t qh = (uint32_t)src[2] | ((uint32_t)src[3] << 8) | ((uint32_t)src[4] << 16) | ((uint32_t)src[5] << 24);
        uint8_t byte_q = src[6 + (lane & 15)];
        int lo4 = (lane < 16) ? (byte_q & 0x0F) : (byte_q >> 4);
        int hi1 = ((qh >> lane) & 1) << 4;
        val = (float)((lo4 | hi1) - 16) * d;
    } else {
        const uint8_t* src = raw + (long long)warp_id * 34;
        uint16_t db = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        float d = f16_to_f32(db);
        val = (float)((int8_t)src[2 + lane]) * d;
    }
    out[(long long)warp_id * 32 + lane] = f32_to_bf16(val);
}

// Exact Gauss-Seidel Single-Block Hessian CD-VP Kernel (unconditionally stable for ANY correlated H > 0!):
//   - Loads H_bb = H[c0:c1, c0:c1] (32x32 = 4 KB) ONCE into shared memory.
//   - For each row r (1 warp = 32 lanes):
//       1. Runs exact 1-column-at-a-time Gauss-Seidel CD over k = 0..31 updating residual `eh` in registers
//          using s_Hbb[k][lane] — strictly decreases the exact quadratic loss at every single column!
//       2. Refits optimal block scale d via closed-form Hessian-weighted projection and guards acceptance
//          against the exact quadratic delta `2*dW^T*eh_0 + dW^T*H_bb*dW <= 0` (guaranteed monotonic!).
extern "C" __global__ void cdvp_block_step_qk32(
    const float* __restrict__ Wq,     // [R, C]
    const float* __restrict__ EH,     // [R, C]
    const float* __restrict__ H_bb,   // [32, 32] exact diagonal block H[c0:c1, c0:c1]
    uint8_t* __restrict__ raw_all,    // [R, nb, bpb]
    float* __restrict__ Wq_out,       // [R, C]
    float* __restrict__ dW_block,     // [R, 32]
    int R, int C, int b, int fmt_code, int n_inner
) {
    __shared__ float s_H[32][32];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        s_H[i >> 5][i & 31] = H_bb[i];
    }
    __syncthreads();

    const int nb = C >> 5;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= R) return;

    const int col = (b << 5) + lane;
    const long long idx_rc = (long long)r * C + col;
    const float h_kk = fmaxf(s_H[lane][lane], 1e-12f);
    const float w_orig = Wq[idx_rc];
    const float eh_orig = EH[idx_rc];

    // Read current block scale & codes so we start from the exact valid grid point
    const long long warp_blk = (long long)r * nb + b;
    float w_cur = w_orig;
    float eh_cur = eh_orig;

    // Step 1: Exact 1-column-at-a-time Gauss-Seidel CD in continuous space (or direct grid CD!)
    // Direct grid CD holding current block scale d fixed, then exact scale refit with monotonic guard!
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
    float best_delta_loss = 0.0f; // relative to w_orig
    uint16_t best_d16 = 0;
    uint8_t best_e8 = e_cur;
    uint8_t best_code = 0;
    bool improved = false;

    // Helper: run 1-col-at-a-time Gauss-Seidel grid CD for a fixed scale df (guaranteed monotonic!)
    if (fabsf(d_cur) > 1e-12f) {
        float w_gs = w_orig;
        float eh_gs = eh_orig;
        uint8_t code_gs = 0;
        // Initialize code_gs from current grid
        if (fmt_code == 1) code_gs = nearest_lut16(w_gs / d_cur, K_IQ4NL);
        else if (fmt_code == 0) code_gs = nearest_lut16(w_gs / d_cur, K_MXFP4);
        else code_gs = (uint8_t)((int)fminf(fmaxf(rintf(w_gs / d_cur), -16.0f), 15.0f) + 16);

        for (int it = 0; it < n_inner; ++it) {
            for (int k = 0; k < 32; ++k) {
                float w_k = __shfl_sync(0xffffffffu, w_gs, k);
                float eh_k = __shfl_sync(0xffffffffu, eh_gs, k);
                float h_k = fmaxf(s_H[k][k], 1e-12f);
                float w_tgt = w_k - eh_k / h_k;

                float w_new_k = w_k;
                uint8_t c_new_k = 0;
                if (fmt_code == 1) {
                    c_new_k = nearest_lut16(w_tgt / d_cur, K_IQ4NL);
                    w_new_k = K_IQ4NL[c_new_k] * d_cur;
                } else if (fmt_code == 0) {
                    c_new_k = nearest_lut16(w_tgt / d_cur, K_MXFP4);
                    w_new_k = K_MXFP4[c_new_k] * d_cur;
                } else {
                    int qi = (int)fminf(fmaxf(rintf(w_tgt / d_cur), -16.0f), 15.0f);
                    c_new_k = (uint8_t)(qi + 16);
                    w_new_k = (float)qi * d_cur;
                }
                float dw = w_new_k - w_k;
                if (dw != 0.0f) {
                    if (lane == k) {
                        w_gs = w_new_k;
                        code_gs = c_new_k;
                    }
                    eh_gs += dw * s_H[k][lane];
                }
            }
        }
        // Exact quadratic objective delta: 2 * sum(dW * eh_orig) + sum(dW * (H_bb @ dW))
        // Note: eh_gs = eh_orig + H_bb @ dW -> dW^T (eh_orig + eh_gs) = 2 dW^T eh_orig + dW^T H_bb dW!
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

        // Step 2: Exact optimal FP16 scale refit on the Gauss-Seidel codes (IQ4_NL / Q5_0)!
        // Minimizes (q*d - w_orig)^T H_bb (q*d - w_orig) + 2*(q*d - w_orig)^T eh_orig over scalar d:
        //   d* = (q^T (H_bb w_orig - eh_orig)) / (q^T H_bb q)
        if (fmt_code == 1 || fmt_code == 2) {
            float q_val = (fmt_code == 1) ? K_IQ4NL[code_gs] : (float)((int)code_gs - 16);
            // Compute Hq = H_bb @ q and Hw = H_bb @ w_orig in registers via 32-step warp broadcast
            float Hq_lane = 0.0f;
            float Hw_lane = 0.0f;
            for (int k = 0; k < 32; ++k) {
                float qk = __shfl_sync(0xffffffffu, q_val, k);
                float wk = __shfl_sync(0xffffffffu, w_orig, k);
                float hkl = s_H[k][lane];
                Hq_lane += qk * hkl;
                Hw_lane += wk * hkl;
            }
            float num = warp_sum(q_val * (Hw_lane - eh_orig));
            float den = warp_sum(q_val * Hq_lane);
            if (den > 1e-12f) {
                float d_opt = fminf(fmaxf(num / den, -65504.0f), 65504.0f);
                uint16_t d16_opt = f32_to_f16(d_opt);
                float df_opt = f16_to_f32(d16_opt);
                float w_opt = q_val * df_opt;
                float dW_opt = w_opt - w_orig;
                // Compute H_bb @ dW_opt = df_opt * Hq_lane - Hw_lane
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
        Wq_out[idx_rc] = best_w;
        dW_block[(long long)r * 32 + lane] = best_w - w_orig;
    } else {
        dW_block[(long long)r * 32 + lane] = 0.0f;
    }
}
"""

_FMT_CODE = {"MXFP4": 0, "IQ4_NL": 1, "Q5_0": 2, "Q8_0": 3}


class NVRTCQK32Engine:
    """Singleton NVRTC-compiled CUDA driver launcher for QK=32 kernels."""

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
                "cdvp_block_step_qk32",
            ):
                fn = ctypes.c_void_p()
                rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8"))
                if rc != 0:
                    raise RuntimeError(f"cuModuleGetFunction({name}) failed: rc={rc}")
                self.fns[name] = fn
        print(f"[Kernel] NVRTC compiled QK=32 (IQ4_NL/MXFP4/Q5_0/Q8_0) {arch} CUBIN in {time.perf_counter()-t0:.2f}s", flush=True)

    @classmethod
    def get(cls, device: torch.device) -> "NVRTCQK32Engine":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            with torch.cuda.device(idx):
                inst = cls(idx)
            cls._instances[idx] = inst
        return inst

    def _launch(self, fn_name: str, grid_x: int, block_x: int, args: list[Any], stream: int):
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device_index):
            rc = self.cu.cuLaunchKernel(
                self.fns[fn_name],
                grid_x, 1, 1,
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
        threads = 128  # 4 warps = 4 QK=32 blocks per CTA
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(Wf.device).cuda_stream

        pW = ctypes.c_uint64(Wf.data_ptr())
        pH = ctypes.c_uint64(hf.data_ptr())
        pR = ctypes.c_uint64(raw.data_ptr())
        pQ = ctypes.c_uint64(wq.data_ptr())
        cR, cC, cIt = ctypes.c_int(R), ctypes.c_int(C), ctypes.c_int(n_iter)

        if fmt == "IQ4_NL":
            self._launch("quant_iq4nl_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cIt], stream)
        elif fmt == "MXFP4":
            self._launch("quant_mxfp4_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC], stream)
        elif fmt == "Q5_0":
            self._launch("quant_q5_0_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC, cIt], stream)
        elif fmt == "Q8_0":
            self._launch("quant_q8_0_imatrix", grid, threads, [pW, pH, pR, pQ, cR, cC], stream)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return raw, (wq if return_fp32 else wq.to(torch.bfloat16))

    @torch.no_grad()
    def unpack_bf16(self, fmt: str, raw_u8: torch.Tensor, shape_pt: tuple[int, ...]) -> torch.Tensor:
        raw_c = raw_u8.contiguous()
        numel = 1
        for d in shape_pt:
            numel *= d
        total_blks = numel // QK32
        out = torch.empty(shape_pt, device=raw_c.device, dtype=torch.bfloat16)
        grid = (total_blks + 3) // 4
        stream = torch.cuda.current_stream(raw_c.device).cuda_stream
        self._launch(
            "unpack_qk32_bf16", grid, 128,
            [ctypes.c_uint64(raw_c.data_ptr()), ctypes.c_uint64(out.data_ptr()), ctypes.c_int(total_blks), ctypes.c_int(_FMT_CODE[fmt])],
            stream,
        )
        return out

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
        R, C = W.shape
        H_f = H.float().contiguous()
        h_diag = H_f.diag().clamp(min=1e-12).contiguous()

        if fmt == "Q8_0":
            return self.quantize_imatrix(fmt, W, h_diag, n_iter=1)

        W_work = W.float().clone().contiguous()
        if (H_fq is not None and gptaq_beta > 0.0) or (hw_shift is not None):
            try:
                L = torch.linalg.cholesky(H_f)
                rhs = torch.matmul(W_work, H_fq.float() - H_f) * gptaq_beta if (H_fq is not None and gptaq_beta > 0.0) else torch.zeros_like(W_work)
                if hw_shift is not None:
                    rhs = rhs + hw_shift.float()
                delta = torch.cholesky_solve(rhs.T, L).T
                lim = 0.15 * max(gptaq_beta, 0.25) * W_work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                W_work.add_(delta.clamp(-lim, lim))
            except RuntimeError:
                pass

        raw, Wq = self.quantize_imatrix(fmt, W_work, h_diag, n_iter=3, return_fp32=True)
        Wq = Wq.contiguous()
        EH = torch.matmul(Wq - W_work, H_f)
        dW_blk = torch.empty((R, QK32), device=W.device, dtype=torch.float32)

        nb = C // QK32
        n_sw = sweeps if sweeps is not None else (4 if fmt in ("MXFP4", "IQ4_NL") else 2)
        fcode = _FMT_CODE[fmt]
        grid = (R + 3) // 4
        stream = torch.cuda.current_stream(W.device).cuda_stream

        pWq = ctypes.c_uint64(Wq.data_ptr())
        pEH = ctypes.c_uint64(EH.data_ptr())
        pRaw = ctypes.c_uint64(raw.data_ptr())
        pDw = ctypes.c_uint64(dW_blk.data_ptr())
        cR, cC, cFc, cIt = ctypes.c_int(R), ctypes.c_int(C), ctypes.c_int(fcode), ctypes.c_int(2)

        # Pre-slice contiguous [nb, 32, 32] exact diagonal blocks of H once!
        H_blks = [H_f[b * QK32 : (b + 1) * QK32, b * QK32 : (b + 1) * QK32].contiguous() for b in range(nb)]

        for _ in range(n_sw):
            for b in range(nb):
                pHbb = ctypes.c_uint64(H_blks[b].data_ptr())
                self._launch("cdvp_block_step_qk32", grid, 128, [pWq, pEH, pHbb, pRaw, pWq, pDw, cR, cC, ctypes.c_int(b), cFc, cIt], stream)
                c0 = b * QK32
                EH.addmm_(dW_blk, H_f[c0 : c0 + QK32, :])

        return raw, Wq.to(torch.bfloat16)
