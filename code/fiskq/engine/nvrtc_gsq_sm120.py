"""
Blackwell (sm_120) Fused NVRTC CUDA Kernels for FiskQ V22.1 Scalar-GSQ & Group-GSQ.

Replaces ~18 separate PyTorch elementwise/RNG/gather kernel launches + hundreds of MB of
temporary activation buffers with 4 single-pass register-resident CUDA kernels:
  1. gsq_scalar_fwd_k : zero-anchored 3-state ({-1,0,+1}) or 5-state ({-2,-1,0,+1,+2}) Gumbel-Softmax
                        + optional Hard-STE zero-noise cooldown mode (`hard_ste=1`).
  2. gsq_scalar_bwd_k : exact stateless-PRNG replay backward -> BF16 logit grads directly in 1 pass.
  3. gsq_group_fwd_k  : all-7-IQ (IQ1_S..IQ3_S) Top-K (K<=8) Group Gumbel-Softmax + in-register
                        grid/sign decode + uint4 STG.E.128 BF16 write + Hard-STE cooldown mode.
  4. gsq_group_bwd_k  : uint4 LDG.E.128 grad_out load + exact stateless-PRNG replay -> g_scale + g_z.

Stateless 2-round Murmur/PCG-style hash PRNG eliminates `torch.rand` HBM traffic AND
`fork_rng`/`get_rng_state` CPU-GPU sync while guaranteeing 100% bit-exact forward/backward replay!
"""
from __future__ import annotations

import ctypes
import time
import torch

CUDA_GSQ_SRC = r"""
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16_bits(float x) {
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
    return b;
}

__device__ __forceinline__ unsigned int f32x2_to_bf16x2_bits(float a, float b) {
    return (unsigned int)f32_to_bf16_bits(a) | ((unsigned int)f32_to_bf16_bits(b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_f16_rn(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Fast stateless 32-bit hash -> uniform (eps, 1-eps) -> Gumbel(-log(-log(u)))
__device__ __forceinline__ float gumbel_hash(unsigned int seed, unsigned long long idx, unsigned int slot) {
    unsigned int h = seed ^ (unsigned int)(idx & 0xFFFFFFFFULL) ^ ((unsigned int)(idx >> 32) * 0x9E3779B1u) ^ (slot * 0x85EBCA6Bu);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    // Map to (1e-7, 1 - 1e-7) strictly
    float u = ((float)(h & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
    return -__logf(-__logf(u));
}

// =========================================================================
// 1. FUSED SCALAR-GSQ FORWARD (n_alt = 2 for {-1,+1}, or n_alt = 4 for {-2,-1,+1,+2})
//    valid_bits bitmask per weight:
//      n_alt==2: bit0=valid(-1), bit1=valid(+1)
//      n_alt==4: bit0=valid(-2), bit1=valid(-1), bit2=valid(+1), bit3=valid(+2)
// =========================================================================
extern "C" __global__ void gsq_scalar_fwd_k(
    const unsigned short* __restrict__ w_base,    // [R, D] bf16
    const float* __restrict__ step_eff,           // [R, n_sb, n_sub] f32
    const unsigned short* __restrict__ z_logits,  // [n_alt, R, D] bf16 (contiguous plane-major)
    const unsigned char* __restrict__ valid_bits, // [R, D] uint8 bitmask
    unsigned short* __restrict__ out_bf16,        // [R, D] bf16
    long long total_n, int D, int n_sub, int n_alt,
    float inv_tau, float kappa, float noise_scale, int hard_ste, unsigned int seed
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_n) return;

    const int qk_sub = 256 / n_sub;
    const long long sub_idx = idx / qk_sub;
    const float st = step_eff[sub_idx];
    const float wb = bf16_bits_to_f32(w_base[idx]);
    const unsigned char vm = valid_bits[idx];

    const float shifts2[2] = {-1.0f, 1.0f};
    const float shifts4[4] = {-2.0f, -1.0f, 1.0f, 2.0f};
    const float* sh_arr = (n_alt == 2) ? shifts2 : shifts4;

    float shift_val = 0.0f;
    if (hard_ste) {
        // Exact hard argmax (zero noise) over {0, alt[0..n_alt-1]}
        float best_z = 0.0f;
        shift_val = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= n_alt) break;
            if ((vm >> k) & 1) {
                float zk = bf16_bits_to_f32(z_logits[(long long)k * total_n + idx]);
                if (zk > best_z) {
                    best_z = zk;
                    shift_val = sh_arr[k];
                }
            }
        }
    } else {
        float l0 = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)idx, 0u) * inv_tau) : 0.0f;
        float m = l0;
        float lk[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= n_alt) break;
            if ((vm >> k) & 1) {
                float zk = bf16_bits_to_f32(z_logits[(long long)k * total_n + idx]) * kappa;
                float gn = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)idx, (unsigned int)(k + 1))) : 0.0f;
                lk[k] = (zk + gn) * inv_tau;
                if (lk[k] > m) m = lk[k];
            } else {
                lk[k] = -1e30f;
            }
        }
        float sum_e = __expf(l0 - m);
        float num_s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= n_alt) break;
            if ((vm >> k) & 1) {
                float ek = __expf(lk[k] - m);
                sum_e += ek;
                num_s = fmaf(ek, sh_arr[k], num_s);
            }
        }
        shift_val = num_s / fmaxf(sum_e, 1e-12f);
    }

    out_bf16[idx] = f32_to_bf16_bits(fmaf(shift_val, st, wb));
}

// =========================================================================
// 2. FUSED SCALAR-GSQ BACKWARD (Exact stateless-PRNG replay in registers!)
// =========================================================================
extern "C" __global__ void gsq_scalar_bwd_k(
    const unsigned short* __restrict__ grad_out,  // [R, D] bf16
    const float* __restrict__ step_eff,           // [R, n_sb, n_sub] f32
    const unsigned short* __restrict__ z_logits,  // [n_alt, R, D] bf16
    const unsigned char* __restrict__ valid_bits, // [R, D] uint8
    unsigned short* __restrict__ gz_out,          // [n_alt, R, D] bf16
    long long total_n, int D, int n_sub, int n_alt,
    float inv_tau, float kappa, float noise_scale, unsigned int seed
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_n) return;

    const int qk_sub = 256 / n_sub;
    const long long sub_idx = idx / qk_sub;
    const float st = step_eff[sub_idx];
    const float go = bf16_bits_to_f32(grad_out[idx]);
    const unsigned char vm = valid_bits[idx];

    const float shifts2[2] = {-1.0f, 1.0f};
    const float shifts4[4] = {-2.0f, -1.0f, 1.0f, 2.0f};
    const float* sh_arr = (n_alt == 2) ? shifts2 : shifts4;

    float l0 = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)idx, 0u) * inv_tau) : 0.0f;
    float m = l0;
    float lk[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_alt) break;
        if ((vm >> k) & 1) {
            float zk = bf16_bits_to_f32(z_logits[(long long)k * total_n + idx]) * kappa;
            float gn = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)idx, (unsigned int)(k + 1))) : 0.0f;
            lk[k] = (zk + gn) * inv_tau;
            if (lk[k] > m) m = lk[k];
        } else {
            lk[k] = -1e30f;
        }
    }
    float sum_e = __expf(l0 - m);
    float pk[4];
    float soft_shift = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_alt) break;
        if ((vm >> k) & 1) {
            pk[k] = __expf(lk[k] - m);
            sum_e += pk[k];
        } else {
            pk[k] = 0.0f;
        }
    }
    float inv_s = 1.0f / fmaxf(sum_e, 1e-12f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_alt) break;
        pk[k] *= inv_s;
        soft_shift = fmaf(pk[k], sh_arr[k], soft_shift);
    }

    const float gs = go * st * (kappa * inv_tau);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k >= n_alt) break;
        float g_val = ((vm >> k) & 1) ? (gs * pk[k] * (sh_arr[k] - soft_shift)) : 0.0f;
        gz_out[(long long)k * total_n + idx] = f32_to_bf16_bits(g_val);
    }
}

// =========================================================================
// Helper: Decode 1 packed IQ candidate ID -> 8 unit floats u[0..7] in registers!
// fmt_id: 0=IQ1_S, 1=IQ1_M, 2=IQ2_XXS, 3=IQ2_XS, 4=IQ2_S, 5=IQ3_XXS, 6=IQ3_S
// =========================================================================
__device__ __forceinline__ void decode_iq_unit_8(
    int fmt_id, int cid, float extra_delta,
    const unsigned long long* __restrict__ grid_u64,
    const unsigned int* __restrict__ grid_u32,
    const unsigned char* __restrict__ ksigns,
    float u[8]
) {
    if (fmt_id == 0) {
        unsigned long long gv = grid_u64[cid & 2047];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            u[j] = (float)((signed char)((gv >> (8 * j)) & 0xFFULL)) + extra_delta;
    } else if (fmt_id == 1) {
        unsigned long long gv = grid_u64[cid & 2047];
        float delt = ((cid >> 11) & 1) ? -0.125f : 0.125f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            u[j] = (float)((signed char)((gv >> (8 * j)) & 0xFFULL)) + delt;
    } else if (fmt_id == 2) {
        unsigned long long gv = grid_u64[cid & 255];
        unsigned char sm = ksigns[(cid >> 8) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float m = (float)((gv >> (8 * j)) & 0xFFULL);
            u[j] = ((sm >> j) & 1) ? -m : m;
        }
    } else if (fmt_id == 3) {
        unsigned long long gv = grid_u64[cid & 511];
        unsigned char sm = ksigns[(cid >> 9) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float m = (float)((gv >> (8 * j)) & 0xFFULL);
            u[j] = ((sm >> j) & 1) ? -m : m;
        }
    } else if (fmt_id == 4) {
        unsigned long long gv = grid_u64[cid & 1023];
        unsigned char sm = (unsigned char)((cid >> 10) & 255);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float m = (float)((gv >> (8 * j)) & 0xFFULL);
            u[j] = ((sm >> j) & 1) ? -m : m;
        }
    } else if (fmt_id == 5) {
        unsigned int g0 = grid_u32[cid & 255];
        unsigned int g1 = grid_u32[(cid >> 8) & 255];
        unsigned char sm = ksigns[(cid >> 16) & 127];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            u[j]     = ((sm >> j) & 1) ? -m0 : m0;
            u[j + 4] = ((sm >> (j + 4)) & 1) ? -m1 : m1;
        }
    } else {
        unsigned int g0 = grid_u32[cid & 511];
        unsigned int g1 = grid_u32[(cid >> 9) & 511];
        unsigned char sm = (unsigned char)((cid >> 18) & 255);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            u[j]     = ((sm >> j) & 1) ? -m0 : m0;
            u[j + 4] = ((sm >> (j + 4)) & 1) ? -m1 : m1;
        }
    }
}

// =========================================================================
// 3. FUSED GROUP-GSQ FORWARD (1 thread = 1 8-weight group, uint4 STG.E.128!)
// =========================================================================
extern "C" __global__ void gsq_group_fwd_k(
    const float* __restrict__ scale_mult32,        // [N_g] f32
    const unsigned short* __restrict__ z_logits,   // [N_g, K-1] bf16
    const int* __restrict__ cand_ids,              // [N_g, K] int32
    const float* __restrict__ extra_delta,         // [N_g] f32 or nullptr
    const unsigned long long* __restrict__ grid_u64,
    const unsigned int* __restrict__ grid_u32,
    const unsigned char* __restrict__ ksigns,
    unsigned short* __restrict__ out_bf16,         // [N_g * 8] bf16 (16-byte aligned!)
    long long N_g, int K, int fmt_id,
    float inv_tau, float kappa, float noise_scale, int hard_ste, unsigned int seed
) {
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N_g) return;

    const float sm = scale_mult32[gid];
    const float ed = (extra_delta != nullptr) ? extra_delta[gid] : 0.0f;
    const int* c_ptr = cand_ids + gid * K;
    const unsigned short* z_ptr = z_logits + gid * (K - 1);

    float w_mix[8];
    if (hard_ste) {
        int best_k = 0;
        float best_z = 0.0f;
        for (int k = 1; k < K; ++k) {
            float zk = bf16_bits_to_f32(z_ptr[k - 1]);
            if (zk > best_z) { best_z = zk; best_k = k; }
        }
        float u[8];
        decode_iq_unit_8(fmt_id, c_ptr[best_k], ed, grid_u64, grid_u32, ksigns, u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) w_mix[j] = u[j] * sm;
    } else {
        float lk[8];
        float m = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)gid, 0u) * inv_tau) : 0.0f;
        lk[0] = m;
        for (int k = 1; k < K; ++k) {
            float zk = bf16_bits_to_f32(z_ptr[k - 1]) * kappa;
            float gn = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)gid, (unsigned int)k)) : 0.0f;
            lk[k] = (zk + gn) * inv_tau;
            if (lk[k] > m) m = lk[k];
        }
        float pk[8];
        float sum_e = 0.0f;
        for (int k = 0; k < K; ++k) {
            pk[k] = __expf(lk[k] - m);
            sum_e += pk[k];
        }
        float inv_s = sm / fmaxf(sum_e, 1e-12f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) w_mix[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float coef = pk[k] * inv_s;
            float u[8];
            decode_iq_unit_8(fmt_id, c_ptr[k], ed, grid_u64, grid_u32, ksigns, u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) w_mix[j] = fmaf(coef, u[j], w_mix[j]);
        }
    }

    uint4 v_out;
    v_out.x = f32x2_to_bf16x2_bits(w_mix[0], w_mix[1]);
    v_out.y = f32x2_to_bf16x2_bits(w_mix[2], w_mix[3]);
    v_out.z = f32x2_to_bf16x2_bits(w_mix[4], w_mix[5]);
    v_out.w = f32x2_to_bf16x2_bits(w_mix[6], w_mix[7]);
    reinterpret_cast<uint4*>(out_bf16)[gid] = v_out;
}

// =========================================================================
// 4. FUSED GROUP-GSQ BACKWARD (uint4 LDG.E.128 grad_out + stateless PRNG replay!)
// =========================================================================
extern "C" __global__ void gsq_group_bwd_k(
    const unsigned short* __restrict__ grad_out,   // [N_g * 8] bf16
    const float* __restrict__ scale_mult32,        // [N_g] f32
    const unsigned short* __restrict__ z_logits,   // [N_g, K-1] bf16
    const int* __restrict__ cand_ids,              // [N_g, K] int32
    const float* __restrict__ extra_delta,         // [N_g] f32 or nullptr
    const unsigned long long* __restrict__ grid_u64,
    const unsigned int* __restrict__ grid_u32,
    const unsigned char* __restrict__ ksigns,
    float* __restrict__ g_scale_out,               // [N_g] f32
    unsigned short* __restrict__ gz_out,           // [N_g, K-1] bf16
    long long N_g, int K, int fmt_id,
    float inv_tau, float kappa, float noise_scale, int hard_ste, unsigned int seed
) {
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N_g) return;

    uint4 g_raw = reinterpret_cast<const uint4*>(grad_out)[gid];
    float go[8];
    go[0] = bf16_bits_to_f32((unsigned short)(g_raw.x & 0xFFFFu));
    go[1] = bf16_bits_to_f32((unsigned short)(g_raw.x >> 16));
    go[2] = bf16_bits_to_f32((unsigned short)(g_raw.y & 0xFFFFu));
    go[3] = bf16_bits_to_f32((unsigned short)(g_raw.y >> 16));
    go[4] = bf16_bits_to_f32((unsigned short)(g_raw.z & 0xFFFFu));
    go[5] = bf16_bits_to_f32((unsigned short)(g_raw.z >> 16));
    go[6] = bf16_bits_to_f32((unsigned short)(g_raw.w & 0xFFFFu));
    go[7] = bf16_bits_to_f32((unsigned short)(g_raw.w >> 16));

    const float sm = scale_mult32[gid];
    const float ed = (extra_delta != nullptr) ? extra_delta[gid] : 0.0f;
    const int* c_ptr = cand_ids + gid * K;
    const unsigned short* z_ptr = z_logits + gid * (K - 1);
    unsigned short* gz_ptr = gz_out + gid * (K - 1);

    float lk[8];
    float m = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)gid, 0u) * inv_tau) : 0.0f;
    lk[0] = m;
    int best_k = 0;
    float best_z = 0.0f;
    for (int k = 1; k < K; ++k) {
        float z_raw = bf16_bits_to_f32(z_ptr[k - 1]);
        if (z_raw > best_z) { best_z = z_raw; best_k = k; }
        float gn = (noise_scale > 0.0f) ? (noise_scale * gumbel_hash(seed, (unsigned long long)gid, (unsigned int)k)) : 0.0f;
        lk[k] = (z_raw * kappa + gn) * inv_tau;
        if (lk[k] > m) m = lk[k];
    }
    float pk[8];
    float sum_e = 0.0f;
    for (int k = 0; k < K; ++k) {
        pk[k] = __expf(lk[k] - m);
        sum_e += pk[k];
    }
    float inv_s = 1.0f / fmaxf(sum_e, 1e-12f);
    for (int k = 0; k < K; ++k) pk[k] *= inv_s;

    float dot_u[8];
    float dot_mix = 0.0f;
    for (int k = 0; k < K; ++k) {
        float u[8];
        decode_iq_unit_8(fmt_id, c_ptr[k], ed, grid_u64, grid_u32, ksigns, u);
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(go[j], u[j], d);
        dot_u[k] = d;
        dot_mix = fmaf(pk[k], d, dot_mix);
    }

    // In Hard-STE cooldown mode, scale gradient uses exact hard-selected candidate!
    g_scale_out[gid] = hard_ste ? dot_u[best_k] : dot_mix;
    const float sc_g = (kappa * inv_tau) * sm;
    for (int k = 1; k < K; ++k) {
        gz_ptr[k - 1] = f32_to_bf16_bits(sc_g * pk[k] * (dot_u[k] - dot_mix));
    }
}

// =========================================================================
// 5. FUSED UINT4 SUB-BLOCK STE FORWARD (LDG.E.128 -> FP32 FMA -> STG.E.128 BF16)
//    Zero temporary FP32 weight tensor! Works for n_sub in {8, 16}, single & dual (wp, wn)!
// =========================================================================
extern "C" __global__ void apply_subblock_ste_bf16_k(
    const unsigned short* __restrict__ wp,    // [nr, D] bf16
    const unsigned short* __restrict__ wn,    // [nr, D] bf16 or nullptr
    const float* __restrict__ eff_d,          // [nr, n_sb, n_sub] f32
    const float* __restrict__ eff_m,          // [nr, n_sb, n_sub] f32 or nullptr
    unsigned short* __restrict__ out_bf16,    // [nr, D] bf16
    long long N_g, int n_sub, int has_m
) {
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N_g) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const long long sub_idx = (n_sub == 16) ? (sb_flat * 16 + (g_in_sb >> 1)) : (sb_flat * 8 + (g_in_sb >> 2));
    const float sd = eff_d[sub_idx];

    uint4 p_raw = reinterpret_cast<const uint4*>(wp)[gid];
    float v[8];
    v[0] = bf16_bits_to_f32((unsigned short)(p_raw.x & 0xFFFFu)) * sd;
    v[1] = bf16_bits_to_f32((unsigned short)(p_raw.x >> 16)) * sd;
    v[2] = bf16_bits_to_f32((unsigned short)(p_raw.y & 0xFFFFu)) * sd;
    v[3] = bf16_bits_to_f32((unsigned short)(p_raw.y >> 16)) * sd;
    v[4] = bf16_bits_to_f32((unsigned short)(p_raw.z & 0xFFFFu)) * sd;
    v[5] = bf16_bits_to_f32((unsigned short)(p_raw.z >> 16)) * sd;
    v[6] = bf16_bits_to_f32((unsigned short)(p_raw.w & 0xFFFFu)) * sd;
    v[7] = bf16_bits_to_f32((unsigned short)(p_raw.w >> 16)) * sd;

    if (has_m) {
        const float sm = eff_m[sub_idx];
        uint4 n_raw = reinterpret_cast<const uint4*>(wn)[gid];
        v[0] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.x & 0xFFFFu)), sm, v[0]);
        v[1] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.x >> 16)), sm, v[1]);
        v[2] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.y & 0xFFFFu)), sm, v[2]);
        v[3] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.y >> 16)), sm, v[3]);
        v[4] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.z & 0xFFFFu)), sm, v[4]);
        v[5] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.z >> 16)), sm, v[5]);
        v[6] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.w & 0xFFFFu)), sm, v[6]);
        v[7] = fmaf(bf16_bits_to_f32((unsigned short)(n_raw.w >> 16)), sm, v[7]);
    }

    uint4 v_out;
    v_out.x = f32x2_to_bf16x2_bits(v[0], v[1]);
    v_out.y = f32x2_to_bf16x2_bits(v[2], v[3]);
    v_out.z = f32x2_to_bf16x2_bits(v[4], v[5]);
    v_out.w = f32x2_to_bf16x2_bits(v[6], v[7]);
    reinterpret_cast<uint4*>(out_bf16)[gid] = v_out;
}

// =========================================================================
// 6. FUSED UINT4 BLACKWELL LION STEP (0 temp upd tensor, 1 single R/W pass!)
//    Reads (p, g, m) via uint4 LDG.E.128, computes exact FP32 Lion update,
//    writes (p, m) via uint4 STG.E.128.
// =========================================================================
extern "C" __global__ void lion_step_bf16_k(
    unsigned short* __restrict__ p_bf16,
    const unsigned short* __restrict__ g_bf16,
    unsigned short* __restrict__ m_bf16,
    long long n_vec8, float lr, float beta1, float beta2, float wd_mul
) {
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_vec8) return;

    uint4 pv = reinterpret_cast<const uint4*>(p_bf16)[gid];
    uint4 gv = reinterpret_cast<const uint4*>(g_bf16)[gid];
    uint4 mv = reinterpret_cast<const uint4*>(m_bf16)[gid];

    unsigned int p_u[4] = {pv.x, pv.y, pv.z, pv.w};
    unsigned int g_u[4] = {gv.x, gv.y, gv.z, gv.w};
    unsigned int m_u[4] = {mv.x, mv.y, mv.z, mv.w};
    unsigned int po[4], mo[4];
    const float omb1 = 1.0f - beta1;
    const float omb2 = 1.0f - beta2;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float p0 = bf16_bits_to_f32((unsigned short)(p_u[k] & 0xFFFFu));
        float g0 = bf16_bits_to_f32((unsigned short)(g_u[k] & 0xFFFFu));
        float m0 = bf16_bits_to_f32((unsigned short)(m_u[k] & 0xFFFFu));
        float c0 = fmaf(beta1, m0, omb1 * g0);
        float s0 = (c0 > 0.0f) ? 1.0f : ((c0 < 0.0f) ? -1.0f : 0.0f);
        p0 = fmaf(-lr, s0, p0 * wd_mul);
        m0 = fmaf(beta2, m0, omb2 * g0);

        float p1 = bf16_bits_to_f32((unsigned short)(p_u[k] >> 16));
        float g1 = bf16_bits_to_f32((unsigned short)(g_u[k] >> 16));
        float m1 = bf16_bits_to_f32((unsigned short)(m_u[k] >> 16));
        float c1 = fmaf(beta1, m1, omb1 * g1);
        float s1 = (c1 > 0.0f) ? 1.0f : ((c1 < 0.0f) ? -1.0f : 0.0f);
        p1 = fmaf(-lr, s1, p1 * wd_mul);
        m1 = fmaf(beta2, m1, omb2 * g1);

        po[k] = f32x2_to_bf16x2_bits(p0, p1);
        mo[k] = f32x2_to_bf16x2_bits(m0, m1);
    }
    reinterpret_cast<uint4*>(p_bf16)[gid] = make_uint4(po[0], po[1], po[2], po[3]);
    reinterpret_cast<uint4*>(m_bf16)[gid] = make_uint4(mo[0], mo[1], mo[2], mo[3]);
}

// =========================================================================
// 7. FUSED BLACKWELL BUILD-TOP-4 IQ CANDIDATES (ALL 7 IQ FORMATS, 0 HBM SCORE MATRIX!)
//    Replaces 8.6-17.2 GB PyTorch [N, 2048] topk with register-resident warp-8 reductions!
// =========================================================================
__device__ __forceinline__ void top4_insert(float v[4], int id[4], float nv, int nid) {
    if (nv < v[3]) {
        if (nv < v[1]) {
            if (nv < v[0]) {
                v[3] = v[2]; id[3] = id[2];
                v[2] = v[1]; id[2] = id[1];
                v[1] = v[0]; id[1] = id[0];
                v[0] = nv;   id[0] = nid;
            } else {
                v[3] = v[2]; id[3] = id[2];
                v[2] = v[1]; id[2] = id[1];
                v[1] = nv;   id[1] = nid;
            }
        } else {
            if (nv < v[2]) {
                v[3] = v[2]; id[3] = id[2];
                v[2] = nv;   id[2] = nid;
            } else {
                v[3] = nv;   id[3] = nid;
            }
        }
    }
}

__device__ __forceinline__ void top2_insert(float& v0, int& i0, float& v1, int& i1, float nv, int nid) {
    if (nv < v1) {
        if (nv < v0) {
            v1 = v0; i1 = i0;
            v0 = nv; i0 = nid;
        } else {
            v1 = nv; i1 = nid;
        }
    }
}

__device__ __forceinline__ int4 finalize_top4_dedup(int b0, const int c[4]) {
    int out[4];
    out[0] = b0;
    int pos = 1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (c[k] != b0 && pos < 4) {
            out[pos++] = c[k];
        }
    }
    while (pos < 4) out[pos++] = c[3];
    return make_int4(out[0], out[1], out[2], out[3]);
}

// 7a. IQ1_S / IQ1_M Warp-8 4+4 Meet-in-the-Middle LUT Top-4 (16 groups/block, 128 threads/block)
extern "C" __global__ void iq1_top4_lut_k(
    const float* __restrict__ W_f32,             // [N_g * 8] f32
    const float* __restrict__ H_diag,            // [D] f32
    const float* __restrict__ dl32,              // [N_g] f32
    const int* __restrict__ base_cid,            // [N_g] int32
    const float* __restrict__ extra_delta,       // [N_g] f32 (IQ1_S) or nullptr (IQ1_M)
    const unsigned short* __restrict__ d_pairs,  // [2048] precomputed lo|(hi<<8)
    int* __restrict__ cand_out,                  // [N_g * 4] int32 (16B aligned!)
    long long N_g, int n_grp_row, int is_iq1m
) {
    __shared__ __align__(16) unsigned short s_pairs[2048];
    __shared__ __align__(16) float2 s_lo[16][81];
    __shared__ __align__(16) float2 s_hi[16][81];

    const int tid = threadIdx.x; // 0..127
    // Load all 2048 pairs (4096 B) via 2 coalesced uint4 LDG.E.128 per thread!
    {
        const uint4* src = reinterpret_cast<const uint4*>(d_pairs);
        uint4* dst = reinterpret_cast<uint4*>(s_pairs);
        dst[tid] = src[tid];
        dst[tid + 128] = src[tid + 128];
    }
    __syncthreads();

    const int grp_loc = tid >> 3;   // 0..15
    const int sub = tid & 7;        // 0..7 (8 lanes per group)
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= N_g) return;

    const int col_grp = (int)(gid % (long long)n_grp_row);
    const float dl = fmaxf(dl32[gid], 1e-8f);
    const float inv_dl = 1.0f / dl;
    const float* wp = W_f32 + gid * 8;
    const float* hp = H_diag + col_grp * 8;

    float t[8], h[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t[j] = wp[j] * inv_dl;
        h[j] = hp[j];
    }

    if (!is_iq1m) {
        const float delt = (extra_delta != nullptr) ? extra_delta[gid] : 0.0f;
        float ap[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ap[j] = -2.0f * h[j] * (t[j] - delt);
        for (int p = sub; p < 81; p += 8) {
            int p0 = p;
            int d0 = p0 % 3; p0 /= 3;
            int d1 = p0 % 3; p0 /= 3;
            int d2 = p0 % 3; p0 /= 3;
            int d3 = p0;
            float c0 = (float)(d0 - 1), c1 = (float)(d1 - 1), c2 = (float)(d2 - 1), c3 = (float)(d3 - 1);
            float vlo = (d0 != 1 ? h[0] : 0.0f) + c0 * ap[0]
                      + (d1 != 1 ? h[1] : 0.0f) + c1 * ap[1]
                      + (d2 != 1 ? h[2] : 0.0f) + c2 * ap[2]
                      + (d3 != 1 ? h[3] : 0.0f) + c3 * ap[3];
            float vhi = (d0 != 1 ? h[4] : 0.0f) + c0 * ap[4]
                      + (d1 != 1 ? h[5] : 0.0f) + c1 * ap[5]
                      + (d2 != 1 ? h[6] : 0.0f) + c2 * ap[6]
                      + (d3 != 1 ? h[7] : 0.0f) + c3 * ap[7];
            s_lo[grp_loc][p] = make_float2(vlo, 0.0f);
            s_hi[grp_loc][p] = make_float2(vhi, 0.0f);
        }
        __syncwarp();
        float bv[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        int   bi[4] = {0, 1, 2, 3};
        for (int c = sub; c < 2048; c += 8) {
            unsigned short pr = s_pairs[c];
            float sc = s_lo[grp_loc][pr & 0xFFu].x + s_hi[grp_loc][pr >> 8].x;
            top4_insert(bv, bi, sc, c);
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov[4]; int oi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ov[k] = __shfl_xor_sync(0xffffffff, bv[k], off);
                oi[k] = __shfl_xor_sync(0xffffffff, bi[k], off);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) top4_insert(bv, bi, ov[k], oi[k]);
        }
        if (sub == 0) {
            reinterpret_cast<int4*>(cand_out)[gid] = finalize_top4_dedup(base_cid[gid], bi);
        }
    } else {
        float ap[8], am[8];
        float base_p = 0.0f, base_m = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float tp = t[j] - 0.125f;
            float tm = t[j] + 0.125f;
            base_p = fmaf(h[j] * tp, tp, base_p);
            base_m = fmaf(h[j] * tm, tm, base_m);
            ap[j] = -2.0f * h[j] * tp;
            am[j] = -2.0f * h[j] * tm;
        }
        for (int p = sub; p < 81; p += 8) {
            int p0 = p;
            int d0 = p0 % 3; p0 /= 3;
            int d1 = p0 % 3; p0 /= 3;
            int d2 = p0 % 3; p0 /= 3;
            int d3 = p0;
            float c0 = (float)(d0 - 1), c1 = (float)(d1 - 1), c2 = (float)(d2 - 1), c3 = (float)(d3 - 1);
            float hlo = (d0 != 1 ? h[0] : 0.0f) + (d1 != 1 ? h[1] : 0.0f) + (d2 != 1 ? h[2] : 0.0f) + (d3 != 1 ? h[3] : 0.0f);
            float hhi = (d0 != 1 ? h[4] : 0.0f) + (d1 != 1 ? h[5] : 0.0f) + (d2 != 1 ? h[6] : 0.0f) + (d3 != 1 ? h[7] : 0.0f);
            float lo_p = base_p + hlo + fmaf(c0, ap[0], fmaf(c1, ap[1], fmaf(c2, ap[2], c3 * ap[3])));
            float lo_m = base_m + hlo + fmaf(c0, am[0], fmaf(c1, am[1], fmaf(c2, am[2], c3 * am[3])));
            float hi_p = hhi + fmaf(c0, ap[4], fmaf(c1, ap[5], fmaf(c2, ap[6], c3 * ap[7])));
            float hi_m = hhi + fmaf(c0, am[4], fmaf(c1, am[5], fmaf(c2, am[6], c3 * am[7])));
            s_lo[grp_loc][p] = make_float2(lo_p, lo_m);
            s_hi[grp_loc][p] = make_float2(hi_p, hi_m);
        }
        __syncwarp();
        float bv[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        int   bi[4] = {0, 1, 2, 3};
        for (int c = sub; c < 2048; c += 8) {
            unsigned short pr = s_pairs[c];
            float2 lo = s_lo[grp_loc][pr & 0xFFu];
            float2 hi = s_hi[grp_loc][pr >> 8];
            top4_insert(bv, bi, lo.x + hi.x, c);
            top4_insert(bv, bi, lo.y + hi.y, c | 2048);
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov[4]; int oi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ov[k] = __shfl_xor_sync(0xffffffff, bv[k], off);
                oi[k] = __shfl_xor_sync(0xffffffff, bi[k], off);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) top4_insert(bv, bi, ov[k], oi[k]);
        }
        if (sub == 0) {
            reinterpret_cast<int4*>(cand_out)[gid] = finalize_top4_dedup(base_cid[gid], bi);
        }
    }
}

// 7b. IQ2_XXS / IQ2_XS / IQ2_S Sign-Aware K=4 Top-4 (1-pass grid scan for s0 + 2 sign flips!)
extern "C" __global__ void iq2_top4_k(
    const float* __restrict__ W_f32,                 // [N_g * 8] f32
    const float* __restrict__ H_diag,                // [D] f32
    const float* __restrict__ dl32,                  // [N_g] f32
    const int* __restrict__ base_cid,                // [N_g] int32
    const unsigned long long* __restrict__ d_grid,   // [grid_n] u64 (256/512/1024)
    const unsigned char* __restrict__ d_ksigns,      // [128] u8
    int* __restrict__ cand_out,                      // [N_g * 4] int32
    long long N_g, int n_grp_row, int grid_n, int sh_s, int use_parity
) {
    __shared__ unsigned long long s_grid[1024];
    __shared__ unsigned char s_ksigns[128];
    __shared__ unsigned char s_smask2idx[256];

    const int tid = threadIdx.x; // 0..127
    for (int i = tid; i < grid_n; i += 128) s_grid[i] = d_grid[i];
    if (use_parity) {
        s_ksigns[tid] = d_ksigns[tid];
        s_smask2idx[tid] = 0;
        s_smask2idx[tid + 128] = 0;
        __syncthreads();
        s_smask2idx[s_ksigns[tid]] = (unsigned char)tid;
    }
    __syncthreads();

    const int grp_loc = tid >> 3;
    const int sub = tid & 7;
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= N_g) return;

    const int col_grp = (int)(gid % (long long)n_grp_row);
    const float inv_dl = 1.0f / fmaxf(dl32[gid], 1e-8f);
    const float* wp = W_f32 + gid * 8;
    const float* hp = H_diag + col_grp * 8;
    const int b0 = base_cid[gid];

    float t[8], h[8], mag_w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t[j] = wp[j] * inv_dl;
        h[j] = hp[j];
        mag_w[j] = fabsf(t[j]) * sqrtf(h[j]);
    }

    // 3 weakest |target|*sqrt(H) coordinates (matching torch.topk(..., k=3, largest=False))
    int j0 = 0, j1 = 1, j2 = 2;
    float wv0 = 1e30f, wv1 = 1e30f, wv2 = 1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float mw = mag_w[j];
        if (mw < wv0) {
            wv2 = wv1; j2 = j1;
            wv1 = wv0; j1 = j0;
            wv0 = mw;  j0 = j;
        } else if (mw < wv1) {
            wv2 = wv1; j2 = j1;
            wv1 = mw;  j1 = j;
        } else if (mw < wv2) {
            wv2 = mw;  j2 = j;
        }
    }

    int s0 = use_parity ? ((b0 >> sh_s) & 127) : ((b0 >> sh_s) & 255);
    int sm0 = use_parity ? (int)s_ksigns[s0] : s0;
    int sm1 = use_parity ? (sm0 ^ (1 << j0) ^ (1 << j1)) : (sm0 ^ (1 << j0));
    int sm2 = use_parity ? (sm0 ^ (1 << j0) ^ (1 << j2)) : (sm0 ^ (1 << j1));
    int s1 = use_parity ? (int)s_smask2idx[sm1] : sm1;
    int s2 = use_parity ? (int)s_smask2idx[sm2] : sm2;

    float a0[8], a1[8], a2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float base_a = -2.0f * h[j] * t[j];
        a0[j] = ((sm0 >> j) & 1) ? -base_a : base_a;
        a1[j] = ((sm1 >> j) & 1) ? -base_a : base_a;
        a2[j] = ((sm2 >> j) & 1) ? -base_a : base_a;
    }

    float v0_0 = 1e30f, v0_1 = 1e30f, v1 = 1e30f, v2 = 1e30f;
    int   q0_0 = 0,     q0_1 = 1,     q1 = 0,     q2 = 0;
    for (int c = sub; c < grid_n; c += 8) {
        unsigned long long gv = s_grid[c];
        float m0 = (float)(gv & 0xFFULL);
        float m1 = (float)((gv >> 8) & 0xFFULL);
        float m2 = (float)((gv >> 16) & 0xFFULL);
        float m3 = (float)((gv >> 24) & 0xFFULL);
        float m4 = (float)((gv >> 32) & 0xFFULL);
        float m5 = (float)((gv >> 40) & 0xFFULL);
        float m6 = (float)((gv >> 48) & 0xFFULL);
        float m7 = (float)((gv >> 56) & 0xFFULL);
        float hG2 = fmaf(h[0] * m0, m0, fmaf(h[1] * m1, m1, fmaf(h[2] * m2, m2, fmaf(h[3] * m3, m3,
                    fmaf(h[4] * m4, m4, fmaf(h[5] * m5, m5, fmaf(h[6] * m6, m6, h[7] * m7 * m7)))))));
        float sc0 = fmaf(a0[0], m0, fmaf(a0[1], m1, fmaf(a0[2], m2, fmaf(a0[3], m3,
                    fmaf(a0[4], m4, fmaf(a0[5], m5, fmaf(a0[6], m6, fmaf(a0[7], m7, hG2))))))));
        float sc1 = fmaf(a1[0], m0, fmaf(a1[1], m1, fmaf(a1[2], m2, fmaf(a1[3], m3,
                    fmaf(a1[4], m4, fmaf(a1[5], m5, fmaf(a1[6], m6, fmaf(a1[7], m7, hG2))))))));
        float sc2 = fmaf(a2[0], m0, fmaf(a2[1], m1, fmaf(a2[2], m2, fmaf(a2[3], m3,
                    fmaf(a2[4], m4, fmaf(a2[5], m5, fmaf(a2[6], m6, fmaf(a2[7], m7, hG2))))))));
        top2_insert(v0_0, q0_0, v0_1, q0_1, sc0, c);
        if (sc1 < v1) { v1 = sc1; q1 = c; }
        if (sc2 < v2) { v2 = sc2; q2 = c; }
    }
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        float ov0 = __shfl_xor_sync(0xffffffff, v0_0, off);
        int   oq0 = __shfl_xor_sync(0xffffffff, q0_0, off);
        float ov1 = __shfl_xor_sync(0xffffffff, v0_1, off);
        int   oq1 = __shfl_xor_sync(0xffffffff, q0_1, off);
        top2_insert(v0_0, q0_0, v0_1, q0_1, ov0, oq0);
        top2_insert(v0_0, q0_0, v0_1, q0_1, ov1, oq1);
        float o1 = __shfl_xor_sync(0xffffffff, v1, off);
        int   i1 = __shfl_xor_sync(0xffffffff, q1, off);
        if (o1 < v1) { v1 = o1; q1 = i1; }
        float o2 = __shfl_xor_sync(0xffffffff, v2, off);
        int   i2 = __shfl_xor_sync(0xffffffff, q2, off);
        if (o2 < v2) { v2 = o2; q2 = i2; }
    }
    if (sub == 0) {
        int raw_c[4] = {(s0 << sh_s) | q0_0, (s0 << sh_s) | q0_1, (s1 << sh_s) | q1, (s2 << sh_s) | q2};
        reinterpret_cast<int4*>(cand_out)[gid] = finalize_top4_dedup(b0, raw_c);
    }
}

// 7c. IQ3_XXS / IQ3_S Factored 4D+4D Top-4 (1-pass grid scan for both 4D halves!)
extern "C" __global__ void iq3_top4_k(
    const float* __restrict__ W_f32,                 // [N_g * 8] f32
    const float* __restrict__ H_diag,                // [D] f32
    const float* __restrict__ dl32,                  // [N_g] f32
    const int* __restrict__ base_cid,                // [N_g] int32
    const unsigned int* __restrict__ d_grid,         // [grid_n] u32 (256/512)
    const unsigned char* __restrict__ d_ksigns,      // [128] u8
    int* __restrict__ cand_out,                      // [N_g * 4] int32
    long long N_g, int n_grp_row, int grid_n, int sh_i1, int sh_s, int use_parity
) {
    __shared__ unsigned int s_grid[512];
    __shared__ unsigned char s_ksigns[128];

    const int tid = threadIdx.x;
    for (int i = tid; i < grid_n; i += 128) s_grid[i] = d_grid[i];
    if (use_parity) s_ksigns[tid] = d_ksigns[tid];
    __syncthreads();

    const int grp_loc = tid >> 3;
    const int sub = tid & 7;
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= N_g) return;

    const int col_grp = (int)(gid % (long long)n_grp_row);
    const float inv_dl = 1.0f / fmaxf(dl32[gid], 1e-8f);
    const float* wp = W_f32 + gid * 8;
    const float* hp = H_diag + col_grp * 8;
    const int b0 = base_cid[gid];

    int s0 = use_parity ? ((b0 >> sh_s) & 127) : ((b0 >> sh_s) & 255);
    int sm0 = use_parity ? (int)s_ksigns[s0] : s0;

    float h[8], a[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = hp[j];
        float base_a = -2.0f * h[j] * (wp[j] * inv_dl);
        a[j] = ((sm0 >> j) & 1) ? -base_a : base_a;
    }

    float v0_0 = 1e30f, v0_1 = 1e30f, v1_0 = 1e30f, v1_1 = 1e30f;
    int   q0_0 = 0,     q0_1 = 1,     q1_0 = 0,     q1_1 = 1;
    for (int c = sub; c < grid_n; c += 8) {
        unsigned int gv = s_grid[c];
        float m0 = (float)(gv & 0xFFu);
        float m1 = (float)((gv >> 8) & 0xFFu);
        float m2 = (float)((gv >> 16) & 0xFFu);
        float m3 = (float)((gv >> 24) & 0xFFu);
        float m02 = m0 * m0, m12 = m1 * m1, m22 = m2 * m2, m32 = m3 * m3;
        float sc0 = fmaf(h[0], m02, fmaf(h[1], m12, fmaf(h[2], m22, fmaf(h[3], m32,
                    fmaf(a[0], m0, fmaf(a[1], m1, fmaf(a[2], m2, a[3] * m3)))))));
        float sc1 = fmaf(h[4], m02, fmaf(h[5], m12, fmaf(h[6], m22, fmaf(h[7], m32,
                    fmaf(a[4], m0, fmaf(a[5], m1, fmaf(a[6], m2, a[7] * m3)))))));
        top2_insert(v0_0, q0_0, v0_1, q0_1, sc0, c);
        top2_insert(v1_0, q1_0, v1_1, q1_1, sc1, c);
    }
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        float ov0 = __shfl_xor_sync(0xffffffff, v0_0, off); int oq0 = __shfl_xor_sync(0xffffffff, q0_0, off);
        float ov1 = __shfl_xor_sync(0xffffffff, v0_1, off); int oq1 = __shfl_xor_sync(0xffffffff, q0_1, off);
        top2_insert(v0_0, q0_0, v0_1, q0_1, ov0, oq0);
        top2_insert(v0_0, q0_0, v0_1, q0_1, ov1, oq1);
        float pv0 = __shfl_xor_sync(0xffffffff, v1_0, off); int pq0 = __shfl_xor_sync(0xffffffff, q1_0, off);
        float pv1 = __shfl_xor_sync(0xffffffff, v1_1, off); int pq1 = __shfl_xor_sync(0xffffffff, q1_1, off);
        top2_insert(v1_0, q1_0, v1_1, q1_1, pv0, pq0);
        top2_insert(v1_0, q1_0, v1_1, q1_1, pv1, pq1);
    }
    if (sub == 0) {
        int raw_c[4] = {
            (s0 << sh_s) | (q1_0 << sh_i1) | q0_0,
            (s0 << sh_s) | (q1_0 << sh_i1) | q0_1,
            (s0 << sh_s) | (q1_1 << sh_i1) | q0_0,
            (s0 << sh_s) | (q1_1 << sh_i1) | q0_1,
        };
        reinterpret_cast<int4*>(cand_out)[gid] = finalize_top4_dedup(b0, raw_c);
    }
}

// =========================================================================
// 8. FUSED REGISTER-RESIDENT BLACKWELL Q3_K IMATRIX + OUTLIER EXACT-FIT + PACK
//    16 threads (half-warp) per 256-weight superblock (1 thread = 16-weight subblock).
//    Collapses ~75 PyTorch full-tensor HBM sweeps (110ms) -> 1 single launch (~1.5ms)!
// =========================================================================
__device__ __forceinline__ float halfwarp_max16(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ float halfwarp_sum16(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

extern "C" __global__ void q3k_imatrix_fused_k(
    const float* __restrict__ W_f32,          // [R, D] f32
    const float* __restrict__ H_diag,         // [D] f32 or nullptr
    unsigned char* __restrict__ raw_out,      // [R * n_sb * 110] u8 (when do_refit_pack==1)
    float* __restrict__ Wq_out,               // [R, D] f32 (when do_refit_pack==1)
    unsigned short* __restrict__ d_out_f16,   // [R * n_sb] f16 bits (when do_refit_pack==0)
    int* __restrict__ sc_out_i32,             // [R * n_sb * 16] i32 (when do_refit_pack==0)
    int* __restrict__ qs_out_i32,             // [R * n_sb * 256] i32 (when do_refit_pack==0)
    long long n_total_sb, int n_sb, int iters, int has_h, int do_refit_pack
) {
    __shared__ unsigned char s_u[8][256];
    __shared__ int s_sc[8][16];

    const int tid = threadIdx.x;    // 0..127 -> 8 superblocks/block
    const int sb_loc = tid >> 4;    // 0..7
    const int sub = tid & 15;       // 0..15 (16 weights per thread)
    const long long g_sb = (long long)blockIdx.x * 8 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const int sb_col = (int)(g_sb % (long long)n_sb);
    const long long w_off = g_sb * 256 + sub * 16;

    float w[16], h[16];
    {
        const float4* wp4 = reinterpret_cast<const float4*>(W_f32 + w_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 v = wp4[k];
            w[k * 4 + 0] = v.x; w[k * 4 + 1] = v.y; w[k * 4 + 2] = v.z; w[k * 4 + 3] = v.w;
        }
    }
    if (has_h) {
        const float4* hp4 = reinterpret_cast<const float4*>(H_diag + sb_col * 256 + sub * 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 v = hp4[k];
            h[k * 4 + 0] = fmaxf(v.x, 1e-12f); h[k * 4 + 1] = fmaxf(v.y, 1e-12f);
            h[k * 4 + 2] = fmaxf(v.z, 1e-12f); h[k * 4 + 3] = fmaxf(v.w, 1e-12f);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) h[j] = 1.0f;
    }

    float peak = 0.0f;
    int dom_j = 0;
    float dom_h = -1.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float aw = fabsf(w[j]);
        if (aw > peak) peak = aw;
        if (h[j] > dom_h) { dom_h = h[j]; dom_j = j; }
    }
    const float dom_abs = fabsf(w[dom_j]);

    float best_sc = peak / 3.5f;
    if (has_h) {
        float best_e = 1e30f;
        float init_cands[11];
        init_cands[0] = peak / 3.5f;
        init_cands[1] = peak / 3.0f;
        init_cands[2] = peak / 4.0f;
        init_cands[3] = fmaxf(dom_abs, 1e-20f);
        init_cands[4] = fminf(-dom_abs, -1e-20f);
        init_cands[5] = fmaxf(dom_abs * 0.5f, 1e-20f);
        init_cands[6] = fminf(-dom_abs * 0.5f, -1e-20f);
        init_cands[7] = fmaxf(dom_abs * (1.0f / 3.0f), 1e-20f);
        init_cands[8] = fminf(-dom_abs * (1.0f / 3.0f), -1e-20f);
        init_cands[9] = fmaxf(dom_abs * 0.25f, 1e-20f);
        init_cands[10] = fminf(-dom_abs * 0.25f, -1e-20f);

        for (int ci = 0; ci < 11; ++ci) {
            float sc_c = init_cands[ci];
            for (int it = 0; it < iters; ++it) {
                float denom = (fabsf(sc_c) < 1e-20f) ? 1e-20f : sc_c;
                float inv_d = 1.0f / denom;
                float num = 0.0f, den = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float q = rintf(w[j] * inv_d);
                    if (q < -4.0f) q = -4.0f;
                    if (q > 3.0f) q = 3.0f;
                    if (it == 0 && ci == 0 && w[j] == -peak && w[j] < 0.0f) q = -4.0f;
                    float hw = h[j] * q;
                    num = fmaf(hw, w[j], num);
                    den = fmaf(hw, q, den);
                }
                if (den > 0.0f) sc_c = num / fmaxf(den, 1e-30f);
            }
            float denom = (fabsf(sc_c) < 1e-20f) ? 1e-20f : sc_c;
            float inv_d = 1.0f / denom;
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float q = rintf(w[j] * inv_d);
                if (q < -4.0f) q = -4.0f;
                if (q > 3.0f) q = 3.0f;
                float diff = fmaf(-q, sc_c, w[j]);
                err = fmaf(h[j] * diff, diff, err);
            }
            if (err < best_e) { best_e = err; best_sc = sc_c; }
        }
    } else {
        float sc_c = best_sc;
        for (int it = 0; it < iters; ++it) {
            float inv_d = 1.0f / fmaxf(sc_c, 1e-20f);
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float q = rintf(w[j] * inv_d);
                if (q < -4.0f) q = -4.0f;
                if (q > 3.0f) q = 3.0f;
                if (it == 0 && w[j] == -peak && w[j] < 0.0f) q = -4.0f;
                num = fmaf(w[j], q, num);
                den = fmaf(q, q, den);
            }
            if (den > 0.0f) sc_c = num / fmaxf(den, 1e-30f);
        }
        best_sc = sc_c;
    }

    // Half-warp max(|best_sc|) across 16 subblocks -> FP16 superblock scale d
    float max_sc = halfwarp_max16(fabsf(best_sc));
    unsigned short d_h = f32_to_f16_rn(fminf(fmaxf(max_sc / 31.0f, 0.0f), 65504.0f));
    float d_f = f16_to_f32(d_h);

    int orig = 0;
    if (d_f > 0.0f) {
        orig = (int)rintf(best_sc / fmaxf(d_f, 1e-12f));
        if (orig < -31) orig = -31;
        if (orig > 31) orig = 31;
    }

    // Exact 14-candidate (offset in {0,-1,1,-2,2,-3,3} x sign in {1,-1}) integer scale search
    const int offs[7] = {0, -1, 1, -2, 2, -3, 3};
    int sc_i = orig;
    float best_se = 1e30f;
    #pragma unroll
    for (int oi = 0; oi < 7; ++oi) {
        #pragma unroll
        for (int si = 0; si < 2; ++si) {
            int cand = (si == 0 ? orig : -orig) + offs[oi];
            if (cand < -32) cand = -32;
            if (cand > 31) cand = 31;
            float a = d_f * (float)cand;
            float inv_a = (a == 0.0f) ? 1.0f : (1.0f / a);
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float q = rintf(w[j] * inv_a);
                if (q < -4.0f) q = -4.0f;
                if (q > 3.0f) q = 3.0f;
                float diff = fmaf(-q, a, w[j]);
                err = fmaf(h[j] * diff, diff, err);
            }
            if (err < best_se) { best_se = err; sc_i = cand; }
        }
    }

    float dl = d_f * (float)sc_i;
    float inv_dl = (dl == 0.0f) ? 1.0f : (1.0f / dl);
    int q_s[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (dl == 0.0f) {
            q_s[j] = 0;
        } else {
            int qv = (int)rintf(w[j] * inv_dl);
            if (qv < -4) qv = -4;
            if (qv > 3) qv = 3;
            q_s[j] = qv;
        }
    }

    if (!do_refit_pack) {
        if (sub == 0) d_out_f16[g_sb] = d_h;
        sc_out_i32[g_sb * 16 + sub] = sc_i;
        int4* qp4 = reinterpret_cast<int4*>(qs_out_i32 + w_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qp4[k] = make_int4(q_s[k * 4 + 0], q_s[k * 4 + 1], q_s[k * 4 + 2], q_s[k * 4 + 3]);
        }
        return;
    }

    // Exact _refit_q6_base(resnap=True) in registers across the 16 subblocks!
    float sc_f = (float)sc_i;
    float uu_p = 0.0f, uw_p = 0.0f, r0_p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float u_v = (float)q_s[j] * sc_f;
        float r0 = fmaf(-d_f, u_v, w[j]);
        uu_p = fmaf(h[j] * u_v, u_v, uu_p);
        uw_p = fmaf(h[j] * u_v, w[j], uw_p);
        r0_p = fmaf(h[j] * r0, r0, r0_p);
    }
    float uu = halfwarp_sum16(uu_p);
    float uw = halfwarp_sum16(uw_p);
    float e0 = halfwarp_sum16(r0_p);
    float d_opt = (uu > 1e-20f) ? (uw / uu) : d_f;
    unsigned short d1_h = f32_to_f16_rn(fminf(fmaxf(d_opt, 0.0f), 65504.0f));
    float d1_f = f16_to_f32(d1_h);
    float a1 = d1_f * sc_f;
    float inv_a1 = (a1 == 0.0f) ? 1.0f : (1.0f / a1);
    int q1[16];
    float r1_p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int qv = 0;
        if (a1 != 0.0f) {
            qv = (int)rintf(w[j] * inv_a1);
            if (qv < -4) qv = -4;
            if (qv > 3) qv = 3;
        }
        q1[j] = qv;
        float r1 = fmaf(-a1, (float)qv, w[j]);
        r1_p = fmaf(h[j] * r1, r1, r1_p);
    }
    float e1 = halfwarp_sum16(r1_p);
    if (isfinite(d_opt) && e1 < e0) {
        d_h = d1_h;
        d_f = d1_f;
        dl = a1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) q_s[j] = q1[j];
    }

    // Write W_q via 4 x float4 STG.E.128 & stage u[256] + sc[16] into SMEM for exact 110-byte pack!
    {
        float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wq4[k] = make_float4(
                (float)q_s[k * 4 + 0] * dl,
                (float)q_s[k * 4 + 1] * dl,
                (float)q_s[k * 4 + 2] * dl,
                (float)q_s[k * 4 + 3] * dl
            );
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int uv = q_s[j] + 4;
        if (uv < 0) uv = 0;
        if (uv > 7) uv = 7;
        s_u[sb_loc][sub * 16 + j] = (unsigned char)uv;
    }
    s_sc[sb_loc][sub] = sc_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 110;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int j = sub * 2 + k;
        unsigned char hm = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) hm |= (((s_u[sb_loc][b * 32 + j] >> 2) & 1) << b);
        raw[j] = hm;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = sub * 4 + k;
        int half = idx >> 5;
        int j = idx & 31;
        int base = half * 128 + j;
        raw[32 + idx] = (unsigned char)(
            (s_u[sb_loc][base + 0] & 3)
            | ((s_u[sb_loc][base + 32] & 3) << 2)
            | ((s_u[sb_loc][base + 64] & 3) << 4)
            | ((s_u[sb_loc][base + 96] & 3) << 6)
        );
    }
    if (sub < 8) {
        int u0 = s_sc[sb_loc][sub] + 32;
        int u8 = s_sc[sb_loc][sub + 8] + 32;
        raw[96 + sub] = (unsigned char)((u0 & 0xF) | ((u8 & 0xF) << 4));
    } else if (sub < 12) {
        int i = sub - 8;
        int u0 = (s_sc[sb_loc][i] + 32) >> 4;
        int u4 = (s_sc[sb_loc][i + 4] + 32) >> 4;
        int u8 = (s_sc[sb_loc][i + 8] + 32) >> 4;
        int u12 = (s_sc[sb_loc][i + 12] + 32) >> 4;
        raw[96 + sub] = (unsigned char)((u0 & 3) | ((u4 & 3) << 2) | ((u8 & 3) << 4) | ((u12 & 3) << 6));
    } else if (sub == 12) {
        raw[108] = (unsigned char)(d_h & 0xFFu);
        raw[109] = (unsigned char)((d_h >> 8) & 0xFFu);
    }
}

// 8b. Fast Q3_K packer (after S-aware _correct_codes) -> exact 110-byte raw_u8 + W_q
extern "C" __global__ void q3k_pack_k(
    const unsigned short* __restrict__ d_f16,  // [n_total_sb] f16 bits
    const int* __restrict__ sc_i32,            // [n_total_sb * 16] i32
    const int* __restrict__ qs_i32,            // [n_total_sb * 256] i32
    unsigned char* __restrict__ raw_out,       // [n_total_sb * 110] u8
    float* __restrict__ Wq_out,                // [n_total_sb * 256] f32
    long long n_total_sb
) {
    __shared__ unsigned char s_u[8][256];
    __shared__ int s_sc[8][16];

    const int tid = threadIdx.x;
    const int sb_loc = tid >> 4;
    const int sub = tid & 15;
    const long long g_sb = (long long)blockIdx.x * 8 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const unsigned short d_h = d_f16[g_sb];
    const float d_f = f16_to_f32(d_h);
    const int sc_i = sc_i32[g_sb * 16 + sub];
    const float dl = d_f * (float)sc_i;
    const long long w_off = g_sb * 256 + sub * 16;

    const int4* qp4 = reinterpret_cast<const int4*>(qs_i32 + w_off);
    float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int4 qv = qp4[k];
        wq4[k] = make_float4((float)qv.x * dl, (float)qv.y * dl, (float)qv.z * dl, (float)qv.w * dl);
        int vals[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int uv = vals[j] + 4;
            if (uv < 0) uv = 0;
            if (uv > 7) uv = 7;
            s_u[sb_loc][sub * 16 + k * 4 + j] = (unsigned char)uv;
        }
    }
    s_sc[sb_loc][sub] = sc_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 110;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int j = sub * 2 + k;
        unsigned char hm = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) hm |= (((s_u[sb_loc][b * 32 + j] >> 2) & 1) << b);
        raw[j] = hm;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = sub * 4 + k;
        int half = idx >> 5;
        int j = idx & 31;
        int base = half * 128 + j;
        raw[32 + idx] = (unsigned char)(
            (s_u[sb_loc][base + 0] & 3)
            | ((s_u[sb_loc][base + 32] & 3) << 2)
            | ((s_u[sb_loc][base + 64] & 3) << 4)
            | ((s_u[sb_loc][base + 96] & 3) << 6)
        );
    }
    if (sub < 8) {
        int u0 = s_sc[sb_loc][sub] + 32;
        int u8 = s_sc[sb_loc][sub + 8] + 32;
        raw[96 + sub] = (unsigned char)((u0 & 0xF) | ((u8 & 0xF) << 4));
    } else if (sub < 12) {
        int i = sub - 8;
        int u0 = (s_sc[sb_loc][i] + 32) >> 4;
        int u4 = (s_sc[sb_loc][i + 4] + 32) >> 4;
        int u8 = (s_sc[sb_loc][i + 8] + 32) >> 4;
        int u12 = (s_sc[sb_loc][i + 12] + 32) >> 4;
        raw[96 + sub] = (unsigned char)((u0 & 3) | ((u4 & 3) << 2) | ((u8 & 3) << 4) | ((u12 & 3) << 6));
    } else if (sub == 12) {
        raw[108] = (unsigned char)(d_h & 0xFFu);
        raw[109] = (unsigned char)((d_h >> 8) & 0xFFu);
    }
}

// =========================================================================
// 9. FUSED BLACKWELL 256-COL EXACT-S GREEDY CODE POLISH (`_correct_codes`)
//    1 warp = 1 row (8 warps / 256 threads per block). Eliminates 24 Python
//    iterations + 24 CPU-GPU acc.any() syncs + (passes-1) GEMMs per superblock!
// =========================================================================
extern "C" __global__ void correct_codes_256_k(
    int* __restrict__ q_io,          // [rows, 256] int32 (in/out)
    const float* __restrict__ a_in,  // [rows, 256] f32
    float* __restrict__ g_io,        // [rows, 256] f32 = (target - a*q) @ S
    const float* __restrict__ S,     // [256, 256] f32 (100% L2-resident!)
    int rows, int passes, int lower, int upper
) {
    __shared__ float s_sd[256];
    __shared__ float s_gain[8][256];
    __shared__ signed char s_move[8][256];
    __shared__ int s_cand_col[8][8];
    __shared__ signed char s_cand_mv[8][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    s_sd[tid] = S[tid * 256 + tid];
    __syncthreads();

    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    int* q_row = q_io + (long long)r * 256;
    const float* a_row = a_in + (long long)r * 256;
    float* g_row = g_io + (long long)r * 256;

    int qv[8];
    float av[8], gv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = k * 32 + lane;
        qv[k] = q_row[c];
        av[k] = a_row[c];
        gv[k] = g_row[c];
    }

    for (int turn = 0; turn < passes; ++turn) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 32 + lane;
            float ga = gv[k] * av[k];
            int sg = (ga > 0.0f) ? 1 : ((ga < 0.0f) ? -1 : 0);
            int qn = qv[k] + sg;
            if (qn < lower) qn = lower;
            if (qn > upper) qn = upper;
            int mv = qn - qv[k];
            float d = av[k] * (float)mv;
            float gn = d * (2.0f * gv[k] - d * s_sd[c]);
            s_gain[warp][c] = gn;
            s_move[warp][c] = (signed char)mv;
        }
        __syncwarp();

        const int shift = (13 * turn) & 255;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            int c = (slot * 32 + lane - shift) & 255;
            float bg = s_gain[warp][c];
            int bc = c;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float og = __shfl_xor_sync(0xffffffff, bg, off);
                int oc = __shfl_xor_sync(0xffffffff, bc, off);
                if (og > bg || (og == bg && oc < bc)) { bg = og; bc = oc; }
            }
            if (lane == 0) {
                s_cand_col[warp][slot] = bc;
                s_cand_mv[warp][slot] = (bg > 0.0f) ? s_move[warp][bc] : (signed char)0;
            }
        }
        __syncwarp();

        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            int col = s_cand_col[warp][slot];
            int mv = (int)s_cand_mv[warp][slot];
            if (mv == 0) continue;
            int owner_lane = col & 31;
            int owner_k = col >> 5;
            float a_s = 0.0f, g_s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k == owner_k) { a_s = av[k]; g_s = gv[k]; }
            }
            a_s = __shfl_sync(0xffffffff, a_s, owner_lane);
            g_s = __shfl_sync(0xffffffff, g_s, owner_lane);
            float d_s = a_s * (float)mv;
            float step_gain = d_s * (2.0f * g_s - d_s * s_sd[col]);
            if (step_gain > 0.0f) {
                if (lane == owner_lane) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k == owner_k) qv[k] += mv;
                    }
                }
                const float* S_row = S + col * 256;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    gv[k] = fmaf(-d_s, S_row[k * 32 + lane], gv[k]);
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q_row[k * 32 + lane] = qv[k];
    }
}
"""

IQ_GSQ_FMT_TO_ID = {
    "IQ1_S": 0,
    "IQ1_M": 1,
    "IQ2_XXS": 2,
    "IQ2_XS": 3,
    "IQ2_S": 4,
    "IQ3_XXS": 5,
    "IQ3_S": 6,
}


class NVRTCGSQEngine:
    """Singleton per-device Blackwell NVRTC engine for fused Scalar-GSQ & Group-GSQ."""

    _instances: dict[int, "NVRTCGSQEngine"] = {}

    @classmethod
    def get(cls, device: torch.device, base_eng) -> "NVRTCGSQEngine":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"), base_eng)
            cls._instances[idx] = inst
        return inst

    def __init__(self, device: torch.device, base_eng):
        self.device = device
        self.cuda = base_eng.base_kernels.cuda
        nvrtc = base_eng.base_kernels.nvrtc
        maj, minor = torch.cuda.get_device_capability(device)

        t0 = time.perf_counter()
        prog = ctypes.c_void_p()
        src_b = CUDA_GSQ_SRC.encode("utf-8")
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"nvrtc_gsq_sm120.cu", 0, None, None) != 0:
            raise RuntimeError("nvrtcCreateProgram failed for nvrtc_gsq_sm120")
        opts = (ctypes.c_char_p * 2)(f"--gpu-architecture=sm_{maj}{minor}".encode(), b"--use_fast_math")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            nvrtc.nvrtcGetProgramLog(prog, lbuf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC GSQ compile error:\n{lbuf.value.decode('utf-8', 'replace')}")
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetCUBIN(prog, cbuf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        self.fns: dict[str, ctypes.c_void_p] = {}
        with torch.cuda.device(self.device):
            if self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ctypes.cast(cbuf, ctypes.c_void_p)) != 0:
                raise RuntimeError("cuModuleLoadData failed for nvrtc_gsq_sm120")
            for name in (
                "gsq_scalar_fwd_k", "gsq_scalar_bwd_k",
                "gsq_group_fwd_k", "gsq_group_bwd_k",
                "apply_subblock_ste_bf16_k", "lion_step_bf16_k",
                "iq1_top4_lut_k", "iq2_top4_k", "iq3_top4_k",
                "q3k_imatrix_fused_k", "q3k_pack_k", "correct_codes_256_k",
            ):
                fn = ctypes.c_void_p()
                if self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode()) != 0:
                    raise RuntimeError(f"cuModuleGetFunction failed for {name}")
                self.fns[name] = fn
        print(f"[Kernel] NVRTC compiled V22.1 Fused Scalar/Group GSQ sm_{maj}{minor} CUBIN in {time.perf_counter()-t0:.2f}s")

    def _launch(self, name: str, total_threads: int, args_list, block: int = 256):
        grid = (int(total_threads) + block - 1) // block
        c_args = (ctypes.c_void_p * len(args_list))(*[ctypes.addressof(a) for a in args_list])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.cuda.cuLaunchKernel(self.fns[name], grid, 1, 1, block, 1, 1, 0, stream, c_args, None)
        if rc != 0:
            raise RuntimeError(f"{name} launch failed rc={rc}")

    @torch.no_grad()
    def scalar_fwd(
        self,
        w_base: torch.Tensor,
        step_eff: torch.Tensor,
        z_logits: torch.Tensor,
        valid_bits: torch.Tensor,
        temperature: float,
        kappa: float,
        noise_scale: float,
        hard_ste: bool,
        seed: int,
    ) -> torch.Tensor:
        w_c = w_base.contiguous()
        st_c = step_eff.contiguous()
        z_c = z_logits.contiguous()
        v_c = valid_bits.contiguous()
        out = torch.empty_like(w_c)
        R, D = w_c.shape
        n_sub = int(st_c.shape[2])
        n_alt = int(z_c.shape[0])
        total_n = R * D
        self._launch(
            "gsq_scalar_fwd_k", total_n,
            [
                ctypes.c_uint64(w_c.data_ptr()),
                ctypes.c_uint64(st_c.data_ptr()),
                ctypes.c_uint64(z_c.data_ptr()),
                ctypes.c_uint64(v_c.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_longlong(total_n),
                ctypes.c_int(D),
                ctypes.c_int(n_sub),
                ctypes.c_int(n_alt),
                ctypes.c_float(1.0 / max(temperature, 1e-4)),
                ctypes.c_float(kappa),
                ctypes.c_float(noise_scale),
                ctypes.c_int(1 if hard_ste else 0),
                ctypes.c_uint32(seed & 0xFFFFFFFF),
            ],
        )
        return out

    @torch.no_grad()
    def scalar_bwd(
        self,
        grad_out: torch.Tensor,
        step_eff: torch.Tensor,
        z_logits: torch.Tensor,
        valid_bits: torch.Tensor,
        temperature: float,
        kappa: float,
        noise_scale: float,
        seed: int,
    ) -> torch.Tensor:
        go_c = grad_out.contiguous()
        st_c = step_eff.contiguous()
        z_c = z_logits.contiguous()
        v_c = valid_bits.contiguous()
        gz = torch.empty_like(z_c)
        R, D = go_c.shape
        n_sub = int(st_c.shape[2])
        n_alt = int(z_c.shape[0])
        total_n = R * D
        self._launch(
            "gsq_scalar_bwd_k", total_n,
            [
                ctypes.c_uint64(go_c.data_ptr()),
                ctypes.c_uint64(st_c.data_ptr()),
                ctypes.c_uint64(z_c.data_ptr()),
                ctypes.c_uint64(v_c.data_ptr()),
                ctypes.c_uint64(gz.data_ptr()),
                ctypes.c_longlong(total_n),
                ctypes.c_int(D),
                ctypes.c_int(n_sub),
                ctypes.c_int(n_alt),
                ctypes.c_float(1.0 / max(temperature, 1e-4)),
                ctypes.c_float(kappa),
                ctypes.c_float(noise_scale),
                ctypes.c_uint32(seed & 0xFFFFFFFF),
            ],
        )
        return gz

    @staticmethod
    def _grid_ptrs(base_eng, fmt: str) -> tuple[int, int, int]:
        g64, g32 = 0, 0
        if fmt in ("IQ1_S", "IQ1_M"):
            g64 = base_eng.d_grid1s_u64.data_ptr()
        elif fmt == "IQ2_XXS":
            g64 = base_eng.d_grid2xxs_u64.data_ptr()
        elif fmt == "IQ2_XS":
            g64 = base_eng.d_grid2xs_u64.data_ptr()
        elif fmt == "IQ2_S":
            g64 = base_eng.d_grid2s_u64.data_ptr()
        elif fmt == "IQ3_XXS":
            g32 = base_eng.d_grid3xxs_u32.data_ptr()
        elif fmt == "IQ3_S":
            g32 = base_eng.d_grid3s_u32.data_ptr()
        ks = base_eng.d_ksigns_u8.data_ptr()
        return g64, g32, ks

    @torch.no_grad()
    def group_fwd(
        self,
        base_eng,
        fmt: str,
        scale_mult32: torch.Tensor,
        z_logits: torch.Tensor,
        cand_ids: torch.Tensor,
        extra_delta: torch.Tensor | None,
        temperature: float,
        kappa: float,
        noise_scale: float,
        hard_ste: bool,
        seed: int,
    ) -> torch.Tensor:
        assert scale_mult32.is_cuda and z_logits.is_cuda and cand_ids.is_cuda, "group_fwd requires CUDA tensors"
        sm_c = scale_mult32.contiguous()
        z_c = z_logits.contiguous()
        c_c = cand_ids.contiguous()
        ed_c = extra_delta.contiguous() if extra_delta is not None else None
        R, n_sb, _, K = c_c.shape
        N_g = R * n_sb * 32
        out = torch.empty((R, n_sb * 256), device=sm_c.device, dtype=torch.bfloat16)
        g64, g32, ks = self._grid_ptrs(base_eng, fmt)
        self._launch(
            "gsq_group_fwd_k", N_g,
            [
                ctypes.c_uint64(sm_c.data_ptr()),
                ctypes.c_uint64(z_c.data_ptr()),
                ctypes.c_uint64(c_c.data_ptr()),
                ctypes.c_uint64(ed_c.data_ptr() if ed_c is not None else 0),
                ctypes.c_uint64(g64),
                ctypes.c_uint64(g32),
                ctypes.c_uint64(ks),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_longlong(N_g),
                ctypes.c_int(K),
                ctypes.c_int(IQ_GSQ_FMT_TO_ID[fmt]),
                ctypes.c_float(1.0 / max(temperature, 1e-4)),
                ctypes.c_float(kappa),
                ctypes.c_float(noise_scale),
                ctypes.c_int(1 if hard_ste else 0),
                ctypes.c_uint32(seed & 0xFFFFFFFF),
            ],
        )
        return out

    @torch.no_grad()
    def group_bwd(
        self,
        base_eng,
        fmt: str,
        grad_out: torch.Tensor,
        scale_mult32: torch.Tensor,
        z_logits: torch.Tensor,
        cand_ids: torch.Tensor,
        extra_delta: torch.Tensor | None,
        temperature: float,
        kappa: float,
        noise_scale: float,
        hard_ste: bool,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        go_c = grad_out.contiguous()
        sm_c = scale_mult32.contiguous()
        z_c = z_logits.contiguous()
        c_c = cand_ids.contiguous()
        ed_c = extra_delta.contiguous() if extra_delta is not None else None
        R, n_sb, _, K = c_c.shape
        N_g = R * n_sb * 32
        g_scale = torch.empty_like(sm_c)
        gz = torch.empty_like(z_c)
        g64, g32, ks = self._grid_ptrs(base_eng, fmt)
        self._launch(
            "gsq_group_bwd_k", N_g,
            [
                ctypes.c_uint64(go_c.data_ptr()),
                ctypes.c_uint64(sm_c.data_ptr()),
                ctypes.c_uint64(z_c.data_ptr()),
                ctypes.c_uint64(c_c.data_ptr()),
                ctypes.c_uint64(ed_c.data_ptr() if ed_c is not None else 0),
                ctypes.c_uint64(g64),
                ctypes.c_uint64(g32),
                ctypes.c_uint64(ks),
                ctypes.c_uint64(g_scale.data_ptr()),
                ctypes.c_uint64(gz.data_ptr()),
                ctypes.c_longlong(N_g),
                ctypes.c_int(K),
                ctypes.c_int(IQ_GSQ_FMT_TO_ID[fmt]),
                ctypes.c_float(1.0 / max(temperature, 1e-4)),
                ctypes.c_float(kappa),
                ctypes.c_float(noise_scale),
                ctypes.c_int(1 if hard_ste else 0),
                ctypes.c_uint32(seed & 0xFFFFFFFF),
            ],
        )
        return g_scale, gz

    @torch.no_grad()
    def apply_subblock_ste_bf16(
        self,
        wp: torch.Tensor,
        eff_d: torch.Tensor,
        wn: torch.Tensor | None = None,
        eff_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """1-pass uint4 LDG/STG.E.128 sub-block STE scale application -> BF16 (0 temp FP32 VRAM!)."""
        wp_c = wp.contiguous()
        ed_c = eff_d.contiguous()
        has_m = 1 if (wn is not None and eff_m is not None) else 0
        wn_c = wn.contiguous() if has_m else wp_c
        em_c = eff_m.contiguous() if has_m else ed_c
        out = torch.empty_like(wp_c)
        N_g = wp_c.numel() // 8
        n_sub = int(ed_c.shape[2])
        self._launch(
            "apply_subblock_ste_bf16_k", N_g,
            [
                ctypes.c_uint64(wp_c.data_ptr()),
                ctypes.c_uint64(wn_c.data_ptr() if has_m else 0),
                ctypes.c_uint64(ed_c.data_ptr()),
                ctypes.c_uint64(em_c.data_ptr() if has_m else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_longlong(N_g),
                ctypes.c_int(n_sub),
                ctypes.c_int(has_m),
            ],
        )
        return out

    @torch.no_grad()
    def lion_step_bf16(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        lr: float,
        beta1: float,
        beta2: float,
        weight_decay: float,
    ) -> None:
        """1-pass fused uint4 Blackwell BF16 Lion update (0 temp tensor, ~6x faster!)."""
        assert p.is_contiguous() and g.is_contiguous() and m.is_contiguous() and (p.numel() % 8 == 0)
        n_vec8 = p.numel() // 8
        self._launch(
            "lion_step_bf16_k", n_vec8,
            [
                ctypes.c_uint64(p.data_ptr()),
                ctypes.c_uint64(g.data_ptr()),
                ctypes.c_uint64(m.data_ptr()),
                ctypes.c_longlong(n_vec8),
                ctypes.c_float(lr),
                ctypes.c_float(beta1),
                ctypes.c_float(beta2),
                ctypes.c_float(1.0 - lr * weight_decay),
            ],
        )

    @torch.no_grad()
    def build_iq_top4(
        self,
        base_eng,
        fmt: str,
        w_f32: torch.Tensor,
        h_diag: torch.Tensor,
        dl32: torch.Tensor,
        base_cid: torch.Tensor,
        extra_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused Blackwell warp-8 Top-4 IQ candidate builder (0 HBM score matrix, 100x-400x faster!)."""
        R, n_sb, _ = base_cid.shape
        n_grp_row = n_sb * 32
        N_g = R * n_grp_row
        w_c = w_f32.contiguous()
        h_c = h_diag.contiguous()
        dl_c = dl32.contiguous()
        b0_c = base_cid.contiguous()
        out = torch.empty((R, n_sb, 32, 4), device=w_c.device, dtype=torch.int32)
        total_threads = N_g * 8  # 8 lanes per group, 16 groups per 128-thread block
        if fmt in ("IQ1_S", "IQ1_M"):
            ed_c = extra_delta.contiguous() if extra_delta is not None else None
            self._launch(
                "iq1_top4_lut_k", total_threads,
                [
                    ctypes.c_uint64(w_c.data_ptr()),
                    ctypes.c_uint64(h_c.data_ptr()),
                    ctypes.c_uint64(dl_c.data_ptr()),
                    ctypes.c_uint64(b0_c.data_ptr()),
                    ctypes.c_uint64(ed_c.data_ptr() if ed_c is not None else 0),
                    ctypes.c_uint64(base_eng.d_grid1s_pairs_u16.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_longlong(N_g),
                    ctypes.c_int(n_grp_row),
                    ctypes.c_int(1 if fmt == "IQ1_M" else 0),
                ],
                block=128,
            )
        elif fmt in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
            g64, _, ks = self._grid_ptrs(base_eng, fmt)
            grid_n = 256 if fmt == "IQ2_XXS" else (512 if fmt == "IQ2_XS" else 1024)
            sh_s = 8 if fmt == "IQ2_XXS" else (9 if fmt == "IQ2_XS" else 10)
            use_par = 0 if fmt == "IQ2_S" else 1
            self._launch(
                "iq2_top4_k", total_threads,
                [
                    ctypes.c_uint64(w_c.data_ptr()),
                    ctypes.c_uint64(h_c.data_ptr()),
                    ctypes.c_uint64(dl_c.data_ptr()),
                    ctypes.c_uint64(b0_c.data_ptr()),
                    ctypes.c_uint64(g64),
                    ctypes.c_uint64(ks),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_longlong(N_g),
                    ctypes.c_int(n_grp_row),
                    ctypes.c_int(grid_n),
                    ctypes.c_int(sh_s),
                    ctypes.c_int(use_par),
                ],
                block=128,
            )
        elif fmt in ("IQ3_XXS", "IQ3_S"):
            _, g32, ks = self._grid_ptrs(base_eng, fmt)
            grid_n = 256 if fmt == "IQ3_XXS" else 512
            sh_i1 = 8 if fmt == "IQ3_XXS" else 9
            sh_s = 16 if fmt == "IQ3_XXS" else 18
            use_par = 1 if fmt == "IQ3_XXS" else 0
            self._launch(
                "iq3_top4_k", total_threads,
                [
                    ctypes.c_uint64(w_c.data_ptr()),
                    ctypes.c_uint64(h_c.data_ptr()),
                    ctypes.c_uint64(dl_c.data_ptr()),
                    ctypes.c_uint64(b0_c.data_ptr()),
                    ctypes.c_uint64(g32),
                    ctypes.c_uint64(ks),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_longlong(N_g),
                    ctypes.c_int(n_grp_row),
                    ctypes.c_int(grid_n),
                    ctypes.c_int(sh_i1),
                    ctypes.c_int(sh_s),
                    ctypes.c_int(use_par),
                ],
                block=128,
            )
        else:
            raise ValueError(f"Unsupported IQ top4 format: {fmt}")
        return out

    @torch.no_grad()
    def quantize_q3_k_imatrix_fused(
        self,
        W_f32: torch.Tensor,
        H_diag: torch.Tensor | None = None,
        iters: int = 3,
        do_refit_pack: bool = True,
    ):
        """Fused register-resident Blackwell Q3_K imatrix + outlier exact-fit (~60x faster!)."""
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        has_h = 1 if H_diag is not None else 0
        H_c = H_diag.float().contiguous() if has_h else W_c
        total_threads = n_total_sb * 16
        if do_refit_pack:
            raw = torch.empty((d_out, n_sb, 110), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "q3k_imatrix_fused_k", total_threads,
                [
                    ctypes.c_uint64(W_c.data_ptr()),
                    ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                    ctypes.c_uint64(raw.data_ptr()),
                    ctypes.c_uint64(Wq.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb),
                    ctypes.c_int(int(iters)), ctypes.c_int(has_h), ctypes.c_int(1),
                ],
                block=128,
            )
            return raw, Wq
        d_f16 = torch.empty((d_out, n_sb), device=dev, dtype=torch.float16)
        sc_i = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.int32)
        q_s = torch.empty((d_out, n_sb, 16, 16), device=dev, dtype=torch.int32)
        self._launch(
            "q3k_imatrix_fused_k", total_threads,
            [
                ctypes.c_uint64(W_c.data_ptr()),
                ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(d_f16.data_ptr()),
                ctypes.c_uint64(sc_i.data_ptr()),
                ctypes.c_uint64(q_s.data_ptr()),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb),
                ctypes.c_int(int(iters)), ctypes.c_int(has_h), ctypes.c_int(0),
            ],
            block=128,
        )
        return d_f16, sc_i, q_s

    @torch.no_grad()
    def pack_q3_k_fused(self, d_f16: torch.Tensor, sc_i: torch.Tensor, q_s: torch.Tensor):
        d_out, n_sb = d_f16.shape
        n_total_sb = d_out * n_sb
        dev = d_f16.device
        dc = d_f16.to(torch.float16).contiguous()
        sc = sc_i.to(torch.int32).contiguous()
        qc = q_s.to(torch.int32).contiguous()
        raw = torch.empty((d_out, n_sb, 110), device=dev, dtype=torch.uint8)
        Wq = torch.empty((d_out, n_sb * 256), device=dev, dtype=torch.float32)
        self._launch(
            "q3k_pack_k", n_total_sb * 16,
            [
                ctypes.c_uint64(dc.data_ptr()),
                ctypes.c_uint64(sc.data_ptr()),
                ctypes.c_uint64(qc.data_ptr()),
                ctypes.c_uint64(raw.data_ptr()),
                ctypes.c_uint64(Wq.data_ptr()),
                ctypes.c_longlong(n_total_sb),
            ],
            block=128,
        )
        return raw, Wq

    @torch.no_grad()
    def correct_codes_256(
        self,
        q_i32: torch.Tensor,
        a_f32: torch.Tensor,
        g_f32: torch.Tensor,
        S_f32: torch.Tensor,
        passes: int,
        lower: int,
        upper: int,
    ) -> torch.Tensor:
        """Fused Blackwell 1-warp/row 256-col greedy exact-S code polish (0 Python loops, 0 syncs!)."""
        rows = int(q_i32.shape[0])
        qc = q_i32.to(torch.int32).contiguous()
        ac = a_f32.to(torch.float32).contiguous()
        gc = g_f32.to(torch.float32).contiguous()
        Sc = S_f32.to(torch.float32).contiguous()
        self._launch(
            "correct_codes_256_k", rows * 32,
            [
                ctypes.c_uint64(qc.data_ptr()),
                ctypes.c_uint64(ac.data_ptr()),
                ctypes.c_uint64(gc.data_ptr()),
                ctypes.c_uint64(Sc.data_ptr()),
                ctypes.c_int(rows),
                ctypes.c_int(int(passes)),
                ctypes.c_int(int(lower)),
                ctypes.c_int(int(upper)),
            ],
            block=256,
        )
        return qc
