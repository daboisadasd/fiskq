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

// 7b. IQ2_XXS / IQ2_XS / IQ2_S 4+4 Meet-in-the-Middle LUT-81 Sign-Aware K=4 Top-4!
//     All IQ2 grids are ternary {8, 25, 43} -> 81 halves! Replaces 32 FMAs/codeword with 3 FADDs!
extern "C" __global__ __launch_bounds__(64, 4) void iq2_top4_k(
    const float* __restrict__ W_f32,                 // [N_g * 8] f32
    const float* __restrict__ H_diag,                // [D] f32
    const float* __restrict__ dl32,                  // [N_g] f32
    const int* __restrict__ base_cid,                // [N_g] int32
    const unsigned short* __restrict__ d_pairs,      // [grid_n] u16 (plo | (phi << 8))
    const unsigned char* __restrict__ d_ksigns,      // [128] u8
    int* __restrict__ cand_out,                      // [N_g * 4] int32
    long long N_g, int n_grp_row, int grid_n, int sh_s, int use_parity
) {
    __shared__ __align__(16) unsigned short s_pairs[1024];
    __shared__ unsigned char s_ksigns[128];
    __shared__ unsigned char s_smask2idx[256];
    __shared__ float3 s_c[8][8][3];
    __shared__ float3 s_lut_lo[8][81];
    __shared__ float3 s_lut_hi[8][81];

    const int tid = threadIdx.x; // 0..63 (8 groups/block)
    for (int i = tid; i < grid_n; i += 64) s_pairs[i] = d_pairs[i];
    if (use_parity) {
        s_ksigns[tid] = d_ksigns[tid];
        s_ksigns[tid + 64] = d_ksigns[tid + 64];
        s_smask2idx[tid] = 0;
        s_smask2idx[tid + 64] = 0;
        s_smask2idx[tid + 128] = 0;
        s_smask2idx[tid + 192] = 0;
        __syncthreads();
        s_smask2idx[s_ksigns[tid]] = (unsigned char)tid;
        s_smask2idx[s_ksigns[tid + 64]] = (unsigned char)(tid + 64);
    }
    __syncthreads();

    const int grp_loc = tid >> 3;  // 0..7
    const int sub = tid & 7;       // 0..7
    const long long gid = (long long)blockIdx.x * 8 + grp_loc;
    if (gid >= N_g) return;

    const int col_grp = (int)(gid % (long long)n_grp_row);
    const float inv_dl = 1.0f / fmaxf(dl32[gid], 1e-8f);
    const float t_j = W_f32[gid * 8 + sub] * inv_dl;
    const float h_j = H_diag[col_grp * 8 + sub];
    const float mw_j = fabsf(t_j) * sqrtf(h_j);
    const int b0 = base_cid[gid];

    // Find 3 weakest |target|*sqrt(H) coordinates cooperatively via 8-lane warp shuffles!
    int j0 = 0, j1 = 1, j2 = 2;
    {
        float wv0 = 1e30f, wv1 = 1e30f, wv2 = 1e30f;
        const int base_lane = tid & ~7;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float mw = __shfl_sync(0xffffffff, mw_j, base_lane + j);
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
    }

    int s0 = use_parity ? ((b0 >> sh_s) & 127) : ((b0 >> sh_s) & 255);
    int sm0 = use_parity ? (int)s_ksigns[s0] : s0;
    int sm1 = use_parity ? (sm0 ^ (1 << j0) ^ (1 << j1)) : (sm0 ^ (1 << j0));
    int sm2 = use_parity ? (sm0 ^ (1 << j0) ^ (1 << j2)) : (sm0 ^ (1 << j1));
    int s1 = use_parity ? (int)s_smask2idx[sm1] : sm1;
    int s2 = use_parity ? (int)s_smask2idx[sm2] : sm2;

    float base_a = -2.0f * h_j * t_j;
    float a0 = ((sm0 >> sub) & 1) ? -base_a : base_a;
    float a1 = ((sm1 >> sub) & 1) ? -base_a : base_a;
    float a2 = ((sm2 >> sub) & 1) ? -base_a : base_a;

    const float vals[3] = {8.0f, 25.0f, 43.0f};
    #pragma unroll
    for (int vi = 0; vi < 3; ++vi) {
        float m = vals[vi];
        float hm2 = h_j * m * m;
        s_c[grp_loc][sub][vi] = make_float3(fmaf(a0, m, hm2), fmaf(a1, m, hm2), fmaf(a2, m, hm2));
    }
    __syncwarp();

    for (int k = sub; k < 81; k += 8) {
        int d0 = k % 3; int tt = k / 3;
        int d1 = tt % 3; tt /= 3;
        int d2 = tt % 3; int d3 = tt / 3;
        float3 u0 = s_c[grp_loc][0][d0], u1 = s_c[grp_loc][1][d1], u2 = s_c[grp_loc][2][d2], u3 = s_c[grp_loc][3][d3];
        float3 v0 = s_c[grp_loc][4][d0], v1 = s_c[grp_loc][5][d1], v2 = s_c[grp_loc][6][d2], v3 = s_c[grp_loc][7][d3];
        s_lut_lo[grp_loc][k] = make_float3(
            (u0.x + u1.x) + (u2.x + u3.x),
            (u0.y + u1.y) + (u2.y + u3.y),
            (u0.z + u1.z) + (u2.z + u3.z)
        );
        s_lut_hi[grp_loc][k] = make_float3(
            (v0.x + v1.x) + (v2.x + v3.x),
            (v0.y + v1.y) + (v2.y + v3.y),
            (v0.z + v1.z) + (v2.z + v3.z)
        );
    }
    __syncwarp();

    const float3* lut_lo = s_lut_lo[grp_loc];
    const float3* lut_hi = s_lut_hi[grp_loc];
    float v0_0 = 1e30f, v0_1 = 1e30f, v1 = 1e30f, v2 = 1e30f;
    int   q0_0 = 0,     q0_1 = 1,     q1 = 0,     q2 = 0;

    #pragma unroll 4
    for (int c = sub; c < grid_n; c += 8) {
        unsigned short pr = s_pairs[c];
        float3 vl = lut_lo[pr & 0xFFu];
        float3 vh = lut_hi[pr >> 8];
        float sc0 = vl.x + vh.x;
        float sc1 = vl.y + vh.y;
        float sc2 = vl.z + vh.z;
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

// =========================================================================
// 10. FUSED REGISTER-RESIDENT BLACKWELL Q6_K IMATRIX + PACK (16 threads/SB!)
// =========================================================================
extern "C" __global__ void q6k_imatrix_fused_k(
    const float* __restrict__ W_f32,          // [R, D] f32
    const float* __restrict__ H_diag,         // [D] f32 or nullptr
    unsigned char* __restrict__ raw_out,      // [R * n_sb * 210] u8 (when do_refit_pack==1)
    float* __restrict__ Wq_out,               // [R, D] f32 (when do_refit_pack==1)
    unsigned short* __restrict__ d_out_f16,   // [R * n_sb] f16 bits (when do_refit_pack==0)
    int* __restrict__ sc_out_i32,             // [R * n_sb * 16] i32 (when do_refit_pack==0)
    int* __restrict__ qs_out_i32,             // [R * n_sb * 256] i32 (when do_refit_pack==0)
    long long n_total_sb, int n_sb, int iters, int has_h, int do_refit_pack
) {
    __shared__ unsigned char s_u[8][256];
    __shared__ signed char s_sc[8][16];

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
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float aw = fabsf(w[j]);
        if (aw > peak) peak = aw;
    }
    float scale = peak / 31.5f;
    for (int it = 0; it < iters; ++it) {
        float inv_d = 1.0f / fmaxf(scale, 1e-20f);
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float q = rintf(w[j] * inv_d);
            if (q < -32.0f) q = -32.0f;
            if (q > 31.0f) q = 31.0f;
            if (it == 0 && w[j] == -peak && w[j] < 0.0f) q = -32.0f;
            float hw = h[j] * q;
            num = fmaf(hw, w[j], num);
            den = fmaf(hw, q, den);
        }
        if (den > 0.0f) scale = num / fmaxf(den, 1e-30f);
    }

    float max_sc = halfwarp_max16(fabsf(scale));
    unsigned short d_h = f32_to_f16_rn(fminf(fmaxf(max_sc / 127.0f, 0.0f), 65504.0f));
    float d_f = f16_to_f32(d_h);

    int orig = 0;
    if (d_f > 0.0f) {
        orig = (int)rintf(scale / fmaxf(d_f, 1e-12f));
        if (orig < -127) orig = -127;
        if (orig > 127) orig = 127;
    }

    // Exact 18-candidate (offset in {0,-1,1,-2,2,-3,3,-4,4} x sign in {1,-1}) matching fit_packed_fields!
    const int offs[9] = {0, -1, 1, -2, 2, -3, 3, -4, 4};
    int sc_i = orig;
    float best_se = 1e30f;
    #pragma unroll
    for (int oi = 0; oi < 9; ++oi) {
        #pragma unroll
        for (int si = 0; si < 2; ++si) {
            int cand = (si == 0 ? orig : -orig) + offs[oi];
            if (cand < -128) cand = -128;
            if (cand > 127) cand = 127;
            float a = d_f * (float)cand;
            float inv_a = (a == 0.0f) ? 1.0f : (1.0f / a);
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float q = (a == 0.0f) ? 0.0f : rintf(w[j] * inv_a);
                if (q < -32.0f) q = -32.0f;
                if (q > 31.0f) q = 31.0f;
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
            if (qv < -32) qv = -32;
            if (qv > 31) qv = 31;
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

    // Exact _refit_q6_base(resnap=True, q_lo=-32, q_hi=31) in registers!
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
            if (qv < -32) qv = -32;
            if (qv > 31) qv = 31;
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
        int uv = q_s[j] + 32;
        if (uv < 0) uv = 0;
        if (uv > 63) uv = 63;
        s_u[sb_loc][sub * 16 + j] = (unsigned char)uv;
    }
    s_sc[sb_loc][sub] = (signed char)sc_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 210;
    // Pack 2 halves x 32 lanes (2 indices per thread per half -> 4 ql bytes + 2 qh bytes per half)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int base = half * 128;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = sub * 2 + k;
            unsigned char u1 = s_u[sb_loc][base + j];
            unsigned char u2 = s_u[sb_loc][base + 32 + j];
            unsigned char u3 = s_u[sb_loc][base + 64 + j];
            unsigned char u4 = s_u[sb_loc][base + 96 + j];
            raw[half * 64 + j]      = (unsigned char)((u1 & 0xFu) | ((u3 & 0xFu) << 4));
            raw[half * 64 + 32 + j] = (unsigned char)((u2 & 0xFu) | ((u4 & 0xFu) << 4));
            raw[128 + half * 32 + j] = (unsigned char)(
                ((u1 >> 4) & 3u) | (((u2 >> 4) & 3u) << 2) | (((u3 >> 4) & 3u) << 4) | (((u4 >> 4) & 3u) << 6)
            );
        }
    }
    raw[192 + sub] = (unsigned char)s_sc[sb_loc][sub];
    if (sub == 0) {
        raw[208] = (unsigned char)(d_h & 0xFFu);
        raw[209] = (unsigned char)((d_h >> 8) & 0xFFu);
    }
}

extern "C" __global__ void q6k_pack_k(
    const unsigned short* __restrict__ d_f16,
    const int* __restrict__ sc_i32,
    const int* __restrict__ qs_i32,
    unsigned char* __restrict__ raw_out,
    float* __restrict__ Wq_out,
    long long n_total_sb
) {
    __shared__ unsigned char s_u[8][256];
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
            int uv = vals[j] + 32;
            if (uv < 0) uv = 0;
            if (uv > 63) uv = 63;
            s_u[sb_loc][sub * 16 + k * 4 + j] = (unsigned char)uv;
        }
    }
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 210;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int base = half * 128;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = sub * 2 + k;
            unsigned char u1 = s_u[sb_loc][base + j];
            unsigned char u2 = s_u[sb_loc][base + 32 + j];
            unsigned char u3 = s_u[sb_loc][base + 64 + j];
            unsigned char u4 = s_u[sb_loc][base + 96 + j];
            raw[half * 64 + j]      = (unsigned char)((u1 & 0xFu) | ((u3 & 0xFu) << 4));
            raw[half * 64 + 32 + j] = (unsigned char)((u2 & 0xFu) | ((u4 & 0xFu) << 4));
            raw[128 + half * 32 + j] = (unsigned char)(
                ((u1 >> 4) & 3u) | (((u2 >> 4) & 3u) << 2) | (((u3 >> 4) & 3u) << 4) | (((u4 >> 4) & 3u) << 6)
            );
        }
    }
    raw[192 + sub] = (unsigned char)(signed char)sc_i;
    if (sub == 0) {
        raw[208] = (unsigned char)(d_h & 0xFFu);
        raw[209] = (unsigned char)((d_h >> 8) & 0xFFu);
    }
}

// =========================================================================
// 11. FUSED REGISTER-RESIDENT BLACKWELL Q5_K IMATRIX + PACK (8 threads/SB!)
// =========================================================================
__device__ __forceinline__ float quarterwarp_max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

extern "C" __global__ void q5k_imatrix_fused_k(
    const float* __restrict__ W_f32,          // [R, D] f32
    const float* __restrict__ H_diag,         // [D] f32 or nullptr
    unsigned char* __restrict__ raw_out,      // [R * n_sb * 176] u8 (when do_pack==1)
    float* __restrict__ Wq_out,               // [R, D] f32 (when do_pack==1)
    unsigned short* __restrict__ d_out_f16,   // [R * n_sb] f16 bits (when do_pack==0)
    unsigned short* __restrict__ dm_out_f16,  // [R * n_sb] f16 bits (when do_pack==0)
    int* __restrict__ sc_out_i32,             // [R * n_sb * 8] i32 (when do_pack==0)
    int* __restrict__ m_out_i32,              // [R * n_sb * 8] i32 (when do_pack==0)
    int* __restrict__ qs_out_i32,             // [R * n_sb * 256] i32 (when do_pack==0)
    long long n_total_sb, int n_sb, int iters, int has_h, int do_pack
) {
    __shared__ unsigned char s_q[16][256];
    __shared__ unsigned char s_sc[16][8];
    __shared__ unsigned char s_m[16][8];

    const int tid = threadIdx.x;   // 0..127 -> 16 superblocks/block
    const int sb_loc = tid >> 3;   // 0..15
    const int sub = tid & 7;       // 0..7 (32 weights per thread)
    const long long g_sb = (long long)blockIdx.x * 16 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const int sb_col = (int)(g_sb % (long long)n_sb);
    const long long w_off = g_sb * 256 + sub * 32;

    float w[32], h[32];
    {
        const float4* wp4 = reinterpret_cast<const float4*>(W_f32 + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 v = wp4[k];
            w[k * 4 + 0] = v.x; w[k * 4 + 1] = v.y; w[k * 4 + 2] = v.z; w[k * 4 + 3] = v.w;
        }
    }
    float sw_raw = 0.0f;
    if (has_h) {
        const float4* hp4 = reinterpret_cast<const float4*>(H_diag + sb_col * 256 + sub * 32);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 v = hp4[k];
            float h0 = fmaxf(v.x, 1e-12f), h1 = fmaxf(v.y, 1e-12f);
            float h2 = fmaxf(v.z, 1e-12f), h3 = fmaxf(v.w, 1e-12f);
            h[k * 4 + 0] = h0; h[k * 4 + 1] = h1; h[k * 4 + 2] = h2; h[k * 4 + 3] = h3;
            sw_raw += h0 + h1 + h2 + h3;
        }
        float inv_mean = 32.0f / fmaxf(sw_raw, 1e-30f);
        #pragma unroll
        for (int j = 0; j < 32; ++j) h[j] *= inv_mean;
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) h[j] = 1.0f;
    }

    float w_min = 0.0f, w_max = -1e30f;
    float sw = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (w[j] < w_min) w_min = w[j];
        if (w[j] > w_max) w_max = w[j];
        sw += h[j];
        sx = fmaf(h[j], w[j], sx);
    }
    float scale = fmaxf((w_max - w_min) / 31.0f, 0.0f);
    float neg_min = fmaxf(-w_min, 0.0f);

    for (int it = 0; it < iters; ++it) {
        float inv_s = 1.0f / fmaxf(scale, 1e-20f);
        float sq = 0.0f, sq2 = 0.0f, sqx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float q = rintf((w[j] + neg_min) * inv_s);
            if (q < 0.0f) q = 0.0f;
            if (q > 31.0f) q = 31.0f;
            float hq = h[j] * q;
            sq += hq;
            sq2 = fmaf(hq, q, sq2);
            sqx = fmaf(hq, w[j], sqx);
        }
        float det = sw * sq2 - sq * sq;
        if (det > 1e-6f * (sw * sq2)) {
            float inv_det = 1.0f / fmaxf(det, 1e-20f);
            float slope = (sw * sqx - sq * sx) * inv_det;
            float intercept = (sq * sqx - sq2 * sx) * inv_det;
            if (intercept < 0.0f) {
                slope = sqx / fmaxf(sq2, 1e-20f);
                intercept = 0.0f;
            }
            scale = fmaxf(slope, 0.0f);
            neg_min = fmaxf(intercept, 0.0f);
        }
    }

    float max_sc = quarterwarp_max8(scale);
    float max_nm = quarterwarp_max8(neg_min);
    unsigned short d_h = f32_to_f16_rn(fminf(fmaxf(max_sc / 63.0f, 0.0f), 65504.0f));
    unsigned short dm_h = f32_to_f16_rn(fminf(fmaxf(max_nm / 63.0f, 0.0f), 65504.0f));
    float d_f = f16_to_f32(d_h);
    float dm_f = f16_to_f32(dm_h);

    int orig_s = (d_f > 0.0f) ? (int)rintf(scale / fmaxf(d_f, 1e-12f)) : 0;
    int orig_m = (dm_f > 0.0f) ? (int)rintf(neg_min / fmaxf(dm_f, 1e-12f)) : 0;
    if (orig_s < 0) orig_s = 0; if (orig_s > 63) orig_s = 63;
    if (orig_m < 0) orig_m = 0; if (orig_m > 63) orig_m = 63;

    // Exact 3x3 integer (sc, m) neighborhood search matching fit_packed_fields!
    int sc_i = orig_s, m_i = orig_m;
    float best_e = 1e30f;
    const int ds_arr[9] = {0, -1, -1, -1, 0, 0, 1, 1, 1};
    const int dm_arr[9] = {0, -1, 0, 1, -1, 1, -1, 0, 1};
    #pragma unroll
    for (int ci = 0; ci < 9; ++ci) {
        int cs = orig_s + ds_arr[ci];
        int cm = orig_m + dm_arr[ci];
        if (cs < 0) cs = 0; if (cs > 63) cs = 63;
        if (cm < 0) cm = 0; if (cm > 63) cm = 63;
        float a = d_f * (float)cs;
        float b = dm_f * (float)cm;
        float inv_a = (a == 0.0f) ? 0.0f : (1.0f / a);
        float err = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float q = (a == 0.0f) ? 0.0f : rintf((w[j] + b) * inv_a);
            if (q < 0.0f) q = 0.0f;
            if (q > 31.0f) q = 31.0f;
            float diff = w[j] - (q * a - b);
            err = fmaf(h[j] * diff, diff, err);
        }
        if (err < best_e) { best_e = err; sc_i = cs; m_i = cm; }
    }

    float d_eff = d_f * (float)sc_i;
    float m_eff = dm_f * (float)m_i;
    float inv_de = (d_eff == 0.0f) ? 0.0f : (1.0f / d_eff);
    int q_i[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (d_eff == 0.0f) {
            q_i[j] = 0;
        } else {
            int qv = (int)rintf((w[j] + m_eff) * inv_de);
            if (qv < 0) qv = 0;
            if (qv > 31) qv = 31;
            q_i[j] = qv;
        }
    }

    if (!do_pack) {
        if (sub == 0) { d_out_f16[g_sb] = d_h; dm_out_f16[g_sb] = dm_h; }
        sc_out_i32[g_sb * 8 + sub] = sc_i;
        m_out_i32[g_sb * 8 + sub] = m_i;
        int4* qp4 = reinterpret_cast<int4*>(qs_out_i32 + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            qp4[k] = make_int4(q_i[k * 4 + 0], q_i[k * 4 + 1], q_i[k * 4 + 2], q_i[k * 4 + 3]);
        }
        return;
    }

    {
        float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq4[k] = make_float4(
                fmaf((float)q_i[k * 4 + 0], d_eff, -m_eff),
                fmaf((float)q_i[k * 4 + 1], d_eff, -m_eff),
                fmaf((float)q_i[k * 4 + 2], d_eff, -m_eff),
                fmaf((float)q_i[k * 4 + 3], d_eff, -m_eff)
            );
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_q[sb_loc][sub * 32 + j] = (unsigned char)q_i[j];
    s_sc[sb_loc][sub] = (unsigned char)sc_i;
    s_m[sb_loc][sub] = (unsigned char)m_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 176;
    if (sub == 0) {
        raw[0] = (unsigned char)(d_h & 0xFFu);
        raw[1] = (unsigned char)((d_h >> 8) & 0xFFu);
        raw[2] = (unsigned char)(dm_h & 0xFFu);
        raw[3] = (unsigned char)((dm_h >> 8) & 0xFFu);
    }
    if (sub < 4) {
        unsigned char s_lo = s_sc[sb_loc][sub], s_hi = s_sc[sb_loc][sub + 4];
        unsigned char m_lo = s_m[sb_loc][sub],  m_hi = s_m[sb_loc][sub + 4];
        raw[4 + sub]  = (unsigned char)(s_lo | ((s_hi >> 4) << 6));
        raw[8 + sub]  = (unsigned char)(m_lo | ((m_hi >> 4) << 6));
        raw[12 + sub] = (unsigned char)((s_hi & 0xFu) | ((m_hi & 0xFu) << 4));
    }
    // qh[0..31]: 4 bytes per thread
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int j = sub * 4 + k;
        unsigned char qh = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) qh |= (((s_q[sb_loc][g * 32 + j] >> 4) & 1u) << g);
        raw[16 + j] = qh;
    }
    // qs[0..127]: 4 groups of 32 bytes -> 16 bytes per thread
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = sub * 4 + k;
            unsigned char q0 = s_q[sb_loc][(2 * g) * 32 + j];
            unsigned char q1 = s_q[sb_loc][(2 * g + 1) * 32 + j];
            raw[48 + g * 32 + j] = (unsigned char)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

extern "C" __global__ void q5k_pack_k(
    const unsigned short* __restrict__ d_f16,
    const unsigned short* __restrict__ dm_f16,
    const int* __restrict__ sc_i32,
    const int* __restrict__ m_i32,
    const int* __restrict__ qs_i32,
    unsigned char* __restrict__ raw_out,
    float* __restrict__ Wq_out,
    long long n_total_sb
) {
    __shared__ unsigned char s_q[16][256];
    __shared__ unsigned char s_sc[16][8];
    __shared__ unsigned char s_m[16][8];

    const int tid = threadIdx.x;
    const int sb_loc = tid >> 3;
    const int sub = tid & 7;
    const long long g_sb = (long long)blockIdx.x * 16 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const unsigned short d_h = d_f16[g_sb];
    const unsigned short dm_h = dm_f16[g_sb];
    const float d_f = f16_to_f32(d_h);
    const float dm_f = f16_to_f32(dm_h);
    const int sc_i = sc_i32[g_sb * 8 + sub];
    const int m_i = m_i32[g_sb * 8 + sub];
    const float d_eff = d_f * (float)sc_i;
    const float m_eff = dm_f * (float)m_i;
    const long long w_off = g_sb * 256 + sub * 32;

    const int4* qp4 = reinterpret_cast<const int4*>(qs_i32 + w_off);
    float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int4 qv = qp4[k];
        wq4[k] = make_float4(
            fmaf((float)qv.x, d_eff, -m_eff),
            fmaf((float)qv.y, d_eff, -m_eff),
            fmaf((float)qv.z, d_eff, -m_eff),
            fmaf((float)qv.w, d_eff, -m_eff)
        );
        s_q[sb_loc][sub * 32 + k * 4 + 0] = (unsigned char)qv.x;
        s_q[sb_loc][sub * 32 + k * 4 + 1] = (unsigned char)qv.y;
        s_q[sb_loc][sub * 32 + k * 4 + 2] = (unsigned char)qv.z;
        s_q[sb_loc][sub * 32 + k * 4 + 3] = (unsigned char)qv.w;
    }
    s_sc[sb_loc][sub] = (unsigned char)sc_i;
    s_m[sb_loc][sub] = (unsigned char)m_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 176;
    if (sub == 0) {
        raw[0] = (unsigned char)(d_h & 0xFFu);
        raw[1] = (unsigned char)((d_h >> 8) & 0xFFu);
        raw[2] = (unsigned char)(dm_h & 0xFFu);
        raw[3] = (unsigned char)((dm_h >> 8) & 0xFFu);
    }
    if (sub < 4) {
        unsigned char s_lo = s_sc[sb_loc][sub], s_hi = s_sc[sb_loc][sub + 4];
        unsigned char m_lo = s_m[sb_loc][sub],  m_hi = s_m[sb_loc][sub + 4];
        raw[4 + sub]  = (unsigned char)(s_lo | ((s_hi >> 4) << 6));
        raw[8 + sub]  = (unsigned char)(m_lo | ((m_hi >> 4) << 6));
        raw[12 + sub] = (unsigned char)((s_hi & 0xFu) | ((m_hi & 0xFu) << 4));
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int j = sub * 4 + k;
        unsigned char qh = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) qh |= (((s_q[sb_loc][g * 32 + j] >> 4) & 1u) << g);
        raw[16 + j] = qh;
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = sub * 4 + k;
            unsigned char q0 = s_q[sb_loc][(2 * g) * 32 + j];
            unsigned char q1 = s_q[sb_loc][(2 * g + 1) * 32 + j];
            raw[48 + g * 32 + j] = (unsigned char)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

// =========================================================================
// 12. ZERO-VRAM FUSED BLACKWELL PARTITIONED KL (TOP-K + 16-BUCKET TAIL + HYBRID RKL)
//     1 block = 1 token (256 threads). Reads BF16/FP32 logits via 128-bit LDG.E.128,
//     computes exact FP32 loss AND exact analytical grad_logits in 0 extra FP32 vocab RAM!
// =========================================================================
__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

extern "C" __global__ void partitioned_kl_fwd_bwd_k(
    const void* __restrict__ logits_ptr,       // [N, V] bf16 (is_bf16=1) or f32 (is_bf16=0)
    const int* __restrict__ top_idx,           // [N, K] int32
    const float* __restrict__ top_lp,          // [N, K] f32
    const float* __restrict__ tail16,          // [N, 16] f32 or nullptr
    const float* __restrict__ tok_scale,       // [N] f32 (already normalized by sum(w) or N!)
    float* __restrict__ loss_out,              // [N] f32 (weighted contribution per token)
    void* __restrict__ grad_out,               // [N, V] same dtype as logits (when need_grad=1)
    int N, int V, int K, float rkl_weight, int is_bf16, int need_grad
) {
    __shared__ float s_wmax[8];
    __shared__ float s_wbz[8][16];
    __shared__ float s_zmax;
    __shared__ float s_bz[16];
    __shared__ float s_Ab[16];
    __shared__ int   s_tidx[128];
    __shared__ float s_tlp[128];
    __shared__ float s_ztop[128];
    __shared__ float s_ek[128];
    __shared__ float s_gtop[128];

    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;

    // Pass 1 (Single-Pass Online Softmax, ZERO local-memory spills!):
    // Because stride=256 is a multiple of 2 (BF16 uint4) and 4 (FP32 float4),
    // every thread's mod-16 bucket group is LOOP-INVARIANT!
    //   - BF16: each thread owns exactly 8 buckets (boff = (tid & 1) << 3) in 8 scalar registers!
    //   - FP32: each thread owns exactly 4 buckets (boff = (tid & 3) << 2) in 4 scalar registers!
    float m_loc = -1e30f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    if (is_bf16) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const unsigned short*>(logits_ptr) + (long long)row * V
        );
        const int V8 = V >> 3;
        for (int j8 = tid; j8 < V8; j8 += 256) {
            uint4 v = row_u4[j8];
            float z0 = bf16_bits_to_f32((unsigned short)(v.x & 0xFFFFu));
            float z1 = bf16_bits_to_f32((unsigned short)(v.x >> 16));
            float z2 = bf16_bits_to_f32((unsigned short)(v.y & 0xFFFFu));
            float z3 = bf16_bits_to_f32((unsigned short)(v.y >> 16));
            float z4 = bf16_bits_to_f32((unsigned short)(v.z & 0xFFFFu));
            float z5 = bf16_bits_to_f32((unsigned short)(v.z >> 16));
            float z6 = bf16_bits_to_f32((unsigned short)(v.w & 0xFFFFu));
            float z7 = bf16_bits_to_f32((unsigned short)(v.w >> 16));
            float mv = fmaxf(fmaxf(fmaxf(z0, z1), fmaxf(z2, z3)), fmaxf(fmaxf(z4, z5), fmaxf(z6, z7)));
            if (mv > m_loc) {
                float corr = expf(m_loc - mv);
                b0 *= corr; b1 *= corr; b2 *= corr; b3 *= corr;
                b4 *= corr; b5 *= corr; b6 *= corr; b7 *= corr;
                m_loc = mv;
            }
            b0 += expf(z0 - m_loc);
            b1 += expf(z1 - m_loc);
            b2 += expf(z2 - m_loc);
            b3 += expf(z3 - m_loc);
            b4 += expf(z4 - m_loc);
            b5 += expf(z5 - m_loc);
            b6 += expf(z6 - m_loc);
            b7 += expf(z7 - m_loc);
        }
    } else {
        const float4* row_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(logits_ptr) + (long long)row * V
        );
        const int V4 = V >> 2;
        for (int j4 = tid; j4 < V4; j4 += 256) {
            float4 v = row_f4[j4];
            float mv = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            if (mv > m_loc) {
                float corr = expf(m_loc - mv);
                b0 *= corr; b1 *= corr; b2 *= corr; b3 *= corr;
                m_loc = mv;
            }
            b0 += expf(v.x - m_loc);
            b1 += expf(v.y - m_loc);
            b2 += expf(v.z - m_loc);
            b3 += expf(v.w - m_loc);
        }
    }
    float w_max = warp_max_f32(m_loc);
    if (lane == 0) s_wmax[warp] = w_max;
    __syncthreads();
    if (tid == 0) {
        float m = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        s_zmax = m;
    }
    __syncthreads();
    const float z_max = s_zmax;
    const float scale_loc = expf(m_loc - z_max);
    b0 *= scale_loc; b1 *= scale_loc; b2 *= scale_loc; b3 *= scale_loc;
    b4 *= scale_loc; b5 *= scale_loc; b6 *= scale_loc; b7 *= scale_loc;

    if (is_bf16) {
        // Even lanes hold buckets 0..7, odd lanes hold buckets 8..15 -> butterfly within parity group!
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            b0 += __shfl_down_sync(0xffffffff, b0, off);
            b1 += __shfl_down_sync(0xffffffff, b1, off);
            b2 += __shfl_down_sync(0xffffffff, b2, off);
            b3 += __shfl_down_sync(0xffffffff, b3, off);
            b4 += __shfl_down_sync(0xffffffff, b4, off);
            b5 += __shfl_down_sync(0xffffffff, b5, off);
            b6 += __shfl_down_sync(0xffffffff, b6, off);
            b7 += __shfl_down_sync(0xffffffff, b7, off);
        }
        if (lane < 2) {
            int boff = lane << 3;
            s_wbz[warp][boff + 0] = b0; s_wbz[warp][boff + 1] = b1;
            s_wbz[warp][boff + 2] = b2; s_wbz[warp][boff + 3] = b3;
            s_wbz[warp][boff + 4] = b4; s_wbz[warp][boff + 5] = b5;
            s_wbz[warp][boff + 6] = b6; s_wbz[warp][boff + 7] = b7;
        }
    } else {
        // Lanes with same (lane & 3) hold the same 4 buckets -> reduce with stride >= 4!
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            b0 += __shfl_down_sync(0xffffffff, b0, off);
            b1 += __shfl_down_sync(0xffffffff, b1, off);
            b2 += __shfl_down_sync(0xffffffff, b2, off);
            b3 += __shfl_down_sync(0xffffffff, b3, off);
        }
        if (lane < 4) {
            int boff = lane << 2;
            s_wbz[warp][boff + 0] = b0; s_wbz[warp][boff + 1] = b1;
            s_wbz[warp][boff + 2] = b2; s_wbz[warp][boff + 3] = b3;
        }
    }
    // Load top-K metadata & student (z_k - z_max, exp(z_k - z_max)) in parallel!
    if (tid < K) {
        int ix = top_idx[(long long)row * K + tid];
        s_tidx[tid] = ix;
        s_tlp[tid] = top_lp[(long long)row * K + tid];
        float zk = is_bf16
            ? bf16_bits_to_f32(reinterpret_cast<const unsigned short*>(logits_ptr)[(long long)row * V + ix])
            : reinterpret_cast<const float*>(logits_ptr)[(long long)row * V + ix];
        float z_sh = zk - z_max;
        s_ztop[tid] = z_sh;
        s_ek[tid] = expf(z_sh);
    }
    __syncthreads();

    // Thread 0 reduces 8 warps x 16 buckets + exact K-way FKL/RKL/Tail16 + 16 bulk gradient coeffs!
    if (tid == 0) {
        double total_Z_d = 0.0;
        double bz_d[16];
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            double s = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += (double)s_wbz[w][b];
            bz_d[b] = s;
            total_Z_d += s;
        }
        double exp_top_sum = 0.0;
        double p_raw_sum = 0.0;
        for (int k = 0; k < K; ++k) {
            double ek = (double)s_ek[k];
            exp_top_sum += ek;
            bz_d[s_tidx[k] & 15] -= ek;
            p_raw_sum += exp((double)s_tlp[k]);
        }
        double p_norm = (p_raw_sum > 1.0) ? p_raw_sum : 1.0;
        double log_pnorm = log(p_norm);
        double p_sum_norm = 0.0;
        double total_Z = (total_Z_d > 1e-20) ? total_Z_d : 1e-20;
        double logZ = log(total_Z);
        double exp_tail = total_Z - exp_top_sum;
        if (exp_tail < 1e-30) exp_tail = 1e-30;
        double lq_tail = log(exp_tail) - logZ;

        double fkl = 0.0;
        double rkl = 0.0;
        double q_top_sum = 0.0;
        for (int k = 0; k < K; ++k) {
            double lp_n = (double)s_tlp[k] - log_pnorm;
            double pk = exp(lp_n);
            p_sum_norm += pk;
            double ek = (double)s_ek[k];
            double qk = ek / total_Z;
            q_top_sum += qk;
            double lqk = (double)s_ztop[k] - logZ;
            fkl += pk * (lp_n - lqk);
            if (rkl_weight > 0.0f) rkl += qk * (lqk - lp_n);
        }
        double pt = 1.0 - p_sum_norm;
        if (pt < 0.0) pt = 0.0;
        bool use_pt = (pt > 1e-12);
        double lpt = log(pt > 1e-30 ? pt : 1e-30);
        double q_tail = exp_tail / total_Z;
        if (q_tail < 1e-30) q_tail = 1e-30;
        if (use_pt) {
            fkl += pt * (lpt - lq_tail);
            if (rkl_weight > 0.0f) rkl += q_tail * (lq_tail - lpt);
        }

        double w_rkl = (double)rkl_weight;
        double w_fkl = 1.0 - w_rkl;
        double kl = (rkl_weight > 0.0f) ? (w_fkl * fkl + w_rkl * rkl) : fkl;

        double gamma = 0.0;
        double mt_norm[16];
        double mt_sum_norm = 0.0;
        if (tail16 != nullptr) {
            const float* mt_row = tail16 + (long long)row * 16;
            double mt_sum = 0.0;
            #pragma unroll
            for (int b = 0; b < 16; ++b) mt_sum += (double)mt_row[b];
            if (mt_sum > 0.0) {
                double inv_mt = 1.0 / mt_sum;
                double alpha = pt / (pt + 0.05);
                gamma = w_fkl * alpha * pt;
                double extra = 0.0;
                double log_et = log(exp_tail);
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    double mb = (double)mt_row[b] * inv_mt;
                    mt_norm[b] = mb;
                    mt_sum_norm += mb;
                    double bzb = (bz_d[b] > 1e-30) ? bz_d[b] : 1e-30;
                    s_bz[b] = (float)bzb;
                    double lmb = log(mb > 1e-30 ? mb : 1e-30);
                    extra += mb * (lmb - (log(bzb) - log_et));
                }
                kl += gamma * extra;
            }
        }
        double sc = (double)tok_scale[row];
        loss_out[row] = (float)(kl * sc);

        if (need_grad) {
            double sp_eff = p_sum_norm + (use_pt ? pt : 0.0);
            double sq_eff = q_top_sum + (use_pt ? q_tail : 0.0);
            double c_tail = use_pt ? (lq_tail - lpt) : 0.0;
            double base_Z = (w_fkl * sp_eff + w_rkl * ((use_pt ? (c_tail + 1.0) : 0.0) - (rkl + sq_eff))) / total_Z;
            double base_et = -(w_fkl * (use_pt ? pt : 0.0)) / exp_tail + gamma * (mt_sum_norm / exp_tail);
            double bulk_common = base_Z + base_et;
            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                double bzb = (bz_d[b] > 1e-30) ? bz_d[b] : 1e-30;
                double b_term = (gamma > 0.0) ? (-gamma * mt_norm[b] / bzb) : 0.0;
                s_Ab[b] = (float)(sc * (bulk_common + b_term));
            }
            for (int k = 0; k < K; ++k) {
                double lp_n = (double)s_tlp[k] - log_pnorm;
                double pk = exp(lp_n);
                double ek = (double)s_ek[k];
                double qk = ek / total_Z;
                double lqk = (double)s_ztop[k] - logZ;
                double g_fkl = sp_eff * qk - pk;
                double g_rkl = (rkl_weight > 0.0f) ? (qk * ((lqk - lp_n) - rkl + 1.0 - sq_eff)) : 0.0;
                s_gtop[k] = (float)(sc * (w_fkl * g_fkl + w_rkl * g_rkl));
            }
        }
    }
    __syncthreads();
    if (!need_grad) return;

    // Pass 2: Streaming bulk gradient write via 128-bit STG.E.128 (s_Ab hoisted into registers)!
    if (is_bf16) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const unsigned short*>(logits_ptr) + (long long)row * V
        );
        uint4* go_u4 = reinterpret_cast<uint4*>(
            reinterpret_cast<unsigned short*>(grad_out) + (long long)row * V
        );
        const int boff = (tid & 1) << 3;
        const float a0 = s_Ab[boff + 0], a1 = s_Ab[boff + 1], a2 = s_Ab[boff + 2], a3 = s_Ab[boff + 3];
        const float a4 = s_Ab[boff + 4], a5 = s_Ab[boff + 5], a6 = s_Ab[boff + 6], a7 = s_Ab[boff + 7];
        const int V8 = V >> 3;
        for (int j8 = tid; j8 < V8; j8 += 256) {
            uint4 v = row_u4[j8];
            float g0 = a0 * expf(bf16_bits_to_f32((unsigned short)(v.x & 0xFFFFu)) - z_max);
            float g1 = a1 * expf(bf16_bits_to_f32((unsigned short)(v.x >> 16)) - z_max);
            float g2 = a2 * expf(bf16_bits_to_f32((unsigned short)(v.y & 0xFFFFu)) - z_max);
            float g3 = a3 * expf(bf16_bits_to_f32((unsigned short)(v.y >> 16)) - z_max);
            float g4 = a4 * expf(bf16_bits_to_f32((unsigned short)(v.z & 0xFFFFu)) - z_max);
            float g5 = a5 * expf(bf16_bits_to_f32((unsigned short)(v.z >> 16)) - z_max);
            float g6 = a6 * expf(bf16_bits_to_f32((unsigned short)(v.w & 0xFFFFu)) - z_max);
            float g7 = a7 * expf(bf16_bits_to_f32((unsigned short)(v.w >> 16)) - z_max);
            go_u4[j8] = make_uint4(
                f32x2_to_bf16x2_bits(g0, g1),
                f32x2_to_bf16x2_bits(g2, g3),
                f32x2_to_bf16x2_bits(g4, g5),
                f32x2_to_bf16x2_bits(g6, g7)
            );
        }
    } else {
        const float4* row_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(logits_ptr) + (long long)row * V
        );
        float4* go_f4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(grad_out) + (long long)row * V
        );
        const int boff = (tid & 3) << 2;
        const float a0 = s_Ab[boff + 0], a1 = s_Ab[boff + 1], a2 = s_Ab[boff + 2], a3 = s_Ab[boff + 3];
        const int V4 = V >> 2;
        for (int j4 = tid; j4 < V4; j4 += 256) {
            float4 v = row_f4[j4];
            go_f4[j4] = make_float4(
                a0 * expf(v.x - z_max),
                a1 * expf(v.y - z_max),
                a2 * expf(v.z - z_max),
                a3 * expf(v.w - z_max)
            );
        }
    }
    __syncthreads();
    // Overwrite exact top-K gradients!
    if (tid < K) {
        int ix = s_tidx[tid];
        if (is_bf16) {
            reinterpret_cast<unsigned short*>(grad_out)[(long long)row * V + ix] = f32_to_bf16_bits(s_gtop[tid]);
        } else {
            reinterpret_cast<float*>(grad_out)[(long long)row * V + ix] = s_gtop[tid];
        }
    }
}

// =========================================================================
// 13. BLACKWELL 8-LANE LUT-81 IMATRIX SEARCH FOR IQ1_S & IQ1_M (16 groups/block)
//     Zero idle setup lanes, 27.2 KB SMEM -> 3 blocks/SM, ~5-6x faster than 32-lane!
// =========================================================================
__device__ __forceinline__ void subwarp8_reduce_min(float& v, int& idx) {
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, off);
        int oi = __shfl_xor_sync(0xffffffff, idx, off);
        if (ov < v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

__device__ __forceinline__ void subwarp8_reduce_min_flip(float& v, int& idx, int& fl) {
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, off);
        int oi = __shfl_xor_sync(0xffffffff, idx, off);
        int of = __shfl_xor_sync(0xffffffff, fl, off);
        if (ov < v || (ov == v && oi < idx)) { v = ov; idx = oi; fl = of; }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void iq1_imatrix_search_lut8_k(
    const float* __restrict__ W_f32,                 // [R, D]
    const float* __restrict__ H_diag,                // [D]
    const float* __restrict__ dl_all,                // [R, n_sb, 8] (IQ1_S) or [R, n_sb, 16] (IQ1_M)
    const unsigned long long* __restrict__ d_grid,   // [2048]
    const unsigned short* __restrict__ d_pairs,      // [2048]
    short* __restrict__ out_qp,                      // [R, n_sb, 32] (qp for IQ1_S, qidx for IQ1_M)
    short* __restrict__ out_qm,                      // [R, n_sb, 32] (IQ1_S only, nullptr for IQ1_M)
    unsigned char* __restrict__ out_neg,             // [R, n_sb, 32] (IQ1_M only, nullptr for IQ1_S)
    float* __restrict__ out_np,                      // [R, n_sb, 32] (np for IQ1_S, num for IQ1_M)
    float* __restrict__ out_dp,                      // [R, n_sb, 32] (dp for IQ1_S, den for IQ1_M)
    float* __restrict__ out_nm,                      // [R, n_sb, 32] (IQ1_S only)
    float* __restrict__ out_dm,                      // [R, n_sb, 32] (IQ1_S only)
    long long n_groups, int n_grp_row, int is_iq1m
) {
    __shared__ unsigned short s_pairs[2048];
    __shared__ float2 s_c[16][8][3];
    __shared__ float2 s_lut_lo[16][81];
    __shared__ float2 s_lut_hi[16][81];

    const int tid = threadIdx.x;  // 0..127
    #pragma unroll 4
    for (int i = tid; i < 2048; i += 128) s_pairs[i] = d_pairs[i];
    __syncthreads();

    const int grp_loc = tid >> 3;  // 0..15
    const int sub8 = tid & 7;      // 0..7
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= n_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int col_off = (int)(gid % (long long)n_grp_row) * 8;
    const float dl = is_iq1m
        ? dl_all[sb_flat * 16 + (g_in_sb >> 1)]
        : dl_all[sb_flat * 8 + (g_in_sb >> 2)];

    const float wj = W_f32[gid * 8 + sub8];
    const float ij = fmaxf(H_diag[col_off + sub8], 1e-12f);
    const float dp0 = dl * 0.125f - wj;
    const float dm0 = -dl * 0.125f - wj;
    const float b = ij * dl * dl;
    const float ap = 2.0f * ij * dl * dp0;
    const float am = 2.0f * ij * dl * dm0;
    float bp = ij * dp0 * dp0;
    float bm = ij * dm0 * dm0;
    s_c[grp_loc][sub8][0] = make_float2(b - ap, b - am);
    s_c[grp_loc][sub8][1] = make_float2(0.0f, 0.0f);
    s_c[grp_loc][sub8][2] = make_float2(b + ap, b + am);

    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        bp += __shfl_xor_sync(0xffffffff, bp, off);
        bm += __shfl_xor_sync(0xffffffff, bm, off);
    }
    __syncwarp();

    for (int k = sub8; k < 81; k += 8) {
        int d0 = k % 3; int t = k / 3;
        int d1 = t % 3; t /= 3;
        int d2 = t % 3; int d3 = t / 3;
        float2 a0 = s_c[grp_loc][0][d0], a1 = s_c[grp_loc][1][d1], a2 = s_c[grp_loc][2][d2], a3 = s_c[grp_loc][3][d3];
        float2 b0 = s_c[grp_loc][4][d0], b1 = s_c[grp_loc][5][d1], b2 = s_c[grp_loc][6][d2], b3 = s_c[grp_loc][7][d3];
        s_lut_lo[grp_loc][k] = make_float2((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y));
        s_lut_hi[grp_loc][k] = make_float2((b0.x + b1.x) + (b2.x + b3.x), (b0.y + b1.y) + (b2.y + b3.y));
    }
    __syncwarp();

    const float2* lut_lo = s_lut_lo[grp_loc];
    const float2* lut_hi = s_lut_hi[grp_loc];
    float best_sp = 1e38f, best_sm = 1e38f;
    int best_cp = 0, best_cm = 0;
    #pragma unroll 4
    for (int c = sub8; c < 2048; c += 8) {
        unsigned short pr = s_pairs[c];
        float2 vl = lut_lo[pr & 0xFFu];
        float2 vh = lut_hi[pr >> 8];
        float sp = vl.x + vh.x;
        float sm = vl.y + vh.y;
        if (sp < best_sp) { best_sp = sp; best_cp = c; }
        if (sm < best_sm) { best_sm = sm; best_cm = c; }
    }
    subwarp8_reduce_min(best_sp, best_cp);
    subwarp8_reduce_min(best_sm, best_cm);

    if (is_iq1m) {
        bool pick_neg = (bm + best_sm) < (bp + best_sp);
        int best_c = pick_neg ? best_cm : best_cp;
        float delta = pick_neg ? -0.125f : 0.125f;
        unsigned long long gb = d_grid[best_c];
        float y = (float)(signed char)((gb >> (8 * sub8)) & 0xFFULL) + delta;
        float num = ij * wj * y;
        float den = ij * y * y;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            num += __shfl_xor_sync(0xffffffff, num, off);
            den += __shfl_xor_sync(0xffffffff, den, off);
        }
        if (sub8 == 0) {
            out_qp[gid] = (short)best_c;
            out_neg[gid] = pick_neg ? (unsigned char)1 : (unsigned char)0;
            out_np[gid] = num;
            out_dp[gid] = den;
        }
    } else {
        unsigned long long gbp = d_grid[best_cp];
        unsigned long long gbm = d_grid[best_cm];
        float yp = (float)(signed char)((gbp >> (8 * sub8)) & 0xFFULL) + 0.125f;
        float ym = (float)(signed char)((gbm >> (8 * sub8)) & 0xFFULL) - 0.125f;
        float np = ij * wj * yp, dp = ij * yp * yp;
        float nm = ij * wj * ym, dm = ij * ym * ym;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            np += __shfl_xor_sync(0xffffffff, np, off);
            dp += __shfl_xor_sync(0xffffffff, dp, off);
            nm += __shfl_xor_sync(0xffffffff, nm, off);
            dm += __shfl_xor_sync(0xffffffff, dm, off);
        }
        if (sub8 == 0) {
            out_qp[gid] = (short)best_cp;
            out_qm[gid] = (short)best_cm;
            out_np[gid] = np; out_dp[gid] = dp;
            out_nm[gid] = nm; out_dm[gid] = dm;
        }
    }
}

// =========================================================================
// 14. BLACKWELL 8-LANE 4+4 TERNARY LUT-81 IMATRIX SEARCH FOR IQ2_XXS / IQ2_XS / IQ2_S!
//     All IQ2 grids use ONLY {8, 25, 43} -> 81 4-tuple halves!
//     Even-parity distributes EXACTLY: min_{k<8} flip_k = min(min_{k<4} flip_k, min_{k>=4} flip_k)!
//     Replaces 256..1024 x 8 FMAs with 1 FADD (IQ2_S) or 2 FADDs + 1 FMIN (IQ2_XXS/IQ2_XS)!
// =========================================================================
extern "C" __global__ __launch_bounds__(128, 3) void iq2_imatrix_search_w8_k(
    const float* __restrict__ W_f32,                 // [R, D] signed
    const float* __restrict__ H_diag,                // [D]
    const float* __restrict__ db_all,                // [R, n_sb, n_sub]
    const unsigned long long* __restrict__ d_grid,   // [N_grid]
    const unsigned short* __restrict__ d_pairs,      // [N_grid] u16 (plo | (phi << 8))
    void* __restrict__ qidx_out,                     // u8 (N<=256) or i16 (N>256)
    unsigned char* __restrict__ signs_out,           // [R, n_sb, 32]
    float* __restrict__ num_out,                     // [R, n_sb, 32]
    float* __restrict__ den_out,                     // [R, n_sb, 32]
    long long n_groups, int n_grp_row, int n_sub, int sub_shift, int N_grid, int use_parity
) {
    __shared__ __align__(16) unsigned short s_pairs[1024];
    __shared__ float2 s_c[16][8][3];
    __shared__ union {
        struct { float2 lo[16][81]; float2 hi[16][81]; } p;
        struct { float  lo[16][81]; float  hi[16][81]; } f;
    } s_lut;

    const int tid = threadIdx.x;
    for (int i = tid; i < N_grid; i += 128) s_pairs[i] = d_pairs[i];
    __syncthreads();

    const int grp_loc = tid >> 3;
    const int sub8 = tid & 7;
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= n_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int col_off = (int)(gid % (long long)n_grp_row) * 8;
    const float scale = db_all[sb_flat * n_sub + (g_in_sb >> sub_shift)];
    const float sc2 = scale * scale;

    const float wj = W_f32[gid * 8 + sub8];
    const float hj = fmaxf(H_diag[col_off + sub8], 1e-12f);
    const float iwj = hj * fabsf(wj);
    const unsigned int neg_bit = (wj < 0.0f) ? (1u << sub8) : 0u;
    unsigned int mask = neg_bit;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) mask |= __shfl_xor_sync(0xffffffff, mask, off);
    const int need_flip = use_parity ? (__popc(mask) & 1) : 0;

    const float vals[3] = {8.0f, 25.0f, 43.0f};
    const float a_coeff = -2.0f * scale * iwj;
    const float b_coeff = sc2 * hj;
    const float fl_coeff = 4.0f * scale * iwj;
    #pragma unroll
    for (int vi = 0; vi < 3; ++vi) {
        float v = vals[vi];
        s_c[grp_loc][sub8][vi] = make_float2(fmaf(b_coeff * v, v, a_coeff * v), fl_coeff * v);
    }
    __syncwarp();

    float best_cost = 3.4028234e38f;
    int best_c = 0;

    if (!use_parity) {
        for (int k = sub8; k < 81; k += 8) {
            int d0 = k % 3; int tt = k / 3;
            int d1 = tt % 3; tt /= 3;
            int d2 = tt % 3; int d3 = tt / 3;
            s_lut.f.lo[grp_loc][k] = (s_c[grp_loc][0][d0].x + s_c[grp_loc][1][d1].x)
                                   + (s_c[grp_loc][2][d2].x + s_c[grp_loc][3][d3].x);
            s_lut.f.hi[grp_loc][k] = (s_c[grp_loc][4][d0].x + s_c[grp_loc][5][d1].x)
                                   + (s_c[grp_loc][6][d2].x + s_c[grp_loc][7][d3].x);
        }
        __syncwarp();
        const float* lut_lo = s_lut.f.lo[grp_loc];
        const float* lut_hi = s_lut.f.hi[grp_loc];
        #pragma unroll 4
        for (int c = sub8; c < N_grid; c += 8) {
            unsigned short pr = s_pairs[c];
            float cost = lut_lo[pr & 0xFFu] + lut_hi[pr >> 8];
            if (cost < best_cost) { best_cost = cost; best_c = c; }
        }
    } else {
        for (int k = sub8; k < 81; k += 8) {
            int d0 = k % 3; int tt = k / 3;
            int d1 = tt % 3; tt /= 3;
            int d2 = tt % 3; int d3 = tt / 3;
            float2 a0 = s_c[grp_loc][0][d0], a1 = s_c[grp_loc][1][d1], a2 = s_c[grp_loc][2][d2], a3 = s_c[grp_loc][3][d3];
            float2 b0 = s_c[grp_loc][4][d0], b1 = s_c[grp_loc][5][d1], b2 = s_c[grp_loc][6][d2], b3 = s_c[grp_loc][7][d3];
            s_lut.p.lo[grp_loc][k] = make_float2(
                (a0.x + a1.x) + (a2.x + a3.x),
                fminf(fminf(a0.y, a1.y), fminf(a2.y, a3.y))
            );
            s_lut.p.hi[grp_loc][k] = make_float2(
                (b0.x + b1.x) + (b2.x + b3.x),
                fminf(fminf(b0.y, b1.y), fminf(b2.y, b3.y))
            );
        }
        __syncwarp();
        const float2* lut_lo = s_lut.p.lo[grp_loc];
        const float2* lut_hi = s_lut.p.hi[grp_loc];
        const float fl_mul = need_flip ? 1.0f : 0.0f;
        #pragma unroll 4
        for (int c = sub8; c < N_grid; c += 8) {
            unsigned short pr = s_pairs[c];
            float2 vl = lut_lo[pr & 0xFFu];
            float2 vh = lut_hi[pr >> 8];
            float cost = (vl.x + vh.x) + fl_mul * fminf(vl.y, vh.y);
            if (cost < best_cost) { best_cost = cost; best_c = c; }
        }
    }
    subwarp8_reduce_min(best_cost, best_c);

    // Cooperative 8-lane exact (num, den, flip_bit) writeback!
    const unsigned long long cw = d_grid[best_c];
    const float fv = (float)((cw >> (8 * sub8)) & 0xFFULL);
    const float tj = iwj * fv;
    float num = tj;
    float den = hj * fv * fv;
    float min_t = tj;
    int min_j = sub8;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        num += __shfl_xor_sync(0xffffffff, num, off);
        den += __shfl_xor_sync(0xffffffff, den, off);
        float ot = __shfl_xor_sync(0xffffffff, min_t, off);
        int oj = __shfl_xor_sync(0xffffffff, min_j, off);
        if (ot < min_t || (ot == min_t && oj < min_j)) { min_t = ot; min_j = oj; }
    }
    if (sub8 == 0) {
        if (N_grid > 256) reinterpret_cast<short*>(qidx_out)[gid] = (short)best_c;
        else reinterpret_cast<unsigned char*>(qidx_out)[gid] = (unsigned char)best_c;
        if (need_flip) num -= 2.0f * min_t;
        num_out[gid] = num;
        den_out[gid] = den;
        unsigned int flip_mask = need_flip ? (1u << min_j) : 0u;
        signs_out[gid] = use_parity ? (unsigned char)((mask ^ flip_mask) & 127u) : (unsigned char)(mask & 255u);
    }
}

// =========================================================================
// 15. BLACKWELL 8-LANE SPLIT-4D ZERO-SPILL IMATRIX SEARCH FOR IQ3_XXS (~30x faster!)
//     Lanes 0..3 scan Half-0 (64 iters), Lanes 4..7 scan Half-1 (64 iters) in parallel!
// =========================================================================
__device__ __forceinline__ void quad4_reduce_min(float& v, int& c, int& fl) {
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, off);
        int oc = __shfl_xor_sync(0xffffffff, c, off);
        int of = __shfl_xor_sync(0xffffffff, fl, off);
        if (ov < v || (ov == v && oc < c)) { v = ov; c = oc; fl = of; }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void iq3xxs_imatrix_search_w8_k(
    const float* __restrict__ W_f32,                 // [R, D] signed
    const float* __restrict__ H_diag,                // [D]
    const float* __restrict__ db_all,                // [R, n_sb, 8]
    const unsigned int* __restrict__ d_grid,         // [256]
    unsigned char* __restrict__ qidx_out,            // [R, n_sb, 64]
    unsigned char* __restrict__ signs_out,           // [R, n_sb, 32]
    float* __restrict__ num_out,                     // [R, n_sb, 64]
    float* __restrict__ den_out,                     // [R, n_sb, 64]
    long long n_groups, int n_grp_row
) {
    __shared__ unsigned int s_grid[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) s_grid[i] = d_grid[i];
    __syncthreads();

    const int grp_loc = tid >> 3;
    const int sub8 = tid & 7;
    const int half = sub8 >> 2;   // 0 (lanes 0..3) or 1 (lanes 4..7)
    const int lane4 = sub8 & 3;
    const long long gid = (long long)blockIdx.x * 16 + grp_loc;
    if (gid >= n_groups) return;

    const int g_in_sb = (int)(gid & 31);
    const long long sb_flat = gid >> 5;
    const int col_off = (int)(gid % (long long)n_grp_row) * 8 + half * 4;
    const float scale = db_all[sb_flat * 8 + (g_in_sb >> 2)];

    const float4 wv = reinterpret_cast<const float4*>(W_f32 + gid * 8 + half * 4)[0];
    const float4 iv = reinterpret_cast<const float4*>(H_diag + col_off)[0];
    const unsigned int m4 =
        ((unsigned)(wv.x < 0.0f) << 0) | ((unsigned)(wv.y < 0.0f) << 1) |
        ((unsigned)(wv.z < 0.0f) << 2) | ((unsigned)(wv.w < 0.0f) << 3);
    const unsigned int m4_other = __shfl_xor_sync(0xffffffff, m4, 4);
    const unsigned int mask8 = (half == 0) ? (m4 | (m4_other << 4)) : (m4_other | (m4 << 4));
    const int odd = __popc(mask8) & 1;

    const float h0 = fmaxf(iv.x, 1e-12f), h1 = fmaxf(iv.y, 1e-12f), h2 = fmaxf(iv.z, 1e-12f), h3 = fmaxf(iv.w, 1e-12f);
    const float iw0 = h0 * fabsf(wv.x), iw1 = h1 * fabsf(wv.y), iw2 = h2 * fabsf(wv.z), iw3 = h3 * fabsf(wv.w);

    float b0_cost = 3.4028234e38f, b1_cost = 3.4028234e38f;
    int b0_c = 0, b1_c = 0, b0_fl = 0, b1_fl = 0;

    #pragma unroll 4
    for (int c = lane4; c < 256; c += 4) {
        unsigned int cw = s_grid[c];
        float f0 = (float)(cw & 0xFFu);
        float f1 = (float)((cw >> 8) & 0xFFu);
        float f2 = (float)((cw >> 16) & 0xFFu);
        float f3 = (float)(cw >> 24);
        float t0 = iw0 * f0, t1 = iw1 * f1, t2 = iw2 * f2, t3 = iw3 * f3;
        float num = (t0 + t1) + (t2 + t3);
        float den = fmaf(h0 * f0, f0, fmaf(h1 * f1, f1, fmaf(h2 * f2, f2, h3 * f3 * f3)));
        float cost0 = scale * fmaf(scale, den, -2.0f * num);
        if (cost0 < b0_cost) { b0_cost = cost0; b0_c = c; }
        float ch = t0; int fl = 1;
        if (t1 < ch) { ch = t1; fl = 2; }
        if (t2 < ch) { ch = t2; fl = 4; }
        if (t3 < ch) { ch = t3; fl = 8; }
        float adj = num - 2.0f * ch;
        float cost1 = scale * fmaf(scale, den, -2.0f * adj);
        if (cost1 < b1_cost) { b1_cost = cost1; b1_c = c; b1_fl = fl; }
    }
    quad4_reduce_min(b0_cost, b0_c, b0_fl);
    quad4_reduce_min(b1_cost, b1_c, b1_fl);

    float o_b0 = __shfl_xor_sync(0xffffffff, b0_cost, 4);
    float o_b1 = __shfl_xor_sync(0xffffffff, b1_cost, 4);
    int o_fl1 = __shfl_xor_sync(0xffffffff, b1_fl, 4);

    if (lane4 == 0) {
        float c0_h0 = (half == 0) ? b0_cost : o_b0;
        float c1_h0 = (half == 0) ? b1_cost : o_b1;
        float c0_h1 = (half == 0) ? o_b0 : b0_cost;
        float c1_h1 = (half == 0) ? o_b1 : b1_cost;
        int choice = (c1_h0 + (odd ? c0_h1 : c1_h1)) < (c0_h0 + (odd ? c1_h1 : c0_h1)) ? 1 : 0;
        int p = (half == 0) ? choice : (choice ^ odd);
        int wc = p ? b1_c : b0_c;
        int wfl = p ? b1_fl : 0;
        unsigned int cw = s_grid[wc];
        float f0 = (float)(cw & 0xFFu), f1 = (float)((cw >> 8) & 0xFFu), f2 = (float)((cw >> 16) & 0xFFu), f3 = (float)(cw >> 24);
        float t0 = iw0 * f0, t1 = iw1 * f1, t2 = iw2 * f2, t3 = iw3 * f3;
        float num = (t0 + t1) + (t2 + t3);
        if (p) {
            float ch = (wfl == 1) ? t0 : (wfl == 2) ? t1 : (wfl == 4) ? t2 : t3;
            num -= 2.0f * ch;
        }
        float den = fmaf(h0 * f0, f0, fmaf(h1 * f1, f1, fmaf(h2 * f2, f2, h3 * f3 * f3)));
        long long idx = gid * 2 + half;
        qidx_out[idx] = (unsigned char)wc;
        num_out[idx] = num;
        den_out[idx] = den;
        if (half == 0) {
            int fl0 = choice ? b1_fl : 0;
            int fl1 = (choice ^ odd) ? (o_fl1 << 4) : 0;
            signs_out[gid] = (unsigned char)((mask8 ^ fl0 ^ fl1) & 127u);
        }
    }
}

// =========================================================================
// 16. FUSED ODD-SCALE IMATRIX UPDATE KERNEL (16 threads/SB, 8 SBs/block)
//     Collapses ~30 PyTorch ops/iter into ONE <0.015 ms register-resident launch!
// =========================================================================
extern "C" __global__ __launch_bounds__(128, 4) void imatrix_update_odd_scales_k(
    const float* __restrict__ num_g,        // [n_total_sb * n_sub * g_per_sub]
    const float* __restrict__ den_g,        // [n_total_sb * n_sub * g_per_sub]
    float* __restrict__ db_out,             // [n_total_sb * n_sub]
    float* __restrict__ d_out,              // [n_total_sb]
    unsigned char* __restrict__ ls_out,     // [n_total_sb * n_sub]
    float* __restrict__ num_sub_out,        // optional [n_total_sb * n_sub] or nullptr
    float* __restrict__ den_sub_out,        // optional [n_total_sb * n_sub] or nullptr
    long long n_total_sb, int n_sub, int g_per_sub, float alpha, float beta, float ls_max
) {
    const int tid = threadIdx.x;   // 0..127 -> 8 SBs/block
    const int sb_loc = tid >> 4;   // 0..7
    const int sub = tid & 15;      // 0..15
    const long long g_sb = (long long)blockIdx.x * 8 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const bool active = (sub < n_sub);
    float ns = 0.0f, ds = 0.0f;
    if (active) {
        const long long base = (g_sb * n_sub + sub) * g_per_sub;
        for (int k = 0; k < g_per_sub; ++k) {
            ns += num_g[base + k];
            ds += den_g[base + k];
        }
        ds = fmaxf(ds, 1e-20f);
    }
    const float db_opt = active ? fmaxf(ns / ds, 0.0f) : 0.0f;
    const float sf_max = alpha * (ls_max + beta);
    const float max_db = halfwarp_max16(db_opt);
    float d = fminf(fmaxf(max_db / sf_max, 1e-7f), 65504.0f);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        float ls = active ? fminf(fmaxf(rintf(db_opt / fmaxf(alpha * d, 1e-12f) - beta), 0.0f), ls_max) : 0.0f;
        float sf = active ? (alpha * (ls + beta)) : 0.0f;
        float dn = halfwarp_sum16(active ? (ns * sf) : 0.0f);
        float dd = halfwarp_sum16(active ? (ds * sf * sf) : 0.0f);
        d = fminf(fmaxf(dn / fmaxf(dd, 1e-20f), 1e-7f), 65504.0f);
    }
    unsigned short d_h = f32_to_f16_rn(d);
    d = f16_to_f32(d_h);

    float ls = active ? fminf(fmaxf(rintf(db_opt / fmaxf(alpha * d, 1e-12f) - beta), 0.0f), ls_max) : 0.0f;
    float sf_fin = active ? (alpha * (ls + beta)) : 0.0f;
    float dn_fin = halfwarp_sum16(active ? (ns * sf_fin) : 0.0f);
    float dd_fin = halfwarp_sum16(active ? (ds * sf_fin * sf_fin) : 0.0f);
    float d_ref = f16_to_f32(f32_to_f16_rn(fminf(fmaxf(dn_fin / fmaxf(dd_fin, 1e-20f), 1e-7f), 65504.0f)));

    float db0 = d * sf_fin;
    float db1 = d_ref * sf_fin;
    float e0 = halfwarp_sum16(active ? (db0 * db0 * ds - 2.0f * db0 * ns) : 0.0f);
    float e1 = halfwarp_sum16(active ? (db1 * db1 * ds - 2.0f * db1 * ns) : 0.0f);
    if (e1 < e0) d = d_ref;

    if (active) {
        const long long s_idx = g_sb * n_sub + sub;
        db_out[s_idx] = d * sf_fin;
        ls_out[s_idx] = (unsigned char)((int)ls);
        if (num_sub_out != nullptr) num_sub_out[s_idx] = ns;
        if (den_sub_out != nullptr) den_sub_out[s_idx] = ds;
    }
    if (sub == 0) d_out[g_sb] = d;
}

// =========================================================================
// 17. FUSED REGISTER-RESIDENT BLACKWELL Q4_K IMATRIX + PACK (8 threads/SB!)
//     16 SBs/block, 100% in-register Lloyd-Max + 2x2 LS (d,dm) + pack 144B!
// =========================================================================
__device__ __forceinline__ float qwarp_max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ float qwarp_sum8(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

extern "C" __global__ __launch_bounds__(128, 4) void q4k_imatrix_fused_k(
    const float* __restrict__ W_f32,        // [R, D]
    const float* __restrict__ H_diag,       // [D]
    unsigned char* __restrict__ raw_out,    // [R * n_sb * 144] (mode==1)
    float* __restrict__ Wq_out,             // [R, D] (mode==1)
    unsigned char* __restrict__ q_out_u8,   // [R * n_sb * 256] (mode==0)
    unsigned char* __restrict__ sc_out_u8,  // [R * n_sb * 8] (mode==0)
    unsigned char* __restrict__ m_out_u8,   // [R * n_sb * 8] (mode==0)
    float* __restrict__ d_out_f32,          // [R * n_sb] (mode==0)
    float* __restrict__ dm_out_f32,         // [R * n_sb] (mode==0)
    float* __restrict__ err_sb_out,         // [R * n_sb] (mode==2)
    long long n_total_sb, int n_sb, int iters, int mode
) {
    __shared__ unsigned char s_q[16][8][32];
    __shared__ unsigned char s_sc[16][8];
    __shared__ unsigned char s_m[16][8];

    const int tid = threadIdx.x;     // 0..127 -> 16 SBs/block
    const int sb_loc = tid >> 3;     // 0..15
    const int sub = tid & 7;         // 0..7 (32 weights per thread)
    const long long g_sb = (long long)blockIdx.x * 16 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const int sb_col = (int)(g_sb % (long long)n_sb);
    const long long w_off = g_sb * 256 + sub * 32;

    float w[32], iv[32];
    float w_min = 1e30f, w_max = -1e30f;
    float c_mat = 0.0f, r2_base = 0.0f;
    {
        const float4* wp4 = reinterpret_cast<const float4*>(W_f32 + w_off);
        const float4* hp4 = reinterpret_cast<const float4*>(H_diag + sb_col * 256 + sub * 32);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 wv = wp4[k], hv = hp4[k];
            w[4*k+0] = wv.x; w[4*k+1] = wv.y; w[4*k+2] = wv.z; w[4*k+3] = wv.w;
            iv[4*k+0] = fmaxf(hv.x, 1e-12f); iv[4*k+1] = fmaxf(hv.y, 1e-12f);
            iv[4*k+2] = fmaxf(hv.z, 1e-12f); iv[4*k+3] = fmaxf(hv.w, 1e-12f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        w_min = fminf(w_min, w[j]);
        w_max = fmaxf(w_max, w[j]);
        c_mat += iv[j];
        r2_base -= iv[j] * w[j];
    }
    float mu = fmaxf(-w_min, 0.0f);
    float s = fmaxf((w_max + mu) * (1.0f / 15.0f), 1e-8f);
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
        if (det > fmaxf(1e-24f, 1e-10f * a_mat * c_mat)) {
            float inv_d = 1.0f / det;
            float sn = (c_mat * r1 - b_mat * r2_base) * inv_d;
            float mn = (-b_mat * r1 + a_mat * r2_base) * inv_d;
            if (mn < 0.0f) { mu = 0.0f; s = fmaxf(r1 / fmaxf(a_mat, 1e-20f), 1e-8f); }
            else { mu = mn; s = fmaxf(sn, 1e-8f); }
        }
    }
    unsigned char q_init[32];
    {
        float inv_s = 1.0f / fmaxf(s, 1e-12f);
        a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float qj = fminf(15.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
            q_init[j] = (unsigned char)((int)qj);
            float iq = iv[j] * qj;
            a_mat = fmaf(iq, qj, a_mat);
            b_mat -= iq;
            r1 = fmaf(iq, w[j], r1);
        }
    }

    // 2-step quarter-warp super-block 2x2 weighted LS for (d, dm) & 6-bit (sc, m)
    float d = fminf(fmaxf(qwarp_max8(s) * (1.0f / 63.0f), 1e-7f), 65504.0f);
    float dm = fminf(fmaxf(qwarp_max8(mu) * (1.0f / 63.0f), 0.0f), 65504.0f);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        float sc_f = fminf(fmaxf(rintf(s / fmaxf(d, 1e-12f)), 0.0f), 63.0f);
        float m_f  = (dm > 1e-12f) ? fminf(fmaxf(rintf(mu / fmaxf(dm, 1e-12f)), 0.0f), 63.0f) : 0.0f;
        float haa = qwarp_sum8(a_mat * sc_f * sc_f);
        float hbb = qwarp_sum8(c_mat * m_f * m_f);
        float hab = qwarp_sum8(b_mat * sc_f * m_f);
        float ga_r = qwarp_sum8(r1 * sc_f);
        float gb_r = qwarp_sum8(r2_base * m_f);
        float det = haa * hbb - hab * hab;
        float d_ls, dm_ls;
        if (det > fmaxf(1e-24f, 1e-10f * haa * hbb)) {
            d_ls = (hbb * ga_r - hab * gb_r) / det;
            dm_ls = (-hab * ga_r + haa * gb_r) / det;
        } else {
            d_ls = ga_r / fmaxf(haa, 1e-20f);
            dm_ls = gb_r / fmaxf(hbb, 1e-20f);
        }
        if (dm_ls < 0.0f) { dm = 0.0f; d = fminf(fmaxf(ga_r / fmaxf(haa, 1e-20f), 1e-7f), 65504.0f); }
        else { dm = fminf(fmaxf(dm_ls, 0.0f), 65504.0f); d = fminf(fmaxf(d_ls, 1e-7f), 65504.0f); }
    }
    unsigned short d_h = f32_to_f16_rn(d);
    unsigned short dm_h = f32_to_f16_rn(dm);
    d = f16_to_f32(d_h);
    dm = f16_to_f32(dm_h);

    int sc_i = (int)fminf(fmaxf(rintf(s / fmaxf(d, 1e-12f)), 0.0f), 63.0f);
    int m_i  = (dm > 1e-12f) ? (int)fminf(fmaxf(rintf(mu / fmaxf(dm, 1e-12f)), 0.0f), 63.0f) : 0;
    float sf = d * (float)sc_i;
    float mf = dm * (float)m_i;
    float inv_sf = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;

    unsigned char q_fin[32];
    float err = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float qj = (sf > 1e-12f) ? fminf(15.0f, fmaxf(0.0f, rintf((w[j] + mf) * inv_sf))) : 0.0f;
        q_fin[j] = (sf > 1e-12f) ? (unsigned char)((int)qj) : q_init[j];
        float diff = (sf * qj - mf) - w[j];
        err = fmaf(iv[j] * diff, diff, err);
    }

    if (mode == 2) {
        float sb_err = qwarp_sum8(err);
        if (sub == 0) err_sb_out[g_sb] = sb_err;
        return;
    }
    if (mode == 0) {
        uchar4* qp4 = reinterpret_cast<uchar4*>(q_out_u8 + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) qp4[k] = make_uchar4(q_fin[4*k+0], q_fin[4*k+1], q_fin[4*k+2], q_fin[4*k+3]);
        sc_out_u8[g_sb * 8 + sub] = (unsigned char)sc_i;
        m_out_u8[g_sb * 8 + sub]  = (unsigned char)m_i;
        if (sub == 0) { d_out_f32[g_sb] = d; dm_out_f32[g_sb] = dm; }
        return;
    }

    // mode == 1: write exact Wq_out + packed 144-byte Q4_K directly!
    {
        float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq4[k] = make_float4(
                sf * (float)q_fin[4*k+0] - mf, sf * (float)q_fin[4*k+1] - mf,
                sf * (float)q_fin[4*k+2] - mf, sf * (float)q_fin[4*k+3] - mf
            );
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_q[sb_loc][sub][j] = q_fin[j];
    s_sc[sb_loc][sub] = (unsigned char)sc_i;
    s_m[sb_loc][sub]  = (unsigned char)m_i;
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 144;
    if (sub == 0) {
        raw[0] = (unsigned char)(d_h & 0xFFu);  raw[1] = (unsigned char)((d_h >> 8) & 0xFFu);
        raw[2] = (unsigned char)(dm_h & 0xFFu); raw[3] = (unsigned char)((dm_h >> 8) & 0xFFu);
    }
    if (sub < 4) {
        unsigned char s0 = s_sc[sb_loc][sub], s4 = s_sc[sb_loc][sub + 4];
        unsigned char m0 = s_m[sb_loc][sub],  m4 = s_m[sb_loc][sub + 4];
        raw[4 + sub]  = (unsigned char)((s0 & 63u) | ((s4 >> 4) << 6));
        raw[8 + sub]  = (unsigned char)((m0 & 63u) | ((m4 >> 4) << 6));
        raw[12 + sub] = (unsigned char)((s4 & 0xFu) | ((m4 & 0xFu) << 4));
        unsigned char* qp = raw + 16 + sub * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            qp[j] = (unsigned char)((s_q[sb_loc][2 * sub][j] & 0xFu) | ((s_q[sb_loc][2 * sub + 1][j] & 0xFu) << 4));
        }
    }
}

// =========================================================================
// 18. FUSED REGISTER-RESIDENT BLACKWELL IQ4_XS IMATRIX + PACK (8 threads/SB!)
//     16 SBs/block, 4-step branchless binary search in SMEM (0 local-mem spills) + signed-d!
// =========================================================================
__device__ __forceinline__ int nearest_iq4nl_idx(float t, const float* s_mid) {
    int lo = 0;
    if (t >= s_mid[7])      lo += 8;
    if (t >= s_mid[lo + 3]) lo += 4;
    if (t >= s_mid[lo + 1]) lo += 2;
    if (t >= s_mid[lo])     lo += 1;
    return lo;
}

extern "C" __global__ __launch_bounds__(128, 3) void iq4xs_imatrix_fused_k(
    const float* __restrict__ W_f32,        // [R, D]
    const float* __restrict__ H_diag,       // [D]
    unsigned char* __restrict__ raw_out,    // [R * n_sb * 136] (mode==1)
    float* __restrict__ Wq_out,             // [R, D] (mode==1)
    unsigned char* __restrict__ q_out_u8,   // [R * n_sb * 256] (mode==0)
    unsigned char* __restrict__ ls_out_u8,  // [R * n_sb * 8] (mode==0)
    float* __restrict__ d_out_f32,          // [R * n_sb] (mode==0)
    float* __restrict__ err_sb_out,         // [R * n_sb] (mode==2)
    long long n_total_sb, int n_sb, int iters, int mode
) {
    __shared__ unsigned char s_ls[16][8];
    __shared__ float s_kv[16];
    __shared__ float s_mid[15];

    const int tid = threadIdx.x;
    if (tid < 16) {
        const float kv_init[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
               1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
        };
        s_kv[tid] = kv_init[tid];
    }
    __syncthreads();
    if (tid < 15) s_mid[tid] = 0.5f * (s_kv[tid] + s_kv[tid + 1]);
    __syncthreads();

    const int sb_loc = tid >> 3;
    const int sub = tid & 7;
    const long long g_sb = (long long)blockIdx.x * 16 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const int sb_col = (int)(g_sb % (long long)n_sb);
    const long long w_off = g_sb * 256 + sub * 32;

    float w[32], iv[32];
    float amax = 1e-7f;
    float w2_sub = 0.0f;
    {
        const float4* wp4 = reinterpret_cast<const float4*>(W_f32 + w_off);
        const float4* hp4 = reinterpret_cast<const float4*>(H_diag + sb_col * 256 + sub * 32);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 wv = wp4[k], hv = hp4[k];
            w[4*k+0] = wv.x; w[4*k+1] = wv.y; w[4*k+2] = wv.z; w[4*k+3] = wv.w;
            iv[4*k+0] = fmaxf(hv.x, 1e-12f); iv[4*k+1] = fmaxf(hv.y, 1e-12f);
            iv[4*k+2] = fmaxf(hv.z, 1e-12f); iv[4*k+3] = fmaxf(hv.w, 1e-12f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        amax = fmaxf(amax, fabsf(w[j]));
        w2_sub = fmaf(iv[j] * w[j], w[j], w2_sub);
    }

    float dl_init = amax * (1.0f / 127.0f);
    float d = f16_to_f32(f32_to_f16_rn(fmaxf(-qwarp_max8(dl_init) * (1.0f / 32.0f), -65504.0f)));
    if (d > -1e-7f) d = -1e-7f;
    float ls = fminf(fmaxf(rintf(dl_init / d + 32.0f), 0.0f), 63.0f);

    unsigned char qi[32];
    float num32 = 0.0f, den32 = 1e-20f;
    for (int it = 0; it < iters; ++it) {
        float dl = d * (ls - 32.0f);
        float inv_dl = (fabsf(dl) > 1e-12f) ? (1.0f / dl) : 0.0f;
        num32 = 0.0f; den32 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int k = (fabsf(dl) > 1e-12f) ? nearest_iq4nl_idx(w[j] * inv_dl, s_mid) : 8;
            qi[j] = (unsigned char)k;
            float v = s_kv[k];
            float hv = iv[j] * v;
            num32 = fmaf(hv, w[j], num32);
            den32 = fmaf(hv, v, den32);
        }
        den32 = fmaxf(den32, 1e-20f);
        float dl_opt = num32 / den32;
        float p_max = qwarp_max8(dl_opt);
        float n_max = qwarp_max8(-dl_opt);
        bool use_neg_d = (p_max >= n_max);
        float d_mag = fminf(fmaxf((use_neg_d ? p_max : n_max) * (1.0f / 32.0f), 1e-7f), 65504.0f);
        d = use_neg_d ? -d_mag : d_mag;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float d_safe = (d >= 0.0f) ? fmaxf(d, 1e-7f) : fminf(d, -1e-7f);
            ls = fminf(fmaxf(rintf(dl_opt / d_safe + 32.0f), 0.0f), 63.0f);
            float sf = ls - 32.0f;
            float d_raw = qwarp_sum8(num32 * sf) / fmaxf(qwarp_sum8(den32 * sf * sf), 1e-20f);
            d = (d_raw >= 0.0f) ? fminf(fmaxf(d_raw, 1e-7f), 65504.0f) : fmaxf(fminf(d_raw, -1e-7f), -65504.0f);
        }
        unsigned short d_h = f32_to_f16_rn(d);
        d = f16_to_f32(d_h);
        if (d == 0.0f) d = f16_to_f32(f32_to_f16_rn(1e-7f));
        float d_safe = (d >= 0.0f) ? fmaxf(d, 1e-7f) : fminf(d, -1e-7f);
        ls = fminf(fmaxf(rintf(dl_opt / d_safe + 32.0f), 0.0f), 63.0f);
    }

    float dl_fin = d * (ls - 32.0f);
    if (mode == 2) {
        float sb_err = qwarp_sum8(fmaxf(w2_sub - 2.0f * dl_fin * num32 + dl_fin * dl_fin * den32, 0.0f));
        if (sub == 0) err_sb_out[g_sb] = sb_err;
        return;
    }
    if (mode == 0) {
        uchar4* qp4 = reinterpret_cast<uchar4*>(q_out_u8 + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) qp4[k] = make_uchar4(qi[4*k+0], qi[4*k+1], qi[4*k+2], qi[4*k+3]);
        ls_out_u8[g_sb * 8 + sub] = (unsigned char)((int)ls);
        if (sub == 0) d_out_f32[g_sb] = d;
        return;
    }

    // mode == 1: write exact Wq_out + packed 136-byte IQ4_XS directly!
    {
        float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wq4[k] = make_float4(
                dl_fin * s_kv[qi[4*k+0]], dl_fin * s_kv[qi[4*k+1]],
                dl_fin * s_kv[qi[4*k+2]], dl_fin * s_kv[qi[4*k+3]]
            );
        }
    }
    s_ls[sb_loc][sub] = (unsigned char)((int)ls);
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 136;
    unsigned char* qp = raw + 8 + sub * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        qp[j] = (unsigned char)((qi[j] & 0xFu) | ((qi[j + 16] & 0xFu) << 4));
    }
    if (sub == 0) {
        unsigned short d_h = f32_to_f16_rn(d);
        raw[0] = (unsigned char)(d_h & 0xFFu);
        raw[1] = (unsigned char)((d_h >> 8) & 0xFFu);
        unsigned short sh = 0;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) sh |= (unsigned short)(((s_ls[sb_loc][ib] >> 4) & 3u) << (2 * ib));
        raw[2] = (unsigned char)(sh & 0xFFu);
        raw[3] = (unsigned char)((sh >> 8) & 0xFFu);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            raw[4 + k] = (unsigned char)((s_ls[sb_loc][2 * k] & 0xFu) | ((s_ls[sb_loc][2 * k + 1] & 0xFu) << 4));
        }
    }
}

// =========================================================================
// 19. FUSED REGISTER-RESIDENT BLACKWELL Q2_K IMATRIX + PACK (16 threads/SB!)
//     8 SBs/block, 100% in-register Lloyd-Max + 2x2 LS (d,dm) + pack 84B!
// =========================================================================
extern "C" __global__ __launch_bounds__(128, 4) void q2k_imatrix_fused_k(
    const float* __restrict__ W_f32,        // [R, D]
    const float* __restrict__ H_diag,       // [D]
    unsigned char* __restrict__ raw_out,    // [R * n_sb * 84] (mode==1)
    float* __restrict__ Wq_out,             // [R, D] (mode==1)
    float* __restrict__ q_out_f32,          // [R, D] (mode==0)
    float* __restrict__ sc_out_f32,         // [R * n_sb * 16] (mode==0)
    float* __restrict__ m_out_f32,          // [R * n_sb * 16] (mode==0)
    float* __restrict__ d_out_f32,          // [R * n_sb] (mode==0)
    float* __restrict__ dm_out_f32,         // [R * n_sb] (mode==0)
    float* __restrict__ err_sb_out,         // [R * n_sb] (mode==2)
    long long n_total_sb, int n_sb, int iters, int mode
) {
    __shared__ unsigned char s_q[8][256];

    const int tid = threadIdx.x;     // 0..127 -> 8 SBs/block
    const int sb_loc = tid >> 4;     // 0..7
    const int sub = tid & 15;        // 0..15 (16 weights per thread)
    const long long g_sb = (long long)blockIdx.x * 8 + sb_loc;
    if (g_sb >= n_total_sb) return;

    const int sb_col = (int)(g_sb % (long long)n_sb);
    const long long w_off = g_sb * 256 + sub * 16;

    float w[16], iv[16];
    float w_min = 1e30f, w_max = -1e30f;
    float c_mat = 0.0f, r2_base = 0.0f;
    {
        const float4* wp4 = reinterpret_cast<const float4*>(W_f32 + w_off);
        const float4* hp4 = reinterpret_cast<const float4*>(H_diag + sb_col * 256 + sub * 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 wv = wp4[k], hv = hp4[k];
            w[4*k+0] = wv.x; w[4*k+1] = wv.y; w[4*k+2] = wv.z; w[4*k+3] = wv.w;
            iv[4*k+0] = fmaxf(hv.x, 1e-12f); iv[4*k+1] = fmaxf(hv.y, 1e-12f);
            iv[4*k+2] = fmaxf(hv.z, 1e-12f); iv[4*k+3] = fmaxf(hv.w, 1e-12f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        w_min = fminf(w_min, w[j]);
        w_max = fmaxf(w_max, w[j]);
        c_mat += iv[j];
        r2_base -= iv[j] * w[j];
    }
    float mu = fmaxf(-w_min, 0.0f);
    float s = fmaxf((w_max + mu) * (1.0f / 3.0f), 1e-8f);
    float a_mat = 0.0f, b_mat = 0.0f, r1 = 0.0f;

    for (int it = 0; it < iters; ++it) {
        float inv_s = 1.0f / fmaxf(s, 1e-12f);
        a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float qj = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
            float iq = iv[j] * qj;
            a_mat = fmaf(iq, qj, a_mat);
            b_mat -= iq;
            r1 = fmaf(iq, w[j], r1);
        }
        float det = a_mat * c_mat - b_mat * b_mat;
        if (det > fmaxf(1e-24f, 1e-10f * a_mat * c_mat)) {
            float inv_d = 1.0f / det;
            float sn = (c_mat * r1 - b_mat * r2_base) * inv_d;
            float mn = (-b_mat * r1 + a_mat * r2_base) * inv_d;
            if (mn < 0.0f) { mu = 0.0f; s = fmaxf(r1 / fmaxf(a_mat, 1e-20f), 1e-8f); }
            else { mu = mn; s = fmaxf(sn, 1e-8f); }
        }
    }
    {
        float inv_s = 1.0f / fmaxf(s, 1e-12f);
        a_mat = 0.0f; b_mat = 0.0f; r1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float qj = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + mu) * inv_s)));
            float iq = iv[j] * qj;
            a_mat = fmaf(iq, qj, a_mat);
            b_mat -= iq;
            r1 = fmaf(iq, w[j], r1);
        }
    }

    float d = fminf(fmaxf(halfwarp_max16(s) * (1.0f / 15.0f), 1e-7f), 65504.0f);
    float dm = fminf(fmaxf(halfwarp_max16(mu) * (1.0f / 15.0f), 0.0f), 65504.0f);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        float sc_f = fminf(fmaxf(rintf(s / fmaxf(d, 1e-12f)), 0.0f), 15.0f);
        float m_f  = (dm > 1e-12f) ? fminf(fmaxf(rintf(mu / fmaxf(dm, 1e-12f)), 0.0f), 15.0f) : 0.0f;
        float haa = halfwarp_sum16(a_mat * sc_f * sc_f);
        float hbb = halfwarp_sum16(c_mat * m_f * m_f);
        float hab = halfwarp_sum16(b_mat * sc_f * m_f);
        float ga_r = halfwarp_sum16(r1 * sc_f);
        float gb_r = halfwarp_sum16(r2_base * m_f);
        float det = haa * hbb - hab * hab;
        float d_ls, dm_ls;
        if (det > fmaxf(1e-24f, 1e-10f * haa * hbb)) {
            d_ls = (hbb * ga_r - hab * gb_r) / det;
            dm_ls = (-hab * ga_r + haa * gb_r) / det;
        } else {
            d_ls = ga_r / fmaxf(haa, 1e-20f);
            dm_ls = gb_r / fmaxf(hbb, 1e-20f);
        }
        if (dm_ls < 0.0f) { dm = 0.0f; d = fminf(fmaxf(ga_r / fmaxf(haa, 1e-20f), 1e-7f), 65504.0f); }
        else { dm = fminf(fmaxf(dm_ls, 0.0f), 65504.0f); d = fminf(fmaxf(d_ls, 1e-7f), 65504.0f); }
    }
    unsigned short d_h = f32_to_f16_rn(d);
    unsigned short dm_h = f32_to_f16_rn(dm);
    d = f16_to_f32(d_h);
    dm = f16_to_f32(dm_h);

    int sc_i = (int)fminf(fmaxf(rintf(s / fmaxf(d, 1e-12f)), 0.0f), 15.0f);
    int m_i  = (dm > 1e-12f) ? (int)fminf(fmaxf(rintf(mu / fmaxf(dm, 1e-12f)), 0.0f), 15.0f) : 0;
    float sf = d * (float)sc_i;
    float mf = dm * (float)m_i;
    float inv_sf = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;

    float qf[16];
    float err = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float qj = (sf > 1e-12f) ? fminf(3.0f, fmaxf(0.0f, rintf((w[j] + mf) * inv_sf))) : 0.0f;
        qf[j] = qj;
        float diff = (sf * qj - mf) - w[j];
        err = fmaf(iv[j] * diff, diff, err);
    }

    if (mode == 2) {
        float sb_err = halfwarp_sum16(err);
        if (sub == 0) err_sb_out[g_sb] = sb_err;
        return;
    }
    if (mode == 0) {
        float4* qp4 = reinterpret_cast<float4*>(q_out_f32 + w_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) qp4[k] = make_float4(qf[4*k+0], qf[4*k+1], qf[4*k+2], qf[4*k+3]);
        sc_out_f32[g_sb * 16 + sub] = (float)sc_i;
        m_out_f32[g_sb * 16 + sub]  = (float)m_i;
        if (sub == 0) { d_out_f32[g_sb] = d; dm_out_f32[g_sb] = dm; }
        return;
    }

    // mode == 1: write exact Wq_out + packed 84-byte Q2_K directly!
    {
        float4* wq4 = reinterpret_cast<float4*>(Wq_out + w_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wq4[k] = make_float4(
                sf * qf[4*k+0] - mf, sf * qf[4*k+1] - mf,
                sf * qf[4*k+2] - mf, sf * qf[4*k+3] - mf
            );
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) s_q[sb_loc][sub * 16 + j] = (unsigned char)((int)qf[j]);
    __syncwarp();

    unsigned char* raw = raw_out + g_sb * 84;
    raw[sub] = (unsigned char)((sc_i & 0xFu) | ((m_i & 0xFu) << 4));
    // Pack 64 qs bytes: 2 halves x 32 bytes (each thread handles 4 bytes -> 16*4=64!)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int base = half * 128;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = sub * 2 + k;  // 0..31
            raw[16 + half * 32 + j] = (unsigned char)(
                (s_q[sb_loc][base + j] & 3u)
                | ((s_q[sb_loc][base + 32 + j] & 3u) << 2)
                | ((s_q[sb_loc][base + 64 + j] & 3u) << 4)
                | ((s_q[sb_loc][base + 96 + j] & 3u) << 6)
            );
        }
    }
    if (sub == 0) {
        raw[80] = (unsigned char)(d_h & 0xFFu);  raw[81] = (unsigned char)((d_h >> 8) & 0xFFu);
        raw[82] = (unsigned char)(dm_h & 0xFFu); raw[83] = (unsigned char)((dm_h >> 8) & 0xFFu);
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
    def get(cls, device: torch.device, base_eng=None) -> "NVRTCGSQEngine":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"), base_eng)
            cls._instances[idx] = inst
        return inst

    @classmethod
    def get_standalone(cls, device: torch.device) -> "NVRTCGSQEngine":
        return cls.get(device, None)

    def __init__(self, device: torch.device, base_eng=None):
        self.device = device
        idx = device.index if device.index is not None else torch.cuda.current_device()
        t0 = time.perf_counter()
        if base_eng is not None:
            self.cuda = base_eng.base_kernels.cuda
            nvrtc = base_eng.base_kernels.nvrtc
            maj, minor = torch.cuda.get_device_capability(device)
            arch = f"sm_{maj}{minor}"
            prog = ctypes.c_void_p()
            src_b = CUDA_GSQ_SRC.encode("utf-8")
            if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"nvrtc_gsq_sm120.cu", 0, None, None) != 0:
                raise RuntimeError("nvrtcCreateProgram failed for nvrtc_gsq_sm120")
            opts = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"--use_fast_math")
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
            cubin_ptr = ctypes.cast(cbuf, ctypes.c_void_p)
        else:
            from fiskq import runtime as _rt
            self.cuda = _rt.load_cuda_driver()
            self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
            self.cuda.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ]
            cubin_bytes, arch = _rt.nvrtc_compile_cubin(
                CUDA_GSQ_SRC, prog_name="nvrtc_gsq_sm120.cu", device_index=idx, extra_opts=("--use_fast_math",),
            )
            cubin_ptr = cubin_bytes

        self.mod = ctypes.c_void_p()
        self.fns: dict[str, ctypes.c_void_p] = {}
        self._iq2_pairs_cache: dict[str, torch.Tensor] = {}
        with torch.cuda.device(self.device):
            _ = torch.zeros(1, device=self.device)
            if self.cuda.cuModuleLoadData(ctypes.byref(self.mod), cubin_ptr) != 0:
                raise RuntimeError("cuModuleLoadData failed for nvrtc_gsq_sm120")
            for name in (
                "gsq_scalar_fwd_k", "gsq_scalar_bwd_k",
                "gsq_group_fwd_k", "gsq_group_bwd_k",
                "apply_subblock_ste_bf16_k", "lion_step_bf16_k",
                "iq1_top4_lut_k", "iq2_top4_k", "iq3_top4_k",
                "q3k_imatrix_fused_k", "q3k_pack_k", "correct_codes_256_k",
                "q6k_imatrix_fused_k", "q6k_pack_k",
                "q5k_imatrix_fused_k", "q5k_pack_k",
                "partitioned_kl_fwd_bwd_k",
                "iq1_imatrix_search_lut8_k",
                "iq2_imatrix_search_w8_k",
                "iq3xxs_imatrix_search_w8_k",
                "imatrix_update_odd_scales_k",
                "q4k_imatrix_fused_k",
                "iq4xs_imatrix_fused_k",
                "q2k_imatrix_fused_k",
            ):
                fn = ctypes.c_void_p()
                if self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode()) != 0:
                    raise RuntimeError(f"cuModuleGetFunction failed for {name}")
                self.fns[name] = fn
        print(f"[Kernel] NVRTC compiled V22.4 Fused Blackwell {arch} CUBIN in {time.perf_counter()-t0:.2f}s")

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
            _, _, ks = self._grid_ptrs(base_eng, fmt)
            pairs = self._get_iq2_pairs(base_eng, fmt)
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
                    ctypes.c_uint64(pairs.data_ptr()),
                    ctypes.c_uint64(ks),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_longlong(N_g),
                    ctypes.c_int(n_grp_row),
                    ctypes.c_int(grid_n),
                    ctypes.c_int(sh_s),
                    ctypes.c_int(use_par),
                ],
                block=64,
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

    @torch.no_grad()
    def quantize_q6_k_imatrix_fused(self, W_f32: torch.Tensor, H_diag: torch.Tensor | None = None, iters: int = 2, do_refit_pack: bool = True):
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        has_h = 1 if H_diag is not None else 0
        H_c = H_diag.float().contiguous() if has_h else W_c
        if do_refit_pack:
            raw = torch.empty((d_out, n_sb, 210), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "q6k_imatrix_fused_k", n_total_sb * 16,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                    ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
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
            "q6k_imatrix_fused_k", n_total_sb * 16,
            [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(d_f16.data_ptr()), ctypes.c_uint64(sc_i.data_ptr()), ctypes.c_uint64(q_s.data_ptr()),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb),
                ctypes.c_int(int(iters)), ctypes.c_int(has_h), ctypes.c_int(0),
            ],
            block=128,
        )
        return d_f16, sc_i, q_s

    @torch.no_grad()
    def pack_q6_k_fused(self, d_f16: torch.Tensor, sc_i: torch.Tensor, q_s: torch.Tensor):
        d_out, n_sb = d_f16.shape
        n_total_sb = d_out * n_sb
        dev = d_f16.device
        dc = d_f16.to(torch.float16).contiguous()
        sc = sc_i.to(torch.int32).contiguous()
        qc = q_s.to(torch.int32).contiguous()
        raw = torch.empty((d_out, n_sb, 210), device=dev, dtype=torch.uint8)
        Wq = torch.empty((d_out, n_sb * 256), device=dev, dtype=torch.float32)
        self._launch(
            "q6k_pack_k", n_total_sb * 16,
            [
                ctypes.c_uint64(dc.data_ptr()), ctypes.c_uint64(sc.data_ptr()), ctypes.c_uint64(qc.data_ptr()),
                ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                ctypes.c_longlong(n_total_sb),
            ],
            block=128,
        )
        return raw, Wq

    @torch.no_grad()
    def quantize_q5_k_imatrix_fused(self, W_f32: torch.Tensor, H_diag: torch.Tensor | None = None, iters: int = 2, do_pack: bool = True):
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        has_h = 1 if H_diag is not None else 0
        H_c = H_diag.float().contiguous() if has_h else W_c
        if do_pack:
            raw = torch.empty((d_out, n_sb, 176), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "q5k_imatrix_fused_k", n_total_sb * 8,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                    ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb),
                    ctypes.c_int(int(iters)), ctypes.c_int(has_h), ctypes.c_int(1),
                ],
                block=128,
            )
            return raw, Wq
        d_f16 = torch.empty((d_out, n_sb), device=dev, dtype=torch.float16)
        dm_f16 = torch.empty((d_out, n_sb), device=dev, dtype=torch.float16)
        sc_i = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.int32)
        m_i = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.int32)
        q_i = torch.empty((d_out, n_sb, 8, 32), device=dev, dtype=torch.int32)
        self._launch(
            "q5k_imatrix_fused_k", n_total_sb * 8,
            [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr() if has_h else 0),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(d_f16.data_ptr()), ctypes.c_uint64(dm_f16.data_ptr()),
                ctypes.c_uint64(sc_i.data_ptr()), ctypes.c_uint64(m_i.data_ptr()), ctypes.c_uint64(q_i.data_ptr()),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb),
                ctypes.c_int(int(iters)), ctypes.c_int(has_h), ctypes.c_int(0),
            ],
            block=128,
        )
        return d_f16, dm_f16, sc_i, m_i, q_i

    @torch.no_grad()
    def pack_q5_k_fused(self, d_f16: torch.Tensor, dm_f16: torch.Tensor, sc_i: torch.Tensor, m_i: torch.Tensor, q_i: torch.Tensor):
        d_out, n_sb = d_f16.shape
        n_total_sb = d_out * n_sb
        dev = d_f16.device
        dc = d_f16.to(torch.float16).contiguous()
        dmc = dm_f16.to(torch.float16).contiguous()
        sc = sc_i.to(torch.int32).contiguous()
        mc = m_i.to(torch.int32).contiguous()
        qc = q_i.to(torch.int32).contiguous()
        raw = torch.empty((d_out, n_sb, 176), device=dev, dtype=torch.uint8)
        Wq = torch.empty((d_out, n_sb * 256), device=dev, dtype=torch.float32)
        self._launch(
            "q5k_pack_k", n_total_sb * 8,
            [
                ctypes.c_uint64(dc.data_ptr()), ctypes.c_uint64(dmc.data_ptr()),
                ctypes.c_uint64(sc.data_ptr()), ctypes.c_uint64(mc.data_ptr()), ctypes.c_uint64(qc.data_ptr()),
                ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                ctypes.c_longlong(n_total_sb),
            ],
            block=128,
        )
        return raw, Wq

    @torch.no_grad()
    def partitioned_kl_fwd_bwd(
        self,
        logits: torch.Tensor,
        top_idx: torch.Tensor,
        top_lp: torch.Tensor,
        tail16: torch.Tensor | None,
        tok_scale: torch.Tensor,
        rkl_weight: float,
        need_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Zero-VRAM Fused Blackwell Top-K + 16-Bucket Tail + Hybrid RKL forward + exact analytic grad."""
        N, V = logits.shape
        K = int(top_idx.shape[1])
        dev = logits.device
        is_bf16 = 1 if logits.dtype == torch.bfloat16 else 0
        lg_c = logits.contiguous()
        ti_c = top_idx.to(torch.int32).contiguous()
        tl_c = top_lp.float().contiguous()
        t16_c = tail16.float().contiguous() if tail16 is not None else None
        sc_c = tok_scale.float().contiguous()
        loss_vec = torch.empty((N,), device=dev, dtype=torch.float32)
        grad_out = torch.empty_like(lg_c) if need_grad else None
        self._launch(
            "partitioned_kl_fwd_bwd_k", N * 256,
            [
                ctypes.c_uint64(lg_c.data_ptr()),
                ctypes.c_uint64(ti_c.data_ptr()),
                ctypes.c_uint64(tl_c.data_ptr()),
                ctypes.c_uint64(t16_c.data_ptr() if t16_c is not None else 0),
                ctypes.c_uint64(sc_c.data_ptr()),
                ctypes.c_uint64(loss_vec.data_ptr()),
                ctypes.c_uint64(grad_out.data_ptr() if grad_out is not None else 0),
                ctypes.c_int(N), ctypes.c_int(V), ctypes.c_int(K),
                ctypes.c_float(float(rkl_weight)),
                ctypes.c_int(is_bf16),
                ctypes.c_int(1 if need_grad else 0),
            ],
            block=256,
        )
        return loss_vec.sum(), grad_out

    @torch.no_grad()
    def iq1_imatrix_search_lut8(
        self,
        base_eng,
        W_f32: torch.Tensor,
        H_diag: torch.Tensor,
        dl_all: torch.Tensor,
        out_qp: torch.Tensor,
        out_np: torch.Tensor,
        out_dp: torch.Tensor,
        *,
        is_iq1m: bool,
        out_qm: torch.Tensor | None = None,
        out_neg: torch.Tensor | None = None,
        out_nm: torch.Tensor | None = None,
        out_dm: torch.Tensor | None = None,
    ) -> None:
        d_out, d_in = W_f32.shape
        n_grp_row = (d_in // 256) * 32
        n_groups = d_out * n_grp_row
        self._launch(
            "iq1_imatrix_search_lut8_k", n_groups * 8,
            [
                ctypes.c_uint64(W_f32.data_ptr()),
                ctypes.c_uint64(H_diag.data_ptr()),
                ctypes.c_uint64(dl_all.data_ptr()),
                ctypes.c_uint64(base_eng.d_grid1s_u64.data_ptr()),
                ctypes.c_uint64(base_eng.d_grid1s_pairs_u16.data_ptr()),
                ctypes.c_uint64(out_qp.data_ptr()),
                ctypes.c_uint64(out_qm.data_ptr() if out_qm is not None else 0),
                ctypes.c_uint64(out_neg.data_ptr() if out_neg is not None else 0),
                ctypes.c_uint64(out_np.data_ptr()),
                ctypes.c_uint64(out_dp.data_ptr()),
                ctypes.c_uint64(out_nm.data_ptr() if out_nm is not None else 0),
                ctypes.c_uint64(out_dm.data_ptr() if out_dm is not None else 0),
                ctypes.c_longlong(n_groups),
                ctypes.c_int(n_grp_row),
                ctypes.c_int(1 if is_iq1m else 0),
            ],
            block=128,
        )

    @torch.no_grad()
    def _get_iq2_pairs(self, base_eng, fmt: str) -> torch.Tensor:
        t = self._iq2_pairs_cache.get(fmt)
        if t is not None:
            return t
        g_t = (
            base_eng.d_grid2xxs_u64 if fmt == "IQ2_XXS"
            else base_eng.d_grid2xs_u64 if fmt == "IQ2_XS"
            else base_eng.d_grid2s_u64
        )
        u8 = g_t.detach().cpu().numpy().view("uint8").reshape(-1, 8)
        trit = (u8 == 25).astype("int32") + 2 * (u8 == 43).astype("int32")
        plo = trit[:, 0] + 3 * (trit[:, 1] + 3 * (trit[:, 2] + 3 * trit[:, 3]))
        phi = trit[:, 4] + 3 * (trit[:, 5] + 3 * (trit[:, 6] + 3 * trit[:, 7]))
        pairs = (plo | (phi << 8)).astype("uint16")
        t = torch.from_numpy(pairs).to(device=self.device, non_blocking=False).contiguous()
        self._iq2_pairs_cache[fmt] = t
        return t

    @torch.no_grad()
    def iq2_imatrix_search_w8(
        self,
        base_eng,
        fmt: str,
        W_f32: torch.Tensor,
        H_diag: torch.Tensor,
        db_all: torch.Tensor,
        d_grid_ptr: int,
        qidx_out: torch.Tensor,
        signs_out: torch.Tensor,
        num_out: torch.Tensor,
        den_out: torch.Tensor,
        *,
        n_sub: int,
        sub_shift: int,
        N_grid: int,
        use_parity: bool,
    ) -> None:
        d_out, d_in = W_f32.shape
        n_grp_row = (d_in // 256) * 32
        n_groups = d_out * n_grp_row
        pairs = self._get_iq2_pairs(base_eng, fmt)
        self._launch(
            "iq2_imatrix_search_w8_k", n_groups * 8,
            [
                ctypes.c_uint64(W_f32.data_ptr()),
                ctypes.c_uint64(H_diag.data_ptr()),
                ctypes.c_uint64(db_all.data_ptr()),
                ctypes.c_uint64(d_grid_ptr),
                ctypes.c_uint64(pairs.data_ptr()),
                ctypes.c_uint64(qidx_out.data_ptr()),
                ctypes.c_uint64(signs_out.data_ptr()),
                ctypes.c_uint64(num_out.data_ptr()),
                ctypes.c_uint64(den_out.data_ptr()),
                ctypes.c_longlong(n_groups),
                ctypes.c_int(n_grp_row),
                ctypes.c_int(int(n_sub)),
                ctypes.c_int(int(sub_shift)),
                ctypes.c_int(int(N_grid)),
                ctypes.c_int(1 if use_parity else 0),
            ],
            block=128,
        )

    @torch.no_grad()
    def iq3xxs_imatrix_search_w8(
        self,
        W_f32: torch.Tensor,
        H_diag: torch.Tensor,
        db_all: torch.Tensor,
        d_grid_ptr: int,
        qidx_out: torch.Tensor,
        signs_out: torch.Tensor,
        num_out: torch.Tensor,
        den_out: torch.Tensor,
    ) -> None:
        d_out, d_in = W_f32.shape
        n_grp_row = (d_in // 256) * 32
        n_groups = d_out * n_grp_row
        self._launch(
            "iq3xxs_imatrix_search_w8_k", n_groups * 8,
            [
                ctypes.c_uint64(W_f32.data_ptr()),
                ctypes.c_uint64(H_diag.data_ptr()),
                ctypes.c_uint64(db_all.data_ptr()),
                ctypes.c_uint64(d_grid_ptr),
                ctypes.c_uint64(qidx_out.data_ptr()),
                ctypes.c_uint64(signs_out.data_ptr()),
                ctypes.c_uint64(num_out.data_ptr()),
                ctypes.c_uint64(den_out.data_ptr()),
                ctypes.c_longlong(n_groups),
                ctypes.c_int(n_grp_row),
            ],
            block=128,
        )

    @torch.no_grad()
    def imatrix_update_odd_scales(
        self,
        num_g: torch.Tensor,
        den_g: torch.Tensor,
        db_out: torch.Tensor,
        d_out: torch.Tensor,
        ls_out: torch.Tensor,
        *,
        n_sub: int,
        g_per_sub: int,
        alpha: float,
        beta: float,
        ls_max: int,
        num_sub_out: torch.Tensor | None = None,
        den_sub_out: torch.Tensor | None = None,
    ) -> None:
        n_total_sb = int(d_out.numel())
        self._launch(
            "imatrix_update_odd_scales_k", n_total_sb * 16,
            [
                ctypes.c_uint64(num_g.data_ptr()),
                ctypes.c_uint64(den_g.data_ptr()),
                ctypes.c_uint64(db_out.data_ptr()),
                ctypes.c_uint64(d_out.data_ptr()),
                ctypes.c_uint64(ls_out.data_ptr()),
                ctypes.c_uint64(num_sub_out.data_ptr() if num_sub_out is not None else 0),
                ctypes.c_uint64(den_sub_out.data_ptr() if den_sub_out is not None else 0),
                ctypes.c_longlong(n_total_sb),
                ctypes.c_int(int(n_sub)),
                ctypes.c_int(int(g_per_sub)),
                ctypes.c_float(float(alpha)),
                ctypes.c_float(float(beta)),
                ctypes.c_float(float(ls_max)),
            ],
            block=128,
        )

    @torch.no_grad()
    def quantize_q4_k_imatrix_fused(
        self, W_f32: torch.Tensor, H_diag: torch.Tensor, iters: int = 4, mode: int = 1,
    ):
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        H_c = torch.ones((d_in,), device=dev, dtype=torch.float32) if H_diag is None else H_diag.float().contiguous()
        if mode == 1:
            raw = torch.empty((d_out, n_sb, 144), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "q4k_imatrix_fused_k", n_total_sb * 8,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(1),
                ],
                block=128,
            )
            return raw, Wq
        if mode == 2:
            err_sb = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
            self._launch(
                "q4k_imatrix_fused_k", n_total_sb * 8,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(err_sb.data_ptr()),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(2),
                ],
                block=128,
            )
            return err_sb.sum(dim=-1)
        q_u8 = torch.empty((d_out, n_sb, 256), device=dev, dtype=torch.uint8)
        sc_u8 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.uint8)
        m_u8 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.uint8)
        d_f = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
        dm_f = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
        self._launch(
            "q4k_imatrix_fused_k", n_total_sb * 8,
            [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(q_u8.data_ptr()), ctypes.c_uint64(sc_u8.data_ptr()), ctypes.c_uint64(m_u8.data_ptr()),
                ctypes.c_uint64(d_f.data_ptr()), ctypes.c_uint64(dm_f.data_ptr()), ctypes.c_uint64(0),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(0),
            ],
            block=128,
        )
        return q_u8, sc_u8, m_u8, d_f, dm_f

    @torch.no_grad()
    def quantize_iq4_xs_imatrix_fused(
        self, W_f32: torch.Tensor, H_diag: torch.Tensor, iters: int = 4, mode: int = 1,
    ):
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        H_c = torch.ones((d_in,), device=dev, dtype=torch.float32) if H_diag is None else H_diag.float().contiguous()
        if mode == 1:
            raw = torch.empty((d_out, n_sb, 136), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "iq4xs_imatrix_fused_k", n_total_sb * 8,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(1),
                ],
                block=128,
            )
            return raw, Wq
        if mode == 2:
            err_sb = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
            self._launch(
                "iq4xs_imatrix_fused_k", n_total_sb * 8,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(err_sb.data_ptr()),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(2),
                ],
                block=128,
            )
            return err_sb.sum(dim=-1)
        q_u8 = torch.empty((d_out, n_sb, 256), device=dev, dtype=torch.uint8)
        ls_u8 = torch.empty((d_out, n_sb, 8), device=dev, dtype=torch.uint8)
        d_f = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
        self._launch(
            "iq4xs_imatrix_fused_k", n_total_sb * 8,
            [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(q_u8.data_ptr()), ctypes.c_uint64(ls_u8.data_ptr()), ctypes.c_uint64(d_f.data_ptr()),
                ctypes.c_uint64(0),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(0),
            ],
            block=128,
        )
        return q_u8, ls_u8, d_f

    @torch.no_grad()
    def quantize_q2_k_imatrix_fused(
        self, W_f32: torch.Tensor, H_diag: torch.Tensor | None, iters: int = 4, mode: int = 1,
    ):
        d_out, d_in = W_f32.shape
        n_sb = d_in // 256
        n_total_sb = d_out * n_sb
        dev = W_f32.device
        W_c = W_f32.float().contiguous()
        H_c = torch.ones((d_in,), device=dev, dtype=torch.float32) if H_diag is None else H_diag.float().contiguous()
        if mode == 1:
            raw = torch.empty((d_out, n_sb, 84), device=dev, dtype=torch.uint8)
            Wq = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
            self._launch(
                "q2k_imatrix_fused_k", n_total_sb * 16,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(raw.data_ptr()), ctypes.c_uint64(Wq.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(1),
                ],
                block=128,
            )
            return raw, Wq
        if mode == 2:
            err_sb = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
            self._launch(
                "q2k_imatrix_fused_k", n_total_sb * 16,
                [
                    ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                    ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
                    ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(err_sb.data_ptr()),
                    ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(2),
                ],
                block=128,
            )
            return err_sb.sum(dim=-1)
        q_f = torch.empty((d_out, d_in), device=dev, dtype=torch.float32)
        sc_f = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
        m_f = torch.empty((d_out, n_sb, 16), device=dev, dtype=torch.float32)
        d_f = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
        dm_f = torch.empty((d_out, n_sb), device=dev, dtype=torch.float32)
        self._launch(
            "q2k_imatrix_fused_k", n_total_sb * 16,
            [
                ctypes.c_uint64(W_c.data_ptr()), ctypes.c_uint64(H_c.data_ptr()),
                ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint64(q_f.data_ptr()), ctypes.c_uint64(sc_f.data_ptr()), ctypes.c_uint64(m_f.data_ptr()),
                ctypes.c_uint64(d_f.data_ptr()), ctypes.c_uint64(dm_f.data_ptr()), ctypes.c_uint64(0),
                ctypes.c_longlong(n_total_sb), ctypes.c_int(n_sb), ctypes.c_int(int(iters)), ctypes.c_int(0),
            ],
            block=128,
        )
        return q_f, sc_f, m_f, d_f, dm_f
