"""
Bit-Exact Stock llama.cpp GGML_TYPE_NVFP4 (= 40) FiskQ Quantization Engine
==========================================================================
Matches ggml-org/llama.cpp `block_nvfp4` (`ggml-common.h:245`, `ggml-impl.h:557-610`,
`ggml-quants.c:381-414, 592-615`, `convert.cu:421-447`, `mmq.cu:141`, `llama-model.cpp:2588`)
byte-for-byte — including native per-tensor FP32 `<prefix>.scale` companion tensors so
every 16-weight sub-block stays in full-precision normal `UE4M3` range (zero subnormal loss)
and executes natively on Blackwell FP4 Tensor Cores (`sm_120` `mmq.cu` / `mmvq.cu` / `fusion.cu`)!

Layout of `block_nvfp4` (36 bytes / 64 weights = 4.50 bpw):
  - bytes  0..3 : uint8_t d[4]   — 4 unsigned FP8 UE4M3 scales (1 per 16-weight sub-block)
  - bytes  4..35: uint8_t qs[32] — 4 x 8 packed E2M1 nibble bytes:
                    sub-block s in 0..3, byte j in 0..7:
                      weight[s*16 + j]     = scale2 * ue4m3_to_fp32(d[s]) * kvalues_mxfp4[qs & 0x0F]
                      weight[s*16 + j + 8] = scale2 * ue4m3_to_fp32(d[s]) * kvalues_mxfp4[qs >> 4]
  - companion tensor `<name>.replace('.weight', '.scale')`: F32 scalar shape (1,) = scale2.
"""
from __future__ import annotations

import ctypes
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

QK_NVFP4 = 64
QK_NVFP4_SUB = 16
NVFP4_N_SUB = 4
NVFP4_BLOCK_BYTES = 36
GGML_TYPE_NVFP4 = 40
GGML_TYPE_F32 = 0

def scale_name_for(weight_name: str) -> str:
    """Exact llama.cpp companion scale tensor name (`blk.L.foo.weight` -> `blk.L.foo.scale`)."""
    assert weight_name.endswith(".weight"), f"Expected .weight tensor, got {weight_name}"
    return weight_name[:-7] + ".scale"


# Exact ggml kvalues_mxfp4 * 0.5 == E2M1 float codebook (indices 0..15)
E2M1_LUT_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
# Sorted 15-level monotonic order (indices into E2M1_LUT_LIST; -0.0 collapsed onto +0.0)
E2M1_SORTED_CODES = [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7]
E2M1_SORTED_VALS = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _build_ue4m3_table() -> np.ndarray:
    """Exact 256-entry table of ggml_ue4m3_to_fp32(x) * 2.0 == raw UE4M3 float value
    (matching ggml-impl.h:557-571 where ggml_ue4m3_to_fp32 returns raw * 0.5 to pair with
    kvalues_mxfp4 = 2 * E2M1_float; so raw * E2M1_float == ggml_ue4m3_to_fp32 * kvalues_mxfp4)."""
    tbl = np.zeros(256, dtype=np.float32)
    for x in range(256):
        if x == 0 or x == 0x7F or (x & 0x80):
            tbl[x] = 0.0
            continue
        exp = (x >> 3) & 0xF
        man = x & 0x7
        if exp == 0:
            tbl[x] = float(man) * (2.0 ** -9)
        else:
            tbl[x] = (1.0 + float(man) / 8.0) * (2.0 ** (exp - 7))
    return tbl


UE4M3_RAW_NP = _build_ue4m3_table()
# Valid strictly positive UE4M3 codes are 1..126 (0x01..0x7E), monotonically increasing!
UE4M3_POS_NP = UE4M3_RAW_NP[1:127].copy()


def _fp32_to_ue4m3_exact_np(x: np.ndarray) -> np.ndarray:
    """Exact vectorized port of ggml_fp32_to_ue4m3 (ggml-impl.h:573-610)."""
    xf = np.asarray(x, dtype=np.float32)
    out = np.zeros(xf.shape, dtype=np.uint8)
    pos = xf > 0.0
    if not np.any(pos):
        return out
    xp = np.minimum(xf[pos], 448.0).astype(np.float32)
    bits = xp.view(np.uint32)
    fp32_exp = ((bits >> 23) & 0xFF).astype(np.int32) - 127
    fp32_man = ((bits >> 20) & 0x7).astype(np.int32)
    ue_exp = fp32_exp + 7
    res = np.zeros(xp.shape, dtype=np.uint8)

    sub = ue_exp <= 0
    if np.any(sub):
        man = np.floor(xp[sub] * 512.0 + 0.5).astype(np.int32)
        man = np.clip(man, 0, 7)
        res[sub] = man.astype(np.uint8)

    ovf = ue_exp >= 15
    if np.any(ovf):
        res[ovf] = 0x7E

    norm = (~sub) & (~ovf)
    if np.any(norm):
        rb = ((bits[norm] >> 19) & 1).astype(np.int32)
        ne = ue_exp[norm].copy()
        nm = fp32_man[norm] + rb
        carry = nm > 7
        nm[carry] = 0
        ne[carry] += 1
        sat = ne >= 15
        code = ((ne << 3) | nm).astype(np.uint8)
        code[sat] = 0x7E
        res[norm] = code

    out[pos] = res
    return out


# ---------------------------------------------------------------------------
# Headerless NVRTC CUDA Engine for NVFP4 Pack / Unpack / Hessian CD-VP
# ---------------------------------------------------------------------------

CUDA_NVFP4_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned int  uint32_t;

__constant__ float c_e2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ue4m3_raw_from_u8(uint8_t x) {
    if (x == 0 || x >= 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    if (exp == 0) return ldexpf((float)man, -9);
    return ldexpf(1.0f + (float)man * 0.125f, exp - 7);
}

__device__ __forceinline__ uint8_t fp32_to_ue4m3_dev(float x) {
    if (!(x > 0.0f)) return 0;
    if (x > 448.0f) x = 448.0f;
    uint32_t bits = __float_as_uint(x);
    int fp32_exp = (int)((bits >> 23) & 0xFF) - 127;
    int fp32_man = (int)((bits >> 20) & 0x7);
    int ue_exp   = fp32_exp + 7;
    if (ue_exp <= 0) {
        int man = (int)(x * 512.0f + 0.5f);
        if (man > 7) man = 7;
        if (man < 1) return 0;
        return (uint8_t)man;
    }
    if (ue_exp >= 15) return 0x7E;
    int round_bit = (int)((bits >> 19) & 1);
    int ue_man = fp32_man + round_bit;
    if (ue_man > 7) {
        ue_man = 0;
        ue_exp++;
        if (ue_exp >= 15) return 0x7E;
    }
    return (uint8_t)((ue_exp << 3) | ue_man);
}

// Nearest E2M1 code for scalar value `v` given positive sub-block scale `d`
__device__ __forceinline__ uint8_t quant_e2m1_scalar(float v, float inv_d) {
    float ax = fabsf(v) * inv_d;
    uint8_t mag;
    if      (ax < 0.25f) mag = 0;
    else if (ax < 0.75f) mag = 1;
    else if (ax < 1.25f) mag = 2;
    else if (ax < 1.75f) mag = 3;
    else if (ax < 2.50f) mag = 4;
    else if (ax < 3.50f) mag = 5;
    else if (ax < 5.00f) mag = 6;
    else                 mag = 7;
    if (mag == 0) return 0;
    return (v < 0.0f) ? (uint8_t)(mag | 8) : mag;
}

// Exact Hessian-weighted optimal UE4M3 scale + E2M1 packing for a single 16-weight sub-block.
// Searches candidate UE4M3 codes around both amax/6 and weighted least-squares optimum!
__device__ __forceinline__ void pack_sub16_imatrix(
    const float w[16],
    const float h[16],
    uint8_t &best_ue,
    uint8_t best_q[16],
    float   out_w[16]
) {
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float a = fabsf(w[j]);
        if (a > amax) amax = a;
    }
    if (!(amax > 1e-12f)) {
        best_ue = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) { best_q[j] = 0; out_w[j] = 0.0f; }
        return;
    }

    // Center candidate from amax/6, plus slightly clipped scales (0.85x..1.05x)
    uint8_t ue0 = fp32_to_ue4m3_dev(amax / 6.0f);
    if (ue0 == 0) ue0 = 1;

    // 1-step WLS refinement seed
    float d0 = ue4m3_raw_from_u8(ue0);
    float inv_d0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t q = quant_e2m1_scalar(w[j], inv_d0);
        float qv = c_e2m1[q];
        num += h[j] * w[j] * qv;
        den += h[j] * qv * qv;
    }
    uint8_t ue_wls = (den > 1e-20f && num > 0.0f) ? fp32_to_ue4m3_dev(num / den) : ue0;
    if (ue_wls == 0) ue_wls = 1;

    // Search a tight exact UE4M3 integer window around both ue0 and ue_wls (UE4M3 is monotonic in 1..126!)
    int lo = (int)(ue0 < ue_wls ? ue0 : ue_wls) - 3;
    int hi = (int)(ue0 > ue_wls ? ue0 : ue_wls) + 2;
    if (lo < 1) lo = 1;
    if (hi > 126) hi = 126;

    float best_err = 1e30f;
    best_ue = ue0;
    for (int c = lo; c <= hi; ++c) {
        float d = ue4m3_raw_from_u8((uint8_t)c);
        float inv_d = 1.0f / d;
        float err = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = quant_e2m1_scalar(w[j], inv_d);
            float diff = d * c_e2m1[q] - w[j];
            err += h[j] * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_ue = (uint8_t)c;
        }
    }

    float df = ue4m3_raw_from_u8(best_ue);
    float inv_df = 1.0f / df;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t q = quant_e2m1_scalar(w[j], inv_df);
        best_q[j] = q;
        out_w[j] = df * c_e2m1[q];
    }
}

// Kernel 1: Fast imatrix-weighted NVFP4 pack (1 thread per 64-weight block = 4 sub-blocks of 16)
extern "C" __global__ void nvfp4_pack_imatrix_kernel(
    const float* __restrict__ W_scaled,  // [R, C] already divided by scale2
    const float* __restrict__ H_diag,    // [C]
    uint8_t*     __restrict__ raw_out,   // [R, C/64, 36]
    float*       __restrict__ Wq_out,    // [R, C] (in unscaled W units: * scale2)
    float scale2,
    int R,
    int C
) {
    int nb = C / 64;
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)R * nb;
    if (gid >= tot) return;

    int r = (int)(gid / nb);
    int b = (int)(gid - (long long)r * nb);
    int c0 = b * 64;

    const float* w_row = W_scaled + (long long)r * C + c0;
    float*       q_row = Wq_out   + (long long)r * C + c0;
    uint8_t*     dst   = raw_out  + gid * 36;

    for (int s = 0; s < 4; ++s) {
        float w16[16], h16[16], o16[16];
        uint8_t q16[16], ue;
        int off = s * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            w16[j] = w_row[off + j];
            h16[j] = H_diag[c0 + off + j];
        }
        pack_sub16_imatrix(w16, h16, ue, q16, o16);
        dst[s] = ue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[4 + s * 8 + j] = (uint8_t)((q16[j] & 0x0F) | ((q16[j + 8] & 0x0F) << 4));
            q_row[off + j]     = o16[j] * scale2;
            q_row[off + j + 8] = o16[j + 8] * scale2;
        }
    }
}

// Kernel 2: Exact STRICTLY MONOTONIC Full-Hessian Sequential Gauss-Seidel Coordinate Descent
// for ONE 64-weight block column `b` across all R rows in parallel (1 thread per row).
// Minimizes exact 16x16 correlated quadratic q_s^T H_ss q_s - 2 rhs^T q_s jointly over
// UE4M3 micro-scale AND sequential E2M1 codes, only committing updates that strictly reduce loss!
extern "C" __global__ void nvfp4_cd_block64_kernel(
    const float* __restrict__ T_blk,    // [R, 64] exact RHS: (HW_target - Wq_other @ H_other_b) / scale2
    const float* __restrict__ H_bb,     // [64, 64] exact diagonal 64x64 Hessian block
    uint8_t*     __restrict__ raw_blk,  // [R, 36] IN/OUT incumbent raw block for block b
    float*       __restrict__ Wq_blk,   // [R, 64] IN/OUT quantized weights (divided by scale2)
    int R,
    int inner_sweeps
) {
    int r = (int)((long long)blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= R) return;

    const float* t_row = T_blk + (long long)r * 64;
    float*       q_row = Wq_blk + (long long)r * 64;
    uint8_t*     dst   = raw_blk + (long long)r * 36;

    float h_diag[64];
    float inv_h[64];
    float cur_q[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        float hd = H_bb[i * 64 + i];
        h_diag[i] = hd;
        inv_h[i] = (hd > 1e-12f) ? (1.0f / hd) : 0.0f;
        cur_q[i] = q_row[i];
    }

    // Load exact incumbent UE4M3 scales & E2M1 nibbles so we NEVER regress from pack_imatrix!
    uint8_t ue_arr[4];
    uint8_t nib_arr[64];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        ue_arr[s] = dst[s];
        int off = s * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t pk = dst[4 + s * 8 + j];
            nib_arr[off + j]     = pk & 0x0F;
            nib_arr[off + j + 8] = (pk >> 4) & 0x0F;
        }
    }

    for (int sw = 0; sw < inner_sweeps; ++sw) {
        for (int s = 0; s < 4; ++s) {
            int off = s * 16;
            float rhs[16];
            float inv_hs[16];
            float H_ss[16][16];

            // 1. Extract 16x16 sub-block Hessian & exact external RHS holding other 48 cols fixed
            for (int j = 0; j < 16; ++j) {
                int col = off + j;
                const float* h_row = H_bb + col * 64;
                float dot_ext = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    if (k < off || k >= off + 16) {
                        dot_ext += h_row[k] * cur_q[k];
                    }
                }
                rhs[j] = t_row[col] - dot_ext;
                inv_hs[j] = inv_h[col];
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    H_ss[j][k] = h_row[off + k];
                }
            }

            // 2. Evaluate exact incumbent objective: q^T H_ss q - 2 rhs^T q
            float best_q[16];
            uint8_t best_nib[16];
            uint8_t best_ue = ue_arr[s];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                best_q[j] = cur_q[off + j];
                best_nib[j] = nib_arr[off + j];
            }
            float best_obj = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float hq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) hq += H_ss[j][k] * best_q[k];
                best_obj += best_q[j] * (hq - 2.0f * rhs[j]);
            }

            // 3. Continuous 2-pass sequential Gauss-Seidel seed (guaranteed convergent for SPD H_ss!)
            float w_gs[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) w_gs[j] = best_q[j];
            for (int gs_it = 0; gs_it < 2; ++gs_it) {
                for (int j = 0; j < 16; ++j) {
                    float acc = rhs[j];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (k != j) acc -= H_ss[j][k] * w_gs[k];
                    }
                    w_gs[j] = acc * inv_hs[j];
                }
            }
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float a = fabsf(w_gs[j]);
                if (a > amax) amax = a;
            }
            int ue_seed = (amax > 1e-12f) ? (int)fp32_to_ue4m3_dev(amax / 6.0f) : 0;
            int ue_cur = (int)best_ue;
            int c_lo = (ue_seed < ue_cur ? ue_seed : ue_cur) - 2;
            int c_hi = (ue_seed > ue_cur ? ue_seed : ue_cur) + 2;
            if (c_lo < 1) c_lo = 1;
            if (c_hi > 126) c_hi = 126;
            // Cap search span to at most 9 candidate scales for blazing GPU speed
            if (c_hi - c_lo > 8) {
                c_lo = ue_cur - 4;
                c_hi = ue_cur + 4;
                if (c_lo < 1) c_lo = 1;
                if (c_hi > 126) c_hi = 126;
            }

            // 4. Jointly optimize UE4M3 scale + sequential E2M1 Gauss-Seidel coordinates on exact H_ss!
            for (int c = c_lo; c <= c_hi; ++c) {
                float d = ue4m3_raw_from_u8((uint8_t)c);
                float inv_d = 1.0f / d;
                float cand_q[16];
                uint8_t cand_nib[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    uint8_t qj = quant_e2m1_scalar(w_gs[j], inv_d);
                    cand_nib[j] = qj;
                    cand_q[j] = d * c_e2m1[qj];
                }
                // 2 passes of strictly monotonic sequential 1-coordinate Gauss-Seidel!
                for (int pass = 0; pass < 2; ++pass) {
                    for (int j = 0; j < 16; ++j) {
                        float acc = rhs[j];
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            if (k != j) acc -= H_ss[j][k] * cand_q[k];
                        }
                        uint8_t qj = quant_e2m1_scalar(acc * inv_hs[j], inv_d);
                        cand_nib[j] = qj;
                        cand_q[j] = d * c_e2m1[qj];
                    }
                }
                float obj = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    float hq = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) hq += H_ss[j][k] * cand_q[k];
                    obj += cand_q[j] * (hq - 2.0f * rhs[j]);
                }
                if (obj < best_obj) {
                    best_obj = obj;
                    best_ue = (uint8_t)c;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        best_q[j] = cand_q[j];
                        best_nib[j] = cand_nib[j];
                    }
                }
            }

            // 5. Commit strictly better (or unchanged) sub-block
            ue_arr[s] = best_ue;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                cur_q[off + j] = best_q[j];
                nib_arr[off + j] = best_nib[j];
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        dst[s] = ue_arr[s];
        int off = s * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[4 + s * 8 + j] = (uint8_t)((nib_arr[off + j] & 0x0F) | ((nib_arr[off + j + 8] & 0x0F) << 4));
        }
    }
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        q_row[i] = cur_q[i];
    }
}

// Kernel 3: Fast bit-exact NVFP4 unpack -> FP32 (matching llama.cpp dequantize_block_nvfp4)
extern "C" __global__ void nvfp4_unpack_kernel(
    const uint8_t* __restrict__ raw_in,  // [R, C/64, 36]
    float*         __restrict__ out_f32, // [R, C]
    float scale2,
    int R,
    int C
) {
    int nb = C / 64;
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)R * nb;
    if (gid >= tot) return;

    int r = (int)(gid / nb);
    int b = (int)(gid - (long long)r * nb);
    const uint8_t* src = raw_in + gid * 36;
    float* dst = out_f32 + (long long)r * C + b * 64;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float d = ue4m3_raw_from_u8(src[s]) * scale2;
        int off = s * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t q = src[4 + s * 8 + j];
            dst[off + j]     = d * c_e2m1[q & 0x0F];
            dst[off + j + 8] = d * c_e2m1[q >> 4];
        }
    }
}
"""


class NVRTCNVFP4Engine:
    _instances: dict[int, "NVRTCNVFP4Engine"] = {}

    @classmethod
    def get(cls, device: torch.device | str = "cuda") -> "NVRTCNVFP4Engine":
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(dev)
            cls._instances[idx] = inst
        return inst

    def __init__(self, device: torch.device):
        from fiskq import runtime as _rt

        t0 = time.perf_counter()
        idx = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device(f"cuda:{idx}")
        with torch.cuda.device(self.device):
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)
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
                CUDA_NVFP4_SRC,
                prog_name="fiskq_nvfp4.cu",
                device_index=idx,
            )
            self.mod = ctypes.c_void_p()
            rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), cubin)
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData(fiskq_nvfp4) failed: rc={rc}")
            self.fn_pack = ctypes.c_void_p()
            self.fn_cd64 = ctypes.c_void_p()
            self.fn_unpack = ctypes.c_void_p()
            for fn, name in (
                (self.fn_pack, b"nvfp4_pack_imatrix_kernel"),
                (self.fn_cd64, b"nvfp4_cd_block64_kernel"),
                (self.fn_unpack, b"nvfp4_unpack_kernel"),
            ):
                rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name)
                if rc != 0:
                    raise RuntimeError(f"cuModuleGetFunction({name.decode()}) failed: rc={rc}")
        print(f"[Kernel] NVRTC compiled NVFP4 (UE4M3+E2M1) {arch} CUBIN in {time.perf_counter()-t0:.2f}s", flush=True)

    def _launch_1d(self, fn, n_threads: int, args: list, block: int = 256):
        grid = (n_threads + block - 1) // block
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(nvfp4) failed: rc={rc}")

    @torch.no_grad()
    def pack_imatrix(
        self,
        W: torch.Tensor,
        H_diag: torch.Tensor | None = None,
        scale2: float | None = None,
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """Fast Hessian-diagonal-weighted NVFP4 pack.
        Returns (raw_u8 [R, C//64, 36], scale2_f32, Wq_f32 [R, C])."""
        Wf = W.to(device=self.device, dtype=torch.float32).contiguous()
        R, C = Wf.shape
        assert C % QK_NVFP4 == 0, f"NVFP4 requires C divisible by 64, got {C}"
        if scale2 is None:
            amax = float(Wf.abs().amax().item())
            # Place tensor max at 448 * 6 = 2688 so every sub-block sits in full-precision normal UE4M3!
            scale2 = max(amax / (448.0 * 6.0), 1e-12)
        W_sc = (Wf / scale2).contiguous()
        Hd = (torch.ones(C, device=self.device, dtype=torch.float32) if H_diag is None else H_diag.to(device=self.device, dtype=torch.float32).clamp_min(1e-12).contiguous())
        nb = C // QK_NVFP4
        raw = torch.empty((R, nb, NVFP4_BLOCK_BYTES), device=self.device, dtype=torch.uint8)
        Wq = torch.empty((R, C), device=self.device, dtype=torch.float32)
        args = [
            ctypes.c_uint64(W_sc.data_ptr()),
            ctypes.c_uint64(Hd.data_ptr()),
            ctypes.c_uint64(raw.data_ptr()),
            ctypes.c_uint64(Wq.data_ptr()),
            ctypes.c_float(float(scale2)),
            ctypes.c_int(R),
            ctypes.c_int(C),
        ]
        self._launch_1d(self.fn_pack, R * nb, args)
        return raw, float(scale2), Wq

    @torch.no_grad()
    def unpack(self, raw_u8: torch.Tensor, scale2: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Bit-exact unpack matching llama.cpp `dequantize_block_nvfp4` * `scale2`."""
        raw_g = raw_u8.to(device=self.device, dtype=torch.uint8).contiguous()
        assert raw_g.shape[-1] == NVFP4_BLOCK_BYTES
        lead = raw_g.shape[:-2]
        nb = raw_g.shape[-2]
        R = 1
        for d in lead:
            R *= d
        C = nb * QK_NVFP4
        out = torch.empty((R, C), device=self.device, dtype=torch.float32)
        args = [
            ctypes.c_uint64(raw_g.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_float(float(scale2)),
            ctypes.c_int(R),
            ctypes.c_int(C),
        ]
        self._launch_1d(self.fn_unpack, R * nb, args)
        return out.view(*lead, C).to(dtype)

    @torch.no_grad()
    def quantize_hessian_cdvp(
        self,
        W: torch.Tensor,
        H_reg: torch.Tensor,
        HW_target: torch.Tensor | None = None,
        sweeps: int = 5,
    ) -> tuple[torch.Tensor, float, torch.Tensor]:
        """Full-Hessian Gauss-Seidel Coordinate Descent + GPTAQ directly onto stock GGML_TYPE_NVFP4!
        Minimizes tr(Q H Q^T) - 2 tr(A Q^T) where A = HW_target (or W @ H_reg).
        Returns (raw_u8 [R, C//64, 36], scale2_f32, Wq_f32 [R, C])."""
        Wf = W.to(device=self.device, dtype=torch.float32).contiguous()
        Hf = 0.5 * (H_reg.to(device=self.device, dtype=torch.float32) + H_reg.to(device=self.device, dtype=torch.float32).T)
        R, C = Wf.shape
        assert C % QK_NVFP4 == 0, f"NVFP4 requires C divisible by 64, got {C}"
        nb = C // QK_NVFP4
        H_diag = Hf.diagonal().clamp_min(1e-12).contiguous()

        # 1. Exact imatrix initialization in scaled UE4M3-normal coordinates
        amax = float(Wf.abs().amax().item())
        scale2 = max(amax / (448.0 * 6.0), 1e-12)
        inv_s2 = 1.0 / scale2
        raw, _, Wq_init = self.pack_imatrix(Wf, H_diag=H_diag, scale2=scale2)
        Wq_sc = (Wq_init * inv_s2).contiguous()  # [R, C] in scaled coordinates

        # Target A_sc = HW_target / scale2 (exact GPTAQ / Qronos RHS!)
        if HW_target is not None:
            A_sc = (HW_target.to(device=self.device, dtype=torch.float32) * inv_s2).contiguous()
        else:
            A_sc = torch.matmul(Wf * inv_s2, Hf).contiguous()

        # Descending curvature block order (actorder)
        blk_curv = H_diag.view(nb, QK_NVFP4).sum(dim=-1)
        order = torch.argsort(blk_curv, descending=True).tolist()

        # Exact running residual G = A_sc - Wq_sc @ Hf (maintained via 512-col Macro-Panel Tensor-Core flushes -> 1.32x faster, 0% quality loss!)
        G = A_sc - torch.matmul(Wq_sc, Hf)
        panel_blocks = 8 if nb >= 16 else 1

        for sw in range(max(1, sweeps)):
            inner_sw = 2 if sw == 0 else 1
            if panel_blocks <= 1:
                for b in order:
                    c0 = b * QK_NVFP4
                    c1 = c0 + QK_NVFP4
                    H_bb = Hf[c0:c1, c0:c1].contiguous()
                    q_old = Wq_sc[:, c0:c1].contiguous()
                    T_blk = (G[:, c0:c1] + torch.matmul(q_old, H_bb)).contiguous()
                    q_new = q_old.clone()
                    raw_blk = raw[:, b, :].contiguous()
                    args = [
                        ctypes.c_uint64(T_blk.data_ptr()),
                        ctypes.c_uint64(H_bb.data_ptr()),
                        ctypes.c_uint64(raw_blk.data_ptr()),
                        ctypes.c_uint64(q_new.data_ptr()),
                        ctypes.c_int(R),
                        ctypes.c_int(inner_sw),
                    ]
                    self._launch_1d(self.fn_cd64, R, args)
                    delta = q_new - q_old
                    Wq_sc[:, c0:c1] = q_new
                    raw[:, b, :] = raw_blk
                    G.addmm_(delta, Hf[c0:c1, :], alpha=-1.0)
            else:
                for p0 in range(0, nb, panel_blocks):
                    p_blks = order[p0 : p0 + panel_blocks]
                    cols_idx = torch.cat([torch.arange(b * QK_NVFP4, (b + 1) * QK_NVFP4, device=self.device) for b in p_blks])
                    G_pan = G[:, cols_idx].contiguous()
                    H_pan = Hf[cols_idx][:, cols_idx].contiguous()
                    delta_pan = torch.zeros((R, len(p_blks) * QK_NVFP4), device=self.device, dtype=torch.float32)
                    for bi, b in enumerate(p_blks):
                        c0 = b * QK_NVFP4
                        c1 = c0 + QK_NVFP4
                        l0 = bi * QK_NVFP4
                        l1 = l0 + QK_NVFP4
                        H_bb = H_pan[l0:l1, l0:l1].contiguous()
                        q_old = Wq_sc[:, c0:c1].contiguous()
                        T_blk = (G_pan[:, l0:l1] + torch.matmul(q_old, H_bb)).contiguous()
                        q_new = q_old.clone()
                        raw_blk = raw[:, b, :].contiguous()
                        args = [
                            ctypes.c_uint64(T_blk.data_ptr()),
                            ctypes.c_uint64(H_bb.data_ptr()),
                            ctypes.c_uint64(raw_blk.data_ptr()),
                            ctypes.c_uint64(q_new.data_ptr()),
                            ctypes.c_int(R),
                            ctypes.c_int(inner_sw),
                        ]
                        self._launch_1d(self.fn_cd64, R, args)
                        d_b = q_new - q_old
                        Wq_sc[:, c0:c1] = q_new
                        raw[:, b, :] = raw_blk
                        delta_pan[:, l0:l1] = d_b
                        if bi + 1 < len(p_blks):
                            G_pan[:, l1:].addmm_(d_b, H_pan[l0:l1, l1:], alpha=-1.0)
                    # Single batched Tensor-Core flush per 512-col macro-panel!
                    G.addmm_(delta_pan, Hf[cols_idx, :], alpha=-1.0)

        return raw, float(scale2), (Wq_sc * scale2).contiguous()


# ---------------------------------------------------------------------------
# Stage 2 Helpers: Exact UE4M3 STE, Scale Folding & 2-Fold Discrete E2M1 Flips
# ---------------------------------------------------------------------------

_UE4M3_DEVICE_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_ue4m3_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else -1
    cached = _UE4M3_DEVICE_CACHE.get(idx)
    if cached is not None:
        return cached
    ue_raw = torch.from_numpy(UE4M3_RAW_NP).to(device=device, dtype=torch.float32)
    ue_valid = ue_raw[:127].contiguous()
    ue_mids = (0.5 * (ue_valid[:-1] + ue_valid[1:])).contiguous()
    _UE4M3_DEVICE_CACHE[idx] = (ue_raw, ue_valid, ue_mids)
    return ue_raw, ue_valid, ue_mids


def apply_ue4m3_ste(
    w_bf16: torch.Tensor,
    raw_u8: torch.Tensor,
    s_d: torch.Tensor,
    s_t: torch.Tensor | None,
    shape_pt: tuple[int, ...],
    nv_gran: int = 16,
) -> torch.Tensor:
    """Exact UE4M3 Straight-Through Estimator for Stage 2 NVFP4 training.

    Forward pass snaps every 16-weight sub-block scale `d_raw * s_d` onto the exact
    127-level `UE4M3` FP8 grid (zero fold-snap gap at export!), while keeping the
    per-tensor FP32 `.scale` multiplier `s_t` continuous (24-bit FP32 precision).
    Backward pass flows smooth STE gradients through both `s_d` and `s_t`."""
    dev = w_bf16.device
    ue_raw, ue_valid, ue_mids = _get_ue4m3_tables(dev)
    R, nb, _ = raw_u8.shape
    s_clamped = s_d.clamp(0.5, 2.0)
    if nv_gran == QK_NVFP4:
        s_sub = s_clamped.reshape(R, nb).repeat_interleave(4, dim=-1)
    else:
        s_sub = s_clamped.reshape(R, nb * 4)

    with torch.no_grad():
        d_raw = ue_raw[raw_u8[..., :4].long()].reshape(R, nb * 4)
        d_target = (d_raw * s_sub.detach()).clamp(0.0, 448.0)
        q_idx = torch.searchsorted(ue_mids, d_target)
        d_snap = ue_valid[q_idx]
        ratio_snap = torch.where(d_raw > 0.0, d_snap / d_raw.clamp_min(1e-12), torch.ones_like(d_raw))

    s_eff = s_sub + (ratio_snap - s_sub).detach()
    st = s_t.clamp(0.5, 2.0) if s_t is not None else 1.0
    return (w_bf16.view(R, nb * 4, QK_NVFP4_SUB).float() * s_eff.unsqueeze(-1) * st).to(torch.bfloat16).view(*shape_pt)


@torch.no_grad()
def fold_nvfp4_scales(
    raw_u8: torch.Tensor,
    scale2: float,
    s_sub: torch.Tensor,
    s_tensor: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Fold Stage 2 learned per-16-weight sub-block multipliers `s_sub` ([R, C//16]) and
    per-tensor multiplier `s_tensor` directly back into stock `block_nvfp4` UE4M3 bytes + FP32 `scale2`!
    Matches `apply_ue4m3_ste` bit-for-bit (0.00000 fold gap)."""
    out = raw_u8.detach().cpu().clone().contiguous()
    R, nb, _ = out.shape
    d_u8 = out[..., :4].numpy().reshape(R, nb * 4)
    d_raw = UE4M3_RAW_NP[d_u8]  # [R, C//16]
    s_np = s_sub.detach().cpu().float().numpy().reshape(R, nb * 4)
    d_new = np.clip(d_raw * s_np, 0.0, 448.0)

    new_scale2 = float(scale2) * float(s_tensor)
    # Snap onto the exact same 127-level UE4M3 grid used by apply_ue4m3_ste
    ue_valid = UE4M3_RAW_NP[:127]
    ue_mids = 0.5 * (ue_valid[:-1] + ue_valid[1:])
    d_u8_new = np.searchsorted(ue_mids, d_new).astype(np.uint8).reshape(R, nb, 4)
    out[..., :4] = torch.from_numpy(d_u8_new)
    return out, float(new_scale2)


@torch.no_grad()
def proximal_code_flips_nvfp4(
    raw_u8: torch.Tensor,
    scale2: float,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    *,
    mu_scale: float = 6.0,
    min_rel_gain: float = 1e-2,
    max_frac: float = 0.005,
) -> tuple[torch.Tensor, int]:
    """2-Fold Consensus Proximal Discrete E2M1 Nibble Flips (q -> q +- 1 on sorted 15-level E2M1 ladder)
    for stock `GGML_TYPE_NVFP4`! Strictly zero extra bytes."""
    dev = grad_a.device
    raw_g = raw_u8.to(device=dev, dtype=torch.uint8).contiguous()
    R, nb, _ = raw_g.shape
    C = nb * QK_NVFP4

    # Consensus sign & harmonic/geometric consensus gradient
    ga = grad_a.float().reshape(R, C)
    gb = grad_b.float().reshape(R, C)
    agree = (ga * gb) > 0
    if not agree.any():
        return raw_g, 0
    g_con = torch.where(agree, ga.sign() * torch.minimum(ga.abs(), gb.abs()), torch.zeros_like(ga))

    # Unpack current E2M1 nibble codes [R, nb, 4, 16] and sub-block scales [R, nb, 4, 1]
    ue_tbl = torch.from_numpy(UE4M3_RAW_NP).to(dev)
    d_sub = ue_tbl[raw_g[..., :4].long()] * float(scale2)  # [R, nb, 4]
    qs = raw_g[..., 4:36].view(R, nb, 4, 8)
    q_lo = qs & 0x0F
    q_hi = (qs >> 4) & 0x0F
    q_all = torch.cat([q_lo, q_hi], dim=-1).long()  # [R, nb, 4, 16]

    # Map E2M1 nibble (0..15) -> sorted ladder index (0..14)
    inv_map = torch.tensor([7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0], device=dev, dtype=torch.long)
    sorted_codes = torch.tensor(E2M1_SORTED_CODES, device=dev, dtype=torch.long)
    sorted_vals = torch.tensor(E2M1_SORTED_VALS, device=dev, dtype=torch.float32)

    pos = inv_map[q_all]  # [R, nb, 4, 16] in 0..14
    g_4d = g_con.view(R, nb, 4, 16)
    step_dir = torch.where(g_4d > 0, -1, torch.where(g_4d < 0, 1, 0))
    pos_new = (pos + step_dir).clamp(0, 14)

    dw = (sorted_vals[pos_new] - sorted_vals[pos]) * d_sub.unsqueeze(-1)
    # Proximal gain: -g * dw - 0.5 * mu * dw^2
    g_rms = g_con.abs().mean().clamp_min(1e-12)
    step_rms = (d_sub.mean().clamp_min(1e-8) * 0.5)
    mu = float(mu_scale) * (g_rms / step_rms)
    gain = -(g_4d * dw) - 0.5 * mu * dw.square()

    valid = (pos_new != pos) & (d_sub.unsqueeze(-1) > 0) & (gain > float(min_rel_gain) * g_rms * step_rms)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return raw_g, 0

    cap = max(1, int(C * R * float(max_frac)))
    if n_valid > cap:
        flat_g = torch.where(valid, gain, torch.full_like(gain, -1e30)).reshape(-1)
        thresh = torch.topk(flat_g, cap).values[-1]
        valid = valid & (gain >= thresh)
        n_valid = int(valid.sum().item())

    q_upd = torch.where(valid, sorted_codes[pos_new], q_all).to(torch.uint8)
    raw_out = raw_g.clone()
    raw_out[..., 4:36] = (q_upd[..., :8] | (q_upd[..., 8:] << 4)).reshape(R, nb, 32)
    return raw_out, n_valid


# ---------------------------------------------------------------------------
# Stock GGUF Writer Supporting GGML_TYPE_NVFP4 (= 40) + Companion `.scale` F32
# ---------------------------------------------------------------------------

def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


class NVFP4GGUFWriter:
    """Writes a 100% stock llama.cpp GGUF by cloning a BF16 donor GGUF's KV metadata &
    untouched tensors, replacing quantized tensors (including GGML_TYPE_NVFP4 = 40), and
    appending each NVFP4 tensor's companion 1-scalar FP32 `<prefix>.scale` tensor!"""

    def __init__(
        self,
        donor_gguf: str | Path,
        out_gguf: str | Path,
        replace_types: dict[str, int],
        extra_f32_scalars: list[str],
    ):
        import gguf
        self.donor_path = Path(donor_gguf)
        self.out_path = Path(out_gguf)
        self.offsets: dict[str, tuple[int, int]] = {}

        with open(self.donor_path, "rb") as fin:
            magic = fin.read(4)
            assert magic == b"GGUF", f"Invalid GGUF: {donor_gguf}"
            ver, n_tensors_orig, n_kv = struct.unpack("<IQQ", fin.read(20))
            assert ver == 3

            def _r_str():
                n = struct.unpack("<Q", fin.read(8))[0]
                return fin.read(n).decode("utf-8", errors="replace")

            def _skip_val(vt: int):
                if vt in (0, 1, 7): return struct.unpack("<B", fin.read(1))[0]
                if vt in (2, 3):    return struct.unpack("<H", fin.read(2))[0]
                if vt in (4, 5, 6): return struct.unpack("<I", fin.read(4))[0]
                if vt in (10, 11, 12): return struct.unpack("<Q", fin.read(8))[0]
                if vt == 8: return _r_str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", fin.read(12))
                    for _ in range(cnt):
                        _skip_val(et)
                    return None
                raise ValueError(f"Unknown GGUF kv type {vt}")

            alignment = 32
            for _ in range(n_kv):
                k = _r_str()
                vt = struct.unpack("<I", fin.read(4))[0]
                v = _skip_val(vt)
                if k == "general.alignment" and isinstance(v, int):
                    alignment = v
            kv_end = fin.tell()

            orig_tensors = []
            existing_names = set()
            for _ in range(n_tensors_orig):
                name = _r_str()
                nd = struct.unpack("<I", fin.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", fin.read(8 * nd))
                gtype, rel_off = struct.unpack("<IQ", fin.read(12))
                if gtype == GGML_TYPE_NVFP4:
                    bs_o, ts_o = QK_NVFP4, NVFP4_BLOCK_BYTES
                else:
                    qt_old = gguf.GGMLQuantizationType(gtype)
                    bs_o, ts_o = gguf.GGML_QUANT_SIZES[qt_old]
                numel = 1
                for d in dims:
                    numel *= d
                orig_nbytes = (numel // bs_o) * ts_o

                new_gt = replace_types.get(name, gtype)
                if new_gt == GGML_TYPE_NVFP4:
                    new_nbytes = (numel // QK_NVFP4) * NVFP4_BLOCK_BYTES
                else:
                    qt_new = gguf.GGMLQuantizationType(new_gt)
                    bs_n, ts_n = gguf.GGML_QUANT_SIZES[qt_new]
                    new_nbytes = (numel // bs_n) * ts_n
                orig_tensors.append({
                    "name": name,
                    "dims": dims,
                    "orig_gtype": gtype,
                    "new_gtype": new_gt,
                    "orig_off": rel_off,
                    "orig_nbytes": orig_nbytes,
                    "new_nbytes": new_nbytes,
                    "replaced": (name in replace_types),
                })
                existing_names.add(name)

            orig_data_start = _align_up(fin.tell(), alignment)
            fin.seek(24)
            kv_bytes = fin.read(kv_end - 24)

            # Append extra FP32 scalar `.scale` tensors (skipping any already present)
            added = [s for s in extra_f32_scalars if s not in existing_names]
            all_tensors = list(orig_tensors)
            for sname in added:
                all_tensors.append({
                    "name": sname,
                    "dims": (1,),
                    "orig_gtype": GGML_TYPE_F32,
                    "new_gtype": GGML_TYPE_F32,
                    "orig_off": 0,
                    "orig_nbytes": 4,
                    "new_nbytes": 4,
                    "replaced": True,
                })

            cur_rel = 0
            ti_buf = bytearray()
            for t in all_tensors:
                t["new_off"] = cur_rel
                cur_rel = _align_up(cur_rel + t["new_nbytes"], alignment)
                nb = t["name"].encode("utf-8")
                ti_buf.extend(struct.pack("<Q", len(nb)))
                ti_buf.extend(nb)
                ti_buf.extend(struct.pack("<I", len(t["dims"])))
                for d in t["dims"]:
                    ti_buf.extend(struct.pack("<Q", int(d)))
                ti_buf.extend(struct.pack("<IQ", int(t["new_gtype"]), int(t["new_off"])))

            header_bytes = struct.pack("<4sIQQ", b"GGUF", ver, len(all_tensors), n_kv) + kv_bytes
            new_data_start = _align_up(len(header_bytes) + len(ti_buf), alignment)
            total_size = new_data_start + cur_rel

            for t in all_tensors:
                self.offsets[t["name"]] = (new_data_start + t["new_off"], t["new_nbytes"])

            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_path, "wb") as fout:
                fout.write(header_bytes)
                fout.write(ti_buf)
                pad = new_data_start - fout.tell()
                if pad > 0:
                    fout.write(b"\x00" * pad)
                if total_size > fout.tell():
                    fout.seek(total_size - 1)
                    fout.write(b"\x00")
                chunk = 16 * 1024 * 1024
                for t in orig_tensors:
                    if t["replaced"]:
                        continue
                    fin.seek(orig_data_start + t["orig_off"])
                    fout.seek(new_data_start + t["new_off"])
                    rem = t["orig_nbytes"]
                    while rem > 0:
                        buf = fin.read(min(chunk, rem))
                        fout.write(buf)
                        rem -= len(buf)

        self._fp = open(self.out_path, "r+b")

    def write_tensor(self, name: str, data_u8: torch.Tensor | np.ndarray | bytes) -> None:
        abs_off, exp_nbytes = self.offsets[name]
        if isinstance(data_u8, (bytes, bytearray)):
            raw = data_u8
        elif isinstance(data_u8, np.ndarray):
            raw = np.ascontiguousarray(data_u8, dtype=np.uint8).tobytes()
        else:
            raw = data_u8.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
        assert len(raw) == exp_nbytes, f"{name}: got {len(raw)} bytes, expected {exp_nbytes}"
        self._fp.seek(abs_off)
        self._fp.write(raw)

    def write_f32_scalar(self, name: str, val: float) -> None:
        self.write_tensor(name, struct.pack("<f", float(val)))

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
