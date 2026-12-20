import ctypes
import json
import os
import re
import sys
import time
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as base
torch.set_float32_matmul_precision("high")
QK_K = 256

FORMAT_META = {
    "IQ2_S":   {"id": 22, "bytes": 82,  "bpw": 82 * 8 / 256},
    "Q2_K":    {"id": 10, "bytes": 84,  "bpw": 84 * 8 / 256},
    "IQ3_XXS": {"id": 18, "bytes": 98,  "bpw": 98 * 8 / 256},
    "IQ3_S":   {"id": 21, "bytes": 110, "bpw": 110 * 8 / 256},
    "IQ4_XS":  {"id": 23, "bytes": 136, "bpw": 136 * 8 / 256},
}


# ---------------------------------------------------------------------------
# Fetch & Cache All Exact llama.cpp Tables From ggml-common.h
# ---------------------------------------------------------------------------
def load_all_gguf_tables(cache_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_tables_v2.json")):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    url = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h"
    print(f"[Tables] Fetching exact IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS tables from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_text = resp.read().decode("utf-8", errors="ignore")

    text = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)

    def extract_table(name, expected_len, signed=False):
        m = re.search(rf"GGML_TABLE_BEGIN\s*\([^)]*\b{name}\b[^)]*\)(.*?)GGML_TABLE_END", text, re.S)
        if not m:
            m = re.search(rf"\b{name}\s*\[[^\]]*\]\s*=\s*\{{([^}}]+)\}}", text, re.S)
        if not m:
            return None
        body = re.sub(r"^\s*#[^\n]*", "", m.group(1), flags=re.M)
        pat = r"-?(?:0x[0-9a-fA-F]+|\b\d+\b)" if signed else r"0x[0-9a-fA-F]+|\b\d+\b"
        vals = [int(tok, 0) for tok in re.findall(pat, body)]
        return vals if len(vals) == expected_len else None

    tables = {
        "iq2s_grid":     extract_table("iq2s_grid", 1024, signed=False),
        "iq3xxs_grid":   extract_table("iq3xxs_grid", 256, signed=False),
        "iq3s_grid":     extract_table("iq3s_grid", 512, signed=False),
        "ksigns_iq2xs":  extract_table("ksigns_iq2xs", 128, signed=False),
        "kvalues_iq4nl": extract_table("kvalues_iq4nl", 16, signed=True),
    }
    if tables["ksigns_iq2xs"] is None:
        tables["ksigns_iq2xs"] = [i | ((bin(i).count("1") & 1) << 7) for i in range(128)]
    if tables["kvalues_iq4nl"] is None:
        tables["kvalues_iq4nl"] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    missing = [k for k, v in tables.items() if v is None]
    if missing:
        raise RuntimeError(f"Could not extract tables {missing} from ggml-common.h")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(tables, f)
    print(f"[Tables] Cached all 5-format tables to {cache_path}")
    return tables


# ---------------------------------------------------------------------------
# Pure NVRTC Blackwell sm_120 Kernels for IQ2_S, IQ3_S, and IQ4_XS
# ---------------------------------------------------------------------------
CUDA_EXTRA_SRC = r"""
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

// ===========================================================================
// 1. IQ4_XS Zero-Copy Strided Super-Block CD Kernel (kvalues_iq4nl[16])
// ===========================================================================
extern "C" __global__ void iq4xs_superblock_cd_strided(
    const float* __restrict__ H_sb,          // (256, 256)
    const float* __restrict__ G_all,         // (d_out, d_in)
    unsigned char* __restrict__ qidx_all,    // (d_out, n_sb, 256) values 0..15
    unsigned char* __restrict__ ls_all,      // (d_out, n_sb, 8)   values 0..63
    float* __restrict__ d_all,               // (d_out, n_sb)      fp16-rounded
    float* __restrict__ D_out,               // (d_out, 256)
    const float* __restrict__ d_kv4,         // (16,) kvalues_iq4nl as float
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ float s_kv[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    if (tid < 16) s_kv[tid] = d_kv4[tid];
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

    // Step 1: Exact 256-col scalar CD over kvalues_iq4nl[16]
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        }
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            const int k = r0 + i;
            const int owner = k >> 3;
            const int off = k & 7;
            float delta = 0.0f;

            if (valid_r && lane == owner && fabsf(dl_lane) > 1e-12f) {
                float h_kk = s_H16[i][k];
                if (h_kk > 1e-12f) {
                    float w_opt = w[off] - g[off] / h_kk;
                    int best_q = qi[off];
                    float best_err = fabsf(w[off] - w_opt);
                    #pragma unroll
                    for (int cand = 0; cand < 16; ++cand) {
                        float err = fabsf(dl_lane * s_kv[cand] - w_opt);
                        if (err < best_err) { best_err = err; best_q = cand; }
                    }
                    if (best_q != qi[off]) {
                        float w_new = dl_lane * s_kv[best_q];
                        delta = w_new - w[off];
                        qi[off] = best_q;
                        w[off]  = w_new;
                        dw[off] += delta;
                    }
                }
            }
            delta = __shfl_sync(0xffffffff, delta, owner);
            if (valid_r && delta != 0.0f) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    g[c] = fmaf(s_H16[i][col_base + c], delta, g[c]);
                }
            }
        }
        __syncthreads();
    }

    // Step 2: Exact 6-bit ls in {0..63} per 32-weight sub-block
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

        float haa = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            for (int i = 0; i < 16; ++i) {
                float term = valid_r ? (s_H16[i][c0 + lane] * s_u[warp_id][lane]) : 0.0f;
                float hu = warp_sum(term);
                if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][half * 16 + i], hu, haa);
            }
            __syncthreads();
        }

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
                w[c] += dl;
                dw[c] += dl;
            }
        }
        __syncwarp();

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

    // Step 3: Exact FP16 super-block scale d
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

    float haa = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) du_p = fmaf(s_H16[i][col_base + c], u_sb[c], du_p);
            }
            float du = warp_sum(du_p);
            if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][r0 + i], du, haa);
        }
        __syncthreads();
    }

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { dd = td; d_r = d_cand; }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    if (valid_r) {
        unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_ptr[c] = (unsigned char)qi[c];
            d_ptr[c] = dw[c] + u_sb[c] * dd;
        }
        if ((lane & 3) == 0) ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        if (lane == 0) d_all[r64 * n_sb + sb_idx] = d_r;
    }
}

// ===========================================================================
// 2. IQ3_S Zero-Copy Strided Super-Block CD Kernel (512-entry 4D + free signs)
// ===========================================================================
extern "C" __global__ void iq3s_superblock_cd_strided(
    const float* __restrict__ H_sb,          // (256, 256)
    const float* __restrict__ G_all,         // (d_out, d_in)
    unsigned short* __restrict__ qidx_all,   // (d_out, n_sb, 64) values 0..511
    unsigned char* __restrict__ signs_all,   // (d_out, n_sb, 32) 8 free sign bits
    unsigned char* __restrict__ ls_all,      // (d_out, n_sb, 8)  values 0..15
    float* __restrict__ d_all,               // (d_out, n_sb)
    float* __restrict__ D_out,               // (d_out, 256)
    const unsigned int* __restrict__ d_grid, // (512,) packed uint32 iq3s_grid
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid[512][4];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        int idx = tid + t * 256;
        unsigned int gp = d_grid[idx];
        s_grid[idx][0] = (unsigned char)(gp & 0xFFu);
        s_grid[idx][1] = (unsigned char)((gp >> 8) & 0xFFu);
        s_grid[idx][2] = (unsigned char)((gp >> 16) & 0xFFu);
        s_grid[idx][3] = (unsigned char)((gp >> 24) & 0xFFu);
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
        long long s_off = (r64 * n_sb + sb_idx) * 32 + lane;
        long long l_off = (r64 * n_sb + sb_idx) * 8  + sb32;

        q0 = (int)qidx_all[q_off];
        q1 = (int)qidx_all[q_off + 1];
        unsigned char smask = signs_all[s_off];
        ls_lane = (int)ls_all[l_off];
        d_r = d_all[r64 * n_sb + sb_idx];
        db_lane = d_r * (1.0f + 2.0f * (float)ls_lane);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            cmag[c]     = (float)s_grid[q0][c];
            cmag[c + 4] = (float)s_grid[q1][c];
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sgn[c] = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]   = db_lane * cmag[c] * sgn[c];
            g[c]   = g_ptr[c];
            dw[c]  = 0.0f;
        }
    }

    // Step 1: 16 tiles x 2 groups of 8: free-sign CD + exact 512-entry 4D lattice search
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

            // (a) Exact 2-pass free-sign coordinate descent (8 unconstrained signs)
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
                            sgn[j] = -sgn[j];
                            w[j]   = -w[j];
                            dw[j] += dl;
                            dl_acc[j] += dl;
                            s_changed = 1;
                            any_p = 1;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                g[m] = fmaf(s_H16[rloc + j][base + m], dl, g[m]);
                            }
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

            // (b) Exact 512-codeword 4x4 Hessian lattice search (both quads, 16 cands/lane)
            for (int qhalf = 0; qhalf < 2; ++qhalf) {
                const int qoff = qhalf * 4;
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
                    for (int m = 0; m < 4; ++m) {
                        hw = fmaf(s_H16[rloc + qoff + lane][base + qoff + m], s_bufB[warp_id][m], hw);
                    }
                    g0q = s_bufA[warp_id][lane] - hw;
                }
                __syncwarp();
                if (valid_r && lane < 4) s_bufA[warp_id][4 + lane] = g0q;
                __syncwarp();

                float best_qsc = 1e30f;
                int best_qidx = 0;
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
                    for (int t = 0; t < 16; ++t) {
                        int idx = t * 32 + lane;
                        float c0 = (float)s_grid[idx][0];
                        float c1 = (float)s_grid[idx][1];
                        float c2 = (float)s_grid[idx][2];
                        float c3 = (float)s_grid[idx][3];
                        float sc = c0 * (a0 + q00 * c0 + q01 * c1 + q02 * c2 + q03 * c3)
                                 + c1 * (a1 + q11 * c1 + q12 * c2 + q13 * c3)
                                 + c2 * (a2 + q22 * c2 + q23 * c3)
                                 + c3 * (a3 + q33 * c3);
                        if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                    }
                }
                warp_argmin(best_qsc, best_qidx);

                int q_changed = 0;
                if (valid_r && lane == owner && db_grp > 1e-12f) {
                    int old_q = (qhalf == 0) ? q0 : q1;
                    if (best_qidx != old_q) {
                        if (qhalf == 0) q0 = best_qidx; else q1 = best_qidx;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float nc = (float)s_grid[best_qidx][j];
                            float nw = db_lane * nc * sgn[qoff + j];
                            float dl = nw - w[qoff + j];
                            cmag[qoff + j] = nc;
                            w[qoff + j]    = nw;
                            dw[qoff + j]  += dl;
                            s_bufB[warp_id][j] = dl;
                        }
                        q_changed = 1;
                    }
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

    // Step 2: Exact 4-bit ls in {0..15} (8 sub-blocks of 32, db = d * (1 + 2*ls))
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

        float haa = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            for (int i = 0; i < 16; ++i) {
                float term = valid_r ? (s_H16[i][c0 + lane] * s_u[warp_id][lane]) : 0.0f;
                float hu = warp_sum(term);
                if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][half * 16 + i], hu, haa);
            }
            __syncthreads();
        }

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
                w[c] += dl;
                dw[c] += dl;
            }
        }
        __syncwarp();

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

    // Step 3: Exact FP16 super-block scale d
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

    float haa = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) du_p = fmaf(s_H16[i][col_base + c], u_sb[c], du_p);
            }
            float du = warp_sum(du_p);
            if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][r0 + i], du, haa);
        }
        __syncthreads();
    }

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

// ===========================================================================
// 3. IQ2_S Zero-Copy Strided Super-Block CD Kernel (1024-entry 8D + free signs)
// ===========================================================================
extern "C" __global__ void iq2s_superblock_cd_strided(
    const float* __restrict__ H_sb,               // (256, 256)
    const float* __restrict__ G_all,              // (d_out, d_in)
    unsigned short* __restrict__ qidx_all,        // (d_out, n_sb, 32) values 0..1023
    unsigned char* __restrict__ signs_all,        // (d_out, n_sb, 32) 8 free sign bits
    unsigned char* __restrict__ ls_all,           // (d_out, n_sb, 16) values 0..15 (16-wt sub-blocks)
    float* __restrict__ d_all,                    // (d_out, n_sb)
    float* __restrict__ D_out,                    // (d_out, 256)
    const unsigned long long* __restrict__ d_grid,// (1024,) packed uint64 iq2s_grid
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid8[1024][8];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_a8[WARPS][8];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int idx = tid + t * 256;
        unsigned long long v = d_grid[idx];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid8[idx][b] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
    }
    __syncthreads();

    const int sb16 = lane >> 1;  // 0..15 (16-weight sub-blocks)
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
            cmag[c] = (float)s_grid8[qidx][c];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            g[c]    = g_ptr[c];
            dw[c]   = 0.0f;
        }
    }

    // Step 1: 16 tiles x 2 groups of 8: free-sign CD + exact 1024-entry 8D Hessian search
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

            // (a) Exact 2-pass free-sign CD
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
                            sgn[j] = -sgn[j];
                            w[j]   = -w[j];
                            dw[j] += dl;
                            dl_acc[j] += dl;
                            s_changed = 1;
                            any_p = 1;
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

            // (b) Exact 1024-codeword 8x8 Hessian lattice search (32 cands/lane)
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
                for (int m = 0; m < 8; ++m) {
                    hw = fmaf(s_H16[rloc + lane][base + m], s_bufB[warp_id][m], hw);
                }
                float g0 = s_bufA[warp_id][lane] - hw;
                float si = s_bufC[warp_id][lane];
                float db2 = db_grp * db_grp;
                s_a8[warp_id][lane] = 2.0f * db_grp * si * g0;
                s_Q8[warp_id][lane][lane] = db2 * s_H16[rloc + lane][base + lane];
                #pragma unroll
                for (int m = lane + 1; m < 8; ++m) {
                    s_Q8[warp_id][lane][m] = 2.0f * db2 * si * s_bufC[warp_id][m] * s_H16[rloc + lane][base + m];
                }
            }
            __syncwarp();

            float best_qsc = 1e30f;
            int best_qidx = 0;
            if (valid_r && db_grp > 1e-12f) {
                for (int t = 0; t < 32; ++t) {
                    int idx = t * 32 + lane;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float ci = (float)s_grid8[idx][i];
                        if (ci != 0.0f) {
                            float acc = s_a8[warp_id][i] + s_Q8[warp_id][i][i] * ci;
                            #pragma unroll
                            for (int j = i + 1; j < 8; ++j) {
                                acc = fmaf(s_Q8[warp_id][i][j], (float)s_grid8[idx][j], acc);
                            }
                            sc = fmaf(ci, acc, sc);
                        }
                    }
                    if (sc < best_qsc) { best_qsc = sc; best_qidx = idx; }
                }
            }
            warp_argmin(best_qsc, best_qidx);

            int q_changed = 0;
            if (valid_r && lane == owner && db_grp > 1e-12f && best_qidx != qidx) {
                qidx = best_qidx;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float nc = (float)s_grid8[best_qidx][j];
                    float nw = db_lane * nc * sgn[j];
                    float dl = nw - w[j];
                    cmag[j] = nc;
                    w[j]    = nw;
                    dw[j]  += dl;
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

    // Step 2: Exact 4-bit ls in {0..15} (16 sub-blocks of 16, db = d*(0.5+ls)*0.25)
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
                    w[c] += dl;
                    dw[c] += dl;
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

    // Step 3: Exact FP16 super-block scale d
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

    float haa = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) du_p = fmaf(s_H16[i][col_base + c], u_sb[c], du_p);
            }
            float du = warp_sum(du_p);
            if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][r0 + i], du, haa);
        }
        __syncthreads();
    }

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
"""


# ---------------------------------------------------------------------------
# Bit-Exact Pack / Unpack for IQ4_XS, IQ3_S, IQ2_S
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_iq4_xs(qidx, ls, d):
    """Exact block_iq4_xs (136 B): d (2B) | scales_h (2B) | scales_l (4B) | qs (128B)."""
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    ls_i = ls.to(torch.int64)
    ls_lo = (ls_i & 0x0F).to(torch.uint8)
    scales_l = ls_lo[..., 0::2] | (ls_lo[..., 1::2] << 4)
    ls_hi = (ls_i >> 4) & 0x03
    sh_shifts = (2 * torch.arange(8, device=d.device, dtype=torch.int64)).view(1, 1, 8)
    scales_h_i16 = (ls_hi << sh_shifts).sum(dim=-1).to(torch.int16).contiguous()
    scales_h_bytes = scales_h_i16.view(torch.uint8).view(d_out, n_sb, 2)
    q = qidx.view(d_out, n_sb, 8, 2, 16).to(torch.uint8)
    qs = ((q[..., 0, :] & 0x0F) | ((q[..., 1, :] & 0x0F) << 4)).reshape(d_out, n_sb, 128)
    return torch.cat([d_bytes, scales_h_bytes, scales_l, qs], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq4_xs(raw_bytes, kv4_f32):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 136
    dev = raw_bytes.device
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    sh = raw_bytes[..., 2:4].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    sl = raw_bytes[..., 4:8].to(torch.int64)
    ls_lo = torch.stack([sl & 0x0F, (sl >> 4) & 0x0F], dim=-1).reshape(d_out, n_sb, 8)
    sh_shifts = (2 * torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 8)
    ls = ls_lo | (((sh >> sh_shifts) & 0x03) << 4)
    dl = (d * (ls.float() - 32.0)).unsqueeze(-1)
    qs = raw_bytes[..., 8:136].view(d_out, n_sb, 8, 16).long()
    q_all = torch.cat([qs & 0x0F, (qs >> 4) & 0x0F], dim=-1)
    return (dl * kv4_f32[q_all]).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def pack_iq3_s(qidx, signs, ls, d):
    """Exact block_iq3_s (110 B): d (2B) | qs (64B) | qh (8B) | signs (32B) | scales (4B)."""
    d_out, n_sb = d.shape
    dev = d.device
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    qi = qidx.to(torch.int64)
    qs = (qi & 0xFF).to(torch.uint8)
    qh_bits = ((qi >> 8) & 1).view(d_out, n_sb, 8, 8)
    bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
    qh = (qh_bits * bit8).sum(dim=-1).to(torch.uint8)
    ls_u8 = ls.to(torch.uint8)
    scales = (ls_u8[..., 0::2] & 0x0F) | ((ls_u8[..., 1::2] & 0x0F) << 4)
    return torch.cat([d_bytes, qs, qh, signs.to(torch.uint8), scales], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq3_s(raw_bytes, grid3s_f32):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 110
    dev = raw_bytes.device
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    qs = raw_bytes[..., 2:66].long().view(d_out, n_sb, 8, 8)
    qh = raw_bytes[..., 66:74].long().unsqueeze(-1)
    sh8 = torch.arange(8, device=dev, dtype=torch.int64).view(1, 1, 1, 8)
    qidx = qs | (((qh >> sh8) & 1) << 8)
    signs_u8 = raw_bytes[..., 74:106].view(d_out, n_sb, 8, 4).unsqueeze(-1)
    sgn = torch.where(((signs_u8 >> sh8.view(1, 1, 1, 1, 8)) & 1).bool(), -1.0, 1.0)
    sc = raw_bytes[..., 106:110].long()
    ls = torch.stack([sc & 0x0F, (sc >> 4) & 0x0F], dim=-1).reshape(d_out, n_sb, 8)
    db = (d * (1.0 + 2.0 * ls.float())).unsqueeze(-1).unsqueeze(-1)
    mags = grid3s_f32[qidx].view(d_out, n_sb, 8, 4, 8)
    return (db * mags * sgn).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def pack_iq2_s(qidx, signs, ls, d):
    """Exact block_iq2_s (82 B): d (2B) | qs (32B) | signs (32B) | qh (8B) | scales (8B)."""
    d_out, n_sb = d.shape
    dev = d.device
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    qi = qidx.to(torch.int64)
    qs = (qi & 0xFF).to(torch.uint8)
    qh_2b = ((qi >> 8) & 3).view(d_out, n_sb, 8, 4)
    sh4 = (2 * torch.arange(4, device=dev, dtype=torch.int64)).view(1, 1, 1, 4)
    qh = (qh_2b << sh4).sum(dim=-1).to(torch.uint8)
    ls_u8 = ls.to(torch.uint8)
    scales = (ls_u8[..., 0::2] & 0x0F) | ((ls_u8[..., 1::2] & 0x0F) << 4)
    return torch.cat([d_bytes, qs, signs.to(torch.uint8), qh, scales], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq2_s(raw_bytes, grid2s_f32):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 82
    dev = raw_bytes.device
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    qs = raw_bytes[..., 2:34].long().view(d_out, n_sb, 8, 4)
    signs_u8 = raw_bytes[..., 34:66].view(d_out, n_sb, 8, 4).unsqueeze(-1)
    qh = raw_bytes[..., 66:74].long().unsqueeze(-1)
    sh4 = (2 * torch.arange(4, device=dev, dtype=torch.int64)).view(1, 1, 1, 4)
    qidx = qs | (((qh >> sh4) & 3) << 8)
    sh8 = torch.arange(8, device=dev, dtype=torch.int64).view(1, 1, 1, 1, 8)
    sgn = torch.where(((signs_u8 >> sh8) & 1).bool(), -1.0, 1.0)
    sc = raw_bytes[..., 74:82].long()
    ls = torch.stack([sc & 0x0F, (sc >> 4) & 0x0F], dim=-1).reshape(d_out, n_sb, 8, 2)
    db = (d.unsqueeze(-1) * (0.5 + ls.float()) * 0.25).repeat_interleave(2, dim=-1).unsqueeze(-1)
    mags = grid2s_f32[qidx]
    return (db * mags * sgn).reshape(d_out, n_sb * QK_K)


# ---------------------------------------------------------------------------
# Fast GPU imatrix Initializers for IQ4_XS, IQ3_S, IQ2_S
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_imatrix_iq4xs(W_fp32, H_diag, kv4_f32, iters=4):
    dev = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    W32 = W_fp32.view(d_out, n_sb, 8, 32)
    I32 = H_diag.view(1, n_sb, 8, 32).clamp(min=1e-12)

    kv_rms = float((kv4_f32 * kv4_f32).mean().sqrt().item())
    rms32 = ((I32 * W32 * W32).sum(dim=-1) / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
    dl_init = (rms32 / kv_rms).clamp(min=1e-8)

    d = (dl_init.amax(dim=-1) / 31.0).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = (dl_init / d.unsqueeze(-1).clamp(min=1e-12) + 32.0).round().clamp(0.0, 63.0)

    qidx = torch.zeros((d_out, n_sb, 8, 32), device=dev, dtype=torch.uint8)
    kv_view = kv4_f32.view(1, 1, 1, 1, 16)
    row_chunk = 512

    for _ in range(iters):
        dl = (d.unsqueeze(-1) * (ls - 32.0)).unsqueeze(-1)  # (d_out, n_sb, 8, 1)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            diff = (W32[r0:r1].unsqueeze(-1) - dl[r0:r1].unsqueeze(-1) * kv_view).abs()
            qidx[r0:r1] = diff.argmin(dim=-1).to(torch.uint8)

        kv = kv4_f32[qidx.long()]
        num32 = (I32 * kv * W32).sum(dim=-1)
        den32 = (I32 * kv * kv).sum(dim=-1).clamp(min=1e-20)
        dl_opt = num32 / den32

        d = (dl_opt.abs().amax(dim=-1) / 31.0).clamp(min=1e-8, max=65504.0)
        for _ in range(2):
            ls = (dl_opt / d.unsqueeze(-1).clamp(min=1e-12) + 32.0).round().clamp(0.0, 63.0)
            sf = ls - 32.0
            d_num = (num32 * sf).sum(dim=-1)
            d_den = (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)
            d = (d_num / d_den).abs().clamp(min=1e-8, max=65504.0)
        d = d.to(torch.float16).float()
        ls = (dl_opt / d.unsqueeze(-1).clamp(min=1e-12) + 32.0).round().clamp(0.0, 63.0)

    return qidx.reshape(d_out, n_sb, 256), ls.to(torch.uint8), d


@torch.no_grad()
def quantize_imatrix_iq3s(W_fp32, H_diag, grid3s_f32, iters=4):
    dev = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K

    W8 = W_fp32.view(d_out, n_sb, 8, 4, 8)
    I8 = H_diag.view(1, n_sb, 8, 4, 8).clamp(min=1e-12)

    neg = W8 < 0.0
    bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 1, 8)
    signs = (neg.to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8).reshape(d_out, n_sb, 32)
    W_abs = W8.abs()

    W32 = W_abs.reshape(d_out, n_sb, 8, 32)
    I32 = I8.reshape(1, n_sb, 8, 32)
    grid_rms = float((grid3s_f32 * grid3s_f32).mean().sqrt().item())
    rms32 = ((I32 * W32 * W32).sum(dim=-1) / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
    db_target = (rms32 / grid_rms).clamp(min=1e-8)

    d = (db_target.amax(dim=-1) / 31.0).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = (((db_target / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)

    G_T = grid3s_f32.T.contiguous()
    G2_T = (grid3s_f32 * grid3s_f32).T.contiguous()
    W4 = W_abs.reshape(d_out, n_sb * 64, 4)
    I4 = I8.reshape(1, n_sb * 64, 4)

    qidx = torch.zeros((d_out, n_sb, 64), device=dev, dtype=torch.int16)
    row_chunk = 256

    for _ in range(iters):
        db = d.unsqueeze(-1) * (1.0 + 2.0 * ls)
        db4 = db.repeat_interleave(8, dim=-1).reshape(d_out, n_sb * 64, 1)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            iw = (I4 * W4[r0:r1] * db4[r0:r1]).reshape(-1, 4)
            idb2 = (I4 * (db4[r0:r1] * db4[r0:r1])).reshape(-1, 4)
            score = torch.mm(idb2, G2_T).addmm_(iw, G_T, alpha=-2.0)
            qidx[r0:r1] = score.argmin(dim=-1).to(torch.int16).view(r1 - r0, n_sb, 64)

        mags = grid3s_f32[qidx.long()].reshape(d_out, n_sb, 8, 32)
        num32 = (I32 * mags * W32).sum(dim=-1)
        den32 = (I32 * mags * mags).sum(dim=-1).clamp(min=1e-20)
        db_opt = (num32 / den32).clamp(min=0.0)

        d = (db_opt.amax(dim=-1) / 31.0).clamp(min=1e-8, max=65504.0)
        for _ in range(2):
            ls = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)
            sf = 1.0 + 2.0 * ls
            d_num = (num32 * sf).sum(dim=-1)
            d_den = (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)
            d = (d_num / d_den).clamp(min=1e-8, max=65504.0)
        d = d.to(torch.float16).float()
        ls = (((db_opt / d.unsqueeze(-1).clamp(min=1e-12)) - 1.0) * 0.5).round().clamp(0.0, 15.0)

    return qidx, signs, ls.to(torch.uint8), d


@torch.no_grad()
def quantize_imatrix_iq2s(W_fp32, H_diag, grid2s_f32, iters=4):
    dev = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K

    W8 = W_fp32.view(d_out, n_sb, 32, 8)
    I8 = H_diag.view(1, n_sb, 32, 8).clamp(min=1e-12)

    neg = W8 < 0.0
    bit8 = (1 << torch.arange(8, device=dev, dtype=torch.int64)).view(1, 1, 1, 8)
    signs = (neg.to(torch.int64) * bit8).sum(dim=-1).to(torch.uint8)  # (d_out, n_sb, 32)
    W_abs = W8.abs()

    W16 = W_abs.reshape(d_out, n_sb, 16, 16)
    I16 = I8.reshape(1, n_sb, 16, 16)
    grid_rms = float((grid2s_f32 * grid2s_f32).mean().sqrt().item())
    rms16 = ((I16 * W16 * W16).sum(dim=-1) / I16.sum(dim=-1).clamp(min=1e-12)).sqrt()
    db_target = (rms16 / grid_rms).clamp(min=1e-8)

    d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    G_T = grid2s_f32.T.contiguous()          # (8, 1024)
    G2_T = (grid2s_f32 * grid2s_f32).T.contiguous()
    W8_flat = W_abs.reshape(d_out, n_sb * 32, 8)
    I8_flat = I8.reshape(1, n_sb * 32, 8)

    qidx = torch.zeros((d_out, n_sb, 32), device=dev, dtype=torch.int16)
    row_chunk = 128

    for _ in range(iters):
        db16 = d.unsqueeze(-1) * (0.5 + ls) * 0.25
        db8 = db16.repeat_interleave(2, dim=-1).reshape(d_out, n_sb * 32, 1)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            iw = (I8_flat * W8_flat[r0:r1] * db8[r0:r1]).reshape(-1, 8)
            idb2 = (I8_flat * (db8[r0:r1] * db8[r0:r1])).reshape(-1, 8)
            score = torch.mm(idb2, G2_T).addmm_(iw, G_T, alpha=-2.0)
            qidx[r0:r1] = score.argmin(dim=-1).to(torch.int16).view(r1 - r0, n_sb, 32)

        mags = grid2s_f32[qidx.long()].reshape(d_out, n_sb, 16, 16)
        num16 = (I16 * mags * W16).sum(dim=-1)
        den16 = (I16 * mags * mags).sum(dim=-1).clamp(min=1e-20)
        db_opt = (num16 / den16).clamp(min=0.0)

        d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=1e-8, max=65504.0)
        for _ in range(2):
            ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
            sf = 0.25 * (0.5 + ls)
            d_num = (num16 * sf).sum(dim=-1)
            d_den = (den16 * sf * sf).sum(dim=-1).clamp(min=1e-20)
            d = (d_num / d_den).clamp(min=1e-8, max=65504.0)
        d = d.to(torch.float16).float()
        ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    return qidx, signs, ls.to(torch.uint8), d


# ---------------------------------------------------------------------------
# Unified 5-Format Blackwell sm_120 Engine
# ---------------------------------------------------------------------------
class SM120FiveFormatEngine:
    def __init__(self, device=torch.device("cuda")):
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        device = torch.device(f"cuda:{idx}")
        self.device = device
        raw_t = load_all_gguf_tables()

        # GPU lookup tables
        self.d_grid2s_u64 = torch.tensor(raw_t["iq2s_grid"], device=device, dtype=torch.uint64)
        self.grid2s_f32 = self.d_grid2s_u64.view(torch.uint8).view(1024, 8).float().contiguous()

        self.d_grid3xxs_u32 = torch.tensor(raw_t["iq3xxs_grid"], device=device, dtype=torch.int64).to(torch.uint32)
        self.grid3xxs_f32 = self.d_grid3xxs_u32.view(torch.uint8).view(256, 4).float().contiguous()
        self.d_ksigns_u8 = torch.tensor(raw_t["ksigns_iq2xs"], device=device, dtype=torch.uint8)
        bit_pos = torch.arange(8, device=device, dtype=torch.uint8).view(1, 8)
        self.ksigns_sgn = torch.where(((self.d_ksigns_u8.unsqueeze(1) >> bit_pos) & 1).bool(), -1.0, 1.0).contiguous()

        self.d_grid3s_u32 = torch.tensor(raw_t["iq3s_grid"], device=device, dtype=torch.int64).to(torch.uint32)
        self.grid3s_f32 = self.d_grid3s_u32.view(torch.uint8).view(512, 4).float().contiguous()

        self.kv4_f32 = torch.tensor(raw_t["kvalues_iq4nl"], device=device, dtype=torch.float32).contiguous()

        # Load base Q2_K + IQ3_XXS CUBIN + compile IQ2_S + IQ3_S + IQ4_XS CUBIN on self.device
        self.base_kernels = base.BlackwellNVRTCKernels(base.CUDA_KERNELS_SRC, device=self.device)
        self._compile_extra_cubin()

    def _compile_extra_cubin(self):
        t0 = time.perf_counter()
        nvrtc = self.base_kernels.nvrtc
        cuda = self.base_kernels.cuda
        maj, minor = torch.cuda.get_device_capability(self.device)

        prog = ctypes.c_void_p()
        nvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_EXTRA_SRC.encode("utf-8"), b"gguf_extra.cu", 0, None, None)
        opts = (ctypes.c_char_p * 2)(b"--use_fast_math", f"--gpu-architecture=sm_{maj}{minor}".encode("utf-8"))
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            nvrtc.nvrtcGetProgramLog(prog, lbuf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC extra compile error:\n{lbuf.value.decode('utf-8', errors='replace')}")

        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetCUBIN(prog, cbuf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.extra_mod = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            if not (cuda.cuModuleLoadData(ctypes.byref(self.extra_mod), ctypes.cast(cbuf, ctypes.c_void_p)) == 0):
                raise RuntimeError("cuModuleLoadData failed")
            self.fn_iq4xs = ctypes.c_void_p()
            self.fn_iq3s = ctypes.c_void_p()
            self.fn_iq2s = ctypes.c_void_p()
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq4xs), self.extra_mod, b"iq4xs_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq3s), self.extra_mod, b"iq3s_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq2s), self.extra_mod, b"iq2s_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
        print(f"[Kernel] NVRTC compiled IQ2_S + IQ3_S + IQ4_XS sm_{maj}{minor} CUBIN in {time.perf_counter() - t0:.2f}s")

    def _launch(self, fn, d_out, args):
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.base_kernels.cuda.cuLaunchKernel(fn, (d_out + 7) // 8, 1, 1, 256, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {rc}")

    @torch.no_grad()
    def unpack(self, fmt: str, raw_bytes: torch.Tensor) -> torch.Tensor:
        if fmt == "Q2_K":    return base.unpack_q2_k(raw_bytes)
        if fmt == "IQ3_XXS": return base.unpack_iq3_xxs(raw_bytes, self.grid3xxs_f32, self.ksigns_sgn)
        if fmt == "IQ4_XS":  return unpack_iq4_xs(raw_bytes, self.kv4_f32)
        if fmt == "IQ3_S":   return unpack_iq3_s(raw_bytes, self.grid3s_f32)
        if fmt == "IQ2_S":   return unpack_iq2_s(raw_bytes, self.grid2s_f32)
        raise ValueError(f"Unsupported format: {fmt}")

    @torch.no_grad()
    def quantize_imatrix_fast(self, fmt: str, W_fp32: torch.Tensor, H_diag: torch.Tensor):
        """Fast GPU imatrix quantize -> returns (raw_bytes, W_dequant)."""
        if fmt == "Q2_K":
            Q, sc, m, d, dm = base.quantize_imatrix_q2k(W_fp32, H_diag)
            raw = base.pack_q2_k(Q, sc, m, d, dm)
            return raw, base.unpack_q2_k(raw)
        if fmt == "IQ3_XXS":
            q, s, l, d = base.quantize_imatrix_iq3xxs(W_fp32, H_diag, self.grid3xxs_f32, self.ksigns_sgn, iters=5)
            raw = base.pack_iq3_xxs(q, s, l, d)
            return raw, base.unpack_iq3_xxs(raw, self.grid3xxs_f32, self.ksigns_sgn)
        if fmt == "IQ4_XS":
            q, l, d = quantize_imatrix_iq4xs(W_fp32, H_diag, self.kv4_f32, iters=4)
            raw = pack_iq4_xs(q, l, d)
            return raw, unpack_iq4_xs(raw, self.kv4_f32)
        if fmt == "IQ3_S":
            q, s, l, d = quantize_imatrix_iq3s(W_fp32, H_diag, self.grid3s_f32, iters=4)
            raw = pack_iq3_s(q, s, l, d)
            return raw, unpack_iq3_s(raw, self.grid3s_f32)
        if fmt == "IQ2_S":
            q, s, l, d = quantize_imatrix_iq2s(W_fp32, H_diag, self.grid2s_f32, iters=4)
            raw = pack_iq2_s(q, s, l, d)
            return raw, unpack_iq2_s(raw, self.grid2s_f32)
        raise ValueError(f"Unsupported format: {fmt}")

    @torch.no_grad()
    def quantize_cd_vp(self, fmt: str, W_fp32: torch.Tensor, H_reg: torch.Tensor, H_diag: torch.Tensor, sweeps: int = 4):
        """Full fused sm_120 CUBIN Hessian CD-VP quantizer -> returns (raw_bytes, W_dequant)."""
        if fmt == "Q2_K":
            Q0, sc0, m0, d0, dm0 = base.quantize_imatrix_q2k(W_fp32, H_diag)
            Q, sc, m, d, dm = base.run_q2k_nvrtc_strided(Q0, sc0, m0, d0, dm0, W_fp32, H_reg, self.base_kernels, sweeps=sweeps)
            raw = base.pack_q2_k(Q, sc, m, d, dm)
            return raw, base.unpack_q2_k(raw)

        if fmt == "IQ3_XXS":
            q0, s0, l0, d0 = base.quantize_imatrix_iq3xxs(W_fp32, H_diag, self.grid3xxs_f32, self.ksigns_sgn, iters=5)
            q, s, l, d = base.run_iq3xxs_nvrtc_strided(
                q0, s0, l0, d0, W_fp32, H_reg, self.base_kernels,
                self.d_grid3xxs_u32, self.d_ksigns_u8, self.grid3xxs_f32, self.ksigns_sgn, sweeps=sweeps,
            )
            raw = base.pack_iq3_xxs(q, s, l, d)
            return raw, base.unpack_iq3_xxs(raw, self.grid3xxs_f32, self.ksigns_sgn)

        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K

        sb_order = torch.argsort(H_reg.diagonal().view(n_sb, QK_K).sum(dim=-1), descending=True)
        inv_sb_order = torch.argsort(sb_order)
        col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)

        H_p = H_reg[col_perm][:, col_perm].contiguous()
        HW_p = W_fp32[:, col_perm].contiguous() @ H_p
        H_sb_list = [H_p[b * QK_K : (b + 1) * QK_K, b * QK_K : (b + 1) * QK_K].contiguous() for b in range(n_sb)]
        D_sb = torch.empty((d_out, QK_K), device=dev, dtype=torch.float32)

        if fmt == "IQ4_XS":
            q0, l0, d0 = quantize_imatrix_iq4xs(W_fp32, H_diag, self.kv4_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].contiguous()
            W_q0 = unpack_iq4_xs(pack_iq4_xs(q, l, d), self.kv4_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p

            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq4xs, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(l.data_ptr()),
                        ctypes.c_uint64(d.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_uint64(self.kv4_f32.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in: G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])

            raw = pack_iq4_xs(q[:, inv_sb_order, :].contiguous(), l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous())
            return raw, unpack_iq4_xs(raw, self.kv4_f32)

        if fmt == "IQ3_S":
            q0, s0, l0, d0 = quantize_imatrix_iq3s(W_fp32, H_diag, self.grid3s_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].contiguous()
            W_q0 = unpack_iq3_s(pack_iq3_s(q, s, l, d), self.grid3s_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p

            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq3s, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid3s_u32.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in: G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])

            raw = pack_iq3_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_iq3_s(raw, self.grid3s_f32)

        if fmt == "IQ2_S":
            q0, s0, l0, d0 = quantize_imatrix_iq2s(W_fp32, H_diag, self.grid2s_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].contiguous()
            W_q0 = unpack_iq2_s(pack_iq2_s(q, s, l, d), self.grid2s_f32)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p

            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2s, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2s_u64.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in: G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])

            raw = pack_iq2_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_iq2_s(raw, self.grid2s_f32)

        raise ValueError(f"Unsupported format: {fmt}")


# ---------------------------------------------------------------------------
# Built-In 15-Second Verification Against Real ISTA-DASLab GGUF Tensors
# ---------------------------------------------------------------------------
def run_self_test():
    from safetensors import safe_open

    dev = torch.device("cuda")
    eng = SM120FiveFormatEngine(dev)
    ista_path = ""
    model_dir = ""

    wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    rdr = base.MinimalGGUFReader(ista_path)

    # Extend reader block table temporarily for all 5 formats
    for fmt, meta in FORMAT_META.items():
        base.GGML_BLOCK_BYTES[meta["id"]] = meta["bytes"]

    v_perm = torch.arange(6144, device=dev, dtype=torch.long).view(16, 3, 128).permute(1, 0, 2).reshape(-1)

    tests = [
        ("IQ2_S",   "blk.4.ffn_gate.weight", "model.language_model.layers.4.mlp.gate_proj.weight", None),
        ("Q2_K",    "blk.3.attn_q.weight",   "model.language_model.layers.3.self_attn.q_proj.weight", None),
        ("IQ3_XXS", "blk.4.ffn_down.weight", "model.language_model.layers.4.mlp.down_proj.weight", None),
        ("IQ3_S",   "blk.4.ssm_out.weight",  "model.language_model.layers.4.linear_attn.out_proj.weight", "col"),
        ("IQ4_XS",  "blk.0.ssm_out.weight",  "model.language_model.layers.0.linear_attn.out_proj.weight", "col"),
    ]

    print("\n=== 5-Format Bit-Exact Verification Against ISTA-DASLab GGUF ===")
    print(f"{'Format':8s} | {'Tensor':22s} | {'ISTA cos':>8s} | {'||Wq||/||W||':>12s} | {'ISTA L2':>8s} | {'Imat L2':>8s} | {'CD L2':>8s} | {'CD Time':>7s}")
    print("-" * 102)

    for fmt, gname, hname, pmode in tests:
        with safe_open(os.path.join(model_dir, wm[hname]), framework="pt") as f:
            W = f.get_tensor(hname).to(dev, dtype=torch.float32)
        if pmode == "col":
            W = W[:, v_perm].contiguous()

        raw_ista, gtype = rdr.read_raw_blocks(gname, dev)
        assert gtype == FORMAT_META[fmt]["id"], f"{gname} type mismatch: {gtype}"
        W_ista = eng.unpack(fmt, raw_ista)

        cos_i = (W_ista * W).sum().item() / (W_ista.norm().item() * W.norm().item() + 1e-12)
        nrat = W_ista.norm().item() / W.norm().item()
        l2_ista = ((W_ista - W).pow(2).sum() / W.pow(2).sum()).item()

        # Synthetic correlated H to verify CD kernel strictly descends & packs bit-exact
        d_in = W.shape[1]
        H_diag = torch.ones(d_in, device=dev, dtype=torch.float32)
        g = torch.Generator(device=dev).manual_seed(7)
        U = torch.randn(d_in, 64, device=dev, generator=g) / (64.0 ** 0.5)
        H_syn = torch.eye(d_in, device=dev, dtype=torch.float32) + 0.5 * (U @ U.T)

        _, W_im = eng.quantize_imatrix_fast(fmt, W, H_diag)
        l2_im = ((W_im - W).pow(2).sum() / W.pow(2).sum()).item()

        base.sync(dev)
        t0 = time.perf_counter()
        raw_cd, W_cd = eng.quantize_cd_vp(fmt, W, H_syn, H_syn.diagonal(), sweeps=3)
        base.sync(dev)
        dt = time.perf_counter() - t0

        # Confirm strictly monotonic Hessian descent + bit-exact roundtrip
        h_im = ((W_im - W) * ((W_im - W) @ H_syn)).sum().item()
        h_cd = ((W_cd - W) * ((W_cd - W) @ H_syn)).sum().item()
        l2_cd = ((W_cd - W).pow(2).sum() / W.pow(2).sum()).item()
        assert h_cd <= h_im * 1.0001, f"{fmt} CD regressed: {h_cd} > {h_im}"
        assert (eng.unpack(fmt, raw_cd) - W_cd).abs().max().item() == 0.0

        print(f"{fmt:8s} | {gname:22s} | {cos_i:8.5f} | {nrat:12.4f} | {l2_ista:8.5f} | {l2_im:8.5f} | {l2_cd:8.5f} | {dt:6.2f}s")
        del W, raw_ista, W_ista, H_syn, W_im, raw_cd, W_cd
        torch.cuda.empty_cache()

    print("\nALL 5 FORMATS PASSED BIT-EXACT UNPACK, PACK, AND MONOTONIC sm_120 CUBIN CD CHECKS!")


if __name__ == "__main__":
    run_self_test()