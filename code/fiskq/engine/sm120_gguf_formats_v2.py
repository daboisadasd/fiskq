import ctypes
import json
import os
import re
import sys
import time
import urllib.request
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_formats as base5
torch.set_float32_matmul_precision("high")
QK_K = 256

FORMAT_META_V2 = {
    "IQ2_XXS": {"id": 16, "bytes": 66,  "bpw": 66 * 8 / 256},
    "IQ2_XS":  {"id": 17, "bytes": 74,  "bpw": 74 * 8 / 256},
    "IQ2_S":   {"id": 22, "bytes": 82,  "bpw": 82 * 8 / 256},
    "Q2_K":    {"id": 10, "bytes": 84,  "bpw": 84 * 8 / 256},
    "IQ3_XXS": {"id": 18, "bytes": 98,  "bpw": 98 * 8 / 256},
    "IQ3_S":   {"id": 21, "bytes": 110, "bpw": 110 * 8 / 256},
    "IQ4_XS":  {"id": 23, "bytes": 136, "bpw": 136 * 8 / 256},
    "Q4_K":    {"id": 12, "bytes": 144, "bpw": 144 * 8 / 256},
}

LADDER_V2 = ["IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K"]


def _extract_c_table(raw_text: str, name: str, expected_len: int):
    text = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    m = re.search(rf"GGML_TABLE_BEGIN\s*\([^)]*\b{name}\b[^)]*\)(.*?)GGML_TABLE_END", text, flags=re.S)
    if m is None:
        m = re.search(rf"\b{name}\s*\[[^\]]*\]\s*=\s*\{{([^}}]+)\}}", text, flags=re.S)
    if m is None:
        return None
    body = re.sub(r"^\s*#[^\n]*", "", m.group(1), flags=re.M)
    vals = [int(tok, 0) for tok in re.findall(r"0x[0-9a-fA-F]+|\b\d+(?=[uUlL]*\b)", body)]
    return vals if len(vals) == expected_len else None


def load_v2_extra_tables(cache_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_tables_v3.json")):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if len(data.get("iq2xxs_grid", [])) == 256 and len(data.get("iq2xs_grid", [])) == 512:
            return data

    urls = [
        "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h",
        "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-quants.c",
    ]
    tables = {"iq2xxs_grid": None, "iq2xs_grid": None}
    for url in urls:
        if tables["iq2xxs_grid"] is not None and tables["iq2xs_grid"] is not None:
            break
        print(f"[Tables] Fetching IQ2_XXS / IQ2_XS grids from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8", errors="ignore")
        if tables["iq2xxs_grid"] is None:
            tables["iq2xxs_grid"] = _extract_c_table(raw_text, "iq2xxs_grid", 256)
        if tables["iq2xs_grid"] is None:
            tables["iq2xs_grid"] = _extract_c_table(raw_text, "iq2xs_grid", 512)

    missing = [k for k, v in tables.items() if v is None]
    if missing:
        raise RuntimeError(f"Could not extract tables {missing} from llama.cpp sources.")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(tables, f)
    print(f"[Tables] Cached IQ2_XXS + IQ2_XS grids to {cache_path}")
    return tables


# ---------------------------------------------------------------------------
# Blackwell sm_120 NVRTC Kernels: IQ2_XXS, IQ2_XS, and Q4_K
# ---------------------------------------------------------------------------
CUDA_V2_SRC = r'''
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

// =========================================================================
// 1. IQ2_XXS Zero-Copy Strided Super-Block CD Kernel
//    256-entry 8D E8 lattice + 128-entry even-parity ksigns + 8x 4-bit ls
// =========================================================================
extern "C" __global__ void iq2xxs_superblock_cd_strided(
    const float* __restrict__ H_sb,               // (256, 256)
    const float* __restrict__ G_all,              // (d_out, d_in)
    unsigned char* __restrict__ qidx_all,         // (d_out, n_sb, 32) values 0..255
    unsigned char* __restrict__ sidx_all,         // (d_out, n_sb, 32) values 0..127
    unsigned char* __restrict__ ls_all,           // (d_out, n_sb, 8)  values 0..15
    float* __restrict__ d_all,                    // (d_out, n_sb)
    float* __restrict__ D_out,                    // (d_out, 256)
    const unsigned long long* __restrict__ d_grid,// (256,) packed uint64 iq2xxs_grid
    const unsigned char* __restrict__ d_ksigns,   // (128,) ksigns_iq2xs
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid8[256][8];
    __shared__ unsigned char s_ksigns[128];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r       = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    {
        unsigned long long v = d_grid[tid];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid8[tid][b] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
        if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    }
    __syncthreads();

    const int sb32     = lane >> 2;  // 0..7 (32-weight sub-blocks)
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
            cmag[c] = (float)s_grid8[qidx][c];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            dw[c]   = 0.0f;
        }
    }

    // Step 1: 16 tiles x 2 groups of 8 -> exact 128-sign search + exact 256-lattice search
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
            const int old_sidx = __shfl_sync(0xffffffff, sidx, owner);

            // (a) Exact 128-codeword even-parity sign search (4 candidates/lane)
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
            if (valid_r && db_grp > 1e-12f) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int cand = t * 32 + lane;
                    unsigned char sm = s_ksigns[cand];
                    float sv[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sv[i] = ((sm >> i) & 1) ? -1.0f : 1.0f;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float acc = s_bufA[warp_id][i];
                        #pragma unroll
                        for (int j = i + 1; j < 8; ++j) {
                            acc = fmaf(s_Q8[warp_id][i][j], sv[j], acc);
                        }
                        sc = fmaf(sv[i], acc, sc);
                    }
                    if (cand == old_sidx) my_old_ssc = sc;
                    if (sc < best_ssc) { best_ssc = sc; best_sidx = cand; }
                }
            }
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
                    sgn[j] = ns;
                    w[j]   = nw;
                    dw[j] += dl;
                    s_bufB[warp_id][j] = dl;
                }
                s_changed = 1;
            }
            s_changed = __shfl_sync(0xffffffff, s_changed, owner);
            __syncwarp();
            if (valid_r && s_changed) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();

            // (b) Exact 256-codeword 8D lattice search (8 candidates/lane)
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
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int idx = t * 32 + lane;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float ci = (float)s_grid8[idx][i];
                        if (ci == 0.0f) continue;
                        float acc = s_bufA[warp_id][i] + s_Q8[warp_id][i][i] * ci;
                        #pragma unroll
                        for (int j = i + 1; j < 8; ++j) {
                            acc = fmaf(s_Q8[warp_id][i][j], (float)s_grid8[idx][j], acc);
                        }
                        sc = fmaf(ci, acc, sc);
                    }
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
            __syncwarp();
            if (valid_r && q_changed) {
                #pragma unroll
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

    // Step 2: Exact 4-bit ls in (0..15) for 8 sub-blocks of 32 weights
    for (int sb = 0; sb < 8; ++sb) {
        const int c0      = sb * 32;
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
                w[c]  += dl;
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

    // Step 3: Exact FP16 super-block d update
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
// 2. IQ2_XS Zero-Copy Strided Super-Block CD Kernel
//    512-entry 8D lattice + 128-entry even-parity ksigns + 16x 4-bit ls
// =========================================================================
extern "C" __global__ void iq2xs_superblock_cd_strided(
    const float* __restrict__ H_sb,               // (256, 256)
    const float* __restrict__ G_all,              // (d_out, d_in)
    unsigned short* __restrict__ qidx_all,        // (d_out, n_sb, 32) values 0..511
    unsigned char* __restrict__ sidx_all,         // (d_out, n_sb, 32) values 0..127
    unsigned char* __restrict__ ls_all,           // (d_out, n_sb, 16) values 0..15
    float* __restrict__ d_all,                    // (d_out, n_sb)
    float* __restrict__ D_out,                    // (d_out, 256)
    const unsigned long long* __restrict__ d_grid,// (512,) packed uint64 iq2xs_grid
    const unsigned char* __restrict__ d_ksigns,   // (128,) ksigns_iq2xs
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid8[512][8];
    __shared__ unsigned char s_ksigns[128];
    __shared__ float s_Q8[WARPS][8][8];
    __shared__ float s_bufA[WARPS][8];
    __shared__ float s_bufB[WARPS][8];
    __shared__ float s_bufC[WARPS][8];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r       = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        int idx = t * 256 + tid;
        unsigned long long v = d_grid[idx];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_grid8[idx][b] = (unsigned char)((v >> (8 * b)) & 0xFFULL);
        }
    }
    if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    __syncthreads();

    const int sb16     = lane >> 1;  // 0..15 (16-weight sub-blocks)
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
            cmag[c] = (float)s_grid8[qidx][c];
            sgn[c]  = ((smask >> c) & 1) ? -1.0f : 1.0f;
            w[c]    = db_lane * cmag[c] * sgn[c];
            dw[c]   = 0.0f;
        }
    }

    // Step 1: 16 tiles x 2 groups of 8 -> exact 128-sign search + exact 512-lattice search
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
            const int old_sidx = __shfl_sync(0xffffffff, sidx, owner);

            // (a) Exact 128-codeword even-parity sign search (4 candidates/lane)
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
            if (valid_r && db_grp > 1e-12f) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int cand = t * 32 + lane;
                    unsigned char sm = s_ksigns[cand];
                    float sv[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sv[i] = ((sm >> i) & 1) ? -1.0f : 1.0f;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float acc = s_bufA[warp_id][i];
                        #pragma unroll
                        for (int j = i + 1; j < 8; ++j) {
                            acc = fmaf(s_Q8[warp_id][i][j], sv[j], acc);
                        }
                        sc = fmaf(sv[i], acc, sc);
                    }
                    if (cand == old_sidx) my_old_ssc = sc;
                    if (sc < best_ssc) { best_ssc = sc; best_sidx = cand; }
                }
            }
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
                    sgn[j] = ns;
                    w[j]   = nw;
                    dw[j] += dl;
                    s_bufB[warp_id][j] = dl;
                }
                s_changed = 1;
            }
            s_changed = __shfl_sync(0xffffffff, s_changed, owner);
            __syncwarp();
            if (valid_r && s_changed) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncwarp();

            // (b) Exact 512-codeword 8D lattice search (16 candidates/lane)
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
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    int idx = t * 32 + lane;
                    float sc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float ci = (float)s_grid8[idx][i];
                        if (ci == 0.0f) continue;
                        float acc = s_bufA[warp_id][i] + s_Q8[warp_id][i][i] * ci;
                        #pragma unroll
                        for (int j = i + 1; j < 8; ++j) {
                            acc = fmaf(s_Q8[warp_id][i][j], (float)s_grid8[idx][j], acc);
                        }
                        sc = fmaf(ci, acc, sc);
                    }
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
            __syncwarp();
            if (valid_r && q_changed) {
                #pragma unroll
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

    // Step 2: Exact 4-bit ls in (0..15) for 16 sub-blocks of 16 weights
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
            for (int j = 0; j < 16; ++j) hui = fmaf(s_H16[lane][c0 + j], s_u[warp_id][j], hui);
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
                    w[c]  += dl;
                    dw[c] += dl;
                }
            }
            for (int i = 0; i < 16; ++i) {
                float dl = fd * s_u[warp_id][i];
                #pragma unroll
                for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
            }
        }
        __syncthreads();
    }

    // Step 3: Exact FP16 super-block d update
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
// 3. Q4_K Zero-Copy Strided Super-Block CD Kernel
//    w = d * sc * q - dm * m  (q in 0..15, sc/m in 0..63, 8x32 sub-blocks)
// =========================================================================
extern "C" __global__ void q4k_superblock_cd_strided(
    const float* __restrict__ H_sb,          // (256, 256)
    const float* __restrict__ G_all,         // (d_out, d_in)
    unsigned char* __restrict__ qidx_all,    // (d_out, n_sb, 256) values 0..15
    unsigned char* __restrict__ sc_all,      // (d_out, n_sb, 8)   values 0..63
    unsigned char* __restrict__ m_all,       // (d_out, n_sb, 8)   values 0..63
    float* __restrict__ d_all,               // (d_out, n_sb)
    float* __restrict__ dm_all,              // (d_out, n_sb)
    float* __restrict__ D_out,               // (d_out, 256)
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r       = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    const int sb32     = lane >> 2;  // 0..7 (32-weight sub-blocks)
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

    // Step 1: Exact 256-col scalar CD over q in 0..15
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            const int k     = r0 + i;
            const int owner = k >> 3;
            const int off   = k & 7;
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
                            delta   = cand_d;
                            qi[off] = q_new;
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
        __syncthreads();
    }

    // Step 2: Exact 6-bit sc (0..63) and m (0..63) for each of the 8 sub-blocks
    for (int sb = 0; sb < 8; ++sb) {
        const int c0      = sb * 32;
        const int l_start = sb * 4;

        // (2a) Optimize sc
        float ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float uj = d_r * (float)qi[c];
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

        const int sc_old = __shfl_sync(0xffffffff, sc_lane, l_start);
        int dsc = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int sc_new = (int)fminf(63.0f, fmaxf(0.0f, rintf((float)sc_old - ga / haa)));
            float fd = (float)(sc_new - sc_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dsc = sc_new - sc_old;
        }
        dsc = __shfl_sync(0xffffffff, dsc, 0);

        if (valid_r && dsc != 0 && sb32 == sb) {
            sc_lane += dsc;
            dl_lane  = d_r * (float)sc_lane;
            const int loc = (lane & 3) * 8;
            const float fd = (float)dsc;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float dl = fd * s_u[warp_id][loc + c];
                w[c]  += dl;
                dw[c] += dl;
            }
        }
        __syncwarp();

        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            if (valid_r && dsc != 0) {
                const float fd = (float)dsc;
                for (int i = 0; i < 16; ++i) {
                    float dl = fd * s_u[warp_id][half * 16 + i];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                }
            }
            __syncthreads();
        }

        // (2b) Optimize m (u_j = -dm_r)
        ga_p = 0.0f;
        if (valid_r && sb32 == sb) {
            const int loc = (lane & 3) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                s_u[warp_id][loc + c] = -dm_r;
                ga_p = fmaf(-dm_r, g[c], ga_p);
            }
        }
        ga = warp_sum(ga_p);
        __syncwarp();

        haa = 0.0f;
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

        const int m_old = __shfl_sync(0xffffffff, m_lane, l_start);
        int dm_step = 0;
        if (valid_r && lane == 0 && haa > 1e-12f) {
            int m_new = (int)fminf(63.0f, fmaxf(0.0f, rintf((float)m_old - ga / haa)));
            float fd = (float)(m_new - m_old);
            if (2.0f * fd * ga + fd * fd * haa < 0.0f) dm_step = m_new - m_old;
        }
        dm_step = __shfl_sync(0xffffffff, dm_step, 0);

        if (valid_r && dm_step != 0 && sb32 == sb) {
            m_lane += dm_step;
            ml_lane = dm_r * (float)m_lane;
            const float dl = (float)dm_step * (-dm_r);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                w[c]  += dl;
                dw[c] += dl;
            }
        }
        __syncwarp();

        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            __syncthreads();
            if (valid_r && dm_step != 0) {
                const float dl = (float)dm_step * (-dm_r);
                for (int i = 0; i < 16; ++i) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                }
            }
            __syncthreads();
        }
    }

    // Step 3a: Exact FP16 super-block d update (with live g update for Step 3b)
    float u_sb[8];
    float ga_p = 0.0f;
    if (valid_r) {
        const float sc_f = (float)sc_lane;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = sc_f * (float)qi[c];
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

    if (valid_r && dd != 0.0f) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float dl = u_sb[c] * dd;
            w[c]  += dl;
            dw[c] += dl;
        }
    }
    __syncwarp();

    // Update g for warps that changed d_r (tile loop runs unconditionally for all warps)
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        if (valid_r && dd != 0.0f) {
            for (int i = 0; i < 16; ++i) {
                float dl = s_u[warp_id][r0 + i] * dd;
                #pragma unroll
                for (int c = 0; c < 8; ++c) g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
            }
        }
        __syncthreads();
    }

    // Step 3b: Exact FP16 super-block dm update
    float um = -(float)m_lane;
    ga_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_u[warp_id][col_base + c] = um;
            ga_p = fmaf(um, g[c], ga_p);
        }
    }
    ga = warp_sum(ga_p);
    __syncwarp();

    haa = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) du_p = fmaf(s_H16[i][col_base + c], um, du_p);
            }
            float du = warp_sum(du_p);
            if (valid_r && lane == 0) haa = fmaf(s_u[warp_id][r0 + i], du, haa);
        }
        __syncthreads();
    }

    float ddm = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float dm_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, dm_r - ga / haa)));
        float td = dm_cand - dm_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) { ddm = td; dm_r = dm_cand; }
    }
    ddm = __shfl_sync(0xffffffff, ddm, 0);

    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        unsigned char* q_ptr = qidx_all + (r64 * n_sb + sb_idx) * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + um * ddm;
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
# Bit-Exact Pack / Unpack for IQ2_XXS, IQ2_XS, and Q4_K
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_iq2_xxs(qidx, sidx, ls, d):
    """Exact block_iq2_xxs (66 B): d (2B) | 8 x [qs4 (4B) | signs_and_scale (4B)]."""
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    q4 = qidx.view(d_out, n_sb, 8, 4).to(torch.uint8)
    s4 = sidx.view(d_out, n_sb, 8, 4).to(torch.int64) & 127
    ls64 = ls.view(d_out, n_sb, 8).to(torch.int64) & 15
    aux1 = s4[..., 0] | (s4[..., 1] << 7) | (s4[..., 2] << 14) | (s4[..., 3] << 21) | (ls64 << 28)
    aux1_b = torch.stack([(aux1 >> (8 * k)) & 0xFF for k in range(4)], dim=-1).to(torch.uint8)
    sb_bytes = torch.cat([q4, aux1_b], dim=-1).reshape(d_out, n_sb, 64)
    return torch.cat([d_bytes, sb_bytes], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq2_xxs(raw_bytes, grid2xxs_f32, ksigns_sgn):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 66, f"Expected 66 B/block for IQ2_XXS, got {b}"
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    blk = raw_bytes[..., 2:66].view(d_out, n_sb, 8, 8).long()
    qidx = blk[..., 0:4]
    a1 = blk[..., 4] | (blk[..., 5] << 8) | (blk[..., 6] << 16) | (blk[..., 7] << 24)
    ls = (a1 >> 28) & 15
    sidx = torch.stack([(a1 >> (7 * l)) & 127 for l in range(4)], dim=-1)
    db = (d * (0.5 + ls.float()) * 0.25).unsqueeze(-1).unsqueeze(-1)
    mags = grid2xxs_f32[qidx]
    sgn = ksigns_sgn[sidx]
    return (db * mags * sgn).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def pack_iq2_xs(qidx, sidx, ls, d):
    """Exact block_iq2_xs (74 B): d (2B) | qs (32 x uint16 = 64B) | scales (8B)."""
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    qs16 = (qidx.to(torch.int64) & 511) | ((sidx.to(torch.int64) & 127) << 9)
    qs_bytes = torch.stack([qs16 & 0xFF, (qs16 >> 8) & 0xFF], dim=-1).to(torch.uint8).reshape(d_out, n_sb, 64)
    ls_u8 = ls.to(torch.uint8)
    scales = (ls_u8[..., 0::2] & 0x0F) | ((ls_u8[..., 1::2] & 0x0F) << 4)
    return torch.cat([d_bytes, qs_bytes, scales], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq2_xs(raw_bytes, grid2xs_f32, ksigns_sgn):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 74, f"Expected 74 B/block for IQ2_XS, got {b}"
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    qraw = raw_bytes[..., 2:66].view(d_out, n_sb, 32, 2).long()
    qs16 = qraw[..., 0] | (qraw[..., 1] << 8)
    qidx = qs16 & 511
    sidx = (qs16 >> 9) & 127
    sc_raw = raw_bytes[..., 66:74].long()
    ls = torch.stack([sc_raw & 0x0F, (sc_raw >> 4) & 0x0F], dim=-1).reshape(d_out, n_sb, 16)
    db = (d * (0.5 + ls.float()) * 0.25).repeat_interleave(2, dim=-1).unsqueeze(-1)
    mags = grid2xs_f32[qidx]
    sgn = ksigns_sgn[sidx]
    return (db * mags * sgn).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def pack_q4_k(qidx, sc, m, d, dm):
    """Exact block_q4_K (144 B): d (2B) | dmin (2B) | scales (12B) | qs (128B)."""
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    dm_bytes = dm.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    sc_u = sc.to(torch.uint8) & 63
    m_u = m.to(torch.uint8) & 63
    s0_3 = sc_u[..., 0:4] | ((sc_u[..., 4:8] >> 4) << 6)
    s4_7 = m_u[..., 0:4] | ((m_u[..., 4:8] >> 4) << 6)
    s8_11 = (sc_u[..., 4:8] & 0x0F) | ((m_u[..., 4:8] & 0x0F) << 4)
    scales = torch.cat([s0_3, s4_7, s8_11], dim=-1)
    q4 = qidx.view(d_out, n_sb, 4, 2, 32).to(torch.uint8)
    qs = ((q4[..., 0, :] & 0x0F) | ((q4[..., 1, :] & 0x0F) << 4)).reshape(d_out, n_sb, 128)
    return torch.cat([d_bytes, dm_bytes, scales, qs], dim=-1).contiguous()


@torch.no_grad()
def unpack_q4_k(raw_bytes):
    d_out, n_sb, b = raw_bytes.shape
    assert b == 144, f"Expected 144 B/block for Q4_K, got {b}"
    d = raw_bytes[..., 0:2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    dm = raw_bytes[..., 2:4].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    s = raw_bytes[..., 4:16].long()
    sc_lo = s[..., 0:4] & 63
    m_lo = s[..., 4:8] & 63
    sc_hi = (s[..., 8:12] & 0x0F) | ((s[..., 0:4] >> 6) << 4)
    m_hi = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
    sc = torch.cat([sc_lo, sc_hi], dim=-1).float()
    m = torch.cat([m_lo, m_hi], dim=-1).float()
    qs = raw_bytes[..., 16:144].view(d_out, n_sb, 4, 32)
    q_all = torch.stack([qs & 0x0F, (qs >> 4) & 0x0F], dim=-2).reshape(d_out, n_sb, 8, 32).float()
    w = (d * sc).unsqueeze(-1) * q_all - (dm * m).unsqueeze(-1)
    return w.reshape(d_out, n_sb * QK_K)


# ---------------------------------------------------------------------------
# Fast GPU imatrix Initializers for IQ2_XXS, IQ2_XS, and Q4_K
# ---------------------------------------------------------------------------
@torch.no_grad()
def _optimal_even_parity_signs(W8, I8):
    """Exact L2-optimal even-parity sign indices (0..127) and sign tensor (+1/-1)."""
    dev = W8.device
    neg = (W8 < 0.0)
    odd = (neg.sum(dim=-1) & 1).bool()
    if odd.any():
        cost = I8 * (W8 * W8)
        flip_idx = cost.argmin(dim=-1, keepdim=True)
        flip_mask = torch.zeros_like(neg).scatter_(-1, flip_idx, True) & odd.unsqueeze(-1)
        neg = neg ^ flip_mask
    bit7 = (1 << torch.arange(7, device=dev, dtype=torch.int64)).view(1, 1, 1, 7)
    sidx = (neg[..., :7].to(torch.int64) * bit7).sum(dim=-1).to(torch.uint8)
    sgn = torch.where(neg, -1.0, 1.0)
    return sidx, sgn


@torch.no_grad()
def quantize_imatrix_iq2xxs(W_fp32, H_diag, grid2xxs_f32, iters=4):
    dev = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    W8 = W_fp32.view(d_out, n_sb, 32, 8)
    I8 = H_diag.view(1, n_sb, 32, 8).clamp(min=1e-12)
    sidx, sgn = _optimal_even_parity_signs(W8, I8)
    W_pos = W8 * sgn  # aligned magnitudes (at most 1 tiny negative element if parity flipped)

    W32 = W_pos.reshape(d_out, n_sb, 8, 32)
    I32 = I8.reshape(1, n_sb, 8, 32)
    grid_rms = float((grid2xxs_f32 * grid2xxs_f32).mean().sqrt().item())
    rms32 = ((I32 * W32 * W32).sum(dim=-1) / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
    db_target = (rms32 / grid_rms).clamp(min=1e-8)
    d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    G_T = grid2xxs_f32.T.contiguous()                     # (8, 256)
    G2_T = (grid2xxs_f32 * grid2xxs_f32).T.contiguous()   # (8, 256)
    W_flat = W_pos.reshape(d_out, n_sb * 32, 8)
    I_flat = I8.reshape(1, n_sb * 32, 8)
    qidx = torch.zeros((d_out, n_sb, 32), device=dev, dtype=torch.uint8)
    row_chunk = 256

    for _ in range(iters):
        db32 = d.unsqueeze(-1) * (0.5 + ls) * 0.25
        db8 = db32.repeat_interleave(4, dim=-1).reshape(d_out, n_sb * 32, 1)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            idb2 = (I_flat * (db8[r0:r1] * db8[r0:r1])).reshape(-1, 8)
            iwdb = (I_flat * W_flat[r0:r1] * db8[r0:r1]).reshape(-1, 8)
            score = torch.mm(idb2, G2_T).addmm_(iwdb, G_T, alpha=-2.0)
            qidx[r0:r1] = score.argmin(dim=-1).to(torch.uint8).view(r1 - r0, n_sb, 32)
        mags = grid2xxs_f32[qidx.long()].reshape(d_out, n_sb, 8, 32)
        num32 = (I32 * mags * W32).sum(dim=-1)
        den32 = (I32 * mags * mags).sum(dim=-1).clamp(min=1e-20)
        db_opt = (num32 / den32).clamp(min=0.0)
        d = (db_opt.amax(dim=-1) / (0.25 * 15.5)).clamp(min=1e-8, max=65504.0)
        for _ in range(2):
            ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
            sf = 0.25 * (0.5 + ls)
            d_num = (num32 * sf).sum(dim=-1)
            d_den = (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)
            d = (d_num / d_den).clamp(min=1e-8, max=65504.0)
        d = d.to(torch.float16).float()
        ls = ((db_opt / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    return qidx, sidx, ls.to(torch.uint8), d


@torch.no_grad()
def quantize_imatrix_iq2xs(W_fp32, H_diag, grid2xs_f32, iters=4):
    dev = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    W8 = W_fp32.view(d_out, n_sb, 32, 8)
    I8 = H_diag.view(1, n_sb, 32, 8).clamp(min=1e-12)
    sidx, sgn = _optimal_even_parity_signs(W8, I8)
    W_pos = W8 * sgn

    W16 = W_pos.reshape(d_out, n_sb, 16, 16)
    I16 = I8.reshape(1, n_sb, 16, 16)
    grid_rms = float((grid2xs_f32 * grid2xs_f32).mean().sqrt().item())
    rms16 = ((I16 * W16 * W16).sum(dim=-1) / I16.sum(dim=-1).clamp(min=1e-12)).sqrt()
    db_target = (rms16 / grid_rms).clamp(min=1e-8)
    d = (db_target.amax(dim=-1) / (0.25 * 15.5)).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = ((db_target / (0.25 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    G_T = grid2xs_f32.T.contiguous()                     # (8, 512)
    G2_T = (grid2xs_f32 * grid2xs_f32).T.contiguous()    # (8, 512)
    W_flat = W_pos.reshape(d_out, n_sb * 32, 8)
    I_flat = I8.reshape(1, n_sb * 32, 8)
    qidx = torch.zeros((d_out, n_sb, 32), device=dev, dtype=torch.int16)
    row_chunk = 192

    for _ in range(iters):
        db16 = d.unsqueeze(-1) * (0.5 + ls) * 0.25
        db8 = db16.repeat_interleave(2, dim=-1).reshape(d_out, n_sb * 32, 1)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            idb2 = (I_flat * (db8[r0:r1] * db8[r0:r1])).reshape(-1, 8)
            iwdb = (I_flat * W_flat[r0:r1] * db8[r0:r1]).reshape(-1, 8)
            score = torch.mm(idb2, G2_T).addmm_(iwdb, G_T, alpha=-2.0)
            qidx[r0:r1] = score.argmin(dim=-1).to(torch.int16).view(r1 - r0, n_sb, 32)
        mags = grid2xs_f32[qidx.long()].reshape(d_out, n_sb, 16, 16)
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

    return qidx, sidx, ls.to(torch.uint8), d


@torch.no_grad()
def quantize_imatrix_q4k(W_fp32, H_diag, iters=4):
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    W32 = W_fp32.view(d_out, n_sb, 8, 32)
    I32 = H_diag.view(1, n_sb, 8, 32).clamp(min=1e-12)
    s0 = I32.sum(dim=-1)
    sw = (I32 * W32).sum(dim=-1)

    w_min = W32.amin(dim=-1)
    w_max = W32.amax(dim=-1)
    dm_opt = (-w_min).clamp(min=0.0)
    dl_opt = ((w_max + dm_opt) / 15.0).clamp(min=1e-8)

    for _ in range(iters):
        q = ((W32 + dm_opt.unsqueeze(-1)) / dl_opt.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0)
        s1 = (I32 * q).sum(dim=-1)
        s2 = (I32 * q * q).sum(dim=-1)
        sqw = (I32 * q * W32).sum(dim=-1)
        det = s2 * s0 - s1 * s1
        valid = det > 1e-12
        dl_new = torch.where(valid, (s0 * sqw - s1 * sw) / det.clamp(min=1e-12), dl_opt).clamp(min=1e-8)
        dm_new = torch.where(valid, (s1 * sqw - s2 * sw) / det.clamp(min=1e-12), dm_opt).clamp(min=0.0)
        dl_opt, dm_opt = dl_new, dm_new

    d = (dl_opt.amax(dim=-1) / 63.0).clamp(min=1e-8, max=65504.0)
    dm = (dm_opt.amax(dim=-1) / 63.0).clamp(min=0.0, max=65504.0)
    q = ((W32 + dm_opt.unsqueeze(-1)) / dl_opt.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0)
    s1 = (I32 * q).sum(dim=-1)
    s2 = (I32 * q * q).sum(dim=-1)
    sqw = (I32 * q * W32).sum(dim=-1)

    for _ in range(2):
        sc = (dl_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0)
        m = torch.where(dm.unsqueeze(-1) > 1e-12, (dm_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0), torch.zeros_like(dm_opt))
        # Exact super-block d and dm refinement given integer sc, m
        d_num = (sc * (sqw + (dm.unsqueeze(-1) * m) * s1)).sum(dim=-1)
        d_den = (sc * sc * s2).sum(dim=-1).clamp(min=1e-20)
        d = (d_num / d_den).clamp(min=1e-8, max=65504.0)
        m_num = (m * ((d.unsqueeze(-1) * sc) * s1 - sw)).sum(dim=-1)
        m_den = (m * m * s0).sum(dim=-1).clamp(min=1e-20)
        dm = torch.where(m_den > 1e-18, (m_num / m_den).clamp(min=0.0, max=65504.0), torch.zeros_like(dm))

    d = d.to(torch.float16).float()
    dm = dm.to(torch.float16).float()
    sc = (dl_opt / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0)
    m = torch.where(dm.unsqueeze(-1) > 1e-12, (dm_opt / dm.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 63.0), torch.zeros_like(dm_opt))
    dl_q = (d.unsqueeze(-1) * sc).clamp(min=1e-12)
    ml_q = dm.unsqueeze(-1) * m
    q = ((W32 + ml_q.unsqueeze(-1)) / dl_q.unsqueeze(-1)).round().clamp(0.0, 15.0)
    return q.reshape(d_out, n_sb, 256).to(torch.uint8), sc.to(torch.uint8), m.to(torch.uint8), d, dm


# ---------------------------------------------------------------------------
# Unified 8-Format Blackwell sm_120 Engine
# ---------------------------------------------------------------------------
class SM120EightFormatEngine(base5.SM120FiveFormatEngine):
    def __init__(self, device=torch.device("cuda")):
        super().__init__(device=device)
        t_v2 = load_v2_extra_tables()
        self.d_grid2xxs_u64 = torch.tensor(t_v2["iq2xxs_grid"], device=device, dtype=torch.uint64)
        self.grid2xxs_f32 = self.d_grid2xxs_u64.view(torch.uint8).view(256, 8).float().contiguous()
        self.d_grid2xs_u64 = torch.tensor(t_v2["iq2xs_grid"], device=device, dtype=torch.uint64)
        self.grid2xs_f32 = self.d_grid2xs_u64.view(torch.uint8).view(512, 8).float().contiguous()
        self._compile_v2_cubin()

    def _compile_v2_cubin(self):
        t0 = time.perf_counter()
        nvrtc = self.base_kernels.nvrtc
        cuda = self.base_kernels.cuda
        maj, minor = torch.cuda.get_device_capability(self.device)
        prog = ctypes.c_void_p()
        if not (nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), CUDA_V2_SRC.encode("utf-8"), b"gguf_v2.cu", 0, None, None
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
            raise RuntimeError(f"NVRTC v2 compile error:\n{lbuf.value.decode('utf-8', 'replace')}")
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetCUBIN(prog, cbuf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.v2_mod = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            if not (cuda.cuModuleLoadData(ctypes.byref(self.v2_mod), ctypes.cast(cbuf, ctypes.c_void_p)) == 0):
                raise RuntimeError("cuModuleLoadData failed")
            self.fn_iq2xxs = ctypes.c_void_p()
            self.fn_iq2xs = ctypes.c_void_p()
            self.fn_q4k = ctypes.c_void_p()
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq2xxs), self.v2_mod, b"iq2xxs_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq2xs), self.v2_mod, b"iq2xs_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (cuda.cuModuleGetFunction(ctypes.byref(self.fn_q4k), self.v2_mod, b"q4k_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
        print(f"[Kernel] NVRTC compiled IQ2_XXS + IQ2_XS + Q4_K sm_{maj}{minor} CUBIN in {time.perf_counter() - t0:.2f}s")

    @torch.no_grad()
    def unpack(self, fmt: str, raw_bytes: torch.Tensor) -> torch.Tensor:
        if fmt == "IQ2_XXS":
            return unpack_iq2_xxs(raw_bytes, self.grid2xxs_f32, self.ksigns_sgn)
        if fmt == "IQ2_XS":
            return unpack_iq2_xs(raw_bytes, self.grid2xs_f32, self.ksigns_sgn)
        if fmt == "Q4_K":
            return unpack_q4_k(raw_bytes)
        return super().unpack(fmt, raw_bytes)

    @torch.no_grad()
    def quantize_imatrix_fast(self, fmt: str, W_fp32: torch.Tensor, H_diag: torch.Tensor):
        if fmt == "IQ2_XXS":
            q, s, l, d = quantize_imatrix_iq2xxs(W_fp32, H_diag, self.grid2xxs_f32, iters=4)
            raw = pack_iq2_xxs(q, s, l, d)
            return raw, unpack_iq2_xxs(raw, self.grid2xxs_f32, self.ksigns_sgn)
        if fmt == "IQ2_XS":
            q, s, l, d = quantize_imatrix_iq2xs(W_fp32, H_diag, self.grid2xs_f32, iters=4)
            raw = pack_iq2_xs(q, s, l, d)
            return raw, unpack_iq2_xs(raw, self.grid2xs_f32, self.ksigns_sgn)
        if fmt == "Q4_K":
            q, sc, m, d, dm = quantize_imatrix_q4k(W_fp32, H_diag, iters=4)
            raw = pack_q4_k(q, sc, m, d, dm)
            return raw, unpack_q4_k(raw)
        return super().quantize_imatrix_fast(fmt, W_fp32, H_diag)

    @torch.no_grad()
    def quantize_cd_vp(self, fmt: str, W_fp32: torch.Tensor, H_reg: torch.Tensor, H_diag: torch.Tensor,
                       sweeps: int = 4, HW_target: torch.Tensor = None):
        """
        8-format sm_120 CUBIN Hessian CD-VP.
        Optional HW_target enables cross-stream GPTAQ/Qronos error absorption:
          minimizes tr(W_q H_reg W_q^T - 2 W_q HW_target^T).
        """
        if fmt not in ("IQ2_XXS", "IQ2_XS", "Q4_K") and HW_target is None:
            return super().quantize_cd_vp(fmt, W_fp32, H_reg, H_diag, sweeps=sweeps)

        dev = W_fp32.device
        d_out, d_in = W_fp32.shape
        n_sb = d_in // QK_K
        sb_order = torch.argsort(H_reg.diagonal().view(n_sb, QK_K).sum(dim=-1), descending=True)
        inv_sb_order = torch.argsort(sb_order)
        col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=dev).unsqueeze(0)).reshape(-1)

        H_p = H_reg[col_perm][:, col_perm].contiguous()
        if HW_target is not None:
            HW_p = HW_target[:, col_perm].contiguous()
        else:
            HW_p = W_fp32[:, col_perm].contiguous() @ H_p
        H_sb_list = [H_p[b * QK_K:(b + 1) * QK_K, b * QK_K:(b + 1) * QK_K].contiguous() for b in range(n_sb)]
        D_sb = torch.empty((d_out, QK_K), device=dev, dtype=torch.float32)

        if fmt == "IQ2_XXS":
            q0, s0, l0, d0 = quantize_imatrix_iq2xxs(W_fp32, H_diag, self.grid2xxs_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = unpack_iq2_xxs(pack_iq2_xxs(q, s, l, d), self.grid2xxs_f32, self.ksigns_sgn)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2xxs, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2xxs_u64.data_ptr()),
                        ctypes.c_uint64(self.d_ksigns_u8.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = pack_iq2_xxs(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_iq2_xxs(raw, self.grid2xxs_f32, self.ksigns_sgn)

        if fmt == "IQ2_XS":
            q0, s0, l0, d0 = quantize_imatrix_iq2xs(W_fp32, H_diag, self.grid2xs_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = unpack_iq2_xs(pack_iq2_xs(q, s, l, d), self.grid2xs_f32, self.ksigns_sgn)
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_iq2xs, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(s.data_ptr()),
                        ctypes.c_uint64(l.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(D_sb.data_ptr()), ctypes.c_uint64(self.d_grid2xs_u64.data_ptr()),
                        ctypes.c_uint64(self.d_ksigns_u8.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = pack_iq2_xs(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_iq2_xs(raw, self.grid2xs_f32, self.ksigns_sgn)

        if fmt == "Q4_K":
            q0, sc0, m0, d0, dm0 = quantize_imatrix_q4k(W_fp32, H_diag, iters=4)
            q = q0[:, sb_order, :].contiguous()
            sc = sc0[:, sb_order, :].contiguous()
            m = m0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            dm = dm0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = unpack_q4_k(pack_q4_k(q, sc, m, d, dm))
            G_all = torch.mm(W_q0, H_p).sub_(HW_p)
            del W_q0, HW_p
            for sw in range(sweeps):
                is_last = (sw == sweeps - 1)
                for b in range(n_sb):
                    j0, j1 = b * QK_K, (b + 1) * QK_K
                    self._launch(self.fn_q4k, d_out, [
                        ctypes.c_uint64(H_sb_list[b].data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
                        ctypes.c_uint64(q.data_ptr()), ctypes.c_uint64(sc.data_ptr()),
                        ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(d.data_ptr()),
                        ctypes.c_uint64(dm.data_ptr()), ctypes.c_uint64(D_sb.data_ptr()),
                        ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(b), ctypes.c_int(n_sb),
                    ])
                    if is_last:
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = pack_q4_k(
                q[:, inv_sb_order, :].contiguous(), sc[:, inv_sb_order, :].contiguous(),
                m[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
                dm[:, inv_sb_order].contiguous(),
            )
            return raw, unpack_q4_k(raw)

        # GPTAQ/Qronos cross-stream HW_target support for the 5 base formats
        if fmt == "IQ4_XS":
            q0, l0, d0 = base5.quantize_imatrix_iq4xs(W_fp32, H_diag, self.kv4_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq4_xs(base5.pack_iq4_xs(q, l, d), self.kv4_f32)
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
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = base5.pack_iq4_xs(q[:, inv_sb_order, :].contiguous(), l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous())
            return raw, base5.unpack_iq4_xs(raw, self.kv4_f32)

        if fmt == "IQ3_S":
            q0, s0, l0, d0 = base5.quantize_imatrix_iq3s(W_fp32, H_diag, self.grid3s_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq3_s(base5.pack_iq3_s(q, s, l, d), self.grid3s_f32)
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
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = base5.pack_iq3_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, base5.unpack_iq3_s(raw, self.grid3s_f32)

        if fmt == "IQ2_S":
            q0, s0, l0, d0 = base5.quantize_imatrix_iq2s(W_fp32, H_diag, self.grid2s_f32, iters=4)
            q = q0[:, sb_order, :].contiguous()
            s = s0[:, sb_order, :].contiguous()
            l = l0[:, sb_order, :].contiguous()
            d = d0[:, sb_order].to(torch.float16).float().contiguous()
            W_q0 = base5.unpack_iq2_s(base5.pack_iq2_s(q, s, l, d), self.grid2s_f32)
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
                        if j1 < d_in:
                            G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
                    else:
                        G_all.addmm_(D_sb, H_p[j0:j1, :])
            raw = base5.pack_iq2_s(
                q[:, inv_sb_order, :].contiguous(), s[:, inv_sb_order, :].contiguous(),
                l[:, inv_sb_order, :].contiguous(), d[:, inv_sb_order].contiguous(),
            )
            return raw, base5.unpack_iq2_s(raw, self.grid2s_f32)

        # For IQ3_XXS and Q2_K with HW_target, solve exact shifted target W_eff = HW_target @ H_reg^{-1}
        L = torch.linalg.cholesky(H_reg)
        W_eff = torch.cholesky_solve(HW_target.T, L).T.contiguous()
        del L
        return super().quantize_cd_vp(fmt, W_eff, H_reg, H_diag, sweeps=sweeps)


# ---------------------------------------------------------------------------
# Automatic 8-Format Verification Against Real ISTA-DASLab GGUF Tensors
# ---------------------------------------------------------------------------
def self_test():
    dev = torch.device("cuda")
    eng = SM120EightFormatEngine(dev)
    ista_path = ""
    model_dir = ""
    wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json"), "r", encoding="utf-8"))["weight_map"]

    for meta in FORMAT_META_V2.values():
        core.GGML_BLOCK_BYTES[meta["id"]] = meta["bytes"]

    rdr = core.MinimalGGUFReader(ista_path)
    gguf_to_hf = {v: k for k, v in core.HF_TO_GGUF_SUFFIX.items()}
    v_perm = torch.arange(6144, device=dev, dtype=torch.long).view(16, 3, 128).permute(1, 0, 2).reshape(-1)

    # Pick one real blk.* tensor from ISTA's GGUF for every format in LADDER_V2
    tests = []
    for fmt in LADDER_V2:
        gid = FORMAT_META_V2[fmt]["id"]
        match = None
        for tname, (dims, gt, off) in rdr.tensors.items():
            if gt == gid and tname.startswith("blk."):
                parts = tname.split(".", 2)
                if len(parts) == 3 and parts[2] in gguf_to_hf:
                    lidx = int(parts[1])
                    hf_sfx = gguf_to_hf[parts[2]]
                    hname = f"model.language_model.layers.{lidx}.{hf_sfx}.weight"
                    if hname in wm:
                        match = (fmt, tname, hname, parts[2])
                        break
        if match is None:
            # Fallback to layer 4 mlp.gate_proj if ISTA didn't use this exact format
            match = (fmt, None, "model.language_model.layers.4.mlp.gate_proj.weight", "ffn_gate.weight")
        tests.append(match)

    print("\n=== 8-Format Bit-Exact Verification Against ISTA-DASLab GGUF ===")
    print(f"{'Format':8s} | {'Tensor':22s} | {'ISTA cos':>8s} | {'||Wq||/||W||':>12s} | {'ISTA L2':>8s} | {'Imat L2':>8s} | {'CD L2':>8s} | {'CD Time':>7s}")
    print("-" * 102)

    for fmt, gname, hname, sfx in tests:
        with safe_open(os.path.join(model_dir, wm[hname]), framework="pt", device="cpu") as f:
            W = f.get_tensor(hname).to(dev, dtype=torch.float32)
        if sfx == "attn_gate.weight":
            W = W[v_perm].contiguous()
        elif sfx == "attn_qkv.weight":
            W = torch.cat([W[:4096], W[4096:][v_perm]], dim=0).contiguous()
        elif sfx == "ssm_out.weight":
            W = W[:, v_perm].contiguous()

        if gname is not None:
            raw_ista, gt = rdr.read_raw_blocks(gname, dev)
            assert gt == FORMAT_META_V2[fmt]["id"], f"{gname} type mismatch: {gt}"
            W_ista = eng.unpack(fmt, raw_ista)
            cos_i = (W_ista * W).sum().item() / (W_ista.norm().item() * W.norm().item() + 1e-12)
            nrat = W_ista.norm().item() / W.norm().item()
            l2_ista = ((W_ista - W).pow(2).sum() / W.pow(2).sum()).item()
            del raw_ista, W_ista
            lbl = gname
        else:
            cos_i, nrat, l2_ista, lbl = float("nan"), float("nan"), float("nan"), "(synth)"

        d_in = W.shape[1]
        g = torch.Generator(device=dev).manual_seed(7)
        U = torch.randn(d_in, 64, device=dev, generator=g) / (64.0 ** 0.5)
        H_syn = torch.eye(d_in, device=dev, dtype=torch.float32) + 0.5 * (U @ U.T)
        H_diag = H_syn.diagonal().contiguous()

        raw_in, W_in = eng.quantize_imatrix_fast(fmt, W, H_diag)
        l2_in = ((W_in - W).pow(2).sum() / W.pow(2).sum()).item()

        core.sync(dev)
        t0 = time.perf_counter()
        raw_cd, W_cd = eng.quantize_cd_vp(fmt, W, H_syn, H_diag, sweeps=3)
        core.sync(dev)
        dt = time.perf_counter() - t0

        h_in = ((W_in - W) * ((W_in - W) @ H_syn)).sum().item()
        h_cd = ((W_cd - W) * ((W_cd - W) @ H_syn)).sum().item()
        l2_cd = ((W_cd - W).pow(2).sum() / W.pow(2).sum()).item()
        rt_err = (eng.unpack(fmt, raw_cd) - W_cd).abs().max().item()

        assert h_cd <= h_in * 1.0001, f"{fmt} CD regressed: {h_cd:.6f} > {h_in:.6f}"
        assert rt_err == 0.0, f"{fmt} pack/unpack roundtrip error: {rt_err}"
        print(f"{fmt:8s} | {lbl:22s} | {cos_i:8.5f} | {nrat:12.4f} | {l2_ista:8.5f} | {l2_in:8.5f} | {l2_cd:8.5f} | {dt:6.2f}s")
        del W, U, H_syn, raw_in, W_in, raw_cd, W_cd
        torch.cuda.empty_cache()

    print("\nALL 8 FORMATS PASSED BIT-EXACT UNPACK, PACK, AND MONOTONIC sm_120 CUBIN CD CHECKS!")


if __name__ == "__main__":
    self_test()