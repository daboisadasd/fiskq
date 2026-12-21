import argparse
import copy
import ctypes
import glob
import json
import os
import re
import struct
import sys
import time
import urllib.request
from collections import defaultdict

import torch
import torch.nn as nn
from safetensors import safe_open
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)

torch.set_float32_matmul_precision("high")
QK_K = 256
SUB_SIZE = 16
N_SUB = QK_K // SUB_SIZE  # 16


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Fetch & Cache Exact llama.cpp iq3xxs_grid[256] + ksigns_iq2xs[128]
# ---------------------------------------------------------------------------
def load_iq3xxs_tables(cache_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "iq3xxs_tables.json")):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["iq3xxs_grid"], data["ksigns_iq2xs"]

    url = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h"
    print(f"[Tables] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_text = resp.read().decode("utf-8", errors="ignore")

    text = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)

    def extract_table(name, expected_lens):
        m = re.search(rf"GGML_TABLE_BEGIN\s*\([^)]*\b{name}\b[^)]*\)(.*?)GGML_TABLE_END", text, re.S)
        if not m:
            m = re.search(rf"\b{name}\s*\[[^\]]*\]\s*=\s*\{{([^}}]+)\}}", text, re.S)
        if not m:
            return None
        body = re.sub(r"^\s*#[^\n]*", "", m.group(1), flags=re.M)
        vals = [int(tok, 0) for tok in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", body)]
        return vals if len(vals) in expected_lens else None

    grid = extract_table("iq3xxs_grid", (256, 1024))
    if grid is None:
        raise RuntimeError("Could not extract iq3xxs_grid from ggml-common.h")
    if len(grid) == 1024:
        grid = [
            grid[4 * i] | (grid[4 * i + 1] << 8) | (grid[4 * i + 2] << 16) | (grid[4 * i + 3] << 24)
            for i in range(256)
        ]

    ksigns = extract_table("ksigns_iq2xs", (128,))
    if ksigns is None:
        ksigns = [i | ((bin(i).count("1") & 1) << 7) for i in range(128)]

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"iq3xxs_grid": grid, "ksigns_iq2xs": ksigns}, f)
    print(f"[Tables] Cached exact iq3xxs_grid[256] + ksigns_iq2xs[128] to {cache_path}")
    return grid, ksigns

# ---------------------------------------------------------------------------
# Minimal Pure-Python GGUF v3 Tensor Reader (Zero External Dependencies)
# ---------------------------------------------------------------------------
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 29: "IQ1_M", 30: "BF16",
}
GGML_BLOCK_BYTES = {10: 84, 18: 98}  # Q2_K, IQ3_XXS (both QK_K=256)

HF_TO_GGUF_SUFFIX = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}


class MinimalGGUFReader:
    def __init__(self, path: str):
        self.path = path
        self.tensors = {}
        self.alignment = 32
        self._parse_header()

    @staticmethod
    def _read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _read_val(cls, f, vtype):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if vtype in fmt:
            sz = struct.calcsize(fmt[vtype])
            return struct.unpack(fmt[vtype], f.read(sz))[0]
        if vtype == 8:
            return cls._read_str(f)
        if vtype == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in fmt:
                f.seek(n * struct.calcsize(fmt[et]), os.SEEK_CUR)
                return None
            for _ in range(n):
                cls._read_val(f, et)
            return None
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

    def _parse_header(self):
        with open(self.path, "rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF", f"Not a GGUF file: {magic}"
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                key = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                val = self._read_val(f, vt)
                if key == "general.alignment" and isinstance(val, int):
                    self.alignment = val
            for _ in range(n_tensors):
                name = self._read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                gtype, offset = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (dims, gtype, offset)
            pos = f.tell()
            rem = pos % self.alignment
            self.data_start = pos if rem == 0 else pos + (self.alignment - rem)

    def read_raw_blocks(self, name: str, device):
        if name not in self.tensors:
            return None, None
        dims, gtype, offset = self.tensors[name]
        if gtype not in GGML_BLOCK_BYTES:
            return None, gtype
        d_in, d_out = int(dims[0]), int(dims[1])
        n_sb = d_in // QK_K
        bpb = GGML_BLOCK_BYTES[gtype]
        nbytes = d_out * n_sb * bpb
        with open(self.path, "rb") as f:
            f.seek(self.data_start + offset)
            buf = bytearray(f.read(nbytes))
        raw = torch.frombuffer(buf, dtype=torch.uint8).view(d_out, n_sb, bpb).to(device)
        return raw, gtype


# ---------------------------------------------------------------------------
# Pure NVRTC Blackwell sm_120 CUDA Kernels (Zero-Copy Strided Q2_K + IQ3_XXS)
# ---------------------------------------------------------------------------
CUDA_KERNELS_SRC = r"""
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

__device__ __forceinline__ void solve_2x2(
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

// ===========================================================================
// 1. Zero-Copy Strided Q2_K Super-Block CD Kernel
// ===========================================================================
extern "C" __global__ void q2k_superblock_cd_strided(
    const float* __restrict__ H_sb,     // (256, 256)
    const float* __restrict__ G_all,    // (d_out, d_in) read at col_off
    float* __restrict__ Q_all,          // (d_out, d_in) in-place at col_off
    float* __restrict__ sc_all,         // (d_out, n_sb, 16) in-place at sb_idx
    float* __restrict__ m_all,          // (d_out, n_sb, 16) in-place at sb_idx
    float* __restrict__ d_all,          // (d_out, n_sb)     in-place at sb_idx
    float* __restrict__ dmin_all,       // (d_out, n_sb)     in-place at sb_idx
    float* __restrict__ D_out,          // (d_out, 256) contiguous output delta
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ float s_v[WARPS][256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * WARPS + warp_id;
    const bool valid_r = (r < d_out);
    const long long r64 = (long long)r;
    const long long col_off = (long long)sb_idx * 256;

    const int sb_j = lane >> 1;
    const int col_base = lane * 8;

    float g[8], q[8], dw[8];
    float sc_lane = 0.0f, m_lane = 0.0f;
    float d_r = 0.0f, dmin_r = 0.0f;

    if (valid_r) {
        const float* g_ptr = G_all + r64 * d_in + col_off + col_base;
        const float* q_ptr = Q_all + r64 * d_in + col_off + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            g[c] = g_ptr[c];
            q[c] = q_ptr[c];
            dw[c] = 0.0f;
        }
        long long sc_off = (r64 * n_sb + sb_idx) * 16 + sb_j;
        sc_lane = sc_all[sc_off];
        m_lane  = m_all[sc_off];
        d_r     = d_all[r64 * n_sb + sb_idx];
        dmin_r  = dmin_all[r64 * n_sb + sb_idx];
    }

    // Step 1: Exact 256-col Q in {0,1,2,3} CD
    float s_eff = d_r * sc_lane;
    float inv_s_eff = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;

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
            if (valid_r && lane == owner && inv_s_eff > 0.0f) {
                float h_kk = s_H16[i][k];
                if (h_kk > 1e-12f) {
                    float q_old = q[off];
                    float q_new = fminf(3.0f, fmaxf(0.0f, rintf(q_old - g[off] * (inv_s_eff / h_kk))));
                    if (q_new != q_old) {
                        float cand_d = (q_new - q_old) * s_eff;
                        if (cand_d * (2.0f * g[off] + cand_d * h_kk) < 0.0f) {
                            delta = cand_d;
                            q[off] = q_new;
                            dw[off] += delta;
                        }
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

    // Step 2: Exact 4-bit (sc_j, m_j) in {0..15} 4-corner solve
    for (int sj = 0; sj < 16; ++sj) {
        const int c0 = sj * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_H16[i][tid] = H_sb[(c0 + i) * 256 + tid];
        }
        __syncthreads();

        const int l0 = sj * 2;
        if (valid_r && (lane == l0 || lane == l0 + 1)) {
            int base_loc = (lane & 1) * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                s_u[warp_id][base_loc + c] = q[c] * d_r;
                s_v[warp_id][base_loc + c] = g[c];
            }
        }
        __syncwarp();

        float haa_p = 0.0f, hbb_p = 0.0f, hab_p = 0.0f, ga_p = 0.0f, gb_p = 0.0f;
        if (valid_r && lane < 16) {
            float ui = s_u[warp_id][lane];
            float gi = s_v[warp_id][lane];
            float hui = 0.0f, hvi = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                float h = s_H16[lane][c0 + m];
                hui = fmaf(h, s_u[warp_id][m], hui);
                hvi = fmaf(h, dmin_r, hvi);
            }
            haa_p = ui * hui;
            hbb_p = dmin_r * hvi;
            hab_p = -ui * hvi;
            ga_p  = ui * gi;
            gb_p  = -dmin_r * gi;
        }

        float haa = warp_sum(haa_p);
        float hbb = warp_sum(hbb_p);
        float hab = warp_sum(hab_p);
        float ga  = warp_sum(ga_p);
        float gb  = warp_sum(gb_p);

        float sc_old = __shfl_sync(0xffffffff, sc_lane, l0);
        float m_old  = __shfl_sync(0xffffffff, m_lane,  l0);

        float best_da = 0.0f, best_db = 0.0f;
        if (valid_r && lane == 0) {
            float da_c, db_c;
            solve_2x2(ga, gb, haa, hbb, hab, da_c, db_c);
            float sc_u = sc_old + da_c;
            float m_u  = m_old  + db_c;
            float sc_t = fminf(15.0f, fmaxf(0.0f, sc_u));
            float m_t  = fminf(15.0f, fmaxf(0.0f, m_u));
            float sc_cands[2] = { floorf(sc_t), ceilf(sc_t) };
            float m_cands[2]  = { floorf(m_t),  ceilf(m_t)  };
            float best_dL = 0.0f;
            for (int a = 0; a < 2; ++a) {
                float da = sc_cands[a] - sc_old;
                for (int b = 0; b < 2; ++b) {
                    float db = m_cands[b] - m_old;
                    float dL = 2.0f * (da * ga + db * gb) + da * da * haa + 2.0f * da * db * hab + db * db * hbb;
                    if (dL < best_dL) { best_dL = dL; best_da = da; best_db = db; }
                }
            }
            // Constrained boundary re-solve when 2x2 optimum hits [0, 15] box
            if (sc_u != sc_t && hbb > 1e-12f) {
                float da = sc_t - sc_old;
                float m_b = fminf(15.0f, fmaxf(0.0f, m_old - (gb + hab * da) / hbb));
                float mbc[2] = { floorf(m_b), ceilf(m_b) };
                for (int b = 0; b < 2; ++b) {
                    float db = mbc[b] - m_old;
                    float dL = 2.0f * (da * ga + db * gb) + da * da * haa + 2.0f * da * db * hab + db * db * hbb;
                    if (dL < best_dL) { best_dL = dL; best_da = da; best_db = db; }
                }
            }
            if (m_u != m_t && haa > 1e-12f) {
                float db = m_t - m_old;
                float sc_b = fminf(15.0f, fmaxf(0.0f, sc_old - (ga + hab * db) / haa));
                float sbc[2] = { floorf(sc_b), ceilf(sc_b) };
                for (int a = 0; a < 2; ++a) {
                    float da = sbc[a] - sc_old;
                    float dL = 2.0f * (da * ga + db * gb) + da * da * haa + 2.0f * da * db * hab + db * db * hbb;
                    if (dL < best_dL) { best_dL = dL; best_da = da; best_db = db; }
                }
            }
        }
        best_da = __shfl_sync(0xffffffff, best_da, 0);
        best_db = __shfl_sync(0xffffffff, best_db, 0);

        if (valid_r && (best_da != 0.0f || best_db != 0.0f)) {
            if (lane == l0 || lane == l0 + 1) {
                sc_lane += best_da;
                m_lane  += best_db;
                int base_loc = (lane & 1) * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float dwi = q[c] * d_r * best_da - dmin_r * best_db;
                    dw[c] += dwi;
                    s_u[warp_id][base_loc + c] = dwi;
                }
            }
            __syncwarp();
            for (int i = 0; i < 16; ++i) {
                float dwi = s_u[warp_id][i];
                if (dwi != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        g[c] = fmaf(s_H16[i][col_base + c], dwi, g[c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Exact FP16 super-block (d, dmin) solve
    float u_sb[8], v_sb[8];
    float ga_p = 0.0f, gb_p = 0.0f;
    if (valid_r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            u_sb[c] = q[c] * sc_lane;
            v_sb[c] = m_lane;
            s_u[warp_id][col_base + c] = u_sb[c];
            s_v[warp_id][col_base + c] = v_sb[c];
            ga_p = fmaf(u_sb[c], g[c], ga_p);
            gb_p = fmaf(-v_sb[c], g[c], gb_p);
        }
    }
    float ga = warp_sum(ga_p);
    float gb = warp_sum(gb_p);
    __syncwarp();

    float haa = 0.0f, hbb = 0.0f, hab = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        }
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f, dv_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float h = s_H16[i][col_base + c];
                    du_p = fmaf(h, u_sb[c], du_p);
                    dv_p = fmaf(h, v_sb[c], dv_p);
                }
            }
            float du = warp_sum(du_p);
            float dv = warp_sum(dv_p);
            if (valid_r && lane == 0) {
                float ur = s_u[warp_id][r0 + i];
                float vr = s_v[warp_id][r0 + i];
                haa = fmaf(ur, du, haa);
                hbb = fmaf(vr, dv, hbb);
                hab = fmaf(-ur, dv, hab);
            }
        }
        __syncthreads();
    }

    float dd = 0.0f, ddm = 0.0f;
    if (valid_r && lane == 0) {
        float dd_c, ddm_c;
        solve_2x2(ga, gb, haa, hbb, hab, dd_c, ddm_c);
        float d_u = d_r + dd_c;
        float m_u = dmin_r + ddm_c;
        float d_cl = fminf(65504.0f, fmaxf(0.0f, d_u));
        float m_cl = fminf(65504.0f, fmaxf(0.0f, m_u));
        float best_dL = 0.0f;
        float best_d = d_r, best_m = dmin_r;
        auto eval_pair = [&](float dc, float mc) {
            float d_q = round_fp16(fminf(65504.0f, fmaxf(0.0f, dc)));
            float m_q = round_fp16(fminf(65504.0f, fmaxf(0.0f, mc)));
            float td = d_q - d_r, tdm = m_q - dmin_r;
            float dL = 2.0f * (td * ga + tdm * gb) + td * td * haa + 2.0f * td * tdm * hab + tdm * tdm * hbb;
            if (dL < best_dL) { best_dL = dL; best_d = d_q; best_m = m_q; }
        };
        eval_pair(d_cl, m_cl);
        if (d_u != d_cl && hbb > 1e-12f) {
            float td = d_cl - d_r;
            eval_pair(d_cl, dmin_r - (gb + hab * td) / hbb);
        }
        if (m_u != m_cl && haa > 1e-12f) {
            float tdm = m_cl - dmin_r;
            eval_pair(d_r - (ga + hab * tdm) / haa, m_cl);
        }
        if (haa > 1e-12f) eval_pair(d_r - ga / haa, dmin_r);
        if (hbb > 1e-12f) eval_pair(d_r, dmin_r - gb / hbb);
        if (best_dL < 0.0f) { dd = best_d - d_r; ddm = best_m - dmin_r; d_r = best_d; dmin_r = best_m; }
    }
    dd  = __shfl_sync(0xffffffff, dd,  0);
    ddm = __shfl_sync(0xffffffff, ddm, 0);

    if (valid_r) {
        float* q_ptr = Q_all + r64 * d_in + col_off + col_base;
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_ptr[c] = q[c];
            d_ptr[c] = dw[c] + u_sb[c] * dd - v_sb[c] * ddm;
        }
        if ((lane & 1) == 0) {
            long long sc_off = (r64 * n_sb + sb_idx) * 16 + sb_j;
            sc_all[sc_off] = sc_lane;
            m_all[sc_off]  = m_lane;
        }
        if (lane == 0) {
            d_all[r64 * n_sb + sb_idx]    = d_r;
            dmin_all[r64 * n_sb + sb_idx] = dmin_r;
        }
    }
}

// ===========================================================================
// 2. Zero-Copy Strided IQ3_XXS Super-Block Exact Lattice+Sign+Scale Kernel
//    1 lane = 8 weights = 1 ksigns_iq2xs group = 2 iq3xxs_grid quads
//    4 lanes = 32 weights = 1 ls (4-bit) sub-block
// ===========================================================================
extern "C" __global__ void iq3xxs_superblock_cd_strided(
    const float* __restrict__ H_sb,          // (256, 256)
    const float* __restrict__ G_all,         // (d_out, d_in) read at sb_idx*256
    unsigned char* __restrict__ qidx_all,    // (d_out, n_sb, 64) in-place
    unsigned char* __restrict__ sidx_all,    // (d_out, n_sb, 32) in-place (0..127)
    unsigned char* __restrict__ ls_all,      // (d_out, n_sb, 8)  in-place (0..15)
    float* __restrict__ d_all,               // (d_out, n_sb)     in-place (fp16-rounded)
    float* __restrict__ D_out,               // (d_out, 256)      contiguous output delta
    const unsigned int* __restrict__ d_grid, // (256,) packed uint32 iq3xxs_grid
    const unsigned char* __restrict__ d_ksigns, // (128,) ksigns_iq2xs
    int d_out, int d_in, int sb_idx, int n_sb
) {
    __shared__ float s_H16[16][256];
    __shared__ float s_u[WARPS][256];
    __shared__ unsigned char s_grid[256][4];
    __shared__ unsigned char s_ksigns[128];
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

    // Load exact llama.cpp tables into SMEM once
    unsigned int gp = d_grid[tid];
    s_grid[tid][0] = (unsigned char)(gp & 0xFFu);
    s_grid[tid][1] = (unsigned char)((gp >> 8) & 0xFFu);
    s_grid[tid][2] = (unsigned char)((gp >> 16) & 0xFFu);
    s_grid[tid][3] = (unsigned char)((gp >> 24) & 0xFFu);
    if (tid < 128) s_ksigns[tid] = d_ksigns[tid];
    __syncthreads();

    const int sb32 = lane >> 2;  // 0..7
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

    // -----------------------------------------------------------------------
    // Step 1: 16 tiles x 2 groups of 8 cols:
    //   (a) Exact 128-entry 8x8 Hessian even-parity sign search (4/lane)
    //   (b) Exact 256-entry 4x4 Hessian lattice search for both quads (8/lane)
    // -----------------------------------------------------------------------
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        }
        __syncthreads();

        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int owner = tile * 2 + g_loc;
            const int base  = owner * 8;
            const int rloc  = g_loc * 8;

            float db_grp = __shfl_sync(0xffffffff, db_lane, owner);

            // --- (a) Exact 128-codeword 8x8 Hessian sign optimization ---
            if (valid_r && lane == owner) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_bufA[warp_id][j] = g[j];
                    s_bufB[warp_id][j] = w[j];
                    s_bufC[warp_id][j] = cmag[j];
                }
            }
            __syncwarp();

            // Zeroed-out gradient g0[j] = g_old[j] - (H_8x8 @ w_old)[j]
            float g0_j = 0.0f;
            if (valid_r && lane < 8) {
                float hw = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    hw = fmaf(s_H16[rloc + lane][base + m], s_bufB[warp_id][m], hw);
                }
                g0_j = s_bufA[warp_id][lane] - hw;
            }
            __syncwarp();
            if (valid_r && lane < 8) {
                s_bufA[warp_id][lane] = g0_j;
            }
            __syncwarp();

            float best_sc = 1e30f;
            int best_sidx = 0;
            if (valid_r && db_grp > 1e-12f) {
                for (int t = 0; t < 4; ++t) {
                    int cand = lane * 4 + t;
                    unsigned char mask = s_ksigns[cand];
                    float v[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v[j] = db_grp * s_bufC[warp_id][j] * (((mask >> j) & 1) ? -1.0f : 1.0f);
                    }
                    float sc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float hv = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            hv = fmaf(s_H16[rloc + j][base + m], v[m], hv);
                        }
                        sc = fmaf(v[j], fmaf(2.0f, s_bufA[warp_id][j], hv), sc);
                    }
                    if (sc < best_sc) { best_sc = sc; best_sidx = cand; }
                }
            }
            warp_argmin(best_sc, best_sidx);

            int s_changed = 0;
            if (valid_r && lane == owner && db_grp > 1e-12f && best_sidx != sidx) {
                sidx = best_sidx;
                unsigned char mask = s_ksigns[sidx];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float ns = ((mask >> j) & 1) ? -1.0f : 1.0f;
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
            if (valid_r && s_changed) {
                __syncwarp();
                for (int j = 0; j < 8; ++j) {
                    float dl = s_bufB[warp_id][j];
                    if (dl != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            g[c] = fmaf(s_H16[rloc + j][col_base + c], dl, g[c]);
                        }
                    }
                }
            }
            __syncwarp();

            // --- (b) Exact 256-codeword 4x4 Hessian lattice search (2 quads) ---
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
                if (valid_r && lane < 4) {
                    s_bufA[warp_id][4 + lane] = g0q;
                }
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
                    for (int t = 0; t < 8; ++t) {
                        int idx = lane * 8 + t;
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
                            for (int c = 0; c < 8; ++c) {
                                g[c] = fmaf(s_H16[rloc + qoff + j][col_base + c], dl, g[c]);
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Step 2: Exact 4-bit sub-block scale ls in {0..15} (8 sub-blocks of 32)
    // -----------------------------------------------------------------------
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

        float haa = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int r0 = c0 + half * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            }
            __syncthreads();
            for (int i = 0; i < 16; ++i) {
                float term = valid_r ? (s_H16[i][c0 + lane] * s_u[warp_id][lane]) : 0.0f;
                float hu = warp_sum(term);
                if (valid_r && lane == 0) {
                    haa = fmaf(s_u[warp_id][half * 16 + i], hu, haa);
                }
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
            db_lane = d_r * (0.5f + (float)ls_lane) * 0.5f;
            int loc = (lane & 3) * 8;
            float fd = (float)dls;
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
            for (int i = 0; i < 16; ++i) {
                s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
            }
            __syncthreads();
            if (valid_r && dls != 0) {
                float fd = (float)dls;
                for (int i = 0; i < 16; ++i) {
                    float dl = fd * s_u[warp_id][half * 16 + i];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        g[c] = fmaf(s_H16[i][col_base + c], dl, g[c]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Exact FP16 super-block scale d update (256x256 Hessian)
    // -----------------------------------------------------------------------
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

    float haa = 0.0f;
    for (int tile = 0; tile < 16; ++tile) {
        const int r0 = tile * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_H16[i][tid] = H_sb[(r0 + i) * 256 + tid];
        }
        __syncthreads();
        for (int i = 0; i < 16; ++i) {
            float du_p = 0.0f;
            if (valid_r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    du_p = fmaf(s_H16[i][col_base + c], u_sb[c], du_p);
                }
            }
            float du = warp_sum(du_p);
            if (valid_r && lane == 0) {
                haa = fmaf(s_u[warp_id][r0 + i], du, haa);
            }
        }
        __syncthreads();
    }

    float dd = 0.0f;
    if (valid_r && lane == 0 && haa > 1e-12f) {
        float d_cand = round_fp16(fminf(65504.0f, fmaxf(0.0f, d_r - ga / haa)));
        float td = d_cand - d_r;
        if (2.0f * td * ga + td * td * haa < 0.0f) {
            dd = td;
            d_r = d_cand;
        }
    }
    dd = __shfl_sync(0xffffffff, dd, 0);

    // -----------------------------------------------------------------------
    // Writeback
    // -----------------------------------------------------------------------
    if (valid_r) {
        float* d_ptr = D_out + r64 * 256 + col_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            d_ptr[c] = dw[c] + u_sb[c] * dd;
        }
        long long q_off = (r64 * n_sb + sb_idx) * 64 + lane * 2;
        qidx_all[q_off]     = (unsigned char)q0;
        qidx_all[q_off + 1] = (unsigned char)q1;
        sidx_all[(r64 * n_sb + sb_idx) * 32 + lane] = (unsigned char)sidx;
        if ((lane & 3) == 0) {
            ls_all[(r64 * n_sb + sb_idx) * 8 + sb32] = (unsigned char)ls_lane;
        }
        if (lane == 0) {
            d_all[r64 * n_sb + sb_idx] = d_r;
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Zero-MSVC NVRTC CUBIN Compiler & Multi-Kernel Launcher
# ---------------------------------------------------------------------------
def _find_nvrtc_dll():
    _pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)
    from fiskq import runtime as _rt
    return _rt.find_nvrtc_lib()


class BlackwellNVRTCKernels:
    def __init__(self, cuda_src: str, device: torch.device | int | None = None):
        t0 = time.perf_counter()
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device(f"cuda:{dev_idx}")
        with torch.cuda.device(self.device):
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)
        nvrtc_path = _find_nvrtc_dll()
        if nvrtc_path is None:
            raise FileNotFoundError("Could not locate nvrtc64_*.dll.")
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(nvrtc_path))

        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")

        self.nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

        maj, minor = torch.cuda.get_device_capability(self.device)
        prog = ctypes.c_void_p()
        self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cuda_src.encode("utf-8"), b"gguf_cd.cu", 0, None, None)
        opts = (ctypes.c_char_p * 2)(b"--use_fast_math", f"--gpu-architecture=sm_{maj}{minor}".encode("utf-8"))
        rc = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, lbuf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile error:\n{lbuf.value.decode('utf-8', errors='replace')}")

        sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        self.nvrtc.nvrtcGetCUBIN(prog, cbuf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.module = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), ctypes.cast(cbuf, ctypes.c_void_p))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData failed: {rc}")

            self.fn_q2k = ctypes.c_void_p()
            self.fn_iq3 = ctypes.c_void_p()
            if not (self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_q2k), self.module, b"q2k_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_iq3), self.module, b"iq3xxs_superblock_cd_strided") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
        print(f"[Kernel] NVRTC compiled Q2_K + IQ3_XXS sm_{maj}{minor} CUBIN in {time.perf_counter() - t0:.2f}s")

    def launch_q2k(self, H_sb, G_all, Q_all, sc_all, m_all, d_all, dmin_all, D_out, sb_idx):
        d_out, d_in = int(G_all.size(0)), int(G_all.size(1))
        n_sb = d_in // QK_K
        args = [
            ctypes.c_uint64(H_sb.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
            ctypes.c_uint64(Q_all.data_ptr()), ctypes.c_uint64(sc_all.data_ptr()),
            ctypes.c_uint64(m_all.data_ptr()), ctypes.c_uint64(d_all.data_ptr()),
            ctypes.c_uint64(dmin_all.data_ptr()), ctypes.c_uint64(D_out.data_ptr()),
            ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(sb_idx), ctypes.c_int(n_sb),
        ]
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.cuda.cuLaunchKernel(self.fn_q2k, (d_out + 7) // 8, 1, 1, 256, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"q2k launch failed: {rc}")

    def launch_iq3xxs(self, H_sb, G_all, qidx_all, sidx_all, ls_all, d_all, D_out, d_grid, d_ksigns, sb_idx):
        d_out, d_in = int(G_all.size(0)), int(G_all.size(1))
        n_sb = d_in // QK_K
        args = [
            ctypes.c_uint64(H_sb.data_ptr()), ctypes.c_uint64(G_all.data_ptr()),
            ctypes.c_uint64(qidx_all.data_ptr()), ctypes.c_uint64(sidx_all.data_ptr()),
            ctypes.c_uint64(ls_all.data_ptr()), ctypes.c_uint64(d_all.data_ptr()),
            ctypes.c_uint64(D_out.data_ptr()), ctypes.c_uint64(d_grid.data_ptr()),
            ctypes.c_uint64(d_ksigns.data_ptr()),
            ctypes.c_int(d_out), ctypes.c_int(d_in), ctypes.c_int(sb_idx), ctypes.c_int(n_sb),
        ]
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.cuda.cuLaunchKernel(self.fn_iq3, (d_out + 7) // 8, 1, 1, 256, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"iq3xxs launch failed: {rc}")


# ---------------------------------------------------------------------------
# Bit-Exact Q2_K & IQ3_XXS Pack / Unpack
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_q2_k(Q, sc, m, d, dmin):
    d_out, d_in = Q.shape
    n_sb = d_in // QK_K
    qh = Q.round().clamp(0, 3).to(torch.uint8).view(d_out, n_sb, 2, 4, 32)
    qs = (qh[..., 0, :] | (qh[..., 1, :] << 2) | (qh[..., 2, :] << 4) | (qh[..., 3, :] << 6)).reshape(d_out, n_sb, 64)
    scales_u8 = sc.round().clamp(0, 15).to(torch.uint8) | (m.round().clamp(0, 15).to(torch.uint8) << 4)
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    dmin_bytes = dmin.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    return torch.cat([scales_u8, qs, d_bytes, dmin_bytes], dim=-1).contiguous()


@torch.no_grad()
def unpack_q2_k(raw_bytes):
    d_out, n_sb, _ = raw_bytes.shape
    scales_u8 = raw_bytes[..., :16]
    qs = raw_bytes[..., 16:80].view(d_out, n_sb, 2, 32)
    d = raw_bytes[..., 80:82].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    dmin = raw_bytes[..., 82:84].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    sc = (scales_u8 & 0x0F).float()
    m = (scales_u8 >> 4).float()
    q_all = torch.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], dim=-2).reshape(d_out, n_sb, N_SUB, SUB_SIZE).float()
    return ((d * sc).unsqueeze(-1) * q_all - (dmin * m).unsqueeze(-1)).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def pack_iq3_xxs(qidx, sidx, ls, d):
    """Exact ggml block_iq3_xxs: d (2B fp16) | qs (64B uint8) | scales_and_signs (32B = 8 x uint32)."""
    d_out, n_sb = d.shape
    d_bytes = d.to(torch.float16).contiguous().view(torch.uint8).view(d_out, n_sb, 2)
    qs_u8 = qidx.to(torch.uint8).contiguous()
    s32 = sidx.to(torch.int64).view(d_out, n_sb, 8, 4)
    l32 = ls.to(torch.int64)
    aux = (
        (s32[..., 0] & 0x7F)
        | ((s32[..., 1] & 0x7F) << 7)
        | ((s32[..., 2] & 0x7F) << 14)
        | ((s32[..., 3] & 0x7F) << 21)
        | ((l32 & 0x0F) << 28)
    ).to(torch.int32).contiguous()
    aux_bytes = aux.view(torch.uint8).view(d_out, n_sb, 32)
    return torch.cat([d_bytes, qs_u8, aux_bytes], dim=-1).contiguous()


@torch.no_grad()
def unpack_iq3_xxs(raw_bytes, grid_f32, ksigns_sgn):
    """Literal vectorized port of llama.cpp dequantize_row_iq3_xxs."""
    d_out, n_sb, block_bytes = raw_bytes.shape
    assert block_bytes == 98
    d = raw_bytes[..., :2].contiguous().view(torch.float16).view(d_out, n_sb, 1).float()
    qs = raw_bytes[..., 2:66].long()  # (d_out, n_sb, 64)
    aux_u8 = raw_bytes[..., 66:98].contiguous()
    if aux_u8.storage_offset() % 4 != 0 or any(s % 4 != 0 for s in aux_u8.stride()[:-1]):
        aux_u8 = aux_u8.clone(memory_format=torch.contiguous_format)
    aux = aux_u8.view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # (d_out, n_sb, 8)

    ls = (aux >> 28) & 0x0F
    db = (d * (0.5 + ls.float()) * 0.5).unsqueeze(-1).unsqueeze(-1)  # (d_out, n_sb, 8, 1, 1)

    s_idx = torch.stack([(aux >> (7 * l)) & 0x7F for l in range(4)], dim=-1)  # (d_out, n_sb, 8, 4)
    signs = ksigns_sgn[s_idx]  # (d_out, n_sb, 8, 4, 8)
    mags = grid_f32[qs].view(d_out, n_sb, 8, 4, 8)  # (d_out, n_sb, 8, 4, 8)
    return (db * mags * signs).reshape(d_out, n_sb * QK_K)


@torch.no_grad()
def dequant_iq3xxs_params(qidx, sidx, ls, d, grid_f32, ksigns_sgn):
    d_out, n_sb = d.shape
    db = (d.unsqueeze(-1) * (0.5 + ls.float()) * 0.5).unsqueeze(-1).unsqueeze(-1)
    signs = ksigns_sgn[sidx.long()].view(d_out, n_sb, 8, 4, 8)
    mags = grid_f32[qidx.long()].view(d_out, n_sb, 8, 4, 8)
    return (db * mags * signs).reshape(d_out, n_sb * QK_K)


# ---------------------------------------------------------------------------
# Fast imatrix Initializers (Q2_K and IQ3_XXS)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_imatrix_q2k(W_fp32, H_diag, iters=4):
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    W_sub = W_fp32.view(d_out, n_sb, N_SUB, SUB_SIZE)
    I_sub = H_diag.view(1, n_sb, N_SUB, SUB_SIZE).clamp(min=1e-12)
    mu = (-W_sub.amin(dim=-1)).clamp(min=0.0)
    s = ((W_sub.amax(dim=-1) + mu) / 3.0).clamp(min=1e-8)
    c_mat = I_sub.sum(dim=-1)
    r2_base = -(I_sub * W_sub).sum(dim=-1)
    for _ in range(iters):
        q = ((W_sub + mu.unsqueeze(-1)) / s.unsqueeze(-1)).round_().clamp_(0.0, 3.0)
        a_mat = (I_sub * q * q).sum(dim=-1)
        b_mat = -(I_sub * q).sum(dim=-1)
        r1 = (I_sub * q * W_sub).sum(dim=-1)
        det = a_mat * c_mat - b_mat * b_mat
        valid = det > (1e-10 * a_mat * c_mat).clamp(min=1e-24)
        s_new = torch.where(valid, (c_mat * r1 - b_mat * r2_base) / det.clamp(min=1e-24), s)
        mu_new = torch.where(valid, (-b_mat * r1 + a_mat * r2_base) / det.clamp(min=1e-24), mu)
        neg_mu = mu_new < 0.0
        mu = mu_new.clamp(min=0.0)
        s = torch.where(neg_mu, (r1 / a_mat.clamp(min=1e-24)).clamp(min=1e-8), s_new).clamp(min=1e-8)

    q = ((W_sub + mu.unsqueeze(-1)) / s.unsqueeze(-1)).round_().clamp_(0.0, 3.0)
    ws = (I_sub * q * q).sum(dim=-1)
    d = (s.amax(dim=-1) / 15.0).clamp(min=0.0, max=65504.0)
    for _ in range(3):
        sc = torch.where(d.unsqueeze(-1) > 1e-12, (s / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(s))
        den = (ws * sc * sc).sum(dim=-1)
        d = torch.where(den > 1e-20, (ws * sc * s).sum(dim=-1) / den.clamp(min=1e-20), d).clamp(min=0.0, max=65504.0)
    d = d.to(torch.float16).float()
    sc = torch.where(d.unsqueeze(-1) > 0.0, (s / d.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(s))

    dmin = (mu.amax(dim=-1) / 15.0).clamp(min=0.0, max=65504.0)
    for _ in range(3):
        m = torch.where(dmin.unsqueeze(-1) > 1e-12, (mu / dmin.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(mu))
        den = (c_mat * m * m).sum(dim=-1)
        dmin = torch.where(den > 1e-20, (c_mat * m * mu).sum(dim=-1) / den.clamp(min=1e-20), dmin).clamp(min=0.0, max=65504.0)
    dmin = dmin.to(torch.float16).float()
    m = torch.where(dmin.unsqueeze(-1) > 0.0, (mu / dmin.unsqueeze(-1).clamp(min=1e-12)).round().clamp(0.0, 15.0), torch.zeros_like(mu))

    s_eff = (d.unsqueeze(-1) * sc).unsqueeze(-1)
    mu_eff = (dmin.unsqueeze(-1) * m).unsqueeze(-1)
    Q = torch.where(s_eff > 1e-12, ((W_sub + mu_eff) / s_eff.clamp(min=1e-12)).round().clamp(0.0, 3.0), torch.zeros_like(W_sub)).reshape(d_out, d_in)
    return Q, sc, m, d, dmin


@torch.no_grad()
def quantize_imatrix_iq3xxs(W_fp32, H_diag, grid_f32, ksigns_sgn, iters=5):
    """Fast GPU imatrix IQ3_XXS quantizer (weighted by H_diag, exact parity + 256-lattice)."""
    device = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K

    W8 = W_fp32.view(d_out, n_sb, 8, 4, 8)
    I8 = H_diag.view(1, n_sb, 8, 4, 8).clamp(min=1e-12)

    # 1. Optimal even-parity signs per 8-weight group (minimizing weighted sign-flip penalty)
    neg = (W8 < 0.0)
    odd = (neg.sum(dim=-1) & 1).bool()  # (d_out, n_sb, 8, 4)
    flip_cost = I8 * (W8 * W8)
    min_j = flip_cost.argmin(dim=-1, keepdim=True)
    flip_mask = torch.zeros_like(neg).scatter_(-1, min_j, odd.unsqueeze(-1))
    neg = neg ^ flip_mask
    bit_w = (1 << torch.arange(7, device=device, dtype=torch.int64)).view(1, 1, 1, 1, 7)
    sidx = (neg[..., :7].to(torch.int64) * bit_w).sum(dim=-1).to(torch.uint8).reshape(d_out, n_sb, 32)
    sgn = torch.where(neg, -1.0, 1.0)
    W_signed = W8 * sgn  # mostly positive magnitudes

    # 2. Initial sub-block scale db from weighted RMS / lattice mean magnitude (~3.2)
    W32 = W_signed.reshape(d_out, n_sb, 8, 32)
    I32 = I8.reshape(1, n_sb, 8, 32)
    rms32 = ((I32 * W32 * W32).sum(dim=-1) / I32.sum(dim=-1).clamp(min=1e-12)).sqrt()
    grid_rms = float((grid_f32 * grid_f32).mean().sqrt().item()); db_target = (rms32 / grid_rms).clamp(min=1e-8)

    d = (db_target.amax(dim=-1) / (0.5 * 15.5)).clamp(min=1e-8, max=65504.0).to(torch.float16).float()
    ls = ((db_target / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    # Precompute grid^2 for fast chunked batched quad search
    G_T = grid_f32.T.contiguous()           # (4, 256)
    G2_T = (grid_f32 * grid_f32).T.contiguous()  # (4, 256)
    W4 = W_signed.reshape(d_out, n_sb * 64, 4)
    I4 = I8.reshape(1, n_sb * 64, 4)

    qidx = torch.zeros((d_out, n_sb, 64), device=device, dtype=torch.uint8)
    row_chunk = 512

    for _ in range(iters):
        db = (d.unsqueeze(-1) * (0.5 + ls) * 0.5)  # (d_out, n_sb, 8)
        db4 = db.repeat_interleave(8, dim=-1).reshape(d_out, n_sb * 64, 1)

        # Find best lattice vector per 4-weight quad in chunks (exact diagonal-H objective)
        for r0 in range(0, d_out, row_chunk):
            r1 = min(d_out, r0 + row_chunk)
            iw = (I4 * W4[r0:r1] * db4[r0:r1]).reshape(-1, 4)
            idb2 = (I4 * (db4[r0:r1] * db4[r0:r1])).reshape(-1, 4)
            # Minimize -2*(I*w*db)@G^T + (I*db^2)@G2^T
            score = torch.mm(idb2, G2_T).addmm_(iw, G_T, alpha=-2.0)
            qidx[r0:r1] = score.argmin(dim=-1).to(torch.uint8).view(r1 - r0, n_sb, 64)

        # Re-solve ls (0..15) and FP16 d by exact weighted least squares
        mags = grid_f32[qidx.long()].reshape(d_out, n_sb, 8, 32)
        num32 = (I32 * mags * W32).sum(dim=-1)
        den32 = (I32 * mags * mags).sum(dim=-1).clamp(min=1e-20)
        db_opt = (num32 / den32).clamp(min=0.0)

        d = (db_opt.amax(dim=-1) / (0.5 * 15.5)).clamp(min=1e-8, max=65504.0)
        for _ in range(2):
            ls = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)
            sf = 0.5 * (0.5 + ls)
            d_num = (num32 * sf).sum(dim=-1)
            d_den = (den32 * sf * sf).sum(dim=-1).clamp(min=1e-20)
            d = (d_num / d_den).clamp(min=1e-8, max=65504.0)
        d = d.to(torch.float16).float()
        ls = ((db_opt / (0.5 * d.unsqueeze(-1)).clamp(min=1e-12)) - 0.5).round().clamp(0.0, 15.0)

    return qidx, sidx, ls.to(torch.uint8), d


# ---------------------------------------------------------------------------
# Two-Split Empirical Bayes Off-Diagonal Shrinkage (Zero Hyperparameters!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_eb_shrunk_hessian(H_even, n_even, H_odd, n_odd, min_damp=1e-4):
    """Computes H_reg = (1 - alpha*) H + alpha* diag(H) from even/odd batch splits."""
    H_full = H_even + H_odd
    n_tot = max(1, n_even + n_odd)
    H_mean = H_full / float(n_tot)
    diag_mean = H_mean.diagonal().clamp(min=1e-12)
    inv_sqrt = diag_mean.rsqrt()

    # Scale-invariant correlation space so outlier channels don't dominate F-norm
    H_hat = H_mean * inv_sqrt.unsqueeze(1) * inv_sqrt.unsqueeze(0)
    off_tot2 = float((H_hat * H_hat).sum().item() - (H_hat.diagonal() ** 2).sum().item())
    del H_hat

    diff = (H_even / float(max(1, n_even))) - (H_odd / float(max(1, n_odd)))
    diff_hat = diff * inv_sqrt.unsqueeze(1) * inv_sqrt.unsqueeze(0)
    off_var2 = 0.25 * float((diff_hat * diff_hat).sum().item() - (diff_hat.diagonal() ** 2).sum().item())
    del diff, diff_hat

    alpha = max(0.0, min(1.0, off_var2 / max(off_tot2, 1e-12)))

    H_reg = H_full.mul(1.0 - alpha)
    H_reg.diagonal().copy_(H_full.diagonal())
    damp = min_damp * float(H_full.diagonal().mean().clamp(min=1e-6).item())
    H_reg.diagonal().add_(damp)
    return H_reg, H_full, alpha


# ---------------------------------------------------------------------------
# MAX-Speed NVRTC Runners (Zero-Copy Strided Q2_K & IQ3_XXS)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_q2k_nvrtc_strided(Q_init, sc_init, m_init, d_init, dmin_init, W_fp32, H_reg, kernels, sweeps=5):
    device = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    H_diag = H_reg.diagonal()

    sub_perm = torch.empty(d_in, device=device, dtype=torch.long)
    for g in range(d_in // SUB_SIZE):
        j0, j1 = g * SUB_SIZE, (g + 1) * SUB_SIZE
        sub_perm[j0:j1] = j0 + torch.argsort(H_diag[j0:j1], descending=True)

    sb_order = torch.argsort(H_diag.view(n_sb, QK_K).sum(dim=-1), descending=True)
    inv_sb_order = torch.argsort(sb_order)
    col_perm = sub_perm.view(n_sb, QK_K)[sb_order].reshape(-1)
    inv_col_perm = torch.argsort(col_perm)

    H_p = H_reg[col_perm][:, col_perm].contiguous()
    HW_p = W_fp32[:, col_perm].contiguous() @ H_p
    Q_all = Q_init[:, col_perm].contiguous()
    sc = sc_init[:, sb_order, :].contiguous()
    m = m_init[:, sb_order, :].contiguous()
    d = d_init[:, sb_order].contiguous()
    dmin = dmin_init[:, sb_order].contiguous()

    H_sb_list = [H_p[b * QK_K : (b + 1) * QK_K, b * QK_K : (b + 1) * QK_K].contiguous() for b in range(n_sb)]
    D_sb = torch.empty((d_out, QK_K), device=device, dtype=torch.float32)

    s_eff = (d.unsqueeze(-1) * sc).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
    mu_eff = (dmin.unsqueeze(-1) * m).reshape(d_out, -1).repeat_interleave(SUB_SIZE, dim=1)
    G_all = torch.mm(Q_all * s_eff - mu_eff, H_p)
    G_all.sub_(HW_p)
    del s_eff, mu_eff, HW_p

    for sw in range(sweeps):
        is_last = (sw == sweeps - 1)
        for b in range(n_sb):
            j0, j1 = b * QK_K, (b + 1) * QK_K
            kernels.launch_q2k(H_sb_list[b], G_all, Q_all, sc, m, d, dmin, D_sb, b)
            if is_last:
                if j1 < d_in:
                    G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
            else:
                G_all.addmm_(D_sb, H_p[j0:j1, :])

    return (
        Q_all[:, inv_col_perm].contiguous(),
        sc[:, inv_sb_order, :].contiguous(),
        m[:, inv_sb_order, :].contiguous(),
        d[:, inv_sb_order].contiguous(),
        dmin[:, inv_sb_order].contiguous(),
    )


@torch.no_grad()
def run_iq3xxs_nvrtc_strided(
    qidx_init, sidx_init, ls_init, d_init, W_fp32, H_reg, kernels, d_grid_u32, d_ksigns_u8, grid_f32, ksigns_sgn, sweeps=4
):
    device = W_fp32.device
    d_out, d_in = W_fp32.shape
    n_sb = d_in // QK_K
    H_diag = H_reg.diagonal()

    # Permute super-blocks ONLY (preserves exact 4-weight quad & 8-weight sign layout!)
    sb_order = torch.argsort(H_diag.view(n_sb, QK_K).sum(dim=-1), descending=True)
    inv_sb_order = torch.argsort(sb_order)
    col_perm = (sb_order.unsqueeze(1) * QK_K + torch.arange(QK_K, device=device).unsqueeze(0)).reshape(-1)

    H_p = H_reg[col_perm][:, col_perm].contiguous()
    HW_p = W_fp32[:, col_perm].contiguous() @ H_p

    qidx = qidx_init[:, sb_order, :].contiguous()
    sidx = sidx_init[:, sb_order, :].contiguous()
    ls = ls_init[:, sb_order, :].contiguous()
    d = d_init[:, sb_order].contiguous()

    H_sb_list = [H_p[b * QK_K : (b + 1) * QK_K, b * QK_K : (b + 1) * QK_K].contiguous() for b in range(n_sb)]
    D_sb = torch.empty((d_out, QK_K), device=device, dtype=torch.float32)

    W_q0 = dequant_iq3xxs_params(qidx, sidx, ls, d, grid_f32, ksigns_sgn)
    G_all = torch.mm(W_q0, H_p)
    G_all.sub_(HW_p)
    del W_q0, HW_p

    for sw in range(sweeps):
        is_last = (sw == sweeps - 1)
        for b in range(n_sb):
            j0, j1 = b * QK_K, (b + 1) * QK_K
            kernels.launch_iq3xxs(H_sb_list[b], G_all, qidx, sidx, ls, d, D_sb, d_grid_u32, d_ksigns_u8, b)
            if is_last:
                if j1 < d_in:
                    G_all[:, j1:].addmm_(D_sb, H_p[j0:j1, j1:])
            else:
                G_all.addmm_(D_sb, H_p[j0:j1, :])

    return (
        qidx[:, inv_sb_order, :].contiguous(),
        sidx[:, inv_sb_order, :].contiguous(),
        ls[:, inv_sb_order, :].contiguous(),
        d[:, inv_sb_order].contiguous(),
    )


# ---------------------------------------------------------------------------
# Qwen 3.8 27B Streaming & Two-Split Hessian Capture
# ---------------------------------------------------------------------------
class ShardedWeightsLoader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
            self.weight_map = json.load(f)["weight_map"]

    def load_into_module(self, module: nn.Module, prefix: str):
        by_shard = defaultdict(list)
        for full_key, shard in self.weight_map.items():
            if full_key.startswith(prefix):
                by_shard[shard].append((full_key, full_key[len(prefix) :]))
        sd = {}
        for shard, items in by_shard.items():
            with safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu") as f:
                for full_key, local_key in items:
                    sd[local_key] = f.get_tensor(full_key)
        module.load_state_dict(sd, strict=False, assign=True)
        return module


def make_layer_mask(layer_type: str, batch_size: int, seq_len: int, dtype, device):
    if layer_type == "linear_attention":
        return None
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len).contiguous()


@torch.no_grad()
def forward_block(layer, hidden_states, rotary_emb, layer_type, micro_bs=2):
    device = next(layer.parameters()).device
    dtype = torch.bfloat16
    n_seq, seq_len, _ = hidden_states.shape
    outs = []
    for s in range(0, n_seq, micro_bs):
        x = hidden_states[s : s + micro_bs].to(device=device, dtype=dtype)
        bs = x.shape[0]
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs, -1)
        pos_emb = rotary_emb(x, pos_ids)
        mask = make_layer_mask(layer_type, bs, seq_len, dtype, device)
        out = layer(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        if isinstance(out, tuple):
            out = out[0]
        outs.append(out.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_block_rel_mse(layer, X_val, Y_val_ref, rotary_emb, layer_type, micro_bs=2):
    Y_q = forward_block(layer, X_val, rotary_emb, layer_type, micro_bs=micro_bs).float()
    Y_ref = Y_val_ref.float()
    diff = Y_q - Y_ref
    return ((diff * diff).sum() / (Y_ref * Y_ref).sum()).item()


@torch.no_grad()
def capture_split_hessians(layer, target_name, X_data, rotary_emb, layer_type, micro_bs=2):
    device = next(layer.parameters()).device
    mod = dict(layer.named_modules())[target_name]
    d_in = mod.in_features
    H_even = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
    H_odd = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
    st = {"step": 0, "n_even": 0, "n_odd": 0}

    def _hook(_m, inp, _out):
        x = inp[0].detach().reshape(-1, d_in).float()
        if (st["step"] & 1) == 0:
            H_even.addmm_(x.T, x)
            st["n_even"] += x.shape[0]
        else:
            H_odd.addmm_(x.T, x)
            st["n_odd"] += x.shape[0]
        st["step"] += 1

    handle = mod.register_forward_hook(_hook)
    try:
        forward_block(layer, X_data, rotary_emb, layer_type, micro_bs=micro_bs)
    finally:
        handle.remove()
    return H_even, st["n_even"], H_odd, st["n_odd"]


@torch.no_grad()
def capture_single_hessian(layer, target_name, X_data, rotary_emb, layer_type, micro_bs=2):
    device = next(layer.parameters()).device
    mod = dict(layer.named_modules())[target_name]
    d_in = mod.in_features
    H = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)

    def _hook(_m, inp, _out):
        x = inp[0].detach().reshape(-1, d_in).float()
        H.addmm_(x.T, x)

    handle = mod.register_forward_hook(_hook)
    try:
        forward_block(layer, X_data, rotary_emb, layer_type, micro_bs=micro_bs)
    finally:
        handle.remove()
    return H


@torch.no_grad()
def eval_linear_rel_mse(W_fp32, W_q_fp32, H):
    diff = W_q_fp32 - W_fp32
    num = (diff * (diff @ H)).sum().item()
    den = (W_fp32 * (W_fp32 @ H)).sum().item()
    return num / max(den, 1e-12)


def get_stream_groups(layer_type: str):
    if layer_type == "full_attention":
        return [
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
            ["mlp.gate_proj", "mlp.up_proj"],
            ["mlp.down_proj"],
        ]
    return [
        ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
        ["linear_attn.out_proj"],
        ["mlp.gate_proj", "mlp.up_proj"],
        ["mlp.down_proj"],
    ]


def load_wikitext_chunks(tokenizer, n_train=128, n_val=8, seq_len=512):
    def build_split(split_name, n_chunks):
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
        text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        return ids[: n_chunks * seq_len].view(n_chunks, seq_len)

    return build_split("train", n_train), build_split("validation", n_val)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--ista-gguf", type=str, default="")
    p.add_argument("--layer", type=int, default=4)
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-val", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--q2k-sweeps", type=int, default=5)
    p.add_argument("--iq3-sweeps", type=int, default=4)
    p.add_argument("--batch-seqs", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Layer {args.layer} | n_train={args.n_train}x{args.seq_len}")

    grid_list, ksigns_list = load_iq3xxs_tables()
    d_grid_u32 = torch.tensor(grid_list, device=device, dtype=torch.int64).to(torch.uint32)
    d_ksigns_u8 = torch.tensor(ksigns_list, device=device, dtype=torch.uint8)
    grid_f32 = d_grid_u32.view(torch.uint8).view(256, 4).float().contiguous()
    bit_pos = torch.arange(8, device=device, dtype=torch.uint8).view(1, 8)
    ksigns_sgn = torch.where(((d_ksigns_u8.unsqueeze(1) >> bit_pos) & 1).bool(), -1.0, 1.0).contiguous()

    kernels = BlackwellNVRTCKernels(CUDA_KERNELS_SRC)

    ista_reader = None
    if os.path.exists(args.ista_gguf):
        ista_reader = MinimalGGUFReader(args.ista_gguf)
        print(f"[ISTA] Opened {args.ista_gguf} ({len(ista_reader.tensors)} tensors) for direct head-to-head comparison")
    else:
        print(f"[ISTA] Not found at {args.ista_gguf} (skipping direct ISTA tensor column; download to compare 1-to-1)")

    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    target_type = layer_types[args.layer]
    stream_groups = get_stream_groups(target_type)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    train_ids, val_ids = load_wikitext_chunks(tokenizer, args.n_train, args.n_val, args.seq_len)
    loader = ShardedWeightsLoader(args.model_dir)
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)

    embed = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size)
    loader.load_into_module(embed, "model.language_model.embed_tokens.")
    with torch.no_grad():
        X_train = embed(train_ids)
        X_val = embed(val_ids)
    del embed

    for idx in range(args.layer):
        blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
        loader.load_into_module(blk, f"model.language_model.layers.{idx}.")
        blk.to(device).eval()
        X_train = forward_block(blk, X_train, rotary_emb, layer_types[idx], micro_bs=args.batch_seqs)
        X_val = forward_block(blk, X_val, rotary_emb, layer_types[idx], micro_bs=args.batch_seqs)
        del blk
        torch.cuda.empty_cache()

    base_layer_cpu = Qwen3_5DecoderLayer(text_cfg, layer_idx=args.layer)
    loader.load_into_module(base_layer_cpu, f"model.language_model.layers.{args.layer}.")
    base_layer_cpu.eval()
    base_mods = dict(base_layer_cpu.named_modules())

    ref_gpu = copy.deepcopy(base_layer_cpu).to(device).eval()
    Y_val_ref = forward_block(ref_gpu, X_val, rotary_emb, target_type, micro_bs=args.batch_seqs)
    del ref_gpu
    torch.cuda.empty_cache()

    def run_format(fmt: str):
        print(f"\n==================== {fmt} (NVRTC sm120 + Empirical Bayes Shrinkage) ====================")
        print(f"{'Projection':24s} | {'alpha*':>6s} | {'Time':>6s} | {'imVal':>9s} | {'OurVal':>9s} | {'vsImat':>7s} | {'ISTAVal (type)':>16s} | {'PackErr':>7s}")
        print("-" * 106)

        work_im = copy.deepcopy(base_layer_cpu).to(device).eval()
        work_us = copy.deepcopy(base_layer_cpu).to(device).eval()
        im_mods = dict(work_im.named_modules())
        us_mods = dict(work_us.named_modules())
        t_total = 0.0

        for grp in stream_groups:
            H_ev, n_ev, H_od, n_od = capture_split_hessians(work_us, grp[0], X_train, rotary_emb, target_type, micro_bs=args.batch_seqs)
            H_reg, H_full, alpha = compute_eb_shrunk_hessian(H_ev, n_ev, H_od, n_od)
            del H_ev, H_od
            H_va = capture_single_hessian(work_us, grp[0], X_val, rotary_emb, target_type, micro_bs=args.batch_seqs)

            for name in grp:
                W_f = base_mods[name].weight.detach().to(device=device, dtype=torch.float32)

                if fmt == "Q2_K":
                    Q0, sc0, m0, d0, dm0 = quantize_imatrix_q2k(W_f, H_full.diagonal())
                    W_im = unpack_q2_k(pack_q2_k(Q0, sc0, m0, d0, dm0))
                    sync(device)
                    t0 = time.perf_counter()
                    Q, sc, m, d, dm = run_q2k_nvrtc_strided(Q0, sc0, m0, d0, dm0, W_f, H_reg, kernels, sweeps=args.q2k_sweeps)
                    sync(device)
                    dt = time.perf_counter() - t0
                    W_us = unpack_q2_k(pack_q2_k(Q, sc, m, d, dm))
                    s_eff = (d.unsqueeze(-1) * sc).unsqueeze(-1)
                    mu_eff = (dm.unsqueeze(-1) * m).unsqueeze(-1)
                    W_dir = (s_eff * Q.view(W_f.shape[0], -1, N_SUB, SUB_SIZE) - mu_eff).reshape_as(W_f)
                    pack_err = float((W_us - W_dir).abs().max().item())
                    del Q0, sc0, m0, d0, dm0, Q, sc, m, d, dm, W_dir
                else:
                    q0, s0, l0, d0 = quantize_imatrix_iq3xxs(W_f, H_full.diagonal(), grid_f32, ksigns_sgn)
                    W_im = unpack_iq3_xxs(pack_iq3_xxs(q0, s0, l0, d0), grid_f32, ksigns_sgn)
                    sync(device)
                    t0 = time.perf_counter()
                    q, s, l, d = run_iq3xxs_nvrtc_strided(
                        q0, s0, l0, d0, W_f, H_reg, kernels, d_grid_u32, d_ksigns_u8, grid_f32, ksigns_sgn, sweeps=args.iq3_sweeps
                    )
                    sync(device)
                    dt = time.perf_counter() - t0
                    W_us = unpack_iq3_xxs(pack_iq3_xxs(q, s, l, d), grid_f32, ksigns_sgn)
                    W_dir = dequant_iq3xxs_params(q, s, l, d, grid_f32, ksigns_sgn)
                    pack_err = float((W_us - W_dir).abs().max().item())
                    del q0, s0, l0, d0, q, s, l, d, W_dir

                t_total += dt
                im_val = eval_linear_rel_mse(W_f, W_im, H_va)
                us_val = eval_linear_rel_mse(W_f, W_us, H_va)
                gain = (1.0 - us_val / max(im_val, 1e-12)) * 100.0

                # Optional direct comparison with ISTA-DASLab's released GGUF tensor
                ista_str = "n/a"
                if ista_reader is not None and name in HF_TO_GGUF_SUFFIX:
                    gname = f"blk.{args.layer}.{HF_TO_GGUF_SUFFIX[name]}"
                    raw_ista, gtype = ista_reader.read_raw_blocks(gname, device)
                    tname = GGML_TYPE_NAMES.get(gtype, str(gtype))
                    if raw_ista is not None and ((fmt == "Q2_K" and gtype == 10) or (fmt == "IQ3_XXS" and gtype == 18)):
                        W_ista = unpack_q2_k(raw_ista) if gtype == 10 else unpack_iq3_xxs(raw_ista, grid_f32, ksigns_sgn)
                        ista_val = eval_linear_rel_mse(W_f, W_ista, H_va)
                        ista_str = f"{ista_val:.6f} ({tname})"
                        del W_ista
                    elif gtype is not None:
                        ista_str = f"- ({tname})"
                    del raw_ista

                print(f"{name:24s} | {alpha:6.3f} | {dt:5.2f}s | {im_val:9.6f} | {us_val:9.6f} | {gain:+6.1f}% | {ista_str:>16s} | {pack_err:7.1e}")

                with torch.no_grad():
                    im_mods[name].weight.copy_(W_im.to(torch.bfloat16))
                    us_mods[name].weight.copy_(W_us.to(torch.bfloat16))
                del W_f, W_im, W_us
                torch.cuda.empty_cache()

            del H_reg, H_full, H_va
            torch.cuda.empty_cache()

        blk_im = eval_block_rel_mse(work_im, X_val, Y_val_ref, rotary_emb, target_type, micro_bs=args.batch_seqs)
        blk_us = eval_block_rel_mse(work_us, X_val, Y_val_ref, rotary_emb, target_type, micro_bs=args.batch_seqs)
        print(f"Summary [{fmt}]: Opt time = {t_total:.2f}s | Block Val Rel-MSE: imatrix={blk_im:.6f} -> ours={blk_us:.6f} ({(1 - blk_us/blk_im)*100:+.1f}%)")
        del work_im, work_us
        torch.cuda.empty_cache()

    run_format("Q2_K")
    run_format("IQ3_XXS")


if __name__ == "__main__":
    main()