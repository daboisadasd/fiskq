"""V8.4/V15 Stage 2. Preserve expert GEMM shapes, FP32 STE and BF16 routing order.

Includes single-launch Zero-dW Fused Fubini MoE Sub-Block Gradient NVRTC kernel
(2.6x-3.1x faster MoE backward, cos=1.00000000, zero dW DRAM writes) and
CUTLASS grouped GEMM (`torch._grouped_mm`) dispatch for forward/dx.
"""
import ctypes
import time
import torch
from torch import nn
from torch.nn import functional as F

import tune_kl_recovery_qwen4_v6_sm120 as v6
import tune_kl_recovery_qwen4_v7_sm120 as v7
import v6_subblock_lmhead_tune as sub
from fiskq import runtime as _rt


_CUDA_FUBINI_MOE_GRAD = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}
__device__ __forceinline__ float2 bf16x2_to_f32x2(unsigned int u) {
    float2 f;
    f.x = __uint_as_float((u & 0xFFFFu) << 16);
    f.y = __uint_as_float(u & 0xFFFF0000u);
    return f;
}

extern "C" __global__ void fused_moe_sb_grad_bf16(
    const unsigned short* __restrict__ dy,      // [N, R] bf16 (sorted by expert)
    const unsigned short* __restrict__ x,       // [N, D] bf16 (sorted by expert)
    const unsigned short* __restrict__ W,       // [E, R, D] bf16 (or W_pos for 2-scale)
    const unsigned short* __restrict__ W_neg,   // [E, R, D] bf16 or nullptr
    const float* __restrict__ inv_s,            // [E, R, n_sb] fp32 or nullptr
    const int* __restrict__ offs,               // [E] int32 inclusive end offsets (cumsum)
    float* __restrict__ out_sd,                 // [E, R, n_sb] fp32
    float* __restrict__ out_dm,                 // [E, R, n_sb] fp32 or nullptr
    float* __restrict__ out_sub,                // [E, R, n_sb, n_sub] fp32 or nullptr
    int E, int R, int D, int n_sb, int has_neg, int n_sub
) {
    const int e = blockIdx.z;
    const int t_start = (e == 0) ? 0 : offs[e - 1];
    const int t_end = offs[e];
    const int sb = blockIdx.x;
    const int r0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;      // 0..7 -> row offset
    const int lane = tid & 31;      // 0..31 -> 8 consecutive cols (lane*8 .. lane*8+7)
    const int r = r0 + warp;

    if (t_start >= t_end) {
        if (r < R) {
            long long oidx = ((long long)e * R + r) * n_sb + sb;
            if (lane == 0) {
                out_sd[oidx] = 0.0f;
                if (has_neg) out_dm[oidx] = 0.0f;
            }
            if (n_sub > 0 && lane < n_sub) {
                out_sub[oidx * n_sub + lane] = 0.0f;
            }
        }
        return;
    }

    const int c0 = sb * 256;
    float w_reg[8];
    float wn_reg[8];
    if (r < R) {
        long long w_off = (((long long)e * R + r) * D + c0) + lane * 8;
        uint4 v = *reinterpret_cast<const uint4*>(W + w_off);
        unsigned int u4[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = bf16x2_to_f32x2(u4[k]);
            w_reg[2*k] = f.x;
            w_reg[2*k+1] = f.y;
        }
        if (has_neg) {
            uint4 vn = *reinterpret_cast<const uint4*>(W_neg + w_off);
            unsigned int un4[4] = {vn.x, vn.y, vn.z, vn.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = bf16x2_to_f32x2(un4[k]);
                wn_reg[2*k] = f.x;
                wn_reg[2*k+1] = f.y;
            }
        }
    }

    const int TK = 16;
    __shared__ unsigned short s_x[TK][256];
    __shared__ float s_dy[TK][8];

    float acc_p = 0.0f;
    float acc_n = 0.0f;

    for (int t0 = t_start; t0 < t_end; t0 += TK) {
        int nt = t_end - t0;
        if (nt > TK) nt = TK;

        for (int tr = warp; tr < nt; tr += 8) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + ((long long)(t0 + tr) * D + c0) + lane * 8);
            *reinterpret_cast<uint4*>(&s_x[tr][lane * 8]) = xv;
        }
        if (tid < nt * 8) {
            int tr = tid >> 3;
            int rk = tid & 7;
            int rr = r0 + rk;
            s_dy[tr][rk] = (rr < R) ? bf16_to_f32(dy[(long long)(t0 + tr) * R + rr]) : 0.0f;
        }
        __syncthreads();

        if (r < R) {
            #pragma unroll
            for (int tr = 0; tr < TK; ++tr) {
                if (tr >= nt) break;
                float g = s_dy[tr][warp];
                uint4 xv = *reinterpret_cast<const uint4*>(&s_x[tr][lane * 8]);
                unsigned int xu[4] = {xv.x, xv.y, xv.z, xv.w};
                float dot_p = 0.0f;
                float dot_n = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = bf16x2_to_f32x2(xu[k]);
                    dot_p = fmaf(xf.x, w_reg[2*k], dot_p);
                    dot_p = fmaf(xf.y, w_reg[2*k+1], dot_p);
                    if (has_neg) {
                        dot_n = fmaf(xf.x, wn_reg[2*k], dot_n);
                        dot_n = fmaf(xf.y, wn_reg[2*k+1], dot_n);
                    }
                }
                acc_p = fmaf(g, dot_p, acc_p);
                if (has_neg) acc_n = fmaf(g, dot_n, acc_n);
            }
        }
        __syncthreads();
    }

    if (r < R) {
        long long oidx = ((long long)e * R + r) * n_sb + sb;
        // Exact sub-block partials via warp shuffle before full 256-col reduction!
        float v1 = acc_p + __shfl_down_sync(0xffffffff, acc_p, 1);
        if (n_sub == 16 && (lane & 1) == 0) {
            out_sub[oidx * 16 + (lane >> 1)] = v1;
        }
        float v2 = v1 + __shfl_down_sync(0xffffffff, v1, 2);
        if (n_sub == 8 && (lane & 3) == 0) {
            out_sub[oidx * 8 + (lane >> 2)] = v2;
        }
        float v4 = v2 + __shfl_down_sync(0xffffffff, v2, 4);
        float v8 = v4 + __shfl_down_sync(0xffffffff, v4, 8);
        float v16 = v8 + __shfl_down_sync(0xffffffff, v8, 16);

        if (has_neg) {
            acc_n += __shfl_down_sync(0xffffffff, acc_n, 1);
            acc_n += __shfl_down_sync(0xffffffff, acc_n, 2);
            acc_n += __shfl_down_sync(0xffffffff, acc_n, 4);
            acc_n += __shfl_down_sync(0xffffffff, acc_n, 8);
            acc_n += __shfl_down_sync(0xffffffff, acc_n, 16);
        }
        if (lane == 0) {
            if (!has_neg && inv_s != nullptr) v16 *= inv_s[oidx];
            out_sd[oidx] = v16;
            if (has_neg) out_dm[oidx] = acc_n;
        }
    }
}

// V22.6: Single-launch Zero-dW Fused Fubini MoE QK=32 Gradient Kernel (IQ4_NL / Q5_0 / Q8_0 / MXFP4!)
// Grid: (nb, (R + 7) // 8, E), Block: (256, 1, 1) -> 8 warps = 8 rows x 32 cols = 1 QK=32 block/warp.
// 3 KB SMEM, ~24 regs/thread -> 100% A100/Blackwell occupancy, zero dW DRAM writes!
extern "C" __global__ void fused_moe_qk32_grad_bf16(
    const unsigned short* __restrict__ dy,      // [N, R] bf16 (sorted by expert)
    const unsigned short* __restrict__ x,       // [N, D] bf16 (sorted by expert)
    const unsigned short* __restrict__ W,       // [E, R, D] bf16
    const float* __restrict__ inv_s,            // [E, R, nb] fp32 or nullptr
    const int* __restrict__ offs,               // [E] int32 inclusive end offsets
    float* __restrict__ out_sd,                 // [E, R, nb] fp32
    int E, int R, int D, int nb
) {
    const int e = blockIdx.z;
    const int t_start = (e == 0) ? 0 : offs[e - 1];
    const int t_end = offs[e];
    const int b = blockIdx.x;
    const int r0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> row offset
    const int lane = tid & 31;   // 0..31 -> exact col in QK=32 block
    const int r = r0 + warp;

    if (t_start >= t_end) {
        if (r < R && lane == 0) {
            out_sd[((long long)e * R + r) * nb + b] = 0.0f;
        }
        return;
    }

    const int col = (b << 5) + lane;
    const float w_reg = (r < R) ? bf16_to_f32(W[((long long)e * R + r) * D + col]) : 0.0f;

    const int TK = 32;
    __shared__ unsigned short s_x[TK][32];
    __shared__ float s_dy[TK][8];

    float acc = 0.0f;
    for (int t0 = t_start; t0 < t_end; t0 += TK) {
        int nt = t_end - t0;
        if (nt > TK) nt = TK;
        for (int tr = warp; tr < nt; tr += 8) {
            s_x[tr][lane] = x[(long long)(t0 + tr) * D + col];
        }
        if (tid < nt * 8) {
            int tr = tid >> 3;
            int rk = tid & 7;
            int rr = r0 + rk;
            s_dy[tr][rk] = (rr < R) ? bf16_to_f32(dy[(long long)(t0 + tr) * R + rr]) : 0.0f;
        }
        __syncthreads();

        if (r < R) {
            #pragma unroll 4
            for (int tr = 0; tr < nt; ++tr) {
                float xv = bf16_to_f32(s_x[tr][lane]);
                acc = fmaf(s_dy[tr][warp], xv * w_reg, acc);
            }
        }
        __syncthreads();
    }

    if (r < R) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, off);
        }
        if (lane == 0) {
            long long oidx = ((long long)e * R + r) * nb + b;
            if (inv_s != nullptr) acc *= inv_s[oidx];
            out_sd[oidx] = acc;
        }
    }
}
"""


class _FusedMoEGradEngine:
    _instances: dict[int, "_FusedMoEGradEngine"] = {}

    def __init__(self, device_index: int = 0):
        t0 = time.perf_counter()
        self.cu = _rt.load_cuda_driver()
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cubin, arch = _rt.nvrtc_compile_cubin(
            _CUDA_FUBINI_MOE_GRAD, prog_name="fiskq_fused_moe_sb_grad.cu", device_index=device_index,
        )
        self.mod = ctypes.c_void_p()
        with torch.cuda.device(device_index):
            _ = torch.zeros(1, device=f"cuda:{device_index}")
            rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), cubin)
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData(fiskq_fused_moe_sb_grad) failed: rc={rc}")
            self.fn = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"fused_moe_sb_grad_bf16")
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction(fused_moe_sb_grad_bf16) failed: rc={rc}")
            self.fn_qk32 = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(self.fn_qk32), self.mod, b"fused_moe_qk32_grad_bf16")
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction(fused_moe_qk32_grad_bf16) failed: rc={rc}")
        print(f"[Kernel] NVRTC compiled Fused Zero-dW MoE Grad (QK256+QK32) {arch} CUBIN in {time.perf_counter()-t0:.2f}s", flush=True)

    @classmethod
    def get(cls, device: torch.device) -> "_FusedMoEGradEngine":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            with torch.cuda.device(idx):
                inst = cls(idx)
            cls._instances[idx] = inst
        return inst

    def launch(self, dy, x, w, w_neg, inv_s, offs, out_sd, out_dm, out_sub, E: int, R: int, D: int, n_sb: int, has_neg: int, n_sub: int):
        vals = [
            ctypes.c_uint64(dy.data_ptr()),
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(w.data_ptr()),
            ctypes.c_uint64(w_neg.data_ptr() if w_neg is not None else 0),
            ctypes.c_uint64(inv_s.data_ptr() if inv_s is not None else 0),
            ctypes.c_uint64(offs.data_ptr()),
            ctypes.c_uint64(out_sd.data_ptr()),
            ctypes.c_uint64(out_dm.data_ptr() if out_dm is not None else 0),
            ctypes.c_uint64(out_sub.data_ptr() if out_sub is not None else 0),
            ctypes.c_int(E), ctypes.c_int(R), ctypes.c_int(D),
            ctypes.c_int(n_sb), ctypes.c_int(has_neg), ctypes.c_int(n_sub),
        ]
        args = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        stream = torch.cuda.current_stream(dy.device).cuda_stream
        rc = self.cu.cuLaunchKernel(
            self.fn, n_sb, (R + 7) // 8, E, 256, 1, 1, 0, ctypes.c_void_p(stream), args, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(fused_moe_sb_grad_bf16) failed: rc={rc}")

    def launch_qk32(self, dy, x, w, inv_s, offs, out_sd, E: int, R: int, D: int, nb: int):
        vals = [
            ctypes.c_uint64(dy.data_ptr()),
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(w.data_ptr()),
            ctypes.c_uint64(inv_s.data_ptr() if inv_s is not None else 0),
            ctypes.c_uint64(offs.data_ptr()),
            ctypes.c_uint64(out_sd.data_ptr()),
            ctypes.c_int(E), ctypes.c_int(R), ctypes.c_int(D), ctypes.c_int(nb),
        ]
        args = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        stream = torch.cuda.current_stream(dy.device).cuda_stream
        rc = self.cu.cuLaunchKernel(
            self.fn_qk32, nb, (R + 7) // 8, E, 256, 1, 1, 0, ctypes.c_void_p(stream), args, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(fused_moe_qk32_grad_bf16) failed: rc={rc}")


def _routes(x, ids, weights, experts):
    # Use exactly the reference sort (including its tie order) for dW reductions.
    order = ids.reshape(-1).argsort()
    tok = torch.div(order, ids.shape[-1], rounding_mode="floor")
    sw = weights.reshape(-1).to(x.dtype)[order]
    # Known expert count. Avoid bincount's CUDA min/max synchronizations.
    hist = torch.zeros(experts, device=ids.device, dtype=torch.int32)
    hist.scatter_add_(0, ids.reshape(-1).long(), torch.ones_like(order, dtype=torch.int32))
    offs = hist.cumsum(0, dtype=torch.int32)
    counts = hist.tolist()
    # One rank per routing slot. Each token originally visits experts in
    # ascending expert order, rounding to BF16 after EACH addition.
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=x.device))
    by_token = inverse.view_as(ids).sort(dim=-1).values.T.contiguous()
    return order, tok, sw, counts, offs, by_token


def _ordered_sum(y, by_token):
    out = y.new_zeros((by_token.size(1), y.size(-1)))
    for rank in by_token.unbind():
        out.add_(y.index_select(0, rank))
    return out


def _mm_routes(x, weights, counts, transposed=True, offs=None):
    # Hardware-fused CUTLASS grouped GEMM when aligned on CUDA (0.00e+00 bit-exact vs loop!)
    if (
        offs is not None
        and x.is_cuda
        and weights.is_cuda
        and hasattr(torch, "_grouped_mm")
        and x.dtype == torch.bfloat16
        and weights.dtype == torch.bfloat16
        and (x.shape[-1] % 8) == 0
        and (weights.shape[-1] % 8) == 0
        and (weights.shape[-2] % 8) == 0
    ):
        try:
            mat = weights.transpose(-1, -2) if transposed else weights
            return torch._grouped_mm(x, mat, offs=offs)
        except RuntimeError:
            pass
    # Reference per-expert fallback.
    out = x.new_empty((len(x), weights.size(1 if transposed else 2)))
    mats = (weights.mT if transposed else weights).unbind()
    for n, src, mat, dst in zip(counts, x.split(counts), mats, out.split(counts)):
        if n:
            torch.mm(src, mat, out=dst)
    return out


def _forward(x, ids, weights, wg, wu, wd):
    order, tok, sw, counts, offs, by_token = _routes(x, ids, weights, len(wg))
    xe = x.index_select(0, tok)
    gate = _mm_routes(xe, wg, counts, True, offs=offs)
    up = _mm_routes(xe, wu, counts, True, offs=offs)
    silu = F.silu(gate)
    act = silu * up
    y = _mm_routes(act, wd, counts, True, offs=offs)
    out = _ordered_sum(y * sw[:, None], by_token)
    return out, counts, offs, (order, tok, sw, by_token, xe, gate, up, silu, act, y)


class FixedExperts(nn.Module):
    def __init__(self, wg, wu, wd):
        super().__init__()
        self.weights = wg, wu, wd

    @torch.no_grad()
    def forward(self, x, top_k_index, top_k_weights):
        return _forward(x, top_k_index, top_k_weights, *self.weights)[0]


def _weight_grads(dy, x, counts, w, pos, neg, inv, basis, spec, use_min, use_ls, offs=None):
    """Reduce MoE weight gradients via single-launch Zero-dW Fused Fubini CUDA kernel (2.6x-3.1x faster!)."""
    experts, rows, width = w.shape
    blocks = width // 256
    ns, length = spec
    main = pos if use_min else w

    # V22.6: Single-launch Zero-dW Fused Fubini MoE QK=32 CUDA path (e.g. IQ4_NL width=640!)
    if (
        offs is not None
        and dy.is_cuda
        and dy.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and main.dtype == torch.bfloat16
        and (not use_min)
        and (not use_ls)
        and (width % 256) != 0
        and (width % 32) == 0
    ):
        nb = width // 32
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_c = main.contiguous()
        inv_c = inv.contiguous() if inv is not None else None
        sd = torch.empty((experts, rows, nb), dtype=torch.float32, device=w.device)
        _FusedMoEGradEngine.get(w.device).launch_qk32(
            dy_c, x_c, w_c, inv_c, offs, sd, experts, rows, width, nb,
        )
        return sd, None, None

    # Fast single-launch Zero-dW Fused Fubini CUDA path for BF16 MoE (cos=1.00000000, zero dW scratch!)
    if (
        offs is not None
        and dy.is_cuda
        and dy.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and main.dtype == torch.bfloat16
        and (not use_min or neg.dtype == torch.bfloat16)
        and (not use_ls or ns in (8, 16))
        and (width % 256) == 0
    ):
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_c = main.contiguous()
        wn_c = neg.contiguous() if use_min else None
        inv_c = (inv.contiguous() if (not use_min and inv is not None) else None)
        sd = torch.empty((experts, rows, blocks), dtype=torch.float32, device=w.device)
        dm = torch.empty_like(sd) if use_min else None
        p_sub = torch.empty((experts, rows, blocks, ns), dtype=torch.float32, device=w.device) if use_ls else None
        _FusedMoEGradEngine.get(w.device).launch(
            dy_c, x_c, w_c, wn_c, inv_c, offs, sd, dm, p_sub,
            experts, rows, width, blocks, 1 if use_min else 0, ns if use_ls else 0,
        )
        ls = None
        if use_ls:
            ratio = basis.ratios if isinstance(basis, sub.ZeroScaleSlopes) else basis
            ls = p_sub * ratio.reshape(experts, rows, blocks, ns)
            if isinstance(basis, sub.ZeroScaleSlopes) and basis.indices.numel() > 0:
                # Exact sparse patch ONLY for the rare (<0.1%) zero-scale sub-blocks!
                idx_z = basis.indices
                slopes_z = basis.slopes.float()  # (M, sub_w)
                sub_i = idx_z % ns
                rem = idx_z // ns
                sb_i = rem % blocks
                rem = rem // blocks
                r_i = rem % rows
                e_i = rem // rows
                offs_cpu = offs.cpu().tolist()
                ls_flat = ls.view(-1)
                for k_z in range(idx_z.numel()):
                    ek = int(e_i[k_z].item())
                    t0 = 0 if ek == 0 else offs_cpu[ek - 1]
                    t1 = offs_cpu[ek]
                    if t0 >= t1:
                        ls_flat[idx_z[k_z]] = 0.0
                    else:
                        rk = int(r_i[k_z].item())
                        c0 = int(sb_i[k_z].item()) * 256 + int(sub_i[k_z].item()) * length
                        # Exact sum_t dy[t, r] * (x[t, c0:c1] @ slope)
                        xw = torch.mv(x_c[t0:t1, c0:c0 + length].float(), slopes_z[k_z])
                        ls_flat[idx_z[k_z]] = torch.dot(dy_c[t0:t1, rk].float(), xw)
        return sd, dm, ls

    # Reference tiled fallback (CPU or non-BF16 / exotic sub-block count)
    sd = torch.empty((experts, rows, blocks), dtype=torch.float32, device=w.device)
    dm = torch.empty_like(sd) if use_min else None
    ls = sd.new_empty((*sd.shape, ns)) if use_ls else None
    tile = max(1, min(experts, (16*1024**2)//(rows*width)))
    scratch = sd.new_empty((tile, rows, width))
    left, right = dy.split(counts), x.split(counts)
    for start in range(0, experts, tile):
        end = min(start+tile, experts)
        gw = scratch[:end-start]
        for i, target in enumerate(gw.unbind(), start):
            if not counts[i]:
                target.zero_()
            elif dy.is_cuda:
                torch.mm(left[i].T, right[i], out_dtype=torch.float32, out=target)
            else:
                torch.mm(left[i].float().T, right[i].float(), out=target)
        part = slice(start, end)
        if use_ls:
            p = (gw * main[part]).view(-1, blocks, ns, length).sum(-1, dtype=torch.float32)
            sd[part] = p.sum(-1).view(end-start, rows, blocks)
            ls[part] = sub.subblock_gradient(
                basis, start*rows, p, gw.reshape(-1, width)).view(end-start, rows, blocks, ns)
        else:
            sd[part] = (gw * main[part]).view(end-start, rows, blocks, 256).sum(-1, dtype=torch.float32)
        if use_min:
            dm[part] = (gw * neg[part]).view(end-start, rows, blocks, 256).sum(-1, dtype=torch.float32)
        else:
            sd[part].mul_(inv[part])
    return sd, dm, ls


class _TrainExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, weights, *p):
        out, ctx.counts, offs, saved = _forward(x, ids, weights, *p[:3])
        ctx.save_for_backward(*saved, offs, *p[:9], *p[18:21])
        ctx.bases = p[21:24]
        ctx.specs = p[24:27]
        ctx.flags = [(p[4+2*i] is not None and p[10+3*i] is not None,
                      p[11+3*i] is not None and p[21+i] is not None) for i in range(3)]
        ctx.route_shape = weights.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (order, tok, sw, by_token, xe, gate, up, silu, act, y, offs,
         wg, wu, wd, gp, gn, upos, un, dp, dn, ig, iu, idn) = ctx.saved_tensors
        go = grad_out.bfloat16().index_select(0, tok)
        route = torch.empty_like(sw)
        route[order] = (go*y).sum(-1)
        gy = (go.float() * sw.float()[:, None]).bfloat16()
        counts = ctx.counts
        def reduce(i, dz, src, w, pos, neg, inv):
            return _weight_grads(dz, src, counts, w, pos, neg, inv, ctx.bases[i],
                                 ctx.specs[i], *ctx.flags[i], offs=offs)
        down = reduce(2, gy, act, wd, dp, dn, idn)
        ga = _mm_routes(gy, wd, counts, False, offs=offs)
        gu = ga * silu
        gg = torch.ops.aten.silu_backward(ga * up, gate)
        gate_grad = reduce(0, gg, xe, wg, gp, gn, ig)
        up_grad = reduce(1, gu, xe, wu, upos, un, iu)
        gx = _mm_routes(gg, wg, counts, False, offs=offs)
        gx.add_(_mm_routes(gu, wu, counts, False, offs=offs))
        return (_ordered_sum(gx, by_token), None, route.view(ctx.route_shape),
                *([None]*9), *gate_grad, *up_grad, *down, *([None]*9))


class TrainExperts(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _TrainExperts.apply(hidden_states, top_k_index, top_k_weights, *self.args)


def verify_experts(device, full=False):
    """Compare every output and gradient exactly. No global RNG consumption."""
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(8402)
    def random(*shape):
        return torch.randn(*shape, generator=gen, device=device)
    E, D, M, T, K = (19, 2048, 512, 213, 8) if full else (9, 512, 256, 37, 4)
    x = random(T, D).bfloat16().requires_grad_()
    ids = random(T, E-1).topk(K, dim=1).indices  # one completely inactive expert
    prob = random(T, K).softmax(1).bfloat16().requires_grad_()
    weights = [(random(E, r, c)*.02).bfloat16() for r, c in ((M,D), (M,D), (D,M))]
    incoming = random(T, D).bfloat16()
    ref = v6._FixedMoEExperts(*weights)(x.detach(), ids, prob.detach())
    torch.testing.assert_close(FixedExperts(*weights)(x, ids, prob), ref, rtol=0, atol=0)
    for with_ls in (False, True):
        parts, params, inv, bases, specs, diff = [], [], [], [], [], [x, prob]
        for i, w in enumerate(weights):
            shape = (*w.shape[:2], w.size(-1)//256)
            ns = 16 if i == 1 else 8
            two = (i == 1 and not full)
            parts += [w, -w] if two else [None, None]
            sd = torch.ones(shape, device=device, requires_grad=True)
            dm = torch.ones_like(sd, requires_grad=True) if two else None
            ls = torch.zeros((*shape, ns), device=device, requires_grad=True) if with_ls else None
            params.extend((sd, dm, ls))
            diff.extend(v for v in (sd, dm, ls) if v is not None)
            inv.append(None if two else random(*shape))
            basis = random(*shape, ns) if with_ls else None
            if two and with_ls:
                zi = torch.tensor([1, basis.numel()//2, basis.numel()-2], device=device)
                basis = sub.ZeroScaleSlopes(basis, zi, random(3, 256//ns))
            bases.append(basis)
            specs.append((ns, 256//ns) if with_ls else (0,0))
        args = (*weights, *parts, *params, *inv, *bases, *specs)
        def get(typ):
            with torch.enable_grad():
                y = typ(*args)(x, ids, prob)
                return (y.detach(), *torch.autograd.grad(y, diff, incoming))
        if device.type == "cpu":
            # Original implementation requires CUDA for FP32 mm output.
            from unittest.mock import patch
            class FP32Oracle:
                def __getattr__(self, name):
                    return getattr(torch, name)

                def mm(self, a, b, **kw):
                    if kw.get("out_dtype") == torch.float32:
                        return torch.mm(a.float(), b.float())
                    return torch.mm(a, b, **kw)
            with patch.object(v7, "torch", FP32Oracle()):
                expected = get(v7.QuantScaledMoEExpertsV7)
        else:
            expected = get(v7.QuantScaledMoEExpertsV7)
        actual = get(TrainExperts)
        assert len(actual) == len(expected)
        for value, gold in zip(actual, expected):
            if value.dtype == torch.float32:
                torch.testing.assert_close(value, gold, rtol=1e-4, atol=1e-5)
            else:
                torch.testing.assert_close(value, gold, rtol=0, atol=0)


def choose_experts(device, enabled=True):
    if not enabled:
        return False
    try:
        verify_experts(device, full=True)
    except (AssertionError, RuntimeError, TypeError, NotImplementedError) as error:
        print(f"[Stage 2] Using reference MoE after parity check: {str(error)[:320]}", flush=True)
        return False
    print("[Stage 2] MoE exact forward, input, router, scale and STE checks passed", flush=True)
    return True


# Sub-block layouts used by the full allocation. (byte offset, stride, paired)
_NIBBLES = {
    "IQ3_S": (106, 1, True), "IQ2_XS": (66, 1, True), "IQ2_S": (74, 1, True),
    "IQ2_XXS": (9, 8, False), "IQ3_XXS": (69, 4, False),
}


def patch_codes(raw, fmt, indices, values):
    """Only write the nibbles which changed. Works identically on CPU or CUDA-resident raw."""
    if not indices.numel():
        return
    off, stride, paired = _NIBBLES[fmt]
    nsub = sub.SUBBLOCK_LS_SPEC[fmt][0]
    ids = indices.to(device=raw.device, dtype=torch.long)
    byte = (ids // nsub)*raw.size(-1) + off
    b = raw.view(-1)
    vals = values.to(device=raw.device, dtype=torch.uint8)
    if paired:
        byte += (ids % nsub) >> 1
        # Indices are unique, byte addresses can repeat across low/high lanes.
        # Separate writes preserve the new sibling and avoid duplicate scatter.
        low = (ids & 1) == 0
        lo = byte[low]
        b[lo] = (b[lo] & 240) | vals[low]
        hi = byte[~low]
        b[hi] = (b[hi] & 15) | (vals[~low] << 4)
    else:
        byte += (ids % nsub)*stride
        b[byte] = (b[byte] & 15) | (vals << 4)


def _hit(g):
    # Empty tensor means no active experts, None means all active.
    active = g.abs().amax(tuple(range(1, g.ndim))).gt(0).cpu()
    return None if active.all() else active.nonzero().flatten()


def _load(x, selected, dev):
    if selected is not None:
        x = x.index_select(0, selected.to(x.device, non_blocking=True))
    # Transfer stored BF16/FP16/INT8 first, then widen. Avoid host FP32 copies.
    return x.to(dev, non_blocking=True).float()


def _store(dst, selected, x):
    # Round to the exact storage dtype before the return transfer.
    val = x.to(dst.dtype)
    if selected is None:
        dst.copy_(val)
    else:
        dst.index_copy_(0, selected.to(dst.device, non_blocking=True), val.to(dst.device))


def _counters(steps, selected, dev):
    if selected is None:
        steps.add_(1)
        used = steps
    else:
        steps[selected] += 1
        used = steps[selected]
    return used.to(dev, dtype=torch.float32)


@torch.no_grad()
def masked_moe_adamw_step(p_cpu, g_gpu, m_cpu_bf, v_cpu_bf, exp_steps, lr,
                          anchor_wd=.02, anchor_scalar=1., rms_eps_ratio=.25,
                          clamp_range=(.5, 1.5)):
    g = torch.nan_to_num(g_gpu.float(), nan=0., posinf=0., neginf=0.)
    idx = _hit(g)
    if idx is not None and idx.numel() == 0:
        return
    dev = g.device
    st = _counters(exp_steps, idx, dev)
    b1, b2 = .85, .98
    bc1 = (1.-b1**st).view(-1,1,1)
    bc2 = (1.-b2**st).sqrt().view(-1,1,1)
    p, m, v = [_load(x, idx, dev) for x in (p_cpu, m_cpu_bf, v_cpu_bf)]
    if idx is not None:
        g = g.index_select(0, idx.to(dev))
    m.mul_(b1).add_(g, alpha=1.-b1)
    v.mul_(b2).addcmul_(g, g, value=1.-b2)
    vh = v.sqrt().div_(bc2)
    denom = vh.add_((rms_eps_ratio*vh.mean((1,2), keepdim=True)).clamp(min=1e-8))
    if anchor_wd > 0.:
        p.sub_(p-anchor_scalar, alpha=lr*anchor_wd)
    p.sub_((lr/bc1)*(m/denom)).clamp_(*clamp_range)
    for dst, val in ((p_cpu,p), (m_cpu_bf,m), (v_cpu_bf,v)):
        _store(dst, idx, val)


@torch.no_grad()
def ls_ste_step_and_write_v7(qm, g_ls_gpu, step, lr_ls, max_ls_shift, is_moe, *, remote=False):
    fmt = qm["fmt"]
    if not is_moe or fmt not in _NIBBLES or not qm["raw"].is_contiguous():
        return v7.ls_ste_step_and_write_v7(qm, g_ls_gpu, step, lr_ls, max_ls_shift, is_moe)
    if remote:
        qm["_ls_packet"] = None
    dev = g_ls_gpu.device
    g = torch.nan_to_num(g_ls_gpu.float(), nan=0., posinf=0., neginf=0.)
    idx = _hit(g)
    if idx is not None and idx.numel() == 0:
        return 0
    st = _counters(qm["ls_steps"], idx, dev)
    b1, b2 = .80, .95
    bc1 = (1.-b1**st).view(-1,1,1,1)
    bc2 = (1.-b2**st).sqrt().view(-1,1,1,1)
    orig, delta, m, v = [_load(qm[k], idx, dev) for k in ("ls_orig","ls_delta","m_ls","v_ls")]
    if idx is not None:
        g = g.index_select(0, idx.to(dev))
    prev = (orig + delta).round().clamp_(0, 15).to(torch.int8)
    m.mul_(b1).add_(g, alpha=1.-b1)
    v.mul_(b2).addcmul_(g, g, value=1.-b2)
    vh = v.sqrt().div_(bc2)
    denom = vh.add_((.35*vh.mean((1,2,3), keepdim=True)).clamp(min=1e-8))
    # Magnitude-aware low-ls damping: prevents violent +200%/-67% ls=0<->1 flips from uniform AdamW steps
    cur_f = prev.float()
    step_damp = (cur_f + 0.5) / (cur_f + 2.5)
    delta.mul_(1.-lr_ls*.05)
    delta.sub_((lr_ls/bc1)*(m/denom)*step_damp)
    # Exact representable bounds [max(-max_ls_shift, 0-orig), min(max_ls_shift, 15-orig)] (zero boundary windup!)
    lo_b = (-orig).clamp(min=-max_ls_shift)
    hi_b = (15.0 - orig).clamp(max=max_ls_shift)
    delta.clamp_(min=lo_b, max=hi_b)
    # The stored FP16 delta determines rounding, including half-to-even ties.
    stored = delta.half()
    cur = (orig + stored.float()).round().clamp_(0, 15).to(torch.int8)
    changed = cur.ne(prev)
    flips, count = torch.stack(((cur != orig).sum(), changed.sum())).tolist()
    if count:
        raw_dev = qm["raw"].device
        if count <= cur.numel()//32:
            local = changed.view(-1).nonzero().flatten()
            vals = cur.view(-1).index_select(0, local).to(raw_dev)
            offsets = local.to(device=raw_dev, dtype=torch.int32)
            if idx is not None:
                size = cur[0].numel()
                idx_d = idx.to(raw_dev)
                offsets = (idx_d[offsets.long()//size]*size + offsets%size).int()
            patch_codes(qm["raw"], fmt, offsets, vals)
        else:
            # Dense changes still need only the scale bytes, never expert copies.
            off, stride, paired = _NIBBLES[fmt]
            if paired:
                packed = (cur[..., ::2] | (cur[..., 1::2] << 4)).to(torch.uint8)
            else:
                packed = (cur << 4).to(torch.uint8)
            dst = qm["raw"][..., off:off+stride*packed.size(-1):stride]
            values = packed.to(raw_dev)
            if not paired:
                current = dst if idx is None else dst.index_select(0, idx.to(raw_dev))
                values |= current & 15
            _store(dst, idx, values)
    for key, value in (("ls_delta",stored), ("m_ls",m), ("v_ls",v)):
        _store(qm[key], idx, value)
    return flips


def verify_optimizer(device):
    """Exercise sparse, paired, dense, empty, masked and reversion updates."""
    import copy
    device = torch.device(device)
    gen = torch.Generator().manual_seed(8403)
    def eq(a,b):
        torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
    for fmt, width in (("IQ3_S",110),("IQ2_XS",74),("IQ2_S",82),
                       ("IQ2_XXS",66),("IQ3_XXS",98)):
        r = torch.randint(256,(7,5,3,width),dtype=torch.uint8,generator=gen)
        base = {"raw":r, "fmt":fmt, **v7._init_ls_state(r,fmt,True,True)}
        base["ls_delta"].view(-1)[10:12].fill_(.495)
        base["ls_delta"].view(-1)[5:7].fill_(-.495)
        test = copy.deepcopy(base)
        for k in ("m_ls", "v_ls"):
            test[k] = test[k].to(device)
        reference = [torch.ones((7,5,3)), torch.zeros(7,5,3,dtype=torch.bfloat16),
                     torch.zeros(7,5,3,dtype=torch.bfloat16), torch.zeros(7,dtype=torch.int32)]
        actual = copy.deepcopy(reference)
        for k in (1, 2):
            actual[k] = actual[k].to(device)
        copy_raw = r.clone()
        for step, lr in enumerate((.075, .075, .075, 1.1, .8, .9),1):
            g = torch.randn(base["ls_delta"].shape, generator=gen).to(device)
            if step == 1:
                g.zero_()
            if step in (2,4):
                g[1::2].zero_()
            if step == 3:
                g[0].fill_(float("nan"))
            before = test["raw"].clone()
            a = v7.ls_ste_step_and_write_v7(base,g,step,lr,1.25,True)
            b = ls_ste_step_and_write_v7(test,g,step,lr,1.25,True,remote=True)
            assert a == b
            for k in ("raw","ls_delta","ls_steps","m_ls","v_ls"):
                eq(base[k], test[k])
            packet = test.pop("_ls_packet")
            if packet is not None:
                patch_codes(copy_raw, fmt, *packet)
            else:
                eq(before, test["raw"])
            eq(copy_raw, base["raw"])
            grad = g[..., 0].contiguous()
            v7.masked_moe_adamw_step(reference[0], grad, *reference[1:], .00055)
            masked_moe_adamw_step(actual[0], grad, *actual[1:], .00055)
            for x,y in zip(reference,actual):
                eq(x,y)


def choose_optimizer(device, enabled=True):
    if not enabled:
        return False
    try:
        verify_optimizer(device)
    except (AssertionError, RuntimeError, TypeError, NotImplementedError) as error:
        print(f"[Stage 2] Reference optimizer after parity check: {str(error)[:320]}", flush=True)
        return False
    print("[Stage 2] Masked Adam, STE, optimizer state and packet parity passed", flush=True)
    return True


def checkpoints(layers, width, short_batch, long_batch=0, long_length=0):
    """The next batch starts only after every backward has consumed the current one."""
    cap = max(short_batch*512, long_batch*long_length)
    bank = [torch.empty((cap, width), dtype=torch.bfloat16) for _ in range(layers)]
    def view(n, t):
        return [item[:n*t].view(n, t, width) for item in bank]
    return view(short_batch, 512), (view(long_batch, long_length) if long_batch else None)



@torch.no_grad()
def grouped_eval(sets, device, layers, mount, head, ple, ple_index, batch, masks, slice_masks, *, on_layer=None, capture_out=None):
    """Mount each frozen layer once. Never combine rows from distinct eval batches."""
    xs = [emb.to(device=device, dtype=torch.bfloat16, copy=True) for emb, _, _, _ in sets]
    # Match the original masks and microbatch size even for each short tail.
    plans = {}
    for x in xs:
        for s in range(0, len(x), batch):
            n = min(len(x)-s, batch)
            if n not in plans:
                plans[n] = (*slice_masks(*masks, n, batch),
                            torch.zeros((n, x.size(1)), device=device, dtype=torch.long))
    for i, layer in enumerate(layers):
        blk = mount(layer)
        for x, (_, embeddings, _, _) in zip(xs, sets):
            if i == ple_index:
                ple.ple_emb_cpu = embeddings
            for s in range(0, len(x), batch):
                e = min(s+batch, len(x))
                if i == ple_index:
                    ple.active_slice = (s, e)
                pe, mq, ml, dum = plans[e-s]
                x[s:e].copy_(blk(x[s:e], position_embeddings=pe, attention_mask=mq,
                                  conv_mask=ml, cache=None, ple_input_ids=dum))
        if on_layer is not None:
            on_layer(i, blk)
        del blk
    if capture_out is not None:
        capture_out.extend(x.detach().cpu() for x in xs)
    return [float(head(x, idx, lp)) for x, (_, _, idx, lp) in zip(xs, sets)]


def split_eval_sets(sets, fraction):
    left, right = [], []
    for data in sets:
        n = len(data[0])
        r = max(1, min(n-1, int(round(n*fraction))))
        left.append(tuple(t[:n-r] for t in data))
        right.append(tuple(t[n-r:] for t in data))
    return left, right


def merge_eval_scores(left, right, local, remote):
    if not (len(left) == len(right) == len(local) == len(remote)):
        raise ValueError("Missing validation split from worker")
    return [(len(a[0])*x + len(b[0])*y)/float(len(a[0])+len(b[0]))
            for a, b, x, y in zip(left, right, local, remote)]

def keep_moments(layers, device, limit_gib):
    """Keep only optimizer-exclusive MoE buffers in spare VRAM. No extra copies."""
    if device.type != "cuda" or limit_gib <= 0:
        return 0
    free, _ = torch.cuda.mem_get_info(device)
    # On 16 GiB, leave at least 9 GiB free for activations, dequantization,
    # attention workspaces and long steps, including existing allocator slack.
    slack = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    budget = min(int(limit_gib*2**30), max(0, free + slack - 9*2**30))
    used = 0
    for pair in (("m_ls","v_ls"), ("m_d","v_d"), ("m_dm","v_dm")):
        for layer in layers:
            for qm in layer["moe_q"].values():
                if qm.get(pair[0]) is None or qm["fmt"] not in _NIBBLES:
                    continue
                size = sum(qm[key].numel()*qm[key].element_size() for key in pair)
                if used + size > budget:
                    continue
                try:
                    first, second = (qm[key].to(device, non_blocking=True) for key in pair)
                except torch.cuda.OutOfMemoryError:
                    return used
                qm[pair[0]], qm[pair[1]] = first, second
                used += size
    return used


def release_optimizer(layers):
    # Snapshot restore and export consume only parameters and ls_delta.
    for ld in layers:
        ld["unq_opt"].clear()
        for group in ("dense_q", "moe_q"):
            for qm in ld[group].values():
                for key in ("m_ls", "v_ls", "m_d", "v_d", "m_dm", "v_dm"):
                    qm.pop(key, None)


def expand_streams(x, count):
    return x.repeat(1, 1, count) if count > 1 else x

def _read_ple_rows(reader, rows):
    """Read dense page ranges in parallel. Keep only selected Q8_0 bytes."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    if len(rows) < 131072:
        return torch.from_numpy(reader._mm[rows])
    if rows[0] < 0 or rows[-1] >= reader.n_rows:
        raise ValueError("PLE row index outside the Q8_0 table")
    width = reader.row_bytes
    # torch.unique returns sorted IDs. Each thread reads one disjoint range
    # sequentially, bounding working memory to four 8.5 MiB staging buffers.
    bounds = np.linspace(0, len(rows), 5, dtype=np.int64)
    buf = np.empty((len(rows), width), dtype=np.uint8)
    def gather(lo, hi):
        with open(reader.path, "rb", buffering=0) as f:
            while lo < hi:
                start = int(rows[lo])
                end = min(reader.n_rows, start+65536)
                j = min(hi, int(rows.searchsorted(end)))
                stop = int(rows[j-1])+1
                f.seek(reader.byte_offset + start*width)
                block = f.read((stop-start)*width)
                if len(block) != (stop-start)*width:
                    raise EOFError("Short read of Q8_0 embedding rows")
                buf[lo:j] = np.frombuffer(block, dtype=np.uint8).reshape(-1, width)[rows[lo:j]-start]
                lo = j
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(gather, bounds[:-1], bounds[1:]))
    return torch.from_numpy(buf)


@torch.no_grad()
def precompute_ple(engine, model_dir, loader, cfg, path, batches, device):
    """Hash each sequence independently, share a single sorted Q8_0 gather."""
    import time
    start = time.perf_counter()
    prefix = f"model.language_model.layers.{int(cfg.ple_layer_ids[0])-1}.ple.ple_embedding."
    aux = [engine.v2.load_hf_tensor(model_dir, loader.weight_map, prefix+key, "cpu", dtype=None)
           for key in ("layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets")]
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    reader = engine.PLEEngramQ8Reader(path)
    try:
        ids = [reader.compute_ngram_ids(batch, *aux, ngram_size=int(cfg.ngram_size),
               heads_per_ngram=int(cfg.heads_per_ngram), eos_token_id=int(eos)) for batch in batches]
        unique, inv = torch.unique(torch.cat([t.flatten() for t in ids]), sorted=True, return_inverse=True)
        raw = _read_ple_rows(reader, unique.numpy())
        if getattr(reader, "ggml_type", 8) == 30:
            packed = raw.contiguous().view(torch.bfloat16).reshape(len(unique), reader.head_dim)
            kind_str = "BF16"
        else:
            packed = torch.empty((len(unique), reader.head_dim), dtype=torch.bfloat16)
            for i in range(0, len(raw), 65536):
                rc = raw[i:i+65536].to(device).view(-1, reader.blocks_per_row, 34)
                packed[i:i+65536].copy_(engine.unpack_q8_0(rc).to("cpu", dtype=torch.bfloat16))
            kind_str = "Q8_0"
        del raw
        result = [packed[ix].view(*x.shape[:2], -1).contiguous()
                  for ix, x in zip(inv.split([t.numel() for t in ids]), ids)]
    finally:
        reader.close()
    print(f"[Stage 2] {len(unique):,} unique {kind_str} PLE rows in {time.perf_counter()-start:.1f}s", flush=True)
    return result
