import ctypes
import os
import sys
import time
import torch
import torch.nn.functional as F
try:
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
except Exception:
    qm = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
from fiskq import runtime as _rt
# Preserve original reference functions before any patching (version-safe across transformers releases)
_ORIG_CHUNK_GATED_DELTA_RULE = getattr(qm, "torch_chunk_gated_delta_rule", None)
_ORIG_CAUSAL_CONV1D_FORWARD = getattr(qm, "causal_conv1d_forward", None)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

CUDA_DELTANET_SRC = r'''
// =========================================================================
// 1. Zero-Copy Batched 64x64 Unit Lower-Triangular TRSM
//    Solves L X1 = R1 and L X2 = R2 simultaneously without torch.cat!
//    Grid: (M, 2) where blockIdx.y==0 -> (R1->X1), blockIdx.y==1 -> (R2->X2)
//    Block: 128 threads (1 thread per column of 128-wide RHS)
//    SMEM: s_L[64][64] (16 KB) + s_X[64][128] (32 KB) = 48 KB
// =========================================================================
extern "C" __global__ void trsm64_dual_fwd(
    const float* __restrict__ L_all,   // (M, 64, 64)
    const float* __restrict__ R1_all,  // (M, 64, 128)
    const float* __restrict__ R2_all,  // (M, 64, 128)
    float* __restrict__ X1_all,        // (M, 64, 128)
    float* __restrict__ X2_all,        // (M, 64, 128)
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int which = blockIdx.y;      // 0 -> R1/X1, 1 -> R2/X2
    const int c = threadIdx.x;         // 0..127

    __shared__ float s_L[64][64];
    __shared__ float s_X[64][128];

    const float* L_ptr = L_all + (long long)m * 4096;
    const float* R_ptr = (which == 0 ? R1_all : R2_all) + (long long)m * 8192;
    float* X_ptr       = (which == 0 ? X1_all : X2_all) + (long long)m * 8192;

    #pragma unroll 4
    for (int idx = c; idx < 4096; idx += 128) {
        int r = idx >> 6;
        int k = idx & 63;
        s_L[r][k] = (k < r) ? L_ptr[idx] : 0.0f;
    }
    __syncthreads();

    for (int i = 0; i < 64; ++i) {
        float val = R_ptr[i * 128 + c];
        const float* l_row = &s_L[i][0];
        #pragma unroll 4
        for (int j = 0; j < i; ++j) {
            val = fmaf(-l_row[j], s_X[j][c], val);
        }
        s_X[i][c] = val;
        X_ptr[i * 128 + c] = val;
    }
}

// =========================================================================
// 2. Zero-Copy Batched 64x64 Transpose TRSM (Backward: L^T dR1=dX1, L^T dR2=dX2)
// =========================================================================
extern "C" __global__ void trsm64_dual_bwd(
    const float* __restrict__ L_all,   // (M, 64, 64)
    const float* __restrict__ dX1_all, // (M, 64, 128)
    const float* __restrict__ dX2_all, // (M, 64, 128)
    float* __restrict__ dR1_all,       // (M, 64, 128)
    float* __restrict__ dR2_all,       // (M, 64, 128)
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int which = blockIdx.y;
    const int c = threadIdx.x;

    __shared__ float s_LT[64][64];
    __shared__ float s_Y[64][128];

    const float* L_ptr  = L_all + (long long)m * 4096;
    const float* dX_ptr = (which == 0 ? dX1_all : dX2_all) + (long long)m * 8192;
    float* dR_ptr       = (which == 0 ? dR1_all : dR2_all) + (long long)m * 8192;

    #pragma unroll 4
    for (int idx = c; idx < 4096; idx += 128) {
        int r = idx >> 6;
        int k = idx & 63;
        s_LT[k][r] = (k < r) ? L_ptr[idx] : 0.0f;
    }
    __syncthreads();

    for (int i = 63; i >= 0; --i) {
        float val = dX_ptr[i * 128 + c];
        const float* lt_row = &s_LT[i][0];
        #pragma unroll 4
        for (int j = i + 1; j < 64; ++j) {
            val = fmaf(-lt_row[j], s_Y[j][c], val);
        }
        s_Y[i][c] = val;
        dR_ptr[i * 128 + c] = val;
    }
}
'''


class _SM120DeltaNetKernels:
    _instances: dict[int, "_SM120DeltaNetKernels"] = {}

    @classmethod
    def get(cls, device: torch.device | int | None = None):
        if device is None:
            idx = torch.cuda.current_device()
        elif isinstance(device, int):
            idx = device
        else:
            idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._instances.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"))
            cls._instances[idx] = inst
        return inst

    def __init__(self, device: torch.device):
        t0 = time.perf_counter()
        self.device = device
        with torch.cuda.device(self.device):
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)
        nvrtc_path = _rt.find_nvrtc_lib()
        if nvrtc_path is None:
            raise FileNotFoundError("Could not locate libnvrtc.so* / nvrtc64_*.dll.")
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(nvrtc_path))

        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cuda = _rt.load_cuda_driver()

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
        if not (self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), CUDA_DELTANET_SRC.encode("utf-8"), b"sm120_deltanet.cu", 0, None, None
        ) == 0):
            raise RuntimeError("nvrtcCreateProgram failed")
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{minor}".encode("utf-8"))
        rc = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, lbuf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC DeltaNet compile error:\n{lbuf.value.decode('utf-8', 'replace')}")

        sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        cbuf = ctypes.create_string_buffer(sz.value)
        self.nvrtc.nvrtcGetCUBIN(prog, cbuf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            if not (self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ctypes.cast(cbuf, ctypes.c_void_p)) == 0):
                raise RuntimeError("cuModuleLoadData failed")
            self.fn_trsm_fwd = ctypes.c_void_p()
            self.fn_trsm_bwd = ctypes.c_void_p()
            if not (self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_trsm_fwd), self.mod, b"trsm64_dual_fwd") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
            if not (self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_trsm_bwd), self.mod, b"trsm64_dual_bwd") == 0):
                raise RuntimeError("cuModuleGetFunction failed")
        print(f"[Kernel] NVRTC compiled Fused DeltaNet Dual-TRSM sm_{maj}{minor} CUBIN in {time.perf_counter() - t0:.2f}s")

    def _launch(self, fn, gx, gy, bx, args):
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        with torch.cuda.device(self.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.cuda.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, stream, params, None)
        if rc != 0:
            raise RuntimeError(f"DeltaNet cuLaunchKernel failed: {rc}")

    def trsm_dual_fwd(self, L, R1, R2):
        M = L.numel() // 4096
        X1 = torch.empty_like(R1)
        X2 = torch.empty_like(R2)
        self._launch(self.fn_trsm_fwd, M, 2, 128, [
            ctypes.c_uint64(L.data_ptr()),
            ctypes.c_uint64(R1.data_ptr()),
            ctypes.c_uint64(R2.data_ptr()),
            ctypes.c_uint64(X1.data_ptr()),
            ctypes.c_uint64(X2.data_ptr()),
            ctypes.c_int(M),
        ])
        return X1, X2

    def trsm_dual_bwd(self, L, dX1, dX2):
        M = L.numel() // 4096
        dR1 = torch.empty_like(dX1)
        dR2 = torch.empty_like(dX2)
        self._launch(self.fn_trsm_bwd, M, 2, 128, [
            ctypes.c_uint64(L.data_ptr()),
            ctypes.c_uint64(dX1.data_ptr()),
            ctypes.c_uint64(dX2.data_ptr()),
            ctypes.c_uint64(dR1.data_ptr()),
            ctypes.c_uint64(dR2.data_ptr()),
            ctypes.c_int(M),
        ])
        return dR1, dR2


class _FusedDualTrsm64Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, L, R1, R2):
        L_c = L.contiguous()
        R1_c = R1.contiguous()
        R2_c = R2.contiguous()
        X1, X2 = _SM120DeltaNetKernels.get(L_c.device).trsm_dual_fwd(L_c, R1_c, R2_c)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(L_c, X1, X2)
        return X1, X2

    @staticmethod
    @torch.autocast(device_type="cuda", enabled=False)
    def backward(ctx, dX1, dX2):
        L_c, X1, X2 = ctx.saved_tensors
        dX1_c = dX1.contiguous() if dX1 is not None else torch.zeros_like(X1)
        dX2_c = dX2.contiguous() if dX2 is not None else torch.zeros_like(X2)
        dR1, dR2 = _SM120DeltaNetKernels.get(L_c.device).trsm_dual_bwd(L_c, dX1_c, dX2_c)
        dL = None
        if ctx.needs_input_grad[0]:
            dL = -(torch.matmul(dR1, X1.transpose(-1, -2)) + torch.matmul(dR2, X2.transpose(-1, -2))).tril(-1)
        return (
            dL,
            dR1 if ctx.needs_input_grad[1] else None,
            dR2 if ctx.needs_input_grad[2] else None,
        )


class _TensorCoreChunkScanFn(torch.autograd.Function):
    """
    Custom autograd chunk recurrence using Blackwell TF32 Tensor Cores (cuBLAS bmm).
    Eliminates 16-step Python autograd graph overhead while keeping exact FP32 state
    and single-batch Tensor Core gradient GEMMs in backward.
    """
    @staticmethod
    def forward(ctx, U, W, Q, K, A, chd, S_init, output_final_state: bool):
        need_bwd = any(ctx.needs_input_grad[:6])
        B, H, N, C, D = U.shape
        BH = B * H
        U2 = U.reshape(BH, N, C, D)
        W2 = W.reshape(BH, N, C, D)
        Q2 = Q.reshape(BH, N, C, D)
        K2 = K.reshape(BH, N, C, D)
        A2 = A.reshape(BH, N, C, C)
        ch2 = chd.reshape(BH, N, 1, 1)

        S = torch.zeros((BH, D, D), device=U.device, dtype=torch.float32) if S_init is None else S_init.reshape(BH, D, D).float().clone()
        O = torch.empty((BH, N, C, D), device=U.device, dtype=torch.float32)
        S_saved = torch.empty((BH, N, D, D), device=U.device, dtype=torch.float32) if need_bwd else None
        V_saved = torch.empty((BH, N, C, D), device=U.device, dtype=torch.float32) if need_bwd else None

        for i in range(N):
            if need_bwd:
                S_saved[:, i] = S
            vn = U2[:, i] - torch.bmm(W2[:, i], S)
            if need_bwd:
                V_saved[:, i] = vn
            O[:, i] = torch.bmm(Q2[:, i], S).baddbmm_(A2[:, i], vn)
            S.mul_(ch2[:, i]).baddbmm_(K2[:, i].transpose(1, 2), vn)

        if need_bwd:
            ctx.save_for_backward(W, Q, K, A, chd, S_saved.view(B, H, N, D, D), V_saved.view(B, H, N, C, D))

        O_out = O.view(B, H, N, C, D)
        S_out = S.view(B, H, D, D) if output_final_state else None
        return O_out, S_out

    @staticmethod
    @torch.autocast(device_type="cuda", enabled=False)
    def backward(ctx, dO, _dS_final):
        W, Q, K, A, chd, S_saved, V_saved = ctx.saved_tensors
        B, H, N, C, D = dO.shape
        BH = B * H
        dO2 = dO.reshape(BH, N, C, D)
        W2 = W.reshape(BH, N, C, D)
        Q2 = Q.reshape(BH, N, C, D)
        K2 = K.reshape(BH, N, C, D)
        A2 = A.reshape(BH, N, C, C)
        ch2 = chd.reshape(BH, N, 1, 1)

        dS = torch.zeros((BH, D, D), device=dO.device, dtype=torch.float32)
        dV = torch.empty((BH, N, C, D), device=dO.device, dtype=torch.float32)
        dS_all = torch.empty((BH, N, D, D), device=dO.device, dtype=torch.float32)

        for i in range(N - 1, -1, -1):
            dS_all[:, i] = dS
            dvi = torch.bmm(A2[:, i].transpose(1, 2), dO2[:, i]).baddbmm_(K2[:, i], dS)
            dV[:, i] = dvi
            dS.mul_(ch2[:, i]).baddbmm_(Q2[:, i].transpose(1, 2), dO2[:, i]).baddbmm_(W2[:, i].transpose(1, 2), dvi, alpha=-1.0)

        dV_5d = dV.view(B, H, N, C, D)
        dS_5d = dS_all.view(B, H, N, D, D)
        dU = dV_5d if ctx.needs_input_grad[0] else None
        dW = -torch.matmul(dV_5d, S_saved.transpose(-1, -2)) if ctx.needs_input_grad[1] else None
        dQ = torch.matmul(dO, S_saved.transpose(-1, -2)) if ctx.needs_input_grad[2] else None
        dK = torch.matmul(V_saved, dS_5d.transpose(-1, -2)) if ctx.needs_input_grad[3] else None
        dA = torch.matmul(dO, V_saved.transpose(-1, -2)) if ctx.needs_input_grad[4] else None
        dchd = (dS_5d * S_saved).sum(dim=(-1, -2)) if ctx.needs_input_grad[5] else None
        return dU, dW, dQ, dK, dA, dchd, None, None


_UPPER_MASK_CACHE = {}


def _get_strictly_upper_mask(chunk_size: int, device: torch.device):
    key = (chunk_size, device)
    m = _UPPER_MASK_CACHE.get(key)
    if m is None:
        m = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device).triu(1)
        _UPPER_MASK_CACHE[key] = m
    return m


@torch.autocast(device_type="cuda", enabled=False)
def fast_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    offsets = kwargs.pop("cu_seqlens", None)
    if offsets is not None:
        bounds = offsets.detach().cpu().tolist()
        if (query.shape[0] != 1 or len(bounds) < 2 or bounds[0] != 0 or
                bounds[-1] != query.shape[1] or any(b < a for a, b in zip(bounds, bounds[1:]))):
            raise ValueError("Packed DeltaNet requires batch size one and valid cumulative token offsets")
        if initial_state is not None and initial_state.shape[0] != len(bounds) - 1:
            raise ValueError("Expected one initial state per packed sequence")
        outputs, states = [], []
        for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
            state = initial_state[i:i + 1] if initial_state is not None else None
            if start == end:
                out = value[:, start:end]
                if output_final_state and state is None:
                    state = value.new_zeros((1, value.size(2), key.size(-1), value.size(-1)), dtype=torch.float32)
            else:
                out, state = fast_chunk_gated_delta_rule(
                    query[:, start:end], key[:, start:end], value[:, start:end],
                    g[:, start:end], beta[:, start:end], chunk_size, state,
                    output_final_state, use_qk_l2norm_in_kernel, **kwargs,
                )
            outputs.append(out)
            if output_final_state:
                states.append(state)
        return torch.cat(outputs, dim=1), torch.cat(states) if output_final_state else None

    if (
        not query.is_cuda
        or chunk_size != 64
        or key.shape[-1] != 128
        or value.shape[-1] != 128
        or (initial_state is not None and torch.is_grad_enabled())
        or (output_final_state and torch.is_grad_enabled())
    ):
        return _ORIG_CHUNK_GATED_DELTA_RULE(
            query, key, value, g, beta,
            chunk_size=chunk_size, initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs,
        )

    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g

    # Normalize Q/K on the smaller num_k_heads (16) BEFORE expanding to num_v_heads (48) (3x less work!)
    query = query.transpose(1, 2).float()
    key = key.transpose(1, 2).float()
    if use_qk_l2norm_in_kernel:
        qk_eps = float(kwargs.get("eps", _QK_L2NORM_EPS))
        query = _l2norm(query, dim=-1, eps=qk_eps)
        key = _l2norm(key, dim=-1, eps=qk_eps)
    query = query * (k_head_dim ** -0.5)

    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.unsqueeze(2).expand(-1, -1, rep, -1, -1).reshape(batch_size, num_v_heads, sequence_length, k_head_dim)
        key = key.unsqueeze(2).expand(-1, -1, rep, -1, -1).reshape(batch_size, num_v_heads, sequence_length, k_head_dim)

    value = value.transpose(1, 2).float()
    beta = beta.transpose(1, 2).float()
    decay = decay.transpose(1, 2).float()

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        decay = F.pad(decay, (0, pad_size))

    num_chunks = (sequence_length + pad_size) // chunk_size
    v_beta = (value * beta.unsqueeze(-1)).reshape(batch_size, num_v_heads, num_chunks, chunk_size, v_head_dim)
    k_beta = (key * beta.unsqueeze(-1)).reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim)
    query = query.reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim)
    key = key.reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim)
    decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    cum_decay = decay.cumsum(dim=3)
    upper_mask = _get_strictly_upper_mask(chunk_size, query.device)
    if torch.is_grad_enabled():
        pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper_mask, float("-inf")).exp()
    else:
        pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
        pairwise_decay.masked_fill_(upper_mask, float("-inf")).exp_()

    ut_system = torch.matmul(k_beta, key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = torch.matmul(query, key.transpose(-1, -2)) * pairwise_decay
    exp_cd = cum_decay.exp()
    decayed_k_beta = k_beta * exp_cd.unsqueeze(-1)

    new_values, k_cumdecay = _FusedDualTrsm64Fn.apply(ut_system, v_beta, decayed_k_beta)

    query_dec = query * exp_cd.unsqueeze(-1)
    key_dec = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = exp_cd[..., -1]

    s_init_f = initial_state.float() if initial_state is not None else None
    core_attn_out, last_recurrent_state = _TensorCoreChunkScanFn.apply(
        new_values, k_cumdecay, query_dec, key_dec, intra_chunk_attn, chunk_decay, s_init_f, output_final_state
    )

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)
    if pad_size:
        core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def fast_causal_conv1d_forward(conv1d, x, cache=None, layer_idx=0, activation=None, **kwargs):
    seq_idx = kwargs.get("seq_idx")
    if seq_idx is not None and cache is None and x.shape[-1]:
        rows = []
        for row, segments in zip(x.unbind(), seq_idx.reshape(x.shape[0], x.shape[-1])):
            cuts = (segments[1:] != segments[:-1]).nonzero().flatten().add(1).tolist()
            ends = [0, *cuts, row.shape[-1]]
            pieces = [fast_causal_conv1d_forward(conv1d, row[None, :, a:b], None, layer_idx,
                        activation=activation, **{k: v for k, v in kwargs.items() if k != "seq_idx"})
                      for a, b in zip(ends, ends[1:])]
            rows.append(torch.cat(pieces, dim=-1))
        return torch.cat(rows)
    if cache is None and activation in ("silu", "swish") and x.is_cuda:
        T = x.shape[-1]
        if conv1d.weight.dtype != x.dtype:
            y = F.conv1d(
                x.to(conv1d.weight.dtype), conv1d.weight, conv1d.bias,
                conv1d.stride, conv1d.padding, conv1d.dilation, conv1d.groups,
            )[..., :T]
            return F.silu(y).to(x.dtype)
        return F.silu(conv1d(x)[..., :T])
    return _ORIG_CAUSAL_CONV1D_FORWARD(conv1d, x, cache, layer_idx, activation=activation, **kwargs)


_PATCHED = False
_QK_L2NORM_EPS = 1e-6


def install_sm120_deltanet(eps: float | None = None):
    """Compile sm_120 DeltaNet Dual-TRSM kernels and monkey-patch Qwen3_5GatedDeltaNet globally."""
    global _PATCHED, _QK_L2NORM_EPS
    if eps is not None:
        _QK_L2NORM_EPS = float(eps)
    _SM120DeltaNetKernels.get()
    if not _PATCHED:
        if qm is not None:
            if hasattr(qm, "torch_chunk_gated_delta_rule"):
                qm.torch_chunk_gated_delta_rule = fast_chunk_gated_delta_rule
            if hasattr(qm, "causal_conv1d_forward"):
                qm.causal_conv1d_forward = fast_causal_conv1d_forward
        _PATCHED = True
    return True


def self_test():
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    _SM120DeltaNetKernels.get()

    print("\n=== Fused sm_120 Gated DeltaNet Forward + Backward Parity & Speed Test ===")
    B, T, Hk, Hv, D = 2, 1024, 16, 48, 128
    g_rng = torch.Generator(device=dev).manual_seed(123)
    q0 = (torch.randn((B, T, Hk, D), device=dev, generator=g_rng) * 0.5).to(torch.bfloat16)
    k0 = (torch.randn((B, T, Hk, D), device=dev, generator=g_rng) * 0.5).to(torch.bfloat16)
    v0 = (torch.randn((B, T, Hv, D), device=dev, generator=g_rng) * 0.5).to(torch.bfloat16)
    dec0 = -torch.rand((B, T, Hv), device=dev, generator=g_rng) * 0.3
    bet0 = torch.sigmoid(torch.randn((B, T, Hv), device=dev, generator=g_rng)).to(torch.bfloat16)
    g_out = torch.randn((B, T, Hv, D), device=dev, dtype=torch.bfloat16, generator=g_rng)

    q_r, k_r, v_r, dec_r, bet_r = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, dec0, bet0)]
    y_ref, _ = _ORIG_CHUNK_GATED_DELTA_RULE(q_r, k_r, v_r, g=dec_r, beta=bet_r, use_qk_l2norm_in_kernel=True)
    y_ref.backward(g_out)

    q_f, k_f, v_f, dec_f, bet_f = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, dec0, bet0)]
    y_fast, _ = fast_chunk_gated_delta_rule(q_f, k_f, v_f, g=dec_f, beta=bet_f, use_qk_l2norm_in_kernel=True)
    y_fast.backward(g_out)

    def rel_err(a, b):
        return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()

    print(f"  Forward out:  rel_err={rel_err(y_fast, y_ref):.2e}, max_abs={(y_fast.float()-y_ref.float()).abs().max().item():.2e}")
    for name, gf, gr in [
        ("dQ", q_f.grad, q_r.grad), ("dK", k_f.grad, k_r.grad), ("dV", v_f.grad, v_r.grad),
        ("dg", dec_f.grad, dec_r.grad), ("dbeta", bet_f.grad, bet_r.grad),
    ]:
        re = rel_err(gf, gr)
        print(f"  Backward {name:5s}: rel_err={re:.2e}, max_abs={(gf.float()-gr.float()).abs().max().item():.2e}")
        assert re < 5e-3, f"Gradient parity failed for {name}: rel_err={re}"
    assert rel_err(y_fast, y_ref) < 2e-3, "Forward parity failed!"

    def bench(fn, iters=8):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    with torch.no_grad():
        ms_fwd_ref = bench(lambda: _ORIG_CHUNK_GATED_DELTA_RULE(q0, k0, v0, g=dec0, beta=bet0, use_qk_l2norm_in_kernel=True))
        ms_fwd_fast = bench(lambda: fast_chunk_gated_delta_rule(q0, k0, v0, g=dec0, beta=bet0, use_qk_l2norm_in_kernel=True))

    def fb_ref():
        q1, k1, v1, d1, b1 = [t.detach().requires_grad_(True) for t in (q0, k0, v0, dec0, bet0)]
        y, _ = _ORIG_CHUNK_GATED_DELTA_RULE(q1, k1, v1, g=d1, beta=b1, use_qk_l2norm_in_kernel=True)
        y.backward(g_out)

    def fb_fast():
        q1, k1, v1, d1, b1 = [t.detach().requires_grad_(True) for t in (q0, k0, v0, dec0, bet0)]
        y, _ = fast_chunk_gated_delta_rule(q1, k1, v1, g=d1, beta=b1, use_qk_l2norm_in_kernel=True)
        y.backward(g_out)

    ms_fb_ref = bench(fb_ref, iters=5)
    ms_fb_fast = bench(fb_fast, iters=5)
    print(f"\n  [Speed B=2, T=1024] Fwd:     ref={ms_fwd_ref:6.2f} ms -> fast={ms_fwd_fast:6.2f} ms ({ms_fwd_ref/ms_fwd_fast:.2f}x)")
    print(f"  [Speed B=2, T=1024] Fwd+Bwd: ref={ms_fb_ref:6.2f} ms -> fast={ms_fb_fast:6.2f} ms ({ms_fb_ref/ms_fb_fast:.2f}x)")
    print("  ALL FUSED DELTANET PARITY & SPEED CHECKS PASSED!")


if __name__ == "__main__":
    self_test()
