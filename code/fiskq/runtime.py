"""GPU-agnostic single-PC runtime for FiskQ Qwen4-35B-A3B quantization.

Handles:
  - Dynamic CUDA architecture detection via torch.cuda.get_device_capability()
    (sm_80 A100, sm_86 RTX 30xx, sm_89 RTX 40xx, sm_90 H100, sm_120 RTX 50xx/PRO).
  - Cross-platform NVRTC discovery & CUBIN compilation (Linux and Windows).
  - Automatic FP8 -> BF16/TF32 GEMM fallback on Ampere/Ada (sm_80..sm_89) while keeping
    native FP8 fast paths available on Hopper/Blackwell (sm_90+).
  - Automatic VRAM-aware batch sizing from 16 GiB consumer GPUs up to 80-96 GiB GPUs.
  - Strict BF16 PLE guard (forbids Q8_0 PLE everywhere — see note below).

WHY WE HARD-BLOCK Q8_0 PLE:
  Qwen4-35B-A3B stores a ~41 GB per-layer n-gram embedding (PLE) table injected at layer 1.
  Quantizing PLE to Q8_0 saves RAM but introduces a ~+0.05-0.08 KL floor BEFORE the trunk
  even starts, completely masking trunk quality differences. Keeping PLE in exact BF16 (in
  system RAM, ~2.5 GB/s lookup overhead) preserves full fidelity at zero VRAM cost.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import glob
import os
from pathlib import Path
import struct
import sys
from typing import Sequence

import torch


@dataclass(frozen=True)
class GpuProfile:
    name: str
    major: int
    minor: int
    vram_gib: float
    supports_fp8: bool
    vram_resident_s2: bool
    lockstep_vram_tiers: int
    expert_batch: int
    s1_batch_seqs: int
    s2_fwd_mb: int
    s2_bwd_mb: int
    s2_vocab_chunk: int
    teacher_bs_512: int
    teacher_bs_4096: int

    @property
    def sm_arch(self) -> str:
        return f"sm_{self.major}{self.minor}"

    @property
    def cmake_cuda_arch(self) -> str:
        return f"{self.major}{self.minor}"


def build_gpu_profile(name: str, major: int, minor: int, vram_gib: float) -> GpuProfile:
    """Derives safe, high-throughput V11 execution parameters for any CUDA GPU."""
    supports_fp8 = int(major) >= 9  # False on A100 (sm_80), True on H100 (sm_90) & Blackwell (sm_120)
    if vram_gib >= 90.0:
        # G4 RTX PRO 6000 (96 GiB) or H200 (141 GiB)
        return GpuProfile(
            name=name,
            major=major,
            minor=minor,
            vram_gib=round(vram_gib, 2),
            supports_fp8=supports_fp8,
            vram_resident_s2=True,
            lockstep_vram_tiers=6,
            expert_batch=48 if supports_fp8 else 32,
            s1_batch_seqs=16,
            s2_fwd_mb=16,
            s2_bwd_mb=8,
            s2_vocab_chunk=1024,
            teacher_bs_512=32,
            teacher_bs_4096=4,
        )
    if vram_gib >= 72.0:
        # A100-80GB (sm_80) or H100-80GB (sm_90)
        return GpuProfile(
            name=name,
            major=major,
            minor=minor,
            vram_gib=round(vram_gib, 2),
            supports_fp8=supports_fp8,
            vram_resident_s2=True,
            lockstep_vram_tiers=4,
            expert_batch=32,
            s1_batch_seqs=16,
            s2_fwd_mb=16,
            s2_bwd_mb=8,
            s2_vocab_chunk=1024,
            teacher_bs_512=32,
            teacher_bs_4096=4,
        )
    if vram_gib >= 38.0:
        # A100-40GB / L40S-48GB
        return GpuProfile(
            name=name,
            major=major,
            minor=minor,
            vram_gib=round(vram_gib, 2),
            supports_fp8=supports_fp8,
            vram_resident_s2=False,
            lockstep_vram_tiers=2,
            expert_batch=16,
            s1_batch_seqs=8,
            s2_fwd_mb=8,
            s2_bwd_mb=4,
            s2_vocab_chunk=512,
            teacher_bs_512=16,
            teacher_bs_4096=2,
        )
    # Compact GPU (e.g. 16-24 GiB local test / verification)
    return GpuProfile(
        name=name,
        major=major,
        minor=minor,
        vram_gib=round(vram_gib, 2),
        supports_fp8=supports_fp8,
        vram_resident_s2=False,
        lockstep_vram_tiers=1,
        expert_batch=8,
        s1_batch_seqs=4,
        s2_fwd_mb=8,
        s2_bwd_mb=4,
        s2_vocab_chunk=256,
        teacher_bs_512=8,
        teacher_bs_4096=2,
    )


def detect_gpu(
    device_index: int = 0,
    capability_override: tuple[int, int] | None = None,
    vram_gib_override: float | None = None,
    name_override: str | None = None,
) -> GpuProfile:
    """Detects active GPU capability & VRAM cleanly via torch.cuda.get_device_capability()."""
    if capability_override is not None:
        maj, minor = int(capability_override[0]), int(capability_override[1])
        vram_gib = float(vram_gib_override if vram_gib_override is not None else 80.0)
        name = name_override or f"Synthetic CUDA sm_{maj}{minor}"
        return build_gpu_profile(name, maj, minor, vram_gib)

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU (16+ GiB VRAM) is required for FiskQ quantization.")
    maj, minor = torch.cuda.get_device_capability(device_index)
    props = torch.cuda.get_device_properties(device_index)
    vram_gib = float(vram_gib_override) if vram_gib_override is not None else (props.total_memory / float(1024**3))
    name = name_override or props.name
    return build_gpu_profile(name, maj, minor, vram_gib)


def find_nvrtc_lib() -> str | None:
    """Locates libnvrtc.so* (Linux/Colab) or nvrtc64_*.dll (Windows local verification)."""
    search_dirs: list[str] = []
    # 1) PyTorch bundled CUDA libs & pip nvidia-cuda-nvrtc packages
    search_dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    for p in sys.path:
        if p and os.path.isdir(p):
            for sub in ("cuda_nvrtc", "cu13", "cu12"):
                search_dirs.append(os.path.join(p, "nvidia", sub, "lib"))
                search_dirs.append(os.path.join(p, "nvidia", sub, "bin"))
    # 2) Linux / Colab standard CUDA locations & LD_LIBRARY_PATH
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key, "")
        if val:
            search_dirs.extend([os.path.join(val, "lib64"), os.path.join(val, "lib"), os.path.join(val, "bin")])
    for ld_dir in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if ld_dir:
            search_dirs.append(ld_dir)
    if os.name != "nt":
        search_dirs.extend([
            "/usr/local/cuda/lib64",
            "/usr/local/cuda/targets/x86_64-linux/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
        ])
        search_dirs.extend(sorted(glob.glob("/usr/local/cuda-*/lib64"), reverse=True))
    else:
        search_dirs.extend(sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin"), reverse=True))

    patterns = ("nvrtc64_*.dll",) if os.name == "nt" else ("libnvrtc.so.*", "libnvrtc.so")
    seen: set[str] = set()
    for d in search_dirs:
        if not d or d in seen or not os.path.isdir(d):
            continue
        seen.add(d)
        for pat in patterns:
            for hit in sorted(glob.glob(os.path.join(d, pat)), reverse=True):
                bn = os.path.basename(hit).lower()
                if "builtins" not in bn and os.path.isfile(hit):
                    return hit

    if os.name != "nt":
        lib = ctypes.util.find_library("nvrtc")
        if lib:
            return lib
    return None


def load_cuda_driver():
    """Loads CUDA driver API (libcuda.so.1 on Linux/Colab, nvcuda.dll on Windows)."""
    if os.name == "nt":
        return ctypes.WinDLL("nvcuda.dll")
    for candidate in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    raise FileNotFoundError("Could not load libcuda.so.1 / libcuda.so")


def nvrtc_compile_cubin(
    cuda_src: str,
    prog_name: str = "kernel.cu",
    device_index: int = 0,
    extra_opts: Sequence[str] = (),
    arch_override: str | None = None,
) -> tuple[bytes, str]:
    """Compiles CUDA C++ source via NVRTC for exact detected sm_{maj}{minor} architecture.

    Returns (cubin_bytes, arch_str) using the dynamically detected GPU capability.
    """
    _ = torch.zeros(1, device=f"cuda:{device_index}")
    torch.cuda.synchronize(device_index)

    nvrtc_path = find_nvrtc_lib()
    if nvrtc_path is None:
        raise FileNotFoundError("Could not locate libnvrtc.so* / nvrtc64_*.dll.")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(nvrtc_path))

    nvrtc = ctypes.CDLL(nvrtc_path)
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    if arch_override is not None:
        arch = arch_override
    else:
        maj, minor = torch.cuda.get_device_capability(device_index)
        arch = f"sm_{maj}{minor}"

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog),
        cuda_src.encode("utf-8"),
        prog_name.encode("utf-8"),
        0,
        None,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram({prog_name}) failed: rc={rc}")

    opt_list = [f"--gpu-architecture={arch}".encode("utf-8")]
    opt_list.extend(o.encode("utf-8") for o in extra_opts)
    opts = (ctypes.c_char_p * len(opt_list))(*opt_list)

    rc = nvrtc.nvrtcCompileProgram(prog, len(opt_list), opts)
    if rc != 0:
        lsz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
        lbuf = ctypes.create_string_buffer(max(1, lsz.value))
        nvrtc.nvrtcGetProgramLog(prog, lbuf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile error ({prog_name}, {arch}):\n{lbuf.value.decode('utf-8', 'replace')}")

    sz = ctypes.c_size_t()
    nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
    cbuf = ctypes.create_string_buffer(sz.value)
    nvrtc.nvrtcGetCUBIN(prog, cbuf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return cbuf.raw, arch


@torch.no_grad()
def fp8_or_bf16_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    scale_a: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
    profile: GpuProfile | None = None,
) -> tuple[torch.Tensor, str]:
    """Arch-safe GEMM wrapper: never calls torch._scaled_mm on A100 (sm_80).

    Returns (result_tensor, path_taken) where path_taken is one of:
      - "fp8_scaled_mm" (only on sm_90+ CUDA when inputs are FP8 e4m3fn)
      - "bf16_mm"       (A100 sm_80 fallback or non-FP8 inputs on CUDA)
      - "fp32_cpu"      (CPU fallback)
    """
    if profile is None and a.is_cuda:
        profile = detect_gpu(a.device.index or 0)

    fp8_dtypes = tuple(dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dt is not None)
    wants_fp8 = bool(fp8_dtypes) and (a.dtype in fp8_dtypes or b.dtype in fp8_dtypes)

    # Native FP8 path ONLY on sm_90+ (H100 / Blackwell) with CUDA tensors
    if a.is_cuda and wants_fp8 and profile is not None and profile.supports_fp8 and hasattr(torch, "_scaled_mm"):
        sa = scale_a if scale_a is not None else torch.ones((), device=a.device, dtype=torch.float32)
        sb = scale_b if scale_b is not None else torch.ones((), device=a.device, dtype=torch.float32)
        # torch._scaled_mm requires row-major A and column-major B (b.T contiguous)
        a_fp8 = a.to(torch.float8_e4m3fn).contiguous()
        b_col = b.to(torch.float8_e4m3fn).t().contiguous().t()
        res = torch._scaled_mm(a_fp8, b_col, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
        if isinstance(res, tuple):
            res = res[0]
        return res, "fp8_scaled_mm"

    # A100 (sm_80) safe fallback OR standard BF16/TF32 GEMM
    if a.is_cuda:
        a_bf = a.float().mul(scale_a).to(torch.bfloat16) if (wants_fp8 and scale_a is not None) else a.to(torch.bfloat16)
        b_bf = b.float().mul(scale_b).to(torch.bfloat16) if (wants_fp8 and scale_b is not None) else b.to(torch.bfloat16)
        if out_dtype == torch.float32:
            return torch.mm(a_bf, b_bf, out_dtype=torch.float32), "bf16_mm"
        return torch.mm(a_bf, b_bf).to(out_dtype), "bf16_mm"

    # CPU path
    af = a.float() * scale_a.float() if (wants_fp8 and scale_a is not None) else a.float()
    bf = b.float() * scale_b.float() if (wants_fp8 and scale_b is not None) else b.float()
    return torch.mm(af, bf).to(out_dtype), "fp32_cpu"


def assert_bf16_ple(ple_path: str | Path, check_header: bool = True) -> Path:
    """Hard runtime guard: Q8_0 PLE is strictly forbidden; requires BF16 PLE (GGML type 30)."""
    p = Path(ple_path)
    if "Q8_0" in p.name.upper():
        raise ValueError(f"STRICT RULE VIOLATION: Q8_0 PLE is forbidden ({p}). Use BF16 PLE only.")
    if check_header and p.exists() and p.is_file():
        with open(p, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"PLE file is not a valid GGUF: {p}")
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            fmt_tbl = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def _skip(vt: int):
                if vt in fmt_tbl:
                    f.seek(fmt_tbl[vt], os.SEEK_CUR)
                elif vt == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, os.SEEK_CUR)
                elif vt == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et in fmt_tbl:
                        f.seek(n * fmt_tbl[et], os.SEEK_CUR)
                    else:
                        for _ in range(n):
                            _skip(et)
                else:
                    raise ValueError(f"Unsupported GGUF metadata type {vt}")

            for _ in range(n_kv):
                kl = struct.unpack("<Q", f.read(8))[0]
                f.seek(kl, os.SEEK_CUR)
                vt = struct.unpack("<I", f.read(4))[0]
                _skip(vt)
            found_ple = False
            for _ in range(n_tensors):
                nl = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nl).decode("utf-8", errors="replace")
                nd = struct.unpack("<I", f.read(4))[0]
                f.seek(8 * nd, os.SEEK_CUR)
                gtype, _off = struct.unpack("<IQ", f.read(12))
                if "per_layer_token_embd" in name or "ngram" in name or "ple" in name:
                    found_ple = True
                    if gtype != 30:  # GGML_TYPE_BF16 == 30
                        raise ValueError(
                            f"STRICT RULE VIOLATION: PLE tensor {name} in {p} has GGML type {gtype}, expected 30 (BF16)!"
                        )
            if not found_ple and n_tensors > 0:
                raise ValueError(f"No PLE tensor found inside {p}")
    return p


def compute_llama_server_slots(
    vram_gib: float,
    gguf_size_bytes: int,
    *,
    ctx_per_slot_avg: int = 49152,
    max_single_slot_ctx: int = 131072,
    min_slots: int = 4,
    max_slots: int = 24,
) -> dict[str, int | float]:
    """Auto-scales llama-server continuous batching (-np) & unified KV pool (-c) for Qwen4-35B-A3B.

    Qwen4-35B-A3B has only 10 full-attention layers (2 KV heads x 256 head_dim x 2 bytes x 2 = 20 KiB/tok)
    plus 30 O(1) DeltaNet layers (~60 MiB recurrent state per slot).
    Using --kv-unified allows all -np slots to share one large KV pool while still permitting any
    hard reasoning problem to reach full 131,072-token context without caps!
    """
    model_gib = gguf_size_bytes / float(1024**3)
    # Reserve ~6.5 GiB for CUDA runtime, compute graph, active PLE lookup buffer, and safety headroom
    compute_reserve_gib = 6.5
    spare_gib = max(4.0, float(vram_gib) - model_gib - compute_reserve_gib)

    # Exact Qwen4-35B-A3B memory per token across 10 full-attn layers (FP16 KV = 20,480 B/tok)
    kv_gib_per_tok = (10 * 2 * 2 * 256 * 2) / float(1024**3)  # ~1.907e-5 GiB/tok
    gdn_state_gib_per_slot = 0.085  # 30 DeltaNet layers FP32 state + conv state

    gib_per_slot = ctx_per_slot_avg * kv_gib_per_tok + gdn_state_gib_per_slot
    raw_slots = int(spare_gib / max(gib_per_slot, 0.25))
    slots = max(min_slots, min(max_slots, raw_slots))

    # Allocate unified KV pool to cover slots * ctx_per_slot_avg, always >= max_single_slot_ctx
    rem_for_kv_gib = max(2.6, spare_gib - slots * gdn_state_gib_per_slot)
    max_pool_toks = int((rem_for_kv_gib * 0.90) / kv_gib_per_tok)
    target_pool = max(max_single_slot_ctx, min(max_pool_toks, slots * ctx_per_slot_avg))
    # Round down to multiple of 4096 tokens
    total_ctx = max(max_single_slot_ctx, (target_pool // 4096) * 4096)

    return {
        "parallel_slots": int(slots),
        "total_ctx": int(total_ctx),
        "max_single_slot_ctx": int(max_single_slot_ctx),
        "spare_vram_gib": round(spare_gib, 2),
        "est_kv_pool_gib": round(total_ctx * kv_gib_per_tok + slots * gdn_state_gib_per_slot, 2),
    }


def add_engine_to_syspath() -> Path:
    """Ensures fiskq/engine is on sys.path for standalone single-PC execution."""
    pkg_dir = Path(__file__).resolve().parent
    engine_dir = pkg_dir / "engine"
    for p in (str(pkg_dir.parent), str(pkg_dir), str(engine_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return engine_dir
