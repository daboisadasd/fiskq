"""FiskQ: Single-GPU KL-Fisher Pareto Quantization for Qwen4-35B-A3B.

Produces 100% stock GGUF models (standard llama.cpp / Strata / vLLM / SGLang formats)
on a single consumer GPU (16+ GiB VRAM) in a few hours, using strictly public leak-free
calibration datasets and exact BF16 Per-Layer Embeddings (PLE).
"""
from .runtime import GpuProfile, assert_bf16_ple, detect_gpu

__version__ = "1.0.0"
__all__ = ["GpuProfile", "assert_bf16_ple", "detect_gpu", "__version__"]
