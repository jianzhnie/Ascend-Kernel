"""Triton kernels for Ascend NPUs."""

from ascendkernel.triton.attention import flash_attention, rotary_position_embedding
from ascendkernel.triton.matmul import gemm, grouped_gemm
from ascendkernel.triton.normalization import rms_norm, swiglu

__all__ = [
    "flash_attention",
    "gemm",
    "grouped_gemm",
    "rms_norm",
    "rotary_position_embedding",
    "swiglu",
]
