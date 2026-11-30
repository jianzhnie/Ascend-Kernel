"""Triton kernels for Ascend NPUs."""

from ascendkernel.triton.activation import clipped_swiglu, swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.matmul import gemm, grouped_gemm
from ascendkernel.triton.normalization import add_rms_norm, l2_norm, rms_norm
from ascendkernel.triton.rope import (
    rotary_position_embedding,
    rotary_position_embedding_qk,
)

__all__ = [
    "add_rms_norm",
    "clipped_swiglu",
    "flash_attention",
    "gemm",
    "grouped_gemm",
    "l2_norm",
    "rms_norm",
    "rotary_position_embedding",
    "rotary_position_embedding_qk",
    "swiglu",
]
