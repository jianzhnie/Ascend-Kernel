"""Optional TileLang-Ascend operators."""

from ascendkernel.operator_catalog import COMMON_OPERATOR_COUNT, COMMON_OPERATOR_NAMES
from ascendkernel.tilelang.attention import attention as dense_attention
from ascendkernel.tilelang.attention import indexed_attention, rope
from ascendkernel.tilelang.common import COMMON_OPERATORS
from ascendkernel.tilelang.matmul import bmm, gemm, grouped_gemm
from ascendkernel.tilelang.normalization import (
    add_rms_norm,
    layer_norm,
    rms_norm,
    scaled_masked_softmax,
    softmax,
)
from ascendkernel.tilelang.quantization import dynamic_quant, quant_matmul
from ascendkernel.tilelang.routing import route_two
from ascendkernel.tilelang.vector import activation, scatter, transpose_copy

assert len(COMMON_OPERATORS) == COMMON_OPERATOR_COUNT
assert tuple(COMMON_OPERATORS) == COMMON_OPERATOR_NAMES
globals().update(COMMON_OPERATORS)

__all__ = [
    "activation",
    "add_rms_norm",
    "bmm",
    "dense_attention",
    "dynamic_quant",
    "gemm",
    "grouped_gemm",
    "indexed_attention",
    "layer_norm",
    "quant_matmul",
    "rms_norm",
    "rope",
    "route_two",
    "scaled_masked_softmax",
    "scatter",
    "softmax",
    "transpose_copy",
]

__all__ = list(dict.fromkeys((*__all__, *COMMON_OPERATOR_NAMES)))
