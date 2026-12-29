"""Shared Ascend C bindings for the extended device operators."""

from __future__ import annotations

from ascendkernel import triton as triton_backend
from ascendkernel.ascendc.runtime import program as core_program
from ascendkernel.core.ops import attention as attention_ops
from ascendkernel.core.ops import matmul as matmul_ops
from ascendkernel.core.ops import normalization as normalization_ops
from ascendkernel.core.ops import quantization as quantization_ops
from ascendkernel.core.ops import routing as routing_ops
from ascendkernel.core.ops import vector as vector_ops
from ascendkernel.core.runtime import bind
from ascendkernel.operator_catalog import COMMON_OPERATOR_NAMES
from ascendkernel.triton import llm as triton_llm

try:
    import torch
except ImportError:
    torch = None

TRITON_OPERATOR_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        name
        for name in (*triton_backend.__all__, *triton_llm.__all__)
        if name not in COMMON_OPERATOR_NAMES
    )
)
TRITON_OPERATORS = {
    operator_name: (
        triton_backend.__dict__[operator_name]
        if operator_name in triton_backend.__dict__
        else triton_llm.__dict__[operator_name]
    )
    for operator_name in TRITON_OPERATOR_NAMES
}

attention = bind(attention_ops.attention, core_program)
gemm = bind(matmul_ops.gemm, core_program)
grouped_gemm = bind(matmul_ops.grouped_gemm, core_program)
indexed_attention = bind(attention_ops.indexed_attention, core_program)
index_rows = bind(vector_ops.index_rows, core_program)
permute_tokens = bind(routing_ops.permute_tokens, core_program)
combine_tokens = bind(routing_ops.combine_tokens, core_program)
expert_load = bind(routing_ops.expert_load, core_program)
dynamic_quant = bind(quantization_ops.dynamic_quant, core_program)
quant_matmul = bind(quantization_ops.quant_matmul, core_program)
rms_norm = bind(normalization_ops.rms_norm, core_program)
rows = normalization_ops.rows
rope = bind(attention_ops.rope, core_program)
