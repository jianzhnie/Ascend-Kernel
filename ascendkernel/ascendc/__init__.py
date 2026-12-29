"""Ascend C operators with explicit device bindings and FP32 accumulation."""

from ascendkernel.ascendc.aligned import (
    ASCENDC_DEVICE_OPERATORS,
    TRITON_OPERATOR_NAMES,
    TRITON_OPERATORS,
)
from ascendkernel.ascendc.common import COMMON_OPERATORS
from ascendkernel.ascendc.runtime import program
from ascendkernel.core.ops import (
    attention,
    matmul,
    normalization,
    quantization,
    routing,
    vector,
)
from ascendkernel.core.runtime import bind
from ascendkernel.operator_catalog import COMMON_OPERATOR_COUNT, COMMON_OPERATOR_NAMES

__all__ = [
    "activation",
    "adamw",
    "add_rms_norm",
    "attention_backward",
    "bmm",
    "combine",
    "combine_tokens",
    "dense_attention",
    "dynamic_quant",
    "expert_ffn",
    "expert_load",
    "gemm",
    "grouped_gemm",
    "index_rows",
    "indexed_attention",
    "layer_norm",
    "lightning_indexer",
    "linear",
    "mla_prolog",
    "permute_tokens",
    "projections",
    "quant_matmul",
    "rms_norm",
    "rope",
    "rotary_cache_update",
    "route_two",
    "scaled_masked_softmax",
    "scatter",
    "softmax",
    "swiglu_backward",
    "token_logprob",
    "topk_topp",
    "transpose_copy",
    "weight_only_gemm",
]

__all__ = list(dict.fromkeys((*__all__, *COMMON_OPERATOR_NAMES)))

bmm = bind(matmul.bmm, program)
gemm = bind(matmul.gemm, program)
grouped_gemm = bind(matmul.grouped_gemm, program)
linear = bind(matmul.linear, program)
projections = bind(matmul.projections, program)
combine = bind(vector.combine, program)
swiglu_backward = bind(vector.swiglu_backward, program)
activation = bind(vector.activation, program)
transpose_copy = bind(vector.transpose_copy, program)
index_rows = bind(vector.index_rows, program)
scatter = bind(vector.scatter, program)
adamw = bind(vector.adamw, program)
rms_norm = bind(normalization.rms_norm, program)
layer_norm = bind(normalization.layer_norm, program)
softmax = bind(normalization.softmax, program)
scaled_masked_softmax = bind(normalization.scaled_masked_softmax, program)
add_rms_norm = bind(normalization.add_rms_norm, program)
token_logprob = bind(normalization.token_logprob, program)
dynamic_quant = bind(quantization.dynamic_quant, program)
quant_matmul = bind(quantization.quant_matmul, program)
weight_only_gemm = bind(quantization.weight_only_gemm, program)
dense_attention = bind(attention.attention, program)
attention_backward = bind(attention.attention_backward, program)
indexed_attention = bind(attention.indexed_attention, program)
lightning_indexer = bind(attention.lightning_indexer, program)
rope = bind(attention.rope, program)
rotary_cache_update = bind(attention.rotary_cache_update, program)
mla_prolog = bind(attention.mla_prolog, program)
route_two = bind(routing.route_two, program)
expert_load = bind(routing.expert_load, program)
permute_tokens = bind(routing.permute_tokens, program)
combine_tokens = bind(routing.combine_tokens, program)
expert_ffn = bind(routing.expert_ffn, program)
topk_topp = bind(routing.topk_topp, program)

assert len(COMMON_OPERATORS) == COMMON_OPERATOR_COUNT
assert tuple(COMMON_OPERATORS) == COMMON_OPERATOR_NAMES
globals().update(COMMON_OPERATORS)
for operator_name, operator in TRITON_OPERATORS.items():
    if operator_name not in globals():
        globals()[operator_name] = operator
for operator_name, operator in ASCENDC_DEVICE_OPERATORS.items():
    globals()[operator_name] = operator
__all__ = list(dict.fromkeys((*__all__, *TRITON_OPERATOR_NAMES)))
