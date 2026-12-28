"""Ascend C implementations of the complete paired operator set."""

from __future__ import annotations

from functools import partial

from ascendkernel.ascendc.runtime import program
from ascendkernel.core.ops import (
    attention as attention_ops,
)
from ascendkernel.core.ops import (
    matmul as matmul_ops,
)
from ascendkernel.core.ops import (
    mhc,
)
from ascendkernel.core.ops import (
    normalization as normalization_ops,
)
from ascendkernel.core.ops import (
    quantization as quantization_ops,
)
from ascendkernel.core.ops import (
    routing as routing_ops,
)
from ascendkernel.core.ops import (
    vector as vector_ops,
)
from ascendkernel.core.runtime import bind
from ascendkernel.operator_catalog import COMMON_OPERATOR_NAMES

try:
    import torch
except ImportError:
    torch = None

attention = bind(attention_ops.attention, program)
attention_backward = bind(attention_ops.attention_backward, program)
indexed_attention = bind(attention_ops.indexed_attention, program)
lightning_indexer = bind(attention_ops.lightning_indexer, program)
mla_prolog = bind(attention_ops.mla_prolog, program)
rope = bind(attention_ops.rope, program)
rotary_cache_update = bind(attention_ops.rotary_cache_update, program)
bmm = bind(matmul_ops.bmm, program)
gemm = bind(matmul_ops.gemm, program)
grouped_gemm = bind(matmul_ops.grouped_gemm, program)
linear = bind(matmul_ops.linear, program)
projections = bind(matmul_ops.projections, program)
add_rms_norm = bind(normalization_ops.add_rms_norm, program)
layer_norm = bind(normalization_ops.layer_norm, program)
rms_norm = bind(normalization_ops.rms_norm, program)
scaled_masked_softmax = bind(normalization_ops.scaled_masked_softmax, program)
softmax = bind(normalization_ops.softmax, program)
token_logprob = bind(normalization_ops.token_logprob, program)
dynamic_quant = bind(quantization_ops.dynamic_quant, program)
quant_matmul = bind(quantization_ops.quant_matmul, program)
weight_only_gemm = bind(quantization_ops.weight_only_gemm, program)
combine_tokens = bind(routing_ops.combine_tokens, program)
expert_ffn = bind(routing_ops.expert_ffn, program)
expert_load = bind(routing_ops.expert_load, program)
permute_tokens = bind(routing_ops.permute_tokens, program)
route_two = bind(routing_ops.route_two, program)
topk_topp = bind(routing_ops.topk_topp, program)
activation = bind(vector_ops.activation, program)
adamw = bind(vector_ops.adamw, program)
scatter = bind(vector_ops.scatter, program)
swiglu_backward = bind(vector_ops.swiglu_backward, program)
transpose_copy = bind(vector_ops.transpose_copy, program)

swiglu = partial(activation, kind="swiglu")
sinkhorn = bind(mhc.sinkhorn, program)


def collective_gemm_wrapper(
    states: torch.Tensor, weight: torch.Tensor, *, operation: str
) -> torch.Tensor:
    """Run a collective GEMM composition when distributed dependencies are present."""
    from ascendkernel.core.distributed.compositions import collective_gemm

    return collective_gemm(states, weight, operation=operation, gemm=gemm)


def expert_parallel_wrapper(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Run the distributed expert composition with this backend's GEMM."""
    from ascendkernel.core.distributed.compositions import expert_parallel

    return expert_parallel(states, indices, weights, up, down, gemm=gemm, swiglu=swiglu)


COMMON_OPERATORS = {
    "adamw": adamw,
    "add_layer_norm": lambda states, residual, weight, bias: (
        layer_norm(states + residual, weight, bias),
        states + residual,
    ),
    "add_rms_norm": add_rms_norm,
    "add_rms_norm_quant": lambda states, residual, weight: dynamic_quant(
        states, residual=residual, weight=weight
    ),
    "all_gather_gemm": partial(collective_gemm_wrapper, operation="all_gather_gemm"),
    "attention_backward": attention_backward,
    "bmm": bmm,
    "cache_write": scatter,
    "cast_transpose": lambda states: transpose_copy(states.float()),
    "cross_entropy": lambda logits, labels: -token_logprob(logits, labels).mean(),
    "dynamic_quant": dynamic_quant,
    "expert_load": partial(expert_load, experts=8),
    "expert_parallel": expert_parallel_wrapper,
    "gate_up_projection": projections,
    "geglu": partial(activation, kind="geglu"),
    "gelu_tanh": partial(activation, kind="gelu_tanh"),
    "gemm": gemm,
    "gemm_all_reduce": partial(collective_gemm_wrapper, operation="gemm_all_reduce"),
    "gemm_bias": lambda states, weight, bias: (
        gemm(states.float(), weight.float()) + bias.float()
    ),
    "gemm_reduce_scatter": partial(
        collective_gemm_wrapper, operation="gemm_reduce_scatter"
    ),
    "gemm_residual": lambda states, weight, residual: (
        gemm(states.float(), weight.float()) + residual.float()
    ),
    "gemm_silu": lambda states, weight: activation(
        gemm(states.float(), weight.float()), "silu"
    ),
    "gemm_swiglu": lambda states, weight: swiglu(gemm(states.float(), weight.float())),
    "gemma_rms_norm": lambda states, weight: rms_norm(
        states.float(), 1 + weight.float()
    ).to(states.dtype),
    "gemv": lambda states, weight: gemm(states, weight[:, None]).squeeze(-1),
    "gqa": partial(attention, causal=True),
    "grouped_gemm": grouped_gemm,
    "grouped_topk": route_two,
    "inference": partial(attention, causal=True),
    "layer_norm": layer_norm,
    "lightning_indexer": lightning_indexer,
    "linear": linear,
    "linear_cross_entropy": lambda states, weight, labels: (
        -token_logprob(linear(states.float(), weight.float()), labels).mean()
    ),
    "linear_logprob": lambda states, weight, labels: token_logprob(
        linear(states.float(), weight.float()), labels
    ),
    "mha": partial(attention, causal=True),
    "mla_cache": scatter,
    "mla_prolog": mla_prolog,
    "moe_ffn": expert_ffn,
    "moe_permute": permute_tokens,
    "moe_topk_route": route_two,
    "moe_unpermute": combine_tokens,
    "mqa_decode": partial(attention, causal=True),
    "norm_gemm": lambda states, weight: gemm(
        rms_norm(states.float(), states.new_ones(states.size(-1))), weight.float()
    ),
    "paged_decode": indexed_attention,
    "permute_quant": lambda states, indices: dynamic_quant(
        permute_tokens(states, indices)[0]
    ),
    "permute_tokens": permute_tokens,
    "prompt": partial(attention, causal=True),
    "qk_norm": lambda query, key, weight: (
        rms_norm(query, weight[0]),
        rms_norm(key, weight[1]),
    ),
    "qk_norm_rope": lambda query, key, query_weight, key_weight, cosine, sine: (
        rope(rms_norm(query, query_weight), cosine, sine),
        rope(rms_norm(key, key_weight), cosine, sine),
    ),
    "qk_norm_rope_cache": rotary_cache_update,
    "qk_rope": lambda query, key, cosine, sine: (
        rope(query, cosine, sine),
        rope(key, cosine, sine),
    ),
    "qkv_projection": projections,
    "quant_transpose": partial(dynamic_quant, transpose=True),
    "rms_norm": rms_norm,
    "rms_norm_quant": lambda states, weight: dynamic_quant(states, weight=weight),
    "rope": rope,
    "rope_cache": rotary_cache_update,
    "router": lambda states, weight: route_two(gemm(states.float(), weight.float())),
    "scaled_masked_softmax": lambda states, keep: scaled_masked_softmax(
        states, 0.5, keep
    ),
    "scatter": scatter,
    "selective_log_softmax": token_logprob,
    "silu": partial(activation, kind="silu"),
    "sinkhorn": sinkhorn,
    "small_m_gemm": gemm,
    "softmax": softmax,
    "sparse_attention": indexed_attention,
    "strided_bmm": lambda states, weight: bmm(states.mT, weight),
    "swiglu": swiglu,
    "swiglu_backward": swiglu_backward,
    "swiglu_quant": partial(dynamic_quant, swiglu=True),
    "topk_normalize": partial(route_two, normalize=True),
    "topk_permute": lambda states, scores: permute_tokens(states, route_two(scores)[1]),
    "topk_topp": partial(topk_topp, topk=8, topp=0.8),
    "transpose_copy": transpose_copy,
    "unpermute_reduce": combine_tokens,
    "w4a16": weight_only_gemm,
    "w8a16": weight_only_gemm,
    "w8a8": quant_matmul,
}

assert tuple(sorted(COMMON_OPERATORS)) == tuple(sorted(COMMON_OPERATOR_NAMES))

__all__ = ["COMMON_OPERATORS"]
