"""Triton implementations of the complete paired operator set."""

from __future__ import annotations

from functools import partial

from ascendkernel.operator_catalog import COMMON_OPERATOR_NAMES
from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.llm.compositions import (
    adamw,
    attention_backward,
    linear,
    projections,
    qk_norm_rope,
    swiglu_backward,
)
from ascendkernel.triton.llm.decode import (
    indexed_attention,
    mla_prolog,
    rotary_cache_update,
)
from ascendkernel.triton.llm.quantization import (
    dynamic_quant,
    quant_matmul,
    weight_only_gemm,
)
from ascendkernel.triton.llm.routing import (
    combine_tokens,
    expert_ffn,
    expert_load,
    permute_tokens,
    route_two,
    topk_topp,
)
from ascendkernel.triton.llm.vector import (
    activation,
    scaled_masked_softmax,
    scatter,
    transpose_copy,
)
from ascendkernel.triton.loss import cross_entropy, fused_linear_cross_entropy
from ascendkernel.triton.matmul import bmm, gemm, grouped_gemm
from ascendkernel.triton.mhc import sinkhorn
from ascendkernel.triton.normalization import (
    add_rms_norm,
    rms_norm,
    rms_norm_without_weight,
)
from ascendkernel.triton.regularization import layer_norm, softmax
from ascendkernel.triton.rope import (
    rotary_position_embedding,
    rotary_position_embedding_qk,
)
from ascendkernel.triton.sparse_attention import lightning_indexer_score

try:
    import torch
except ImportError:
    torch = None


def collective_gemm_wrapper(
    states: torch.Tensor, weight: torch.Tensor, *, operation: str
) -> torch.Tensor:
    """Run a collective GEMM composition when distributed dependencies are present."""
    from ascendkernel.triton.llm.distributed import collective_gemm

    return collective_gemm(states, weight, operation=operation)


def expert_parallel_wrapper(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Run the distributed expert composition with Triton projections."""
    from ascendkernel.triton.llm.distributed import expert_parallel

    return expert_parallel(states, indices, weights, up, down)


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
    "cross_entropy": cross_entropy,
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
    "gqa": partial(flash_attention, is_causal=True),
    "grouped_gemm": grouped_gemm,
    "grouped_topk": route_two,
    "inference": partial(flash_attention, is_causal=True),
    "layer_norm": layer_norm,
    "lightning_indexer": lambda query, key, weight: lightning_indexer_score(
        query, key, weight, 1.0
    ).argsort(dim=-1, descending=True, stable=True)[..., :64],
    "linear": linear,
    "linear_cross_entropy": fused_linear_cross_entropy,
    "linear_logprob": lambda states, weight, labels: (
        -cross_entropy(linear(states, weight), labels, reduction="none")
    ),
    "mha": partial(flash_attention, is_causal=True),
    "mla_cache": scatter,
    "mla_prolog": mla_prolog,
    "moe_ffn": expert_ffn,
    "moe_permute": permute_tokens,
    "moe_topk_route": route_two,
    "moe_unpermute": combine_tokens,
    "mqa_decode": partial(flash_attention, is_causal=True),
    "norm_gemm": lambda states, weight: gemm(
        rms_norm_without_weight(states.float()), weight.float()
    ),
    "paged_decode": indexed_attention,
    "permute_quant": lambda states, indices: dynamic_quant(
        permute_tokens(states, indices)[0]
    ),
    "permute_tokens": permute_tokens,
    "prompt": partial(flash_attention, is_causal=True),
    "qk_norm": lambda query, key, weight: (
        rms_norm(query, weight[0]),
        rms_norm(key, weight[1]),
    ),
    "qk_norm_rope": qk_norm_rope,
    "qk_norm_rope_cache": rotary_cache_update,
    "qk_rope": rotary_position_embedding_qk,
    "qkv_projection": projections,
    "quant_transpose": partial(dynamic_quant, transpose=True),
    "rms_norm": rms_norm,
    "rms_norm_quant": lambda states, weight: dynamic_quant(states, weight=weight),
    "rope": rotary_position_embedding,
    "rope_cache": rotary_cache_update,
    "router": lambda states, weight: route_two(gemm(states.float(), weight.float())),
    "scaled_masked_softmax": lambda states, keep: scaled_masked_softmax(
        states, 0.5, keep
    ),
    "scatter": scatter,
    "selective_log_softmax": lambda logits, labels: (
        -cross_entropy(logits, labels, reduction="none")
    ),
    "silu": partial(activation, kind="silu"),
    "sinkhorn": sinkhorn,
    "small_m_gemm": gemm,
    "softmax": softmax,
    "sparse_attention": indexed_attention,
    "strided_bmm": lambda states, weight: bmm(states.transpose(1, 2), weight),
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
