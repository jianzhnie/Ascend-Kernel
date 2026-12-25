"""Bind shared LLM compositions to a specific device implementation."""

from functools import partial

import torch

from ascendkernel.core.distributed.compositions import collective_gemm, expert_parallel
from ascendkernel.core.ops import (
    attention as attention_ops,
)
from ascendkernel.core.ops import (
    matmul,
    normalization,
    quantization,
    routing,
    vector,
)
from ascendkernel.core.runtime import Program, bind
from benchmarks.validation.raw_torch.examples import TensorOperation


def candidates(
    dtype: torch.dtype, program: Program, gemm: TensorOperation
) -> dict[str, TensorOperation]:
    bmm = bind(matmul.bmm, program)
    grouped_gemm = bind(matmul.grouped_gemm, program)
    linear = bind(matmul.linear, program)
    projections = bind(matmul.projections, program)
    swiglu_backward = bind(vector.swiglu_backward, program)
    activation = bind(vector.activation, program)
    transpose_copy = bind(vector.transpose_copy, program)
    scatter = bind(vector.scatter, program)
    adamw = bind(vector.adamw, program)
    rms_norm = bind(normalization.rms_norm, program)
    layer_norm = bind(normalization.layer_norm, program)
    scaled_masked_softmax = bind(normalization.scaled_masked_softmax, program)
    add_rms_norm = bind(normalization.add_rms_norm, program)
    token_logprob = bind(normalization.token_logprob, program)
    dynamic_quant = bind(quantization.dynamic_quant, program)
    quant_matmul = bind(quantization.quant_matmul, program)
    weight_only_gemm = bind(quantization.weight_only_gemm, program)
    attention = bind(attention_ops.attention, program)
    attention_backward = bind(attention_ops.attention_backward, program)
    indexed_attention = bind(attention_ops.indexed_attention, program)
    lightning_indexer = bind(attention_ops.lightning_indexer, program)
    rope = bind(attention_ops.rope, program)
    rotary_cache_update = bind(attention_ops.rotary_cache_update, program)
    mla_prolog = bind(attention_ops.mla_prolog, program)
    route_two = bind(routing.route_two, program)
    expert_load = bind(routing.expert_load, program)
    permute_tokens = bind(routing.permute_tokens, program)
    combine_tokens = bind(routing.combine_tokens, program)
    expert_ffn = bind(routing.expert_ffn, program)
    topk_topp = bind(routing.topk_topp, program)
    swiglu = partial(activation, kind="swiglu")

    def linear_cross_entropy(x, w, y):
        return -token_logprob(linear(x.float(), w.float()), y).mean()

    operations: dict[str, TensorOperation] = {
        "gemm": gemm,
        "small_m_gemm": gemm,
        "gemv": lambda x, w: gemm(x, w[:, None]).squeeze(-1),
        "linear": linear,
        "bmm": bmm,
        "strided_bmm": lambda x, w: bmm(x.mT, w),
        "grouped_gemm": grouped_gemm,
        "gemm_bias": lambda x, w, b: gemm(x.float(), w.float()) + b.float(),
        "gemm_residual": lambda x, w, y: gemm(x.float(), w.float()) + y.float(),
        "gemm_silu": lambda x, w: activation(gemm(x.float(), w.float()), "silu"),
        "gemm_swiglu": lambda x, w: swiglu(gemm(x.float(), w.float())),
        "norm_gemm": lambda x, w: gemm(
            rms_norm(x.float(), x.new_ones(x.size(-1), dtype=torch.float32)), w.float()
        ),
        "qkv_projection": projections,
        "gate_up_projection": projections,
        "rms_norm": rms_norm,
        "add_rms_norm": add_rms_norm,
        "gemma_rms_norm": lambda x, w: rms_norm(x.float(), 1 + w.float()).to(x.dtype),
        "layer_norm": layer_norm,
        "add_layer_norm": lambda x, y, w, b: (
            layer_norm(x.float() + y.float(), w.float(), b.float()).to(x.dtype),
            x + y,
        ),
        "scaled_masked_softmax": lambda x, keep: scaled_masked_softmax(x, 0.5, keep),
        "swiglu_backward": swiglu_backward,
        "transpose_copy": transpose_copy,
        "cast_transpose": lambda x: transpose_copy(x.float()),
        "scatter": scatter,
        "cache_write": scatter,
        "mla_cache": scatter,
        "rope": rope,
        "qk_norm": lambda q, k, w: (rms_norm(q, w[0]), rms_norm(k, w[1])),
        "qk_rope": lambda q, k, c, s: (rope(q, c, s), rope(k, c, s)),
        "qk_norm_rope": lambda q, k, a, b, c, s: (
            rope(rms_norm(q, a), c, s),
            rope(rms_norm(k, b), c, s),
        ),
        "attention_backward": attention_backward,
        "paged_decode": indexed_attention,
        "sparse_attention": indexed_attention,
        "lightning_indexer": lightning_indexer,
        "rope_cache": rotary_cache_update,
        "qk_norm_rope_cache": rotary_cache_update,
        "mla_prolog": mla_prolog,
        "cross_entropy": lambda x, y: -token_logprob(x, y).mean(),
        "selective_log_softmax": token_logprob,
        "linear_cross_entropy": linear_cross_entropy,
        "linear_logprob": lambda x, w, y: token_logprob(
            linear(x.float(), w.float()), y
        ),
        "adamw": partial(adamw, step=3, learning_rate=0.01, decay=0.02),
        "dynamic_quant": dynamic_quant,
        "quant_transpose": partial(dynamic_quant, transpose=True),
        "rms_norm_quant": lambda x, w: dynamic_quant(x, weight=w),
        "add_rms_norm_quant": lambda x, y, w: dynamic_quant(x, residual=y, weight=w),
        "swiglu_quant": partial(dynamic_quant, swiglu=True),
        "w8a8": partial(quant_matmul, output_dtype=dtype),
        "w4a16": weight_only_gemm,
        "w8a16": weight_only_gemm,
        "router": lambda x, w: route_two(gemm(x.float(), w.float())),
        "moe_topk_route": route_two,
        "grouped_topk": route_two,
        "topk_normalize": partial(route_two, normalize=True),
        "permute_tokens": permute_tokens,
        "moe_permute": permute_tokens,
        "unpermute_reduce": combine_tokens,
        "moe_unpermute": combine_tokens,
        "topk_permute": lambda x, s: permute_tokens(x, route_two(s)[1]),
        "expert_load": partial(expert_load, experts=8),
        "permute_quant": lambda x, i: dynamic_quant(permute_tokens(x, i)[0]),
        "moe_ffn": expert_ffn,
        "topk_topp": partial(topk_topp, topk=8, topp=0.8),
        "expert_parallel": partial(expert_parallel, gemm=gemm, swiglu=swiglu),
    }
    for name in ("silu", "swiglu", "gelu_tanh", "geglu"):
        operations[name] = partial(activation, kind=name)
    for name in ("mha", "gqa", "mqa_decode", "prompt", "inference"):
        operations[name] = partial(attention, causal=True)
    for name in ("gemm_all_reduce", "all_gather_gemm", "gemm_reduce_scatter"):
        operations[name] = partial(collective_gemm, operation=name, gemm=gemm)
    return operations
