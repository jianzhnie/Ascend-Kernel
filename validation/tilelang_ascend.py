"""TileLang callables for the same phase-two inputs, including explicit composites."""

from functools import partial

import torch

from ascendkernel.distributed.llm import collective_gemm, expert_parallel
from ascendkernel.tilelang import quantization, routing, vector
from ascendkernel.tilelang.attention import (
    attention,
    attention_backward,
    indexed_attention,
    lightning_indexer,
    mla_prolog,
    rope,
    rotary_cache_update,
)
from ascendkernel.tilelang.matmul import bmm, gemm, grouped_gemm, linear, projections
from ascendkernel.tilelang.normalization import (
    add_rms_norm,
    layer_norm,
    rms_norm,
    scaled_masked_softmax,
    token_logprob,
)
from validation.raw_examples import TensorOperation


def candidates(dtype: torch.dtype) -> dict[str, TensorOperation]:
    swiglu = partial(vector.activation, kind="swiglu")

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
        "gemm_silu": lambda x, w: vector.activation(gemm(x.float(), w.float()), "silu"),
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
        "swiglu_backward": vector.swiglu_backward,
        "transpose_copy": vector.transpose_copy,
        "cast_transpose": lambda x: vector.transpose_copy(x.float()),
        "scatter": vector.scatter,
        "cache_write": vector.scatter,
        "mla_cache": vector.scatter,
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
        "adamw": partial(vector.adamw, step=3, learning_rate=0.01, decay=0.02),
        "dynamic_quant": quantization.dynamic_quant,
        "quant_transpose": partial(quantization.dynamic_quant, transpose=True),
        "rms_norm_quant": lambda x, w: quantization.dynamic_quant(x, weight=w),
        "add_rms_norm_quant": lambda x, y, w: quantization.dynamic_quant(
            x, residual=y, weight=w
        ),
        "swiglu_quant": partial(quantization.dynamic_quant, swiglu=True),
        "w8a8": partial(quantization.quant_matmul, output_dtype=dtype),
        "w4a16": quantization.weight_only_gemm,
        "w8a16": quantization.weight_only_gemm,
        "router": lambda x, w: routing.route_two(gemm(x.float(), w.float())),
        "moe_topk_route": routing.route_two,
        "grouped_topk": routing.route_two,
        "topk_normalize": partial(routing.route_two, normalize=True),
        "permute_tokens": routing.permute_tokens,
        "moe_permute": routing.permute_tokens,
        "unpermute_reduce": routing.combine_tokens,
        "moe_unpermute": routing.combine_tokens,
        "topk_permute": lambda x, s: routing.permute_tokens(x, routing.route_two(s)[1]),
        "expert_load": partial(routing.expert_load, experts=8),
        "permute_quant": lambda x, i: quantization.dynamic_quant(
            routing.permute_tokens(x, i)[0]
        ),
        "moe_ffn": routing.expert_ffn,
        "topk_topp": partial(routing.topk_topp, topk=8, topp=0.8),
        "expert_parallel": partial(expert_parallel, gemm=gemm, swiglu=swiglu),
    }
    for name in ("silu", "swiglu", "gelu_tanh", "geglu"):
        operations[name] = partial(vector.activation, kind=name)
    for name in ("mha", "gqa", "mqa_decode", "prompt", "inference"):
        operations[name] = partial(attention, causal=True)
    for name in ("gemm_all_reduce", "all_gather_gemm", "gemm_reduce_scatter"):
        operations[name] = partial(collective_gemm, operation=name, gemm=gemm)
    return operations
