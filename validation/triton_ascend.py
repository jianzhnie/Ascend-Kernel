"""Triton implementations bound to the exact phase-two device arguments."""

from functools import partial

import torch

from ascendkernel.triton import llm
from ascendkernel.triton import llm_decode as decode
from ascendkernel.triton import llm_quantization as quant
from ascendkernel.triton import llm_routing as routing
from ascendkernel.triton import llm_vector as vector
from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.llm_distributed import collective_gemm, expert_parallel
from ascendkernel.triton.loss import cross_entropy
from ascendkernel.triton.matmul import bmm, gemm, grouped_gemm
from ascendkernel.triton.mhc import sinkhorn
from ascendkernel.triton.normalization import (
    add_rms_norm,
    rms_norm,
    rms_norm_without_weight,
)
from ascendkernel.triton.regularization import layer_norm
from ascendkernel.triton.rope import (
    rotary_position_embedding,
    rotary_position_embedding_qk,
)
from ascendkernel.triton.sparse_attention import lightning_indexer_score
from validation.raw_examples import TensorOperation


def candidates(dtype: torch.dtype) -> dict[str, tuple[str, TensorOperation]]:
    """Describe actual kernel paths, including host and framework compositions."""
    token_loss = partial(cross_entropy, reduction="none")
    operators: dict[str, tuple[str, TensorOperation]] = {
        "sparse_attention": ("indexed_attention", decode.indexed_attention),
        "paged_decode": ("indexed_attention", decode.indexed_attention),
        "rope_cache": (
            "rotary_position_embedding_qk+scatter",
            decode.rotary_cache_update,
        ),
        "qk_norm_rope_cache": (
            "rms_norm+rotary_position_embedding_qk+scatter",
            decode.rotary_cache_update,
        ),
        "mla_prolog": (
            "gemm+rms_norm+bmm+rotary_position_embedding_qk+scatter",
            decode.mla_prolog,
        ),
        "scatter": ("scatter", vector.scatter),
        "cache_write": ("scatter", vector.scatter),
        "mla_cache": ("scatter", vector.scatter),
        "moe_topk_route": ("route_two", routing.route_two),
        "grouped_topk": ("route_two_grouped", routing.route_two),
        "topk_normalize": ("route_two", partial(routing.route_two, normalize=True)),
        "router": (
            "gemm+route_two",
            lambda x, w: routing.route_two(gemm(x.float(), w.float())),
        ),
        "permute_tokens": ("argsort+route_rows", routing.permute_tokens),
        "moe_permute": ("argsort+route_rows", routing.permute_tokens),
        "unpermute_reduce": ("argsort+route_rows", routing.combine_tokens),
        "moe_unpermute": ("argsort+route_rows", routing.combine_tokens),
        "expert_load": (
            "expert_counts+cumsum",
            partial(routing.expert_load, experts=8),
        ),
        "topk_permute": (
            "route_two+argsort+route_rows",
            lambda x, scores: routing.permute_tokens(x, routing.route_two(scores)[1]),
        ),
        "permute_quant": (
            "argsort+route_rows+quantize_rows",
            lambda x, ids: quant.dynamic_quant(routing.permute_tokens(x, ids)[0]),
        ),
        "moe_ffn": (
            "argsort+route_rows+expert_counts+grouped_gemm+swiglu",
            routing.expert_ffn,
        ),
        "topk_topp": (
            "argsort+softmax+cumsum+scatter",
            partial(routing.topk_topp, topk=8, topp=0.8),
        ),
        "gemm": ("gemm", gemm),
        "gemv": ("gemm", lambda a, b: gemm(a, b[:, None]).squeeze(-1)),
        "linear": ("gemm+bias", llm.linear),
        "bmm": ("bmm", bmm),
        "strided_bmm": ("bmm", lambda a, b: bmm(a.transpose(1, 2), b)),
        "grouped_gemm": ("grouped_gemm", grouped_gemm),
        "small_m_gemm": ("gemm", gemm),
        "gemm_bias": (
            "gemm+bias",
            lambda a, b, c: gemm(a.float(), b.float()) + c.float(),
        ),
        "gemm_residual": (
            "gemm+residual",
            lambda a, b, c: gemm(a.float(), b.float()) + c.float(),
        ),
        "gemm_silu": (
            "gemm+silu",
            lambda a, b: vector.activation(gemm(a.float(), b.float()), "silu"),
        ),
        "gemm_swiglu": ("gemm+swiglu", lambda a, b: swiglu(gemm(a.float(), b.float()))),
        "norm_gemm": (
            "rms_norm_without_weight+gemm",
            lambda a, b: gemm(rms_norm_without_weight(a.float()), b.float()),
        ),
        "qkv_projection": ("pack+gemm+split", llm.projections),
        "gate_up_projection": ("pack+gemm+split", llm.projections),
        "swiglu": ("swiglu", swiglu),
        "swiglu_backward": ("swiglu+swiglu_backward", llm.swiglu_backward),
        "rms_norm": ("rms_norm", rms_norm),
        "gemma_rms_norm": (
            "rms_norm",
            lambda x, w: rms_norm(x.float(), 1 + w.float()).to(x.dtype),
        ),
        "add_rms_norm": ("add_rms_norm", add_rms_norm),
        "layer_norm": ("layer_norm", layer_norm),
        "add_layer_norm": (
            "add+layer_norm",
            lambda x, y, w, b: (
                layer_norm(x.float() + y.float(), w.float(), b.float()).to(x.dtype),
                x + y,
            ),
        ),
        "scaled_masked_softmax": (
            "masked_softmax",
            lambda x, keep: vector.scaled_masked_softmax(x, 0.5, keep),
        ),
        "transpose_copy": ("transpose", vector.transpose_copy),
        "cast_transpose": (
            "cast+transpose",
            lambda x: vector.transpose_copy(x.float()),
        ),
        "rope": ("rotary_position_embedding", rotary_position_embedding),
        "qk_rope": ("rotary_position_embedding_qk", rotary_position_embedding_qk),
        "qk_norm": ("rms_norm", lambda q, k, w: (rms_norm(q, w[0]), rms_norm(k, w[1]))),
        "qk_norm_rope": ("rms_norm+rotary_position_embedding_qk", llm.qk_norm_rope),
        "attention_backward": ("flash_attention+dQ+dKV", llm.attention_backward),
        "lightning_indexer": (
            "lightning_indexer+argsort",
            lambda q, k, w: lightning_indexer_score(q, k, w, 1.0).argsort(
                dim=-1, descending=True, stable=True
            )[..., :64],
        ),
        "selective_log_softmax": (
            "cross_entropy",
            lambda a, b: -token_loss(a, b),
        ),
        "cross_entropy": ("cross_entropy", cross_entropy),
        "linear_cross_entropy": (
            "gemm+cross_entropy",
            lambda a, b, c: cross_entropy(llm.linear(a.float(), b.float()), c),
        ),
        "linear_logprob": (
            "gemm+cross_entropy",
            lambda a, b, c: -token_loss(llm.linear(a.float(), b.float()), c),
        ),
        "adamw": (
            "adamw_update",
            partial(llm.adamw, step=3, learning_rate=0.01, decay=0.02),
        ),
        "dynamic_quant": ("quantize_rows", quant.dynamic_quant),
        "rms_norm_quant": (
            "quantize_rows",
            lambda x, w: quant.dynamic_quant(x, weight=w),
        ),
        "add_rms_norm_quant": (
            "quantize_rows",
            lambda x, y, w: quant.dynamic_quant(x, residual=y, weight=w),
        ),
        "swiglu_quant": ("quantize_rows", partial(quant.dynamic_quant, swiglu=True)),
        "quant_transpose": (
            "quantize_rows",
            partial(quant.dynamic_quant, transpose=True),
        ),
        "w8a8": ("scaled_int8", partial(quant.quant_matmul, output_dtype=dtype)),
        "w4a16": ("unpack_weights+gemm", quant.weight_only_gemm),
        "w8a16": ("unpack_weights+gemm", quant.weight_only_gemm),
    }
    operators["sinkhorn"] = ("sinkhorn", lambda x: sinkhorn(x.float(), iterations=10))
    for name in ("silu", "gelu_tanh", "geglu"):
        operators[name] = (name, partial(vector.activation, kind=name))
    for name in ("gqa", "mha", "mqa_decode", "prompt", "inference"):
        operators[name] = ("flash_attention", partial(flash_attention, is_causal=True))
    for name in ("all_gather_gemm", "gemm_all_reduce", "gemm_reduce_scatter"):
        operators[name] = (
            "gemm+HCCL" if name != "all_gather_gemm" else "HCCL+gemm",
            partial(collective_gemm, operation=name),
        )
    operators["expert_parallel"] = ("HCCL+gemm+swiglu+gemm+HCCL", expert_parallel)
    return operators
