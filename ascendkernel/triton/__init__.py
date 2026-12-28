"""Triton kernels for Ascend NPUs."""

from ascendkernel.operator_catalog import COMMON_OPERATOR_COUNT, COMMON_OPERATOR_NAMES
from ascendkernel.triton.activation import clipped_swiglu, swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.common import COMMON_OPERATORS
from ascendkernel.triton.convolution import causal_conv1d, causal_conv1d_update
from ascendkernel.triton.fused_normalization import (
    dropout_add_rms_norm,
    gated_rms_norm,
)
from ascendkernel.triton.inference import (
    apply_repetition_penalty,
    argmax_sample,
    multinomial_sample,
    sample_token,
    temperature_scale,
    topk_sample,
    topp_sample,
    varlen_attention,
    varlen_decode,
    varlen_prefill,
)
from ascendkernel.triton.inference_moe import (
    contiguous_grouped_gemm,
    masked_grouped_gemm,
    moe_align_block_size,
    moe_permute_with_padding,
    rotary_qk_cache_update,
)
from ascendkernel.triton.inference_special import (
    apply_grammar_bitmask,
    apply_lora,
    build_tree_attention_mask,
    lora_gather,
    lora_scatter,
    speculative_verify,
    tree_attention,
)
from ascendkernel.triton.kv_cache import (
    dequantize_paged_kv_cache,
    dsa_decode,
    dsa_prefill,
    paged_attention,
    quantize_paged_kv_cache,
    quantized_dsa_decode,
    read_paged_kv_cache,
    write_paged_kv_cache,
)
from ascendkernel.triton.linear_attention import (
    chunk_delta_h,
    chunk_o,
    chunk_scaled_dot_kkt,
    gla_recurrence,
    retention_recurrence,
    rwkv_time_mix,
    varlen_gated_delta_rule,
    wy_fast,
)
from ascendkernel.triton.llm.decode import indexed_attention, mla_prolog
from ascendkernel.triton.llm.quantization import (
    dynamic_quant,
    quant_matmul,
    weight_only_gemm,
)
from ascendkernel.triton.llm.routing import route_two
from ascendkernel.triton.llm.vector import scaled_masked_softmax
from ascendkernel.triton.loss import (
    chunk_cross_entropy,
    cross_entropy,
    fused_linear_cross_entropy,
)
from ascendkernel.triton.matmul import bmm, gemm, grouped_gemm
from ascendkernel.triton.mhc import mhc_post, mhc_pre_sinkhorn_premix, sinkhorn
from ascendkernel.triton.moe import moe_token_permute, moe_token_unpermute
from ascendkernel.triton.normalization import (
    add_rms_norm,
    l2_norm,
    rms_norm,
    rms_norm_without_weight,
)
from ascendkernel.triton.optimizer import adamw_update
from ascendkernel.triton.prefix_cache import PrefixCacheEntry, PrefixKVCache
from ascendkernel.triton.quantization import (
    fp4_gemm,
    fp8_gemm,
    int8_gemm,
    quantize_fp4,
    quantize_fp8,
    quantize_int8,
    quantized_flash_attention,
)
from ascendkernel.triton.regularization import layer_norm, softmax
from ascendkernel.triton.rope import (
    rotary_position_embedding,
    rotary_position_embedding_inplace,
    rotary_position_embedding_qk,
    rotary_position_embedding_qk_inplace,
)
from ascendkernel.triton.sparse_attention import (
    build_sparse_indices,
    lightning_indexer_score,
    sparse_mla,
    sparse_shared_kv_attention,
    varlen_sparse_attention,
)
from ascendkernel.triton.specialized import (
    chunk_gated_delta_rule,
    chunk_local_cumsum,
    engram_gate,
    kda_recurrence,
    solve_tril,
)

assert len(COMMON_OPERATORS) == COMMON_OPERATOR_COUNT
assert tuple(COMMON_OPERATORS) == COMMON_OPERATOR_NAMES
globals().update(COMMON_OPERATORS)

__all__ = [
    "adamw_update",
    "add_rms_norm",
    "bmm",
    "build_sparse_indices",
    "causal_conv1d",
    "causal_conv1d_update",
    "chunk_delta_h",
    "chunk_cross_entropy",
    "chunk_gated_delta_rule",
    "chunk_local_cumsum",
    "chunk_o",
    "chunk_scaled_dot_kkt",
    "clipped_swiglu",
    "cross_entropy",
    "dequantize_paged_kv_cache",
    "dropout_add_rms_norm",
    "dsa_decode",
    "dsa_prefill",
    "dynamic_quant",
    "engram_gate",
    "flash_attention",
    "fp4_gemm",
    "fp8_gemm",
    "fused_linear_cross_entropy",
    "gated_rms_norm",
    "gemm",
    "gla_recurrence",
    "grouped_gemm",
    "indexed_attention",
    "int8_gemm",
    "kda_recurrence",
    "l2_norm",
    "layer_norm",
    "lightning_indexer_score",
    "mhc_post",
    "mhc_pre_sinkhorn_premix",
    "mla_prolog",
    "moe_token_permute",
    "moe_token_unpermute",
    "paged_attention",
    "quant_matmul",
    "quantize_fp4",
    "quantize_paged_kv_cache",
    "quantize_fp8",
    "quantize_int8",
    "quantized_dsa_decode",
    "quantized_flash_attention",
    "read_paged_kv_cache",
    "retention_recurrence",
    "rms_norm",
    "rms_norm_without_weight",
    "rwkv_time_mix",
    "rotary_position_embedding",
    "rotary_position_embedding_inplace",
    "rotary_position_embedding_qk",
    "rotary_position_embedding_qk_inplace",
    "route_two",
    "scaled_masked_softmax",
    "sinkhorn",
    "softmax",
    "solve_tril",
    "sparse_mla",
    "sparse_shared_kv_attention",
    "swiglu",
    "weight_only_gemm",
    "write_paged_kv_cache",
    "wy_fast",
    "apply_grammar_bitmask",
    "apply_lora",
    "apply_repetition_penalty",
    "argmax_sample",
    "build_tree_attention_mask",
    "contiguous_grouped_gemm",
    "lora_gather",
    "lora_scatter",
    "masked_grouped_gemm",
    "moe_align_block_size",
    "moe_permute_with_padding",
    "multinomial_sample",
    "PrefixCacheEntry",
    "PrefixKVCache",
    "rotary_qk_cache_update",
    "sample_token",
    "speculative_verify",
    "temperature_scale",
    "topk_sample",
    "topp_sample",
    "tree_attention",
    "varlen_attention",
    "varlen_decode",
    "varlen_gated_delta_rule",
    "varlen_prefill",
    "varlen_sparse_attention",
]

__all__ = list(dict.fromkeys((*__all__, *COMMON_OPERATOR_NAMES)))
