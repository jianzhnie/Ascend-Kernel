"""Triton kernels for Ascend NPUs."""

from ascendkernel.triton.activation import clipped_swiglu, swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.convolution import causal_conv1d, causal_conv1d_update
from ascendkernel.triton.fused_normalization import (
    dropout_add_rms_norm,
    gated_rms_norm,
)
from ascendkernel.triton.kv_cache import (
    dequantize_paged_kv_cache,
    dsa_decode,
    dsa_prefill,
    paged_attention,
    quantize_paged_kv_cache,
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
    wy_fast,
)
from ascendkernel.triton.loss import cross_entropy, fused_linear_cross_entropy
from ascendkernel.triton.matmul import gemm, grouped_gemm
from ascendkernel.triton.moe import moe_token_permute, moe_token_unpermute
from ascendkernel.triton.normalization import add_rms_norm, l2_norm, rms_norm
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
    rotary_position_embedding_qk,
)
from ascendkernel.triton.sparse_attention import (
    build_sparse_indices,
    lightning_indexer_score,
    sparse_mla,
    sparse_shared_kv_attention,
)
from ascendkernel.triton.specialized import (
    chunk_gated_delta_rule,
    chunk_local_cumsum,
    engram_gate,
    kda_recurrence,
    mhc_post,
    mhc_pre_sinkhorn_premix,
    sinkhorn,
    solve_tril,
)

__all__ = [
    "add_rms_norm",
    "build_sparse_indices",
    "causal_conv1d",
    "causal_conv1d_update",
    "chunk_delta_h",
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
    "engram_gate",
    "flash_attention",
    "fp4_gemm",
    "fp8_gemm",
    "fused_linear_cross_entropy",
    "gated_rms_norm",
    "gemm",
    "gla_recurrence",
    "grouped_gemm",
    "int8_gemm",
    "kda_recurrence",
    "l2_norm",
    "layer_norm",
    "lightning_indexer_score",
    "mhc_post",
    "mhc_pre_sinkhorn_premix",
    "moe_token_permute",
    "moe_token_unpermute",
    "paged_attention",
    "quantize_fp4",
    "quantize_paged_kv_cache",
    "quantize_fp8",
    "quantize_int8",
    "quantized_flash_attention",
    "read_paged_kv_cache",
    "retention_recurrence",
    "rms_norm",
    "rwkv_time_mix",
    "rotary_position_embedding",
    "rotary_position_embedding_qk",
    "sinkhorn",
    "softmax",
    "solve_tril",
    "sparse_mla",
    "sparse_shared_kv_attention",
    "swiglu",
    "write_paged_kv_cache",
    "wy_fast",
]
