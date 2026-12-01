"""Paged and quantized KV cache with DSA prefill/decode entry points."""

from __future__ import annotations

from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.normalization import require_backend
from ascendkernel.triton.quantization import quantize_int8
from ascendkernel.triton.sparse_attention import sparse_shared_kv_attention

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def write_paged_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write BSHD tokens into cloned paged caches and return the new caches.

    key/value_cache are [B,num_blocks,Hkv,block_size,D]. positions is [B,S].
    """
    require_backend()
    if key_cache.shape != value_cache.shape or key.shape != value.shape:
        raise ValueError("key and value cache/input shapes must match")
    if key.ndim != 4 or key_cache.ndim != 5:
        raise ValueError("key must be BSHD and cache must be [B,N,H,block,D]")
    if key.shape[:2] != positions.shape:
        raise ValueError("positions must be [B,S]")
    if key_cache.shape[0] != key.shape[0]:
        raise ValueError("cache and input batch dimensions must match")
    if key_cache.shape[2] != key.shape[2] or key_cache.shape[4] != key.shape[3]:
        raise ValueError("cache and input head dimensions must match")
    block_size = key_cache.shape[3]
    updated_key_cache = key_cache.clone()
    updated_value_cache = value_cache.clone()
    for batch_index in range(key.shape[0]):
        for sequence_index in range(key.shape[1]):
            logical_position = int(positions[batch_index, sequence_index])
            if logical_position < 0:
                continue
            block_index = block_table[batch_index, logical_position // block_size]
            block_offset = logical_position % block_size
            updated_key_cache[batch_index, block_index, :, block_offset] = key[
                batch_index, sequence_index
            ]
            updated_value_cache[batch_index, block_index, :, block_offset] = value[
                batch_index, sequence_index
            ]
    return updated_key_cache, updated_value_cache


def read_paged_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read valid logical tokens and return contiguous KV and a validity mask."""
    require_backend()
    if key_cache.shape != value_cache.shape:
        raise ValueError("key and value cache shapes must match")
    batch_size, _, kv_heads, block_size, head_dimension = key_cache.shape
    maximum_length = int(cache_seqlens.max())
    key = torch.zeros(
        (batch_size, maximum_length, kv_heads, head_dimension),
        dtype=key_cache.dtype,
        device=key_cache.device,
    )
    value = torch.zeros_like(key)
    valid_mask = torch.zeros(
        (batch_size, maximum_length), dtype=torch.bool, device=key_cache.device
    )
    for batch_index in range(batch_size):
        sequence_length = int(cache_seqlens[batch_index])
        for logical_position in range(sequence_length):
            block_index = block_table[batch_index, logical_position // block_size]
            block_offset = logical_position % block_size
            key[batch_index, logical_position] = key_cache[
                batch_index, block_index, :, block_offset
            ]
            value[batch_index, logical_position] = value_cache[
                batch_index, block_index, :, block_offset
            ]
            valid_mask[batch_index, logical_position] = True
    return key, value, valid_mask


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Apply attention over valid logical pages and preserve GQA/MQA."""
    require_backend()
    key, value, valid_mask = read_paged_kv_cache(
        key_cache, value_cache, block_table, cache_seqlens
    )
    output = torch.zeros_like(query)
    for batch_index in range(query.shape[0]):
        sequence_length = int(cache_seqlens[batch_index])
        if sequence_length == 0:
            continue
        output[batch_index] = flash_attention(
            query[batch_index].unsqueeze(0),
            key[batch_index, :sequence_length].unsqueeze(0),
            value[batch_index, :sequence_length].unsqueeze(0),
            scale=scale,
            is_causal=is_causal,
            attention_mask=valid_mask[batch_index, :sequence_length]
            .unsqueeze(0)
            .expand(1, query.shape[1], sequence_length)
            .contiguous(),
        )[0]
    return output


def quantize_paged_kv_cache(
    key_cache: torch.Tensor, value_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize paged K/V to INT8 and return per-head scales."""
    require_backend()
    key_quantized, key_scale = quantize_int8(key_cache)
    value_quantized, value_scale = quantize_int8(value_cache)
    return key_quantized, key_scale, value_quantized, value_scale


def dequantize_paged_kv_cache(
    key_cache: torch.Tensor,
    key_scale: torch.Tensor,
    value_cache: torch.Tensor,
    value_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize paged INT8 K/V to the requested activation dtype."""
    require_backend()
    key = key_cache.to(output_dtype) * key_scale.to(output_dtype).unsqueeze(-1)
    value = value_cache.to(output_dtype) * value_scale.to(output_dtype).unsqueeze(-1)
    return key, value


def dsa_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run DSA prefill with arbitrary valid or masked sparse indices."""
    require_backend()
    return sparse_shared_kv_attention(query, key, value, indices, scale=scale)


def dsa_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run DSA decode by gathering sparse logical positions from paged KV."""
    require_backend()
    key, value, _ = read_paged_kv_cache(
        key_cache, value_cache, block_table, cache_seqlens
    )
    return sparse_shared_kv_attention(query, key, value, indices, scale=scale)


def quantized_dsa_decode(
    query: torch.Tensor,
    quantized_key_cache: torch.Tensor,
    key_scale: torch.Tensor,
    quantized_value_cache: torch.Tensor,
    value_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_sequence_lengths: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Decode sparse attention from per-head INT8 paged KV caches."""
    require_backend()
    if (
        quantized_key_cache.dtype != torch.int8
        or quantized_value_cache.dtype != torch.int8
    ):
        raise ValueError("quantized KV caches must use int8")
    key_cache, value_cache = dequantize_paged_kv_cache(
        quantized_key_cache,
        key_scale,
        quantized_value_cache,
        value_scale,
        query.dtype,
    )
    return dsa_decode(
        query,
        key_cache,
        value_cache,
        block_table,
        cache_sequence_lengths,
        indices,
        scale,
    )
