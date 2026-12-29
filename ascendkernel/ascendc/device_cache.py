"""Ascend C paged-cache read, write, and rotary update compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import torch
from ascendkernel.ascendc.device_rope import rotary_position_embedding_qk


def write_paged_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write KV rows into cloned pages on the NPU."""
    updated_key_cache = key_cache.clone()
    updated_value_cache = value_cache.clone()
    block_size = key_cache.size(3)
    for batch_index in range(key.size(0)):
        for sequence_index in range(key.size(1)):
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
    """Gather valid paged KV rows into contiguous NPU tensors."""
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


def rotary_qk_cache_update(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate Q/K with Ascend C and update paged KV copies."""
    rotated_query, rotated_key = rotary_position_embedding_qk(
        query, key, cosine, sine, interleaved, rotary_dimension
    )
    updated_key, updated_value = write_paged_kv_cache(
        key_cache, value_cache, rotated_key, value, block_table, positions
    )
    return rotated_query, updated_key, updated_value
