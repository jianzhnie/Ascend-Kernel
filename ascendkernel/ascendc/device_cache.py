"""Ascend C paged-cache read, write, and rotary update compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import core_program, torch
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
    if key.numel() == 0:
        return updated_key_cache, updated_value_cache
    block_size = key_cache.size(3)
    batch_size, _, heads, _, head_dimension = key_cache.shape
    key_cache_float = updated_key_cache.float().contiguous()
    value_cache_float = updated_value_cache.float().contiguous()
    core_program(
        "paged_cache_write",
        batch_size,
        key.size(1),
        key_cache.size(1),
        heads,
        block_size,
        head_dimension,
    )(
        key_cache_float,
        value_cache_float,
        key.float().contiguous(),
        value.float().contiguous(),
        block_table.to(torch.int64).contiguous(),
        positions.to(torch.int64).contiguous(),
    )
    return key_cache_float.to(key_cache.dtype), value_cache_float.to(value_cache.dtype)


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
        dtype=torch.float32,
        device=key_cache.device,
    )
    value = torch.zeros_like(key)
    valid_mask = torch.zeros(
        (batch_size, maximum_length), dtype=torch.bool, device=key_cache.device
    )
    if maximum_length == 0:
        return key.to(key_cache.dtype), value.to(value_cache.dtype), valid_mask
    core_program(
        "paged_cache_read",
        batch_size,
        key_cache.size(1),
        kv_heads,
        block_size,
        head_dimension,
        maximum_length,
    )(
        key_cache.float().contiguous(),
        value_cache.float().contiguous(),
        block_table.to(torch.int64).contiguous(),
        cache_seqlens.to(torch.int64).contiguous(),
        key,
        value,
        valid_mask,
    )
    return key.to(key_cache.dtype), value.to(value_cache.dtype), valid_mask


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
