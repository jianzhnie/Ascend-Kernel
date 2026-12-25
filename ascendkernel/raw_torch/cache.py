"""Out-of-place slot addressing, prefix reuse and paged decoding."""

import torch

from ascendkernel.raw_torch.attention import (
    attention,
    qk_norm_rope,
    rotary_position_embedding,
)
from ascendkernel.raw_torch.quantization import dequantize, quantize


def physical_slots(
    block_table: torch.Tensor, positions: torch.Tensor, page_size: int
) -> torch.Tensor:
    """Map valid nonnegative [B,S] positions through a [B,pages] int64 table."""
    if (
        page_size <= 0
        or positions.ndim != 2
        or block_table.ndim != 2
        or positions.size(0) != block_table.size(0)
        or positions.dtype != torch.long
        or block_table.dtype != torch.long
    ):
        raise ValueError(
            "expected matching int64 tables and positions and positive page size"
        )
    return block_table.gather(
        1, positions // page_size
    ) * page_size + positions.remainder(page_size)


def cache_write(
    cache: torch.Tensor, slots: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Replace unique flattened slots in [pages,page_size,...] with [...slots,...]."""
    if (
        cache.ndim < 3
        or slots.dtype != torch.long
        or updates.shape != (*slots.shape, *cache.shape[2:])
        or updates.dtype != cache.dtype
    ):
        raise ValueError("incompatible cache updates or slot indices")
    flat = cache.flatten(0, 1).clone()
    return flat.index_copy_(
        0, slots.flatten(), updates.reshape(-1, *cache.shape[2:])
    ).reshape_as(cache)


def cache_gather(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather slots in logical order, preserving trailing cache dimensions."""
    if slots.dtype != torch.long or cache.ndim < 3:
        raise ValueError("expected int64 slots and a paged cache")
    return (
        cache.flatten(0, 1)
        .index_select(0, slots.flatten())
        .reshape(*slots.shape, *cache.shape[2:])
    )


def move_blocks(
    cache: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    *,
    swap: bool = False,
) -> torch.Tensor:
    """Copy source pages atomically, or swap two disjoint unique page lists."""
    if (
        source.ndim != 1
        or source.shape != destination.shape
        or source.dtype != torch.long
        or destination.dtype != torch.long
    ):
        raise ValueError("expected equal-length int64 page vectors")
    updated = cache.clone()
    updated.index_copy_(0, destination, cache.index_select(0, source))
    if swap:
        updated.index_copy_(0, source, cache.index_select(0, destination))
    return updated


def prefix_lengths(
    tokens: torch.Tensor, candidates: torch.Tensor, page_size: int
) -> torch.Tensor:
    """Return whole-page reusable token counts for [B,S] against [P,S] prefixes."""
    if (
        page_size <= 0
        or tokens.ndim != 2
        or candidates.ndim != 2
        or tokens.size(1) != candidates.size(1)
    ):
        raise ValueError("invalid prefix shapes or page size")
    equal = tokens[:, None, :] == candidates
    matches = equal.int().cumprod(-1).sum(-1)
    return (matches // page_size) * page_size


def paged_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Read valid prefixes from [pages,size,H,D] caches for BSHD causal attention."""
    if (
        lengths.shape != query.shape[:1]
        or lengths.dtype != torch.long
        or keys.shape[:3] != values.shape[:3]
    ):
        raise ValueError("expected matching caches and int64 lengths per sequence")
    positions = torch.arange(block_table.size(1) * keys.size(1), device=query.device)
    valid = positions < lengths[:, None]
    safe = positions.expand_as(valid).masked_fill(~valid, 0)
    slots = physical_slots(block_table, safe, keys.size(1)).masked_fill(~valid, 0)
    offsets = torch.arange(query.size(1), device=query.device) - query.size(1)
    keep = positions <= (lengths[:, None] + offsets)[..., None]
    return attention(
        query,
        cache_gather(keys, slots),
        cache_gather(values, slots),
        attention_mask=keep,
    )


def rotary_cache_update(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optionally normalize BSHD Q/K before rotating and updating separate KV pages."""
    if weights is None:
        query = rotary_position_embedding(query, cosine, sine)
        key = rotary_position_embedding(key, cosine, sine)
    else:
        query, key = qk_norm_rope(query, key, *weights, cosine, sine)
    return (
        query,
        cache_write(key_cache, slots, key),
        cache_write(value_cache, slots, value),
    )


def quantized_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """Simulate independent INT8 KV row caches and FP32 decode."""
    keys = dequantize(*quantize(key))
    values = dequantize(*quantize(value))
    return attention(query.float(), keys, values, is_causal=True).to(query.dtype)
