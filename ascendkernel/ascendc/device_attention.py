"""Ascend C attention compositions for extended operators."""

from __future__ import annotations

from ascendkernel.ascendc.device_cache import read_paged_kv_cache
from ascendkernel.ascendc.device_common import (
    attention,
    core_program,
    indexed_attention,
    torch,
)


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run attention through Ascend C Cube and vector kernels."""
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or query.size(0) != key.size(0)
        or key.shape[:3] != value.shape[:3]
        or query.size(-1) != key.size(-1)
        or query.size(2) % key.size(2)
        or (is_causal and query.size(1) > key.size(1))
    ):
        raise ValueError("expected matched BSHD attention tensors")
    if attention_mask is not None and attention_mask.shape != (
        query.size(0),
        query.size(1),
        key.size(1),
    ):
        raise ValueError("attention_mask must have shape [B,Q,K]")
    if torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        return attention(
            query,
            key,
            value,
            causal=is_causal,
            keep=attention_mask,
            scale=scale,
        )
    batch_size, query_length, query_heads, query_dimension = query.shape
    key_length, key_heads, _ = key.shape[1:]
    value_dimension = value.size(-1)
    output = torch.empty(
        (batch_size, query_length, query_heads, value_dimension),
        dtype=torch.float32,
        device=query.device,
    )
    core_program(
        "attention",
        batch_size,
        query_length,
        key_length,
        query_heads,
        key_heads,
        query_dimension,
        value_dimension,
        query_dimension**-0.5 if scale is None else scale,
        int(is_causal),
    )(
        query.float().contiguous(),
        key.float().contiguous(),
        value.float().contiguous(),
        None if attention_mask is None else attention_mask.to(torch.uint8).contiguous(),
        output,
    )
    return output.to(query.dtype)


def varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cumulative_query_lengths: torch.Tensor,
    cumulative_key_lengths: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Apply packed attention with one Ascend C launch per sequence."""
    batch_size = cumulative_query_lengths.numel() - 1
    if cumulative_key_lengths.numel() != batch_size + 1:
        raise ValueError("cumulative arrays must have matching boundaries")
    output = torch.zeros(
        (query.size(0), query.size(1), value.size(-1)),
        dtype=query.dtype,
        device=query.device,
    )
    for batch_index in range(batch_size):
        query_start = int(cumulative_query_lengths[batch_index])
        query_end = int(cumulative_query_lengths[batch_index + 1])
        key_start = int(cumulative_key_lengths[batch_index])
        key_end = int(cumulative_key_lengths[batch_index + 1])
        if query_end == query_start:
            continue
        output[query_start:query_end] = flash_attention(
            query[query_start:query_end].unsqueeze(0),
            key[key_start:key_end].unsqueeze(0),
            value[key_start:key_end].unsqueeze(0),
            scale=scale,
            is_causal=is_causal,
        )[0]
    return output


def varlen_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cumulative_query_lengths: torch.Tensor,
    cumulative_key_lengths: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Run packed causal prefill with Ascend C attention launches."""
    return varlen_attention(
        query,
        key,
        value,
        cumulative_query_lengths,
        cumulative_key_lengths,
        scale,
        is_causal,
    )


def varlen_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cumulative_query_lengths: torch.Tensor,
    cumulative_key_lengths: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run packed right-aligned causal decode with Ascend C attention launches."""
    return varlen_attention(
        query,
        key,
        value,
        cumulative_query_lengths,
        cumulative_key_lengths,
        scale,
        True,
    )


def sparse_shared_kv_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Gather sparse KV rows and run the Ascend C attention composition."""
    return indexed_attention(query, key, value, indices, scale=scale)


def sparse_mla(
    query: torch.Tensor,
    latent_key: torch.Tensor,
    latent_value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run sparse single-head MLA through the Ascend C indexed attention path."""
    return sparse_shared_kv_attention(query, latent_key, latent_value, indices, scale)


def dsa_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run DSA prefill with Ascend C indexed attention."""
    return sparse_shared_kv_attention(query, key, value, indices, scale)


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Read paged KV and run each valid sequence through Ascend C attention."""
    key, value, valid_mask = read_paged_kv_cache(
        key_cache, value_cache, block_table, cache_seqlens
    )
    if key.size(1) == 0:
        return torch.zeros_like(query)
    attention_mask = valid_mask[:, None, :].expand(
        query.size(0), query.size(1), key.size(1)
    )
    return flash_attention(
        query,
        key,
        value,
        scale=scale,
        is_causal=is_causal,
        attention_mask=attention_mask.contiguous(),
    )


def dsa_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Read paged KV and run sparse Ascend C indexed attention."""
    key, value, _ = read_paged_kv_cache(
        key_cache, value_cache, block_table, cache_seqlens
    )
    return sparse_shared_kv_attention(query, key, value, indices, scale)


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
    """Dequantize paged KV and run sparse Ascend C indexed attention."""
    key_cache = quantized_key_cache.to(query.dtype) * key_scale.to(
        query.dtype
    ).unsqueeze(-1)
    value_cache = quantized_value_cache.to(query.dtype) * value_scale.to(
        query.dtype
    ).unsqueeze(-1)
    return dsa_decode(
        query,
        key_cache,
        value_cache,
        block_table,
        cache_sequence_lengths,
        indices,
        scale,
    )


def varlen_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    cumulative_query_lengths: torch.Tensor,
    cumulative_key_lengths: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run packed sparse attention with one Ascend C indexed launch per sequence."""
    batch_size = cumulative_query_lengths.numel() - 1
    output = torch.zeros(
        (query.size(0), query.size(1), value.size(-1)),
        dtype=query.dtype,
        device=query.device,
    )
    for batch_index in range(batch_size):
        query_start = int(cumulative_query_lengths[batch_index])
        query_end = int(cumulative_query_lengths[batch_index + 1])
        key_start = int(cumulative_key_lengths[batch_index])
        key_end = int(cumulative_key_lengths[batch_index + 1])
        if query_end == query_start:
            continue
        output[query_start:query_end] = sparse_shared_kv_attention(
            query[query_start:query_end].unsqueeze(0),
            key[key_start:key_end].unsqueeze(0),
            value[key_start:key_end].unsqueeze(0),
            indices[query_start:query_end].unsqueeze(0),
            scale,
        )[0]
    return output
