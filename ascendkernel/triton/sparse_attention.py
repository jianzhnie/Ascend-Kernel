"""Lightning indexing and shared-KV sparse attention for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.attention import flash_attention, require_backend
from ascendkernel.triton.normalization import validate_vector_input

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as import_error:
    torch = None
    triton = None
    tl = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def lightning_indexer_kernel(
        query_pointer,
        keys_pointer,
        weights_pointer,
        output_pointer,
        sequence_length: tl.constexpr,
        pool_length: tl.constexpr,
        query_heads: tl.constexpr,
        head_dimension: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_SEQUENCE: tl.constexpr,
        BLOCK_POOL: tl.constexpr,
    ):
        sequence_tile = tl.program_id(0)
        pool_tile = tl.program_id(1)
        batch_index = tl.program_id(2)
        sequence_indices = sequence_tile * BLOCK_SEQUENCE + tl.arange(0, BLOCK_SEQUENCE)
        pool_indices = pool_tile * BLOCK_POOL + tl.arange(0, BLOCK_POOL)
        head_indices = tl.arange(0, head_dimension)
        keys = tl.load(
            keys_pointer
            + batch_index * pool_length * head_dimension
            + pool_indices[:, None] * head_dimension
            + head_indices,
            mask=(pool_indices[:, None] < pool_length)
            & (head_indices[None, :] < head_dimension),
            other=0.0,
        )
        output = tl.zeros((BLOCK_SEQUENCE, BLOCK_POOL), dtype=tl.float32)
        for head_index in range(query_heads):
            query = tl.load(
                query_pointer
                + batch_index * sequence_length * query_heads * head_dimension
                + head_index * head_dimension
                + sequence_indices[:, None] * query_heads * head_dimension
                + head_indices,
                mask=(sequence_indices[:, None] < sequence_length)
                & (head_indices[None, :] < head_dimension),
                other=0.0,
            )
            scores = tl.maximum(tl.dot(query, tl.trans(keys)) * scale, 0.0)
            weights = tl.load(
                weights_pointer
                + batch_index * sequence_length * query_heads
                + head_index
                + sequence_indices * query_heads,
                mask=sequence_indices < sequence_length,
                other=0.0,
            ).to(tl.float32)
            output += weights[:, None] * scores
        tl.store(
            output_pointer
            + batch_index * sequence_length * pool_length
            + sequence_indices[:, None] * pool_length
            + pool_indices,
            output,
            mask=(sequence_indices[:, None] < sequence_length)
            & (pool_indices[None, :] < pool_length),
        )


def lightning_indexer_score(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute weighted ReLU QK scores without a per-head score tensor."""
    require_backend()
    validate_vector_input(query)
    validate_vector_input(pool_keys)
    validate_vector_input(weights)
    if query.ndim != 4 or pool_keys.ndim != 3 or weights.ndim != 3:
        raise ValueError("query must be [B,S,H,D], keys [B,P,D], weights [B,S,H]")
    if query.shape[:2] != weights.shape[:2] or query.shape[2] != weights.shape[2]:
        raise ValueError("weights must match query batch, sequence, and heads")
    if pool_keys.shape[0] != query.shape[0] or pool_keys.shape[-1] != query.shape[-1]:
        raise ValueError("pool_keys must match query batch and head dimension")
    if query.shape[-1] != triton.next_power_of_2(query.shape[-1]):
        raise ValueError("head dimension must be a power of two")
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    output = torch.empty(
        (query.shape[0], query.shape[1], pool_keys.shape[1]),
        dtype=torch.float32,
        device=query.device,
    )
    lightning_indexer_kernel[
        (
            triton.cdiv(query.shape[1], 16),
            triton.cdiv(pool_keys.shape[1], 32),
            query.shape[0],
        )
    ](
        query,
        pool_keys,
        weights,
        output,
        query.shape[1],
        pool_keys.shape[1],
        query.shape[2],
        query.shape[3],
        scale,
        BLOCK_SEQUENCE=16,
        BLOCK_POOL=32,
    )
    return output


def sparse_shared_kv_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Gather valid KV indices per query and apply shared-KV attention.

    indices is [B,S,P] with values in [0,key_length). Query uses BSHD and may
    have more heads than KV. Gathered keys and values remain differentiable.
    """
    require_backend()
    validate_vector_input(query)
    validate_vector_input(key)
    validate_vector_input(value)
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must be BSHD tensors")
    if indices.ndim != 3 or tuple(indices.shape[:2]) != tuple(query.shape[:2]):
        raise ValueError("indices must have shape [B,S,P]")
    if indices.dtype != torch.int64 or indices.device != query.device:
        raise ValueError("indices must be int64 and on the query NPU")
    if key.shape[0] != query.shape[0] or key.shape[:3] != value.shape[:3]:
        raise ValueError("key and value must share batch, sequence, and KV heads")
    if query.shape[2] % key.shape[2] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    if int(indices.max()) >= key.shape[1]:
        raise ValueError("indices contains an out-of-range KV position")
    if indices.dtype != torch.int64:
        raise ValueError("indices must be int64")
    valid_indices = (indices >= 0) & (indices < key.shape[1])
    safe_indices = indices.clamp(min=0)
    query_groups = query.shape[2] // key.shape[2]
    output = torch.zeros(
        (*query.shape[:3], value.shape[-1]), dtype=query.dtype, device=query.device
    )
    for batch_index in range(query.shape[0]):
        for key_head_index in range(key.shape[2]):
            selected_key = (
                key[batch_index, :, key_head_index]
                .index_select(0, safe_indices[batch_index].flatten())
                .reshape(*safe_indices[batch_index].shape, key.shape[-1])
            )
            selected_value = (
                value[batch_index, :, key_head_index]
                .index_select(0, safe_indices[batch_index].flatten())
                .reshape(*safe_indices[batch_index].shape, value.shape[-1])
            )
            query_start = key_head_index * query_groups
            query_end = query_start + query_groups
            query_slice = query[batch_index, :, query_start:query_end].unsqueeze(1)
            output[batch_index, :, query_start:query_end] = flash_attention(
                query_slice.contiguous(),
                selected_key.unsqueeze(2).contiguous(),
                selected_value.unsqueeze(2).contiguous(),
                scale=scale,
                attention_mask=valid_indices[batch_index].unsqueeze(1).contiguous(),
            ).squeeze(1)
    output = torch.where(
        valid_indices.any(dim=-1, keepdim=True).unsqueeze(-2),
        output,
        torch.zeros_like(output),
    )
    return output


def sparse_mla(
    query: torch.Tensor,
    latent_key: torch.Tensor,
    latent_value: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Apply sparse attention with one shared latent KV head."""
    require_backend()
    if latent_key.shape[2] != 1 or latent_value.shape[2] != 1:
        raise ValueError("sparse_mla requires exactly one latent KV head")
    return sparse_shared_kv_attention(
        query, latent_key, latent_value, indices, scale=scale
    )


def build_sparse_indices(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Select valid KV indices from [B,S,P] scores using native TopK."""
    require_backend()
    if scores.ndim != 3:
        raise ValueError("scores must be [B,S,P]")
    if topk <= 0 or topk > scores.shape[-1]:
        raise ValueError("topk must be in [1, P]")
    return torch.topk(scores, topk, dim=-1, sorted=False).indices
