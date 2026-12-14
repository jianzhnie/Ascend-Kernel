"""Lightning indexing and shared-KV sparse attention for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.attention import require_backend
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


if triton is not None:

    class LightningIndexerFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            query: torch.Tensor,
            pool_keys: torch.Tensor,
            weights: torch.Tensor,
            scale: float | None,
        ) -> torch.Tensor:
            scale = query.shape[-1] ** -0.5 if scale is None else scale
            output = torch.empty(
                (query.shape[0], query.shape[1], pool_keys.shape[1]),
                dtype=torch.float32,
                device=query.device,
            )
            lightning_indexer_kernel[
                (
                    triton.cdiv(query.shape[1], 128),
                    triton.cdiv(pool_keys.shape[1], 128),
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
                BLOCK_SEQUENCE=128,
                BLOCK_POOL=128,
            )
            context.save_for_backward(query, pool_keys, weights)
            context.scale = scale
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
            query, pool_keys, weights = context.saved_tensors
            scores = torch.einsum("bshd,bpd->bhsp", query.float(), pool_keys.float())
            grad_scores = grad_output.float().unsqueeze(1)
            grad_scores = grad_scores * weights.float().permute(0, 2, 1).unsqueeze(-1)
            grad_scores = grad_scores * (scores > 0) * context.scale
            grad_query = torch.einsum("bhsp,bpd->bshd", grad_scores, pool_keys.float())
            grad_keys = torch.einsum("bhsp,bshd->bpd", grad_scores, query.float())
            grad_weights = grad_output.float().unsqueeze(1)
            grad_weights = grad_weights * scores.clamp(min=0) * context.scale
            grad_weights = grad_weights.sum(-1).permute(0, 2, 1)
            return (
                grad_query.to(query.dtype),
                grad_keys.to(pool_keys.dtype),
                grad_weights.to(weights.dtype),
                None,
            )


def lightning_indexer_score(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute weighted ReLU QK scores with query, key, and weight gradients."""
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
    if query.dtype != pool_keys.dtype or query.dtype != weights.dtype:
        raise ValueError("query, pool_keys, and weights must share dtype")
    return LightningIndexerFunction.apply(query, pool_keys, weights, scale)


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
    if (
        indices.ndim != 3
        or tuple(indices.shape[:2]) != tuple(query.shape[:2])
        or indices.shape[-1] == 0
    ):
        raise ValueError("indices must have non-empty shape [B,S,P]")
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
    batch_size, sequence_length = query.shape[:2]
    key_value_heads = key.shape[2]
    selected_count = sequence_length * safe_indices.shape[-1]
    gather_indices = safe_indices.reshape(batch_size, 1, selected_count, 1)
    gather_indices = gather_indices.expand(
        batch_size, key_value_heads, selected_count, key.shape[-1]
    )
    selected_key = key.permute(0, 2, 1, 3).gather(2, gather_indices)
    selected_key = selected_key.reshape(
        batch_size,
        key_value_heads,
        sequence_length,
        safe_indices.shape[-1],
        key.shape[-1],
    )
    value_gather_indices = safe_indices.reshape(batch_size, 1, selected_count, 1)
    value_gather_indices = value_gather_indices.expand(
        batch_size, key_value_heads, selected_count, value.shape[-1]
    )
    selected_value = value.permute(0, 2, 1, 3).gather(2, value_gather_indices)
    selected_value = selected_value.reshape(
        batch_size,
        key_value_heads,
        sequence_length,
        safe_indices.shape[-1],
        value.shape[-1],
    )
    selected_key = selected_key.permute(0, 2, 3, 1, 4).contiguous()
    selected_value = selected_value.permute(0, 2, 3, 1, 4).contiguous()
    selected_key = selected_key.permute(0, 1, 3, 2, 4)
    selected_value = selected_value.permute(0, 1, 3, 2, 4)
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    query_group_size = query.shape[2] // key_value_heads
    grouped_query = query.reshape(
        batch_size, sequence_length, key_value_heads, query_group_size, -1
    )
    scores = torch.einsum("bshgd,bshpd->bhsgp", grouped_query, selected_key).float()
    scores = scores * scale
    scores = scores.masked_fill(~valid_indices.unsqueeze(1).unsqueeze(3), -torch.inf)
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = torch.where(
        valid_indices.unsqueeze(1).unsqueeze(3), probabilities, 0.0
    )
    output = torch.einsum(
        "bhsgp,bshpd->bshgd", probabilities, selected_value.float()
    ).to(query.dtype)
    output = output.reshape(
        batch_size, sequence_length, query.shape[2], value.shape[-1]
    )
    output = torch.where(
        valid_indices.any(dim=-1, keepdim=True).unsqueeze(-2),
        output,
        torch.zeros_like(output),
    )
    return output


def varlen_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    cumulative_query_lengths: torch.Tensor,
    cumulative_key_lengths: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Apply sparse attention to packed TND sequences with local KV indices.

    Each query row has its own index vector. Negative indices are masked, and
    empty query sequences produce no rows. Inputs remain unmodified.
    """
    require_backend()
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query, key, and value must be packed TND tensors")
    if indices.ndim != 2 or indices.shape[0] != query.shape[0]:
        raise ValueError("indices must be [total_query_tokens,P]")
    cumulative_arrays = (cumulative_query_lengths, cumulative_key_lengths)
    if any(
        array.ndim != 1 or array.dtype != torch.int64 for array in cumulative_arrays
    ):
        raise ValueError("cumulative lengths must be one-dimensional int64 tensors")
    if (
        cumulative_query_lengths.numel() != cumulative_key_lengths.numel()
        or cumulative_query_lengths.numel() < 2
    ):
        raise ValueError("cumulative lengths must contain the same batch boundaries")
    query_offsets = cumulative_query_lengths.cpu().tolist()
    key_offsets = cumulative_key_lengths.cpu().tolist()
    if query_offsets[0] != 0 or key_offsets[0] != 0:
        raise ValueError("cumulative lengths must start at zero")
    if query_offsets[-1] != query.shape[0] or key_offsets[-1] != key.shape[0]:
        raise ValueError("last cumulative lengths must equal packed token counts")
    output = torch.zeros(
        (query.shape[0], query.shape[1], value.shape[-1]),
        dtype=query.dtype,
        device=query.device,
    )
    for batch_index in range(len(query_offsets) - 1):
        query_start, query_end = query_offsets[batch_index : batch_index + 2]
        key_start, key_end = key_offsets[batch_index : batch_index + 2]
        if query_end < query_start or key_end < key_start:
            raise ValueError("cumulative lengths must be monotonically increasing")
        if query_end == query_start:
            continue
        if key_end == key_start:
            if (indices[query_start:query_end] >= 0).any():
                raise ValueError("an empty KV sequence requires all indices masked")
            continue
        output[query_start:query_end] = sparse_shared_kv_attention(
            query[query_start:query_end].unsqueeze(0),
            key[key_start:key_end].unsqueeze(0),
            value[key_start:key_end].unsqueeze(0),
            indices[query_start:query_end].unsqueeze(0),
            scale,
        )[0]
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
