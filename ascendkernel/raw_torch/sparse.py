"""Sparse retrieval, multi-head latent attention and streaming KV reductions."""

import torch

from ascendkernel.raw_torch.attention import attention
from ascendkernel.raw_torch.vector import validate_inputs


def window_mask(
    length: int, window: int, global_tokens: int, device: torch.device
) -> torch.Tensor:
    """Build a causal [S,S] window with a shared always-visible prefix."""
    if length < 1 or window < 1 or not 0 <= global_tokens <= length:
        raise ValueError("invalid window or prefix length")
    positions = torch.arange(length, device=device)
    distance = positions[:, None] - positions
    return (distance >= 0) & ((distance < window) | (positions < global_tokens))


def block_mask(blocks: torch.Tensor, block_size: int, length: int) -> torch.Tensor:
    """Expand a boolean block map to token pairs, truncating the last block."""
    if (
        block_size <= 0
        or length <= 0
        or blocks.dtype != torch.bool
        or blocks.shape[-2:] != ((length + block_size - 1) // block_size,) * 2
    ):
        raise ValueError("invalid block mask dimensions")
    return blocks.repeat_interleave(block_size, -2).repeat_interleave(block_size, -1)[
        ..., :length, :length
    ]


def lightning_indexer(
    query: torch.Tensor, key: torch.Tensor, head_weights: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank shared [B,K,D] keys by weighted positive [B,Q,H,D] inner products."""
    validate_inputs(query, key, head_weights)
    if (
        query.ndim != 4
        or key.ndim != 3
        or head_weights.shape != query.shape[:3]
        or not 1 <= topk <= key.size(1)
    ):
        raise ValueError("invalid indexer dimensions or top-k")
    scores = (query.float() @ key.float().transpose(1, 2)[:, None]).relu()
    scores = (scores * head_weights.float().unsqueeze(-1)).sum(2)
    return scores, scores.argsort(dim=-1, descending=True, stable=True)[..., :topk]


def sparse_gather(states: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather [B,Q,K] choices from a per-batch [B,S,...] table."""
    if (
        indices.ndim != 3
        or indices.dtype != torch.long
        or indices.size(0) != states.size(0)
    ):
        raise ValueError("expected int64 indices [batch,queries,choices]")
    batches = torch.arange(states.size(0), device=states.device)
    return states[batches[:, None, None], indices]


def sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Compute BSHD attention on selected KV rows, ignoring negative padding IDs."""
    if indices.shape[:2] != query.shape[:2]:
        raise ValueError("indices must match query batch and length")
    selected = indices.clamp_min(0)
    keys = sparse_gather(key, selected).flatten(0, 1)
    values = sparse_gather(value, selected).flatten(0, 1)
    result = attention(
        query.flatten(0, 1)[:, None],
        keys,
        values,
        attention_mask=(indices >= 0).flatten(0, 1)[:, None],
    )
    return result.reshape(*query.shape[:3], value.size(-1))


def latent_attention(
    query: torch.Tensor,
    latent: torch.Tensor,
    up_weight: torch.Tensor,
    position_key: torch.Tensor,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project [B,K,R] using [H,R,Dcontent+Dv] and append shared rotary keys."""
    validate_inputs(query, latent, up_weight, position_key)
    content = query.size(-1) - position_key.size(-1)
    if (
        latent.ndim != 3
        or up_weight.ndim != 3
        or up_weight.shape[:2] != (query.size(2), latent.size(-1))
        or not 0 < content < up_weight.size(-1)
        or position_key.shape[:2] != latent.shape[:2]
    ):
        raise ValueError("incompatible latent projections or rotary keys")
    projected = torch.einsum("bsr,hrd->bshd", latent.float(), up_weight.float()).to(
        query.dtype
    )
    keys = torch.cat(
        (
            projected[..., :content],
            position_key.unsqueeze(2).expand(-1, -1, query.size(2), -1),
        ),
        dim=-1,
    )
    values = projected[..., content:]
    if indices is not None:
        return sparse_attention(query, keys, values, indices)
    return attention(query, keys, values, is_causal=True)


def native_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    gates: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Mix complete-block means, selected tokens and local attention for decode."""
    if (
        query.size(1) != 1
        or not 1 <= block_size <= key.size(1)
        or gates.shape != (*query.shape[:3], 3)
    ):
        raise ValueError(
            "expected one query, valid block size and three mixing gates per head"
        )
    end = key.size(1) // block_size * block_size
    compressed = [
        tensor[:, :end].float().unflatten(1, (-1, block_size)).mean(2).to(query.dtype)
        for tensor in (key, value)
    ]
    branches = torch.stack(
        (
            attention(query, *compressed),
            sparse_attention(query, key, value, indices),
            attention(query, key[:, -block_size:], value[:, -block_size:]),
        ),
        dim=-1,
    )
    return (branches.float() * gates.float().unsqueeze(-2)).sum(-1).to(query.dtype)


def merge_attention(
    query: torch.Tensor,
    keys: tuple[torch.Tensor, ...],
    values: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Merge nonempty BSHD KV shards online by rescaling partial normalizers."""
    if not keys or len(keys) != len(values):
        raise ValueError("expected matching nonempty KV shards")
    validate_inputs(query, *keys, *values)
    queries = query.float().transpose(1, 2) * query.size(-1) ** -0.5
    maximum = queries.new_full((*queries.shape[:-1], 1), -torch.inf)
    denominator = torch.zeros_like(maximum)
    numerator = queries.new_zeros((*queries.shape[:-1], values[0].size(-1)))
    for key, value in zip(keys, values, strict=True):
        if key.shape[:3] != value.shape[:3] or query.size(2) % key.size(2):
            raise ValueError("incompatible KV shard")
        repeats = query.size(2) // key.size(2)
        scores = queries @ key.float().repeat_interleave(repeats, 2).permute(0, 2, 3, 1)
        updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
        correction = (maximum - updated).exp()
        weights = (scores - updated).exp()
        numerator = numerator * correction + weights @ value.float().repeat_interleave(
            repeats, 2
        ).transpose(1, 2)
        denominator = denominator * correction + weights.sum(-1, keepdim=True)
        maximum = updated
    return (numerator / denominator).transpose(1, 2).to(query.dtype)
