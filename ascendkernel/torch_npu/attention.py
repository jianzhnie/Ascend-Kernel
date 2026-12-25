"""BSHD native training, prefill, decode and sparse attention."""

from typing import Literal

import torch
import torch.nn.functional as functional

from ascendkernel.torch_npu.runtime import HALF, backend, require_indices
from ascendkernel.torch_npu.vector import cache_write, rms_norm


def rotary_position_embedding(
    states: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    """Full-width half-split RoPE with shared [S,D] tables."""
    if (
        states.ndim != 4
        or states.size(-1) % 2
        or cosine.shape != (states.size(1), states.size(-1))
        or sine.shape != cosine.shape
    ):
        raise ValueError("expected BSHD input and full even [S,D] rotation tables")
    extension = backend(states, cosine, sine)
    return extension.npu_rotary_mul(states, cosine[None, :, None], sine[None, :, None])


def qk_rope(
    query: torch.Tensor, key: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return rotary_position_embedding(query, cosine, sine), rotary_position_embedding(
        key, cosine, sine
    )


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return qk_rope(
        rms_norm(query, query_weight), rms_norm(key, key_weight), cosine, sine
    )


def validate_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> None:
    if (
        query.ndim != 4
        or key.ndim != 4
        or key.shape != value.shape
        or query.size(0) != key.size(0)
        or query.size(-1) != key.size(-1)
        or not key.size(2)
        or query.size(2) % key.size(2)
    ):
        raise ValueError("expected compatible BSHD tensors and divisible query heads")


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool = False,
    mode: Literal["training", "prompt", "incremental", "inference"] = "training",
) -> torch.Tensor:
    """Apply full or right-aligned causal attention in BSHD layout."""
    validate_attention(query, key, value)
    if mode == "incremental" and query.size(1) != 1:
        raise ValueError("incremental attention only accepts one query")
    if is_causal and query.size(1) > key.size(1):
        raise ValueError("causal queries cannot exceed KV length")
    extension = backend(query, key, value, dtypes=HALF)
    scale = query.size(-1) ** -0.5
    mask = None
    if is_causal and query.size(1) > 1:
        positions = torch.arange(key.size(1), device=query.device)
        mask = positions > positions[-query.size(1) :, None]
    if mode == "training":
        return extension.npu_fusion_attention(
            query,
            key,
            value,
            query.size(2),
            "BSND",
            scale=scale,
            atten_mask=mask,
            keep_prob=1.0,
        )[0]
    if mode == "prompt":
        return extension.npu_prompt_flash_attention(
            query,
            key,
            value,
            num_heads=query.size(2),
            num_key_value_heads=key.size(2),
            input_layout="BSND",
            scale_value=scale,
            atten_mask=mask,
            next_tokens=2147483647,
        )
    if mode == "incremental":
        return extension.npu_incre_flash_attention(
            query,
            key,
            value,
            num_heads=query.size(2),
            num_key_value_heads=key.size(2),
            input_layout="BSND",
            scale_value=scale,
        )
    if mode == "inference":
        width = query.size(-1)
        padding = -width % 16
        if padding:
            query, key, value = (
                functional.pad(t, (0, padding)) for t in (query, key, value)
            )
        return extension.npu_fused_infer_attention_score(
            query,
            key,
            value,
            num_heads=query.size(2),
            num_key_value_heads=key.size(2),
            input_layout="BSND",
            scale=scale,
            atten_mask=mask,
        )[0][..., :width]
    raise ValueError("unsupported attention mode")


def attention_backward(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, upstream: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute forward statistics for unmasked Q, K and V gradients."""
    validate_attention(query, key, value)
    if upstream.shape != query.shape:
        raise ValueError("attention output gradient must match queries")
    extension = backend(query, key, value, upstream, dtypes=HALF)
    scale = query.size(-1) ** -0.5
    heads = query.size(2)
    output, maximum, total, softmax, seed, offset, count = (
        extension.npu_fusion_attention(query, key, value, heads, "BSND", scale=scale)
    )
    result = extension.npu_fusion_attention_grad(
        query,
        key,
        value,
        upstream,
        heads,
        "BSND",
        softmax_max=maximum,
        softmax_sum=total,
        softmax_in=softmax,
        attention_in=output,
        scale_value=scale,
        seed=seed,
        offset=offset,
        numels=count,
    )
    return result[:3]


def lightning_indexer(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int
) -> torch.Tensor:
    """Select shared keys, returning [B,S,K] int64 token IDs only."""
    if (
        query.ndim != 4
        or query.size(-1) != 128
        or key.ndim != 3
        or key.size(2) != 128
        or key.size(0) != query.size(0)
        or weights.shape != query.shape[:-1]
        or not 1 <= topk <= min(2048, key.size(1))
    ):
        raise ValueError("expected 128-wide index heads and valid top-k")
    extension = backend(query, key, weights, dtypes=HALF)
    indices, _ = extension.npu_lightning_indexer(
        query.contiguous(),
        key.unsqueeze(2).contiguous(),
        weights.contiguous(),
        sparse_count=topk,
        sparse_mode=0,
    )
    return indices.squeeze(2).long()


def sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Apply sparse attention over a shared 512-wide KV head."""
    validate_attention(query, key, value)
    require_indices(query, indices)
    if (
        indices.ndim != 3
        or indices.shape[:2] != query.shape[:2]
        or key.size(2) != 1
        or key.size(-1) != 512
    ):
        raise ValueError("expected [B,Q,K] choices and one 512-wide KV head")
    extension = backend(query, key, value, dtypes=HALF)
    return extension.npu_sparse_flash_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        indices.int().unsqueeze(2).contiguous(),
        query.size(-1) ** -0.5,
        query_rope=query.new_zeros((*query.shape[:-1], 64)),
        key_rope=key.new_zeros((*key.shape[:-1], 64)),
        sparse_mode=0,
        attention_mode=2,
    )[0]


def mla_prolog(
    states: torch.Tensor,
    down_query: torch.Tensor,
    up_query: torch.Tensor,
    up_key: torch.Tensor,
    down_key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    sine: torch.Tensor,
    cosine: torch.Tensor,
    slots: torch.Tensor,
    latent_cache: torch.Tensor,
    rotary_cache: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """BF16 MLA projection including NZ conversion and two out-of-place page writes."""
    if (
        states.ndim != 3
        or states.size(-1) != 7168
        or states.size(1) > 16
        or up_key.ndim != 3
        or up_key.size(0) not in (1, 2, 4, 8, 16, 32, 64, 128)
    ):
        raise ValueError("expected [B,S<=16,7168] states and supported MLA heads")
    heads = up_key.size(0)
    if (
        down_query.shape != (7168, 1536)
        or up_query.shape != (1536, heads * 192)
        or up_key.shape != (heads, 128, 512)
        or down_key.shape != (7168, 576)
        or query_weight.shape != (1536,)
        or key_weight.shape != (512,)
    ):
        raise ValueError("invalid MLA projection parameters")
    if (
        slots.shape != states.shape[:2]
        or slots.dtype != torch.int64
        or sine.shape != (*slots.shape, 64)
        or cosine.shape != sine.shape
        or latent_cache.shape[1:] != (128, 1, 512)
        or rotary_cache.shape != (latent_cache.size(0), 128, 1, 64)
    ):
        raise ValueError("invalid MLA tables, slots or cache")
    require_indices(states, slots)
    extension = backend(
        states,
        down_query,
        up_query,
        up_key,
        down_key,
        query_weight,
        key_weight,
        sine,
        cosine,
        latent_cache,
        rotary_cache,
        dtypes=(torch.bfloat16,),
    )
    return extension.npu_mla_prolog(
        states,
        extension.npu_format_cast(down_query, 29),
        extension.npu_format_cast(up_query, 29),
        up_key,
        extension.npu_format_cast(down_key, 29),
        query_weight,
        key_weight,
        sine,
        cosine,
        slots,
        latent_cache.clone(),
        rotary_cache.clone(),
        cache_mode="PA_BSND",
    )


def paged_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Decode one token per batch using a logical-to-physical block table."""
    require_indices(query, block_table)
    require_indices(query, lengths)
    if (
        query.ndim != 4
        or query.size(1) != 1
        or keys.ndim != 4
        or keys.shape != values.shape
        or keys.size(1) % 16
        or keys.size(-1) != query.size(-1)
        or query.size(-1) % 16
        or not keys.size(2)
        or query.size(2) % keys.size(2)
        or block_table.ndim != 2
        or block_table.size(0) != query.size(0)
        or lengths.shape != query.shape[:1]
    ):
        raise ValueError(
            "expected aligned paged KV, one query and one length per sequence"
        )
    extension = backend(query, keys, values, dtypes=HALF)
    torch.npu.synchronize(query.device)
    sizes = lengths.cpu().tolist()
    if any(n < 1 or n > keys.size(1) * block_table.size(1) for n in sizes):
        raise ValueError("prefix length exceeds the block table")
    return extension.npu_fused_infer_attention_score(
        query,
        keys.flatten(2),
        values.flatten(2),
        input_layout="BSND",
        block_size=keys.size(1),
        block_table=block_table.int(),
        actual_seq_lengths_kv=sizes,
        scale=query.size(-1) ** -0.5,
        num_heads=query.size(2),
        num_key_value_heads=keys.size(2),
    )[0]


def rotary_cache_update(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return rotated queries and separate updated copies of the K and V pages."""
    if weights is None:
        query, key = qk_rope(query, key, cosine, sine)
    else:
        if weights.shape != (2, query.size(-1)):
            raise ValueError("expected two head scales")
        query, key = qk_norm_rope(query, key, weights[0], weights[1], cosine, sine)
    return (
        query,
        cache_write(key_cache, slots, key),
        cache_write(value_cache, slots, value),
    )
