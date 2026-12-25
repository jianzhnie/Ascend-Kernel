"""Online attention directly over selected tokens or a physical page table."""

from __future__ import annotations

from ascendkernel.triton.llm import qk_norm_rope
from ascendkernel.triton.llm_vector import scatter
from ascendkernel.triton.matmul import bmm, gemm
from ascendkernel.triton.normalization import (
    require_backend,
    rms_norm,
    validate_vector_input,
)
from ascendkernel.triton.rope import rotary_position_embedding_qk

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:
    torch = None
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def indexed_attention_kernel(
        query_pointer,
        key_pointer,
        value_pointer,
        index_pointer,
        length_pointer,
        output_pointer,
        query_length: tl.constexpr,
        query_heads: tl.constexpr,
        key_heads: tl.constexpr,
        width: tl.constexpr,
        key_rows: tl.constexpr,
        choices: tl.constexpr,
        page_size: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_FEATURES: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
    ):
        output_row = tl.program_id(0)
        query_row = output_row // query_heads
        batch = query_row // query_length
        key_head = (output_row % query_heads) // (query_heads // key_heads)
        features = tl.arange(0, BLOCK_FEATURES)
        query = tl.load(
            query_pointer + output_row * width + features,
            mask=features < width,
            other=0.0,
        ).to(tl.float32)
        accumulator = tl.zeros((BLOCK_FEATURES,), tl.float32)
        maximum = tl.full((1,), float("-inf"), tl.float32)
        total = tl.zeros((1,), tl.float32)
        if page_size > 0:
            length = tl.load(length_pointer + batch).to(tl.int32)
        for start in range(0, choices, BLOCK_KEYS):
            positions = start + tl.arange(0, BLOCK_KEYS)
            valid = positions < choices
            if page_size > 0:
                pages = tl.load(
                    index_pointer
                    + batch * (choices // page_size)
                    + positions // page_size,
                    mask=valid,
                    other=-1,
                ).to(tl.int32)
                slots = pages * page_size + positions % page_size
                valid = valid & (positions < length) & (slots >= 0) & (slots < key_rows)
            else:
                local = tl.load(
                    index_pointer + query_row * choices + positions,
                    mask=valid,
                    other=-1,
                ).to(tl.int32)
                valid = valid & (local >= 0) & (local < key_rows)
                slots = batch * key_rows + local
            offsets = (tl.where(valid, slots, 0) * key_heads + key_head)[
                :, None
            ] * width + features[None, :]
            mask = valid[:, None] & (features[None, :] < width)
            key = tl.load(key_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
            logits = tl.sum(key * query[None, :], axis=1) * scale
            scores = tl.where(valid, logits, float("-inf"))
            updated = tl.maximum(maximum, tl.max(scores, axis=0))
            safe = tl.where(updated == float("-inf"), 0.0, updated)
            correction = tl.exp(maximum - safe)
            weights = tl.exp(scores - safe)
            value = tl.load(value_pointer + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            accumulator = accumulator * correction + tl.sum(
                value * weights[:, None], axis=0
            )
            total = total * correction + tl.sum(weights, axis=0)
            maximum = updated
        result = accumulator / tl.maximum(total, 1.0)
        tl.store(
            output_pointer + output_row * width + features,
            result,
            mask=features < width,
        )


def indexed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read contiguous BSHD sparse KV or [pages,page_size,H,D] for one-token decode.

    With lengths, indices are [B,blocks] page IDs. Otherwise they are
    [B,Q,K] token IDs. Invalid slots are ignored. Empty rows return zero.
    """
    require_backend()
    for tensor in (query, key, value):
        validate_vector_input(tensor)
        if (
            tensor.ndim != 4
            or tensor.device != query.device
            or tensor.dtype != query.dtype
        ):
            raise ValueError(
                "expected four-dimensional tensors with shared dtype and NPU"
            )
    if (
        key.shape != value.shape
        or query.size(2) % key.size(2)
        or query.size(-1) != key.size(-1)
        or query.size(-1) > 512
    ):
        raise ValueError("invalid head count or width above 512")
    if (
        indices.dtype not in (torch.int32, torch.int64)
        or indices.device != query.device
        or not indices.numel()
    ):
        raise ValueError("expected nonempty integer indices on the query device")
    if lengths is None:
        if (
            indices.ndim != 3
            or indices.shape[:2] != query.shape[:2]
            or key.size(0) != query.size(0)
        ):
            raise ValueError("expected [B,Q,K] sparse token IDs")
        page_size = 0
        choices = indices.size(-1)
        key_rows = key.size(1)
    else:
        if (
            query.size(1) != 1
            or indices.ndim != 2
            or indices.size(0) != query.size(0)
            or lengths.shape != query.shape[:1]
            or lengths.device != query.device
            or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected single-query decode and [B] prefix lengths")
        lengths = lengths.contiguous()
        page_size = key.size(1)
        choices = indices.size(1) * page_size
        key_rows = key.size(0) * page_size
    output = torch.empty_like(query)
    indexed_attention_kernel[(query.numel() // query.size(-1),)](
        query,
        key,
        value,
        indices.contiguous(),
        lengths,
        output,
        query.size(1),
        query.size(2),
        key.size(2),
        query.size(-1),
        key_rows,
        choices,
        page_size,
        query.size(-1) ** -0.5,
        BLOCK_FEATURES=triton.next_power_of_2(query.size(-1)),
        BLOCK_KEYS=16,
    )
    return output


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
) -> tuple[torch.Tensor, ...]:
    """Rotate BSHD Q/K and return two updated cache copies at unique slots."""
    if weights is None:
        query, key = rotary_position_embedding_qk(query, key, cosine, sine)
    else:
        if weights.shape != (2, query.size(-1)):
            raise ValueError("expected two head scales")
        query, key = qk_norm_rope(query, key, weights[0], weights[1], cosine, sine)
    return query, scatter(key_cache, slots, key), scatter(value_cache, slots, value)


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
    latent: torch.Tensor,
    rotary: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Single-batch BF16 MLA projection with fresh latent and position pages."""
    require_backend()
    if (
        states.ndim != 3
        or states.size(0) != 1
        or states.dtype != torch.bfloat16
        or up_key.ndim != 3
        or up_key.shape[1:] != (128, 512)
        or up_query.size(-1) != 192 * up_key.size(0)
        or down_key.size(-1) != 576
    ):
        raise ValueError("expected BF16 [1,S,D] and compatible MLA projections")
    rows = states[0]
    compressed = rms_norm(gemm(rows, down_query), query_weight, 1e-5)
    projected = gemm(compressed, up_query).view(rows.size(0), up_key.size(0), 192)
    plain, position = projected.split((128, 64), -1)
    queries = (
        bmm(plain.transpose(0, 1).contiguous(), up_key)
        .transpose(0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    latent_rows, key_positions = gemm(rows, down_key).split((512, 64), -1)
    latent_rows = rms_norm(latent_rows.contiguous(), key_weight, 1e-5)[None, :, None, :]

    def rearrange(x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (32, 2)).transpose(-1, -2).flatten(-2).contiguous()

    query_rope, key_rope = rotary_position_embedding_qk(
        rearrange(position[None]),
        rearrange(key_positions[None, :, None, :]),
        cosine[0],
        sine[0],
    )
    return (
        queries,
        query_rope,
        scatter(latent, slots, latent_rows),
        scatter(rotary, slots, key_rope),
    )
