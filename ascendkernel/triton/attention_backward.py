"""Key-tiled attention gradients with one writer per shared KV head."""

from __future__ import annotations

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
    def key_value_gradient_kernel(
        query_pointer,
        key_pointer,
        value_pointer,
        gradient_pointer,
        normalizer_pointer,
        delta_pointer,
        mask_pointer,
        key_gradient_pointer,
        value_gradient_pointer,
        query_length: tl.constexpr,
        key_length: tl.constexpr,
        query_heads: tl.constexpr,
        key_heads: tl.constexpr,
        head_width: tl.constexpr,
        value_width: tl.constexpr,
        scale: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        BLOCK_HEAD: tl.constexpr,
        BLOCK_VALUE: tl.constexpr,
    ):
        head = tl.program_id(1)
        batch = head // key_heads
        key_head = head % key_heads
        keys = tl.program_id(0) * BLOCK_KEYS + tl.arange(0, BLOCK_KEYS)
        features = tl.arange(0, BLOCK_HEAD)
        values = tl.arange(0, BLOCK_VALUE)
        rows = (batch * key_length + keys) * key_heads + key_head
        key_offsets = rows[:, None] * head_width + features[None, :]
        value_offsets = rows[:, None] * value_width + values[None, :]
        valid_key = (keys[:, None] < key_length) & (features[None, :] < head_width)
        valid_value = (keys[:, None] < key_length) & (values[None, :] < value_width)
        key = tl.load(key_pointer + key_offsets, mask=valid_key, other=0.0)
        value = tl.load(value_pointer + value_offsets, mask=valid_value, other=0.0)
        key_gradient = tl.zeros((BLOCK_KEYS, BLOCK_HEAD), tl.float32)
        value_gradient = tl.zeros((BLOCK_KEYS, BLOCK_VALUE), tl.float32)
        groups: tl.constexpr = query_heads // key_heads
        for group in range(groups):
            query_head = key_head * groups + group
            # Masked Cube tiles with short queries can produce nonfinite dK on Ascend.
            if BLOCK_QUERIES == 1:
                for index in range(query_length):
                    row = (batch * query_length + index) * query_heads + query_head
                    q = tl.load(
                        query_pointer + row * head_width + features,
                        mask=features < head_width,
                        other=0.0,
                    ).to(tl.float32)
                    dy = tl.load(
                        gradient_pointer + row * value_width + values,
                        mask=values < value_width,
                        other=0.0,
                    ).to(tl.float32)
                    stat = (batch * query_heads + query_head) * query_length + index
                    lse = tl.load(normalizer_pointer + stat)
                    bias = tl.load(delta_pointer + stat)
                    mask_index = (batch * query_length + index) * key_length + keys
                    keep = tl.load(
                        mask_pointer + mask_index, mask=keys < key_length, other=0
                    ).to(tl.int1)
                    if CAUSAL:
                        keep = keep & (keys <= index + key_length - query_length)
                    logits = tl.sum(key * q[None, :], axis=1) * scale
                    prob = tl.where(keep, tl.exp(logits - lse), 0.0)
                    slope = tl.sum(value * dy[None, :], axis=1) - bias
                    key_gradient += (prob * slope * scale)[:, None] * q[None, :]
                    value_gradient += prob[:, None] * dy[None, :]
            else:
                for start in range(0, query_length, BLOCK_QUERIES):
                    queries = start + tl.arange(0, BLOCK_QUERIES)
                    query_rows = (
                        batch * query_length + queries
                    ) * query_heads + query_head
                    query = tl.load(
                        query_pointer
                        + query_rows[:, None] * head_width
                        + features[None, :],
                        mask=(queries[:, None] < query_length)
                        & (features[None, :] < head_width),
                        other=0.0,
                    )
                    gradient = tl.load(
                        gradient_pointer
                        + query_rows[:, None] * value_width
                        + values[None, :],
                        mask=(queries[:, None] < query_length)
                        & (values[None, :] < value_width),
                        other=0.0,
                    )
                    statistics = (
                        batch * query_heads + query_head
                    ) * query_length + queries
                    normalizer = tl.load(
                        normalizer_pointer + statistics,
                        mask=queries < query_length,
                        other=0.0,
                    )
                    delta = tl.load(
                        delta_pointer + statistics,
                        mask=queries < query_length,
                        other=0.0,
                    )
                    scores = tl.dot(key, tl.trans(query)) * scale
                    valid = (keys[:, None] < key_length) & (
                        queries[None, :] < query_length
                    )
                    if HAS_MASK:
                        offsets = (
                            batch * query_length + queries[None, :]
                        ) * key_length + keys[:, None]
                        valid = valid & tl.load(
                            mask_pointer + offsets, mask=valid, other=0
                        ).to(tl.int1)
                    if CAUSAL:
                        valid = valid & (
                            keys[:, None]
                            <= queries[None, :] + key_length - query_length
                        )
                    probability = tl.where(
                        valid, tl.exp(scores - normalizer[None, :]), 0.0
                    )
                    derivative = tl.dot(value, tl.trans(gradient))
                    weighted = probability * (derivative - delta[None, :]) * scale
                    key_gradient = tl.dot(weighted.to(query.dtype), query, key_gradient)
                    value_gradient = tl.dot(
                        probability.to(gradient.dtype), gradient, value_gradient
                    )
        tl.store(key_gradient_pointer + key_offsets, key_gradient, mask=valid_key)
        tl.store(
            value_gradient_pointer + value_offsets, value_gradient, mask=valid_value
        )


def key_value_gradients(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gradient: torch.Tensor,
    normalizer: torch.Tensor,
    delta: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce all contributing GQA heads in FP32 before rounding dK and dV."""
    key_gradient = torch.empty_like(key)
    value_gradient = torch.empty_like(value)
    key_value_gradient_kernel[
        (triton.cdiv(key.size(1), 32), key.size(0) * key.size(2))
    ](
        query,
        key,
        value,
        gradient,
        normalizer,
        delta,
        query if attention_mask is None else attention_mask,
        key_gradient,
        value_gradient,
        query.size(1),
        key.size(1),
        query.size(2),
        key.size(2),
        key.size(3),
        value.size(3),
        scale,
        is_causal,
        attention_mask is not None,
        BLOCK_QUERIES=1 if attention_mask is not None and query.size(1) <= 32 else 32,
        BLOCK_KEYS=32,
        BLOCK_HEAD=max(16, triton.next_power_of_2(key.size(3))),
        BLOCK_VALUE=max(16, triton.next_power_of_2(value.size(3))),
    )
    return key_gradient, value_gradient
