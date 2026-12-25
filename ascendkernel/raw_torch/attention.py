"""Out-of-place BSHD attention and rotation with explicit FP32 intermediates."""

import math

import torch

from ascendkernel.raw_torch.vector import rms_norm, validate_inputs


def rotary_position_embedding(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> torch.Tensor:
    """Rotate the leading even R features of [B,S,H,D] using [S,R] tables."""
    validate_inputs(hidden_states, cosine, sine)
    if hidden_states.ndim != 4:
        raise ValueError("RoPE requires [batch, sequence, heads, features]")
    head_dimension = hidden_states.shape[-1]
    width = head_dimension if rotary_dimension is None else rotary_dimension
    if width <= 0 or width > head_dimension or width % 2:
        raise ValueError("rotary_dimension must be even and in [1, head_dimension]")
    if cosine.shape != (hidden_states.shape[1], width) or sine.shape != cosine.shape:
        raise ValueError("rotation tables must have shape [sequence, rotary_dimension]")
    states = hidden_states[..., :width].float()
    if interleaved:
        rotated = torch.stack((-states[..., 1::2], states[..., ::2]), dim=-1)
        rotated = rotated.flatten(-2)
    else:
        first, second = states.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
    result = states * cosine.float()[None, :, None, :]
    result = result + rotated * sine.float()[None, :, None, :]
    result = result.to(hidden_states.dtype)
    if width == head_dimension:
        return result
    return torch.cat((result, hidden_states[..., width:]), dim=-1)


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply separate [D] RMS scales, then shared RoPE to BSHD Q and K."""
    if query.shape[:2] != key.shape[:2] or query.shape[-1:] != key.shape[-1:]:
        raise ValueError("Q and K must agree in batch, sequence and head dimension")
    return (
        rotary_position_embedding(
            rms_norm(query, query_weight, epsilon),
            cosine,
            sine,
            interleaved,
            rotary_dimension,
        ),
        rotary_position_embedding(
            rms_norm(key, key_weight, epsilon),
            cosine,
            sine,
            interleaved,
            rotary_dimension,
        ),
    )


def scaled_masked_softmax(
    scores: torch.Tensor, scale: float, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Normalize [..., K] with broadcastable boolean keep-mask and zero empty rows."""
    validate_inputs(scores)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    scaled = scores.float() * scale
    if mask is None:
        return scaled.softmax(-1).to(scores.dtype)
    if mask.dtype != torch.bool or mask.device != scores.device:
        raise ValueError("mask must be boolean and on the scores device")
    if mask.ndim > scores.ndim or any(
        size not in (1, scores.shape[-axis])
        for axis, size in enumerate(reversed(mask.shape), start=1)
    ):
        raise ValueError("mask must broadcast to the score shape")
    allowed = mask.expand_as(scores)
    masked = scaled.masked_fill(~allowed, -torch.inf)
    # Empty rows must be finite before softmax to keep their gradients finite.
    safe = masked.masked_fill(~allowed.any(dim=-1, keepdim=True), 0.0)
    return safe.softmax(-1).masked_fill(~allowed, 0.0).to(scores.dtype)


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize MHA/GQA/MQA scores and return [B,Sq,Hq,Dv] in input dtype.

    A True entry in [B,Sq,Sk] allows attention. Causal queries align to the KV end.
    """
    validate_inputs(query, key, value)
    if any(tensor.ndim != 4 for tensor in (query, key, value)):
        raise ValueError("Q, K and V must use [batch, sequence, heads, features]")
    batch_size, query_length, query_heads, head_dimension = query.shape
    key_length, key_heads = key.shape[1:3]
    if key.shape[:3] != value.shape[:3] or batch_size != key.shape[0]:
        raise ValueError("batch sizes and KV sequence lengths and heads must match")
    if query_heads % key_heads or head_dimension != key.shape[-1]:
        raise ValueError("Q heads must be divisible by KV heads and Q/K widths equal")
    if attention_mask is not None:
        if attention_mask.shape != (batch_size, query_length, key_length):
            raise ValueError("attention_mask must have shape [B,Sq,Sk]")
        if attention_mask.dtype != torch.bool or attention_mask.device != query.device:
            raise ValueError("attention_mask must be boolean and on the query device")
        attention_mask = attention_mask[:, None, :, :]
    if is_causal:
        if query_length > key_length:
            raise ValueError("causal query length cannot exceed KV length")
        positions = torch.arange(key_length, device=query.device)
        causal = positions[None, :] <= positions[-query_length:, None]
        attention_mask = causal if attention_mask is None else attention_mask & causal

    if query_heads != key_heads:
        group_size = query_heads // key_heads
        key = key.repeat_interleave(group_size, dim=2)
        value = value.repeat_interleave(group_size, dim=2)
    scores = query.float().transpose(1, 2) @ key.float().permute(0, 2, 3, 1)
    scale = head_dimension**-0.5 if scale is None else scale
    probabilities = scaled_masked_softmax(scores, scale, attention_mask)
    context = probabilities @ value.float().transpose(1, 2)
    return context.transpose(1, 2).contiguous().to(query.dtype)
