"""Ascend C rotary position embedding compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import core_program, torch, vector_ops


def rotary_position_embedding(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> torch.Tensor:
    """Run half-split or interleaved RoPE through Ascend C weighted pairs."""
    dimension = hidden_states.size(-1) if rotary_dimension is None else rotary_dimension
    if dimension <= 0 or dimension > hidden_states.size(-1) or dimension % 2:
        raise ValueError("rotary_dimension must be a positive even prefix")
    if cosine.shape != (hidden_states.size(1), dimension) or sine.shape != cosine.shape:
        raise ValueError("cosine and sine must have shape [S, rotary_dimension]")
    half = dimension // 2
    prefix = hidden_states[..., :dimension]
    if interleaved:
        first, second = prefix[..., 0::2], prefix[..., 1::2]
    else:
        first, second = prefix[..., :half], prefix[..., half:]
    cosine_pair = cosine[..., :half][None, :, None, :]
    sine_pair = sine[..., :half][None, :, None, :]
    first_rotated = vector_ops.combine(
        core_program, first, cosine_pair, -second, sine_pair
    )
    second_rotated = vector_ops.combine(
        core_program, second, cosine_pair, first, sine_pair
    )
    if interleaved:
        rotated = torch.stack((first_rotated, second_rotated), dim=-1).flatten(-2)
    else:
        rotated = torch.cat((first_rotated, second_rotated), dim=-1)
    if dimension == hidden_states.size(-1):
        return rotated.to(hidden_states.dtype)
    return torch.cat((rotated, hidden_states[..., dimension:]), dim=-1)


def rotary_position_embedding_inplace(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> torch.Tensor:
    """Rotate a tensor in place after an Ascend C weighted-pair launch."""
    rotated = rotary_position_embedding(
        hidden_states, cosine, sine, interleaved, rotary_dimension
    )
    hidden_states.copy_(rotated)
    return hidden_states


def rotary_position_embedding_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key with two Ascend C weighted-pair launches."""
    return (
        rotary_position_embedding(query, cosine, sine, interleaved, rotary_dimension),
        rotary_position_embedding(key, cosine, sine, interleaved, rotary_dimension),
    )


def rotary_position_embedding_qk_inplace(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key in place with Ascend C weighted-pair launches."""
    return (
        rotary_position_embedding_inplace(
            query, cosine, sine, interleaved, rotary_dimension
        ),
        rotary_position_embedding_inplace(
            key, cosine, sine, interleaved, rotary_dimension
        ),
    )
