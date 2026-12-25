"""Eager projections, normalization, position biases and reproducible transforms."""

import torch
import torch.nn.functional as functional

from ascendkernel.raw_torch.vector import layer_norm, rms_norm, validate_inputs


def exact_gelu(states: torch.Tensor) -> torch.Tensor:
    """Apply the Gaussian CDF in FP32 without a tanh approximation."""
    validate_inputs(states)
    x = states.float()
    return (x * 0.5 * (1.0 + torch.erf(x / 2**0.5))).to(states.dtype)


def split_k_gemm(left: torch.Tensor, right: torch.Tensor, parts: int) -> torch.Tensor:
    """Sum FP32 partial products of [M,K] and [K,N], including uneven splits."""
    validate_inputs(left, right)
    if (
        left.ndim != 2
        or right.ndim != 2
        or left.size(1) != right.size(0)
        or not 1 <= parts <= left.size(1)
    ):
        raise ValueError("incompatible split-K matrix sizes or part count")
    products = [
        x.float() @ y.float()
        for x, y in zip(
            left.tensor_split(parts, 1), right.tensor_split(parts, 0), strict=True
        )
    ]
    return torch.stack(products).sum(0).to(left.dtype)


def block_sparse_gemm(
    left: torch.Tensor, right: torch.Tensor, blocks: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Apply a boolean [ceil(K/b),ceil(N/b)] block pattern before dense GEMM."""
    validate_inputs(left, right)
    if (
        block_size <= 0
        or blocks.dtype != torch.bool
        or blocks.shape
        != tuple((size + block_size - 1) // block_size for size in right.shape)
    ):
        raise ValueError("invalid sparse block layout")
    pattern = blocks.repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
    return left @ right.masked_fill(~pattern[: right.size(0), : right.size(1)], 0.0)


def projections(
    states: torch.Tensor, *weights: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Return separate [...,N] projections from one packed [sum(N),K] matrix."""
    validate_inputs(states, *weights)
    if not weights or any(
        weight.ndim != 2 or weight.size(1) != states.size(-1) for weight in weights
    ):
        raise ValueError("expected nonempty compatible projection weights")
    return functional.linear(states, torch.cat(weights)).split(
        [weight.size(0) for weight in weights], -1
    )


def gemma_rms_norm(states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply a unit-offset RMS scale in FP32 and restore the input dtype."""
    validate_inputs(states, weight)
    return rms_norm(states.float(), weight.float() + 1).to(states.dtype)


def add_layer_norm(
    states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize a residual sum, returning normalized and raw outputs."""
    validate_inputs(states, residual, weight, bias)
    if states.shape != residual.shape:
        raise ValueError("residual shape mismatch")
    summed = states.float() + residual.float()
    return layer_norm(summed, weight.float(), bias.float()).to(states.dtype), summed.to(
        states.dtype
    )


def dropout(
    states: torch.Tensor, uniform: torch.Tensor, probability: float
) -> torch.Tensor:
    """Apply inverted dropout with caller-supplied uniform draws in [0,1)."""
    validate_inputs(states)
    if (
        states.shape != uniform.shape
        or uniform.device != states.device
        or not uniform.is_floating_point()
        or not 0 <= probability <= 1
    ):
        raise ValueError("invalid dropout probability or random draw tensor")
    if probability == 1:
        return states * 0
    return (
        states.float().masked_fill(uniform < probability, 0) / (1 - probability)
    ).to(states.dtype)


def online_softmax(logits: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Merge last-axis chunks using a running log partition in FP32."""
    validate_inputs(logits)
    if chunk_size <= 0:
        raise ValueError("chunk size must be positive")
    pieces = logits.float().split(chunk_size, -1)
    denominator = pieces[0].logsumexp(-1, keepdim=True)
    for piece in pieces[1:]:
        denominator = torch.logaddexp(denominator, piece.logsumexp(-1, keepdim=True))
    return (logits.float() - denominator).exp().to(logits.dtype)


def alibi(slopes: torch.Tensor, query_length: int, key_length: int) -> torch.Tensor:
    """Return right-aligned negative distance bias [H,Q,K] from [H] slopes."""
    validate_inputs(slopes)
    if slopes.ndim != 1 or not 0 < query_length <= key_length:
        raise ValueError("expected slopes [heads] and 0 < Q <= K")
    positions = torch.arange(key_length, device=slopes.device)
    distances = (positions[-query_length:, None] - positions).abs()
    return (-slopes.float()[:, None, None] * distances).to(slopes.dtype)


def relative_position_bias(
    table: torch.Tensor, query_length: int, key_length: int
) -> torch.Tensor:
    """Look up clipped key minus query offsets in [2*radius+1,H]."""
    validate_inputs(table)
    if table.ndim != 2 or table.size(0) % 2 == 0 or not 0 < query_length <= key_length:
        raise ValueError("expected an odd distance count and 0 < Q <= K")
    radius = table.size(0) // 2
    positions = torch.arange(key_length, device=table.device)
    offsets = positions - positions[-query_length:, None]
    return table[offsets.clamp(-radius, radius) + radius].permute(2, 0, 1)


def normal_from_uniform(draws: torch.Tensor) -> torch.Tensor:
    """Box-Muller transform of open-interval uniform pairs [...,2]."""
    if draws.size(-1) != 2:
        raise ValueError("expected pairs of independent uniform draws")
    radius, angle = draws.float().unbind(-1)
    return ((-2 * radius.log()).sqrt() * (2 * torch.pi * angle).cos()).to(draws.dtype)
