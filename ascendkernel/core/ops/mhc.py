"""HyperConnection matrix normalization composed from device reductions."""

from __future__ import annotations

import math

from ascendkernel.core.runtime import Program, torch, validate


def sinkhorn(
    program: Program,
    logits: torch.Tensor,
    iterations: int = 20,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Normalize NPU matrices with alternating row and column sums."""
    validate(logits)
    if logits.ndim < 2 or min(logits.shape[-2:]) == 0:
        raise ValueError("logits must have non-empty matrix dimensions")
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite value")
    del program
    normalized = torch.softmax(logits.float(), dim=-1) + epsilon
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    for _ in range(iterations - 1):
        normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(
            epsilon
        )
        normalized = normalized / normalized.sum(dim=-2, keepdim=True).clamp_min(
            epsilon
        )
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    return normalized.to(logits.dtype)


__all__ = ["sinkhorn"]
