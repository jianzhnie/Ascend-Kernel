"""Backend-specific compute with explicit HCCL collectives on the default group."""

from __future__ import annotations

from typing import Protocol

from ascendkernel.raw_torch.communication import (
    all_gather,
    all_reduce,
    exchange,
    reduce_scatter,
)

try:
    import torch
    import torch.distributed as distributed
except ImportError:
    torch = None
    distributed = None


class Projection(Protocol):
    def __call__(self, left: torch.Tensor, right: torch.Tensor, /) -> torch.Tensor: ...


class Gate(Protocol):
    def __call__(self, states: torch.Tensor, /) -> torch.Tensor: ...


if torch is not None:

    class Collective(torch.autograd.Function):
        """Apply the adjoint collective to the upstream gradient of each rank."""

        @staticmethod
        def forward(context, values, operation, adjoint):
            context.adjoint = adjoint
            return operation(values)

        @staticmethod
        def backward(context, gradient):
            return context.adjoint(gradient), None, None


def communicate(values, operation, adjoint):
    if values.requires_grad and torch.is_grad_enabled():
        return Collective.apply(values, operation, adjoint)
    return operation(values)


def collective_gemm(
    states: torch.Tensor, weight: torch.Tensor, *, operation: str, gemm: Projection
) -> torch.Tensor:
    """Return a fresh matrix with the requested sum, gather or row shard."""
    if operation == "all_gather_gemm":
        return gemm(communicate(states, all_gather, reduce_scatter), weight)
    if operation == "gemm_all_reduce":
        return communicate(gemm(states, weight), all_reduce, all_reduce)
    if operation == "gemm_reduce_scatter":
        return communicate(gemm(states, weight), reduce_scatter, all_gather)
    raise ValueError("unsupported collective ordering")


def expert_parallel(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    gemm: Projection,
    swiglu: Gate,
) -> torch.Tensor:
    """Dispatch padded inputs to one local SwiGLU expert per rank and combine."""
    size = distributed.get_world_size()
    if (
        states.ndim != 2
        or indices.ndim != 2
        or indices.dtype != torch.long
        or indices.shape != weights.shape
        or indices.size(0) != states.size(0)
        or down.ndim != 2
        or up.shape != (states.size(1), 2 * down.size(0))
        or down.size(1) != states.size(1)
    ):
        raise ValueError("invalid distributed expert dimensions")
    coefficients = states.new_zeros((states.size(0), size), dtype=torch.float32)
    coefficients.scatter_add_(1, indices, weights.float())
    owners = torch.arange(size, device=states.device)
    assigned = (indices[..., None] == owners).any(1).T
    dispatched = exchange(states[None] * assigned.unsqueeze(-1).to(states.dtype))
    projected = gemm(dispatched.flatten(0, 1).float(), up.float())
    hidden = swiglu(projected)
    outputs = gemm(hidden, down.float()).view(size, *states.shape)
    combined = exchange(outputs) * coefficients.T.unsqueeze(-1)
    return combined.sum(0).to(states.dtype)
