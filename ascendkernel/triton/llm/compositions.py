"""LLM compositions that preserve the eager input layouts and return new tensors."""

from __future__ import annotations

from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.matmul import gemm
from ascendkernel.triton.normalization import rms_norm
from ascendkernel.triton.optimizer import adamw_update
from ascendkernel.triton.rope import rotary_position_embedding_qk

try:
    import torch
except ImportError:
    torch = None


def linear(
    states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Project [M,K] with [N,K] rows and optional bias before final rounding."""
    if (
        weight.ndim != 2
        or states.ndim != 2
        or weight.size(1) != states.size(1)
        or states.dtype != weight.dtype
        or states.device != weight.device
    ):
        raise ValueError("expected matched [M,K] and [N,K] inputs")
    if bias is None:
        return gemm(states, weight.T.contiguous())
    if (
        bias.shape != weight.shape[:1]
        or bias.device != states.device
        or bias.dtype != states.dtype
    ):
        raise ValueError("expected matching bias [N]")
    return (gemm(states.float(), weight.T.contiguous().float()) + bias.float()).to(
        states.dtype
    )


def projections(
    states: torch.Tensor, *weights: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """One packed projection and views of its disjoint column ranges."""
    if not weights:
        raise ValueError("expected at least one weight")
    return linear(states, torch.cat(weights)).split(
        [weight.size(0) for weight in weights], -1
    )


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return rotary_position_embedding_qk(
        rms_norm(query, query_weight), rms_norm(key, key_weight), cosine, sine
    )


def swiglu_backward(states: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """Return the packed gradient, including the cost of forward recomputation."""
    with torch.enable_grad():
        inputs = states.detach().requires_grad_()
        return torch.autograd.grad(swiglu(inputs), inputs, gradient)[0]


def attention_backward(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, gradient: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Recompute online statistics and return dQ, dK and dV in input precision."""
    with torch.enable_grad():
        inputs = tuple(t.detach().requires_grad_() for t in (query, key, value))
        return torch.autograd.grad(flash_attention(*inputs), inputs, gradient)


def adamw(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    step: int,
    learning_rate: float,
    decay: float,
) -> tuple[torch.Tensor, ...]:
    """Run one AdamW step on private copies of the parameter and FP32 moments."""
    parameter, first, second = parameter.clone(), first.clone(), second.clone()
    adamw_update(
        [parameter],
        [gradient],
        [first],
        [second],
        step,
        learning_rate,
        weight_decay=decay,
    )
    return parameter, first, second
