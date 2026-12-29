"""Multi-row Ascend FP32 vector reductions with explicit tail handling."""

from __future__ import annotations

import math

from ascendkernel.core.runtime import Program, packed_rows, torch, validate


def rows(
    program: Program,
    states: torch.Tensor,
    operation: str,
    weight: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    width = states.size(-1)
    if width > 2048:
        x = states.float()
        if operation == "rms_norm":
            square_sum = rows(program, x.square(), "sum")
            return x * torch.rsqrt(square_sum / width + epsilon) * weight.float()
        if operation == "softmax":
            numerators = (x - x.amax(-1, keepdim=True)).exp()
            return numerators / rows(program, numerators, "sum")
        if operation == "l2_norm":
            squared_sum = rows(program, x.square(), "sum")
            return x * torch.rsqrt(squared_sum + epsilon)
        blocks = torch.nn.functional.pad(x, (0, -width % 2048)).unflatten(
            -1, (-1, 2048)
        )
        partials = rows(program, blocks, operation).squeeze(-1)
        if operation == "sum":
            return partials.sum(-1, keepdim=True)
        return partials.amax(-1, keepdim=True)
    count = states.numel() // width
    tile = 512 if width <= 512 else 2048
    group = min(16, 4096 // tile)
    extra = -count % (2 * group)
    values = states.reshape(count, width).float().contiguous()
    if extra or tile != width:
        padding = -float("inf") if operation == "softmax" else 0.0
        values = torch.nn.functional.pad(
            values, (0, tile - width, 0, extra), value=padding
        )
    if weight is None:
        weights = values[:1]
    else:
        weights = weight.float().reshape(1, width).contiguous()
        if width < tile:
            weights = torch.nn.functional.pad(weights, (0, tile - width))
    out_width = 1 if operation in ("amax", "sum") else tile
    output = values.new_empty((count + extra, tile))
    program("row", operation, tile, width if weight is not None else tile, epsilon)(
        values, weights, output
    )
    return (
        output[:count, : min(width, out_width)]
        .contiguous()
        .view(*states.shape[:-1], min(width, out_width))
    )


if torch is not None:

    class RowSoftmax(torch.autograd.Function):
        @staticmethod
        def forward(context, program, states):
            context.program = program
            probabilities = rows(program, states, "softmax")
            context.save_for_backward(probabilities)
            return probabilities

        @staticmethod
        def backward(context, gradient):
            (probabilities,) = context.saved_tensors
            weighted = probabilities * gradient
            return None, weighted - probabilities * rows(
                context.program, weighted, "sum"
            )

    class RMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(context, program, states, weight, epsilon):
            context.program = program
            context.save_for_backward(states, weight)
            context.epsilon = epsilon
            return rows(program, states, "rms_norm", weight, epsilon).to(states.dtype)

        @staticmethod
        def backward(context, gradient):
            states, weight = context.saved_tensors
            x = states.float()
            inverse = torch.rsqrt(x.square().mean(-1, keepdim=True) + context.epsilon)
            norm = x * inverse
            weighted = gradient.float() * weight.float()
            derivative = inverse * (
                weighted - norm * (norm * weighted).mean(-1, keepdim=True)
            )
            weight_gradient = (gradient.float() * norm).reshape(-1, x.size(-1)).sum(0)
            return (
                None,
                derivative.to(states.dtype),
                weight_gradient.to(weight.dtype),
                None,
            )


def rms_norm(
    program: Program,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Normalize nonempty strided NPU rows with FP32 statistics.

    FP16, BF16 and FP32 preserve dtype and inputs, including single FP32 rows.
    """
    validate(hidden_states, weight)
    if (
        weight.ndim != 1
        or weight.size(0) != hidden_states.size(-1)
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("expected weight [width] and positive epsilon")
    if (
        hidden_states.is_contiguous()
        and weight.is_contiguous()
        and hidden_states.size(-1) <= 16384
        and not (
            torch.is_grad_enabled()
            and (hidden_states.requires_grad or weight.requires_grad)
        )
    ):
        return packed_rows(program, hidden_states, weight, epsilon)
    return RMSNorm.apply(program, hidden_states, weight, epsilon)


def layer_norm(
    program: Program, states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Center rows in FP32, apply weighted RMS and add bias before rounding."""
    validate(states, weight, bias)
    if weight.shape != bias.shape:
        raise ValueError("expected matching bias and weight")
    centered = states.float() - states.float().mean(-1, keepdim=True)
    return (rms_norm(program, centered, weight.float(), 1e-5) + bias.float()).to(
        states.dtype
    )


def softmax(program: Program, states: torch.Tensor) -> torch.Tensor:
    """FP32 probabilities for finite, nonempty NPU rows."""
    validate(states)
    return RowSoftmax.apply(program, states.float())


def scaled_masked_softmax(
    program: Program, states: torch.Tensor, scale: float, keep: torch.Tensor
) -> torch.Tensor:
    """Normalize kept columns of NPU rows, returning zero for wholly masked rows."""
    validate(states)
    if keep.dtype != torch.bool or keep.device != states.device:
        raise ValueError("expected a boolean mask on the same device")
    values = (states.float() * scale).masked_fill(~keep, torch.finfo(torch.float32).min)
    return softmax(program, values).masked_fill(~keep, 0).to(states.dtype)


def add_rms_norm(
    program: Program, states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return RMSNorm of the unrounded FP32 sum and a fresh rounded residual."""
    validate(states, residual, weight)
    if states.shape != residual.shape:
        raise ValueError("residual shape mismatch")
    total = states.float() + residual.float()
    return rms_norm(program, total, weight.float()).to(states.dtype), total.to(
        states.dtype
    )


def token_logprob(
    program: Program, logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """FP32 target log probabilities for valid int64 labels and finite logits."""
    validate(logits)
    if (
        logits.ndim != 2
        or labels.dtype != torch.long
        or labels.device != logits.device
        or labels.shape != logits.shape[:1]
    ):
        raise ValueError("expected [tokens,vocabulary] and one int64 label per row")
    centered = logits.float() - logits.float().amax(-1, keepdim=True)
    denominator = rows(program, centered.exp(), "sum")
    return (centered.gather(1, labels[:, None]) - denominator.log()).flatten()
