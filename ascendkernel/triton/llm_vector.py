"""Standalone gated activations, masked reductions and layout changes."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend, validate_vector_input
from ascendkernel.triton.regularization import softmax_gradient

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
    def activation_kernel(
        input_pointer,
        output_pointer,
        gradient_pointer,
        width: tl.constexpr,
        SILU: tl.constexpr,
        GATED: tl.constexpr,
        APPROXIMATE: tl.constexpr,
        BACKWARD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = columns < width
        offsets = row * width + columns
        if GATED:
            values = tl.load(
                input_pointer + row * 2 * width + columns, mask=valid, other=0.0
            ).to(tl.float32)
            gates = row * 2 * width + width + columns
        else:
            gates = offsets
        x = tl.load(input_pointer + gates, mask=valid, other=0.0).to(tl.float32)
        if SILU:
            factor = tl.sigmoid(x)
            if BACKWARD:
                derivative = factor + x * factor * (1.0 - factor)
        elif APPROXIMATE:
            factor = tl.sigmoid(1.595769121605731 * (x + 0.044715 * x * x * x))
            if BACKWARD:
                derivative = factor + x * factor * (
                    1.0 - factor
                ) * 1.595769121605731 * (1.0 + 0.134145 * x * x)
        else:
            factor = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
            if BACKWARD:
                derivative = factor + x * tl.exp(-0.5 * x * x) * 0.3989422804014327
        if BACKWARD:
            upstream = tl.load(gradient_pointer + offsets, mask=valid, other=0.0).to(
                tl.float32
            )
            if GATED:
                tl.store(
                    output_pointer + row * 2 * width + columns,
                    upstream * x * factor,
                    mask=valid,
                )
                upstream = upstream * values
            tl.store(output_pointer + gates, upstream * derivative, mask=valid)
        else:
            result = x * factor
            if GATED:
                result = result * values
            tl.store(output_pointer + offsets, result, mask=valid)

    class ActivationFunction(torch.autograd.Function):
        @staticmethod
        def forward(context, states, kind):
            context.save_for_backward(states)
            context.kind = kind
            return apply_activation(states, kind, None)

        @staticmethod
        def backward(context, gradient):
            (states,) = context.saved_tensors
            return apply_activation(states, context.kind, gradient.contiguous()), None

    @triton.jit
    def transpose_kernel(
        input_pointer,
        output_pointer,
        rows: tl.constexpr,
        columns: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        column = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = (row[:, None] < rows) & (column[None, :] < columns)
        tile = tl.load(
            input_pointer + row[:, None] * columns + column[None, :],
            mask=valid,
            other=0.0,
        )
        tl.store(
            output_pointer + column[:, None] * rows + row[None, :],
            tl.trans(tile),
            mask=(column[:, None] < columns) & (row[None, :] < rows),
        )

    @triton.jit
    def masked_softmax_kernel(
        input_pointer,
        mask_pointer,
        output_pointer,
        scale,
        width: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        columns = tl.arange(0, BLOCK_SIZE)
        offsets = tl.program_id(0) * width + columns
        valid = columns < width
        keep = tl.load(mask_pointer + offsets, mask=valid, other=0).to(tl.int1)
        logits = (
            tl.load(input_pointer + offsets, mask=valid, other=0.0).to(tl.float32)
            * scale
        )
        logits = tl.where(keep, logits, float("-inf"))
        maximum = tl.max(logits, axis=0)
        numerator = tl.where(keep, tl.exp(logits - maximum), 0.0)
        output = numerator / tl.maximum(tl.sum(numerator, axis=0), 1.0)
        tl.store(output_pointer + offsets, output, mask=valid)

    class MaskedSoftmaxFunction(torch.autograd.Function):
        @staticmethod
        def forward(context, states, scale, keep):
            output = torch.empty_like(states)
            width = states.size(-1)
            masked_softmax_kernel[(states.numel() // width,)](
                states,
                keep,
                output,
                scale,
                width,
                BLOCK_SIZE=triton.next_power_of_2(width),
            )
            context.save_for_backward(output)
            context.scale = scale
            return output

        @staticmethod
        def backward(context, gradient):
            (output,) = context.saved_tensors
            return softmax_gradient(gradient, output, context.scale), None, None


def apply_activation(
    states: torch.Tensor, kind: str, gradient: torch.Tensor | None
) -> torch.Tensor:
    width = states.size(-1) // (2 if kind == "geglu" else 1)
    rows = states.numel() // states.size(-1)
    output = (
        states.new_empty((*states.shape[:-1], width))
        if gradient is None
        else torch.empty_like(states)
    )
    activation_kernel[(rows, triton.cdiv(width, 512))](
        states,
        output,
        gradient,
        width,
        kind == "silu",
        kind == "geglu",
        kind == "gelu_tanh",
        gradient is not None,
        BLOCK_SIZE=512,
    )
    return output


def activation(states: torch.Tensor, kind: str) -> torch.Tensor:
    """Apply SiLU, GELU or [value,gate] GeGLU to contiguous NPU rows in FP32."""
    require_backend()
    validate_vector_input(states)
    if kind not in ("silu", "gelu", "gelu_tanh", "geglu") or (
        kind == "geglu" and states.size(-1) % 2
    ):
        raise ValueError("expected silu, gelu, gelu_tanh or even-width geglu")
    return ActivationFunction.apply(states, kind)


def scaled_masked_softmax(
    states: torch.Tensor, scale: float, keep: torch.Tensor
) -> torch.Tensor:
    """Normalize kept columns in FP32 and zero fully masked NPU rows."""
    require_backend()
    validate_vector_input(states)
    if (
        keep.dtype != torch.bool
        or keep.device != states.device
        or states.size(-1) > 8192
    ):
        raise ValueError("expected a boolean NPU mask and row width up to 8192")
    return MaskedSoftmaxFunction.apply(
        states, scale, keep.expand_as(states).contiguous()
    )


def transpose_copy(states: torch.Tensor) -> torch.Tensor:
    """Materialize a contiguous transpose of a dense NPU matrix for inference."""
    require_backend()
    validate_vector_input(states)
    if states.ndim != 2:
        raise ValueError("expected a contiguous matrix")
    rows, columns = states.shape
    output = states.new_empty((columns, rows))
    transpose_kernel[(triton.cdiv(rows, 32), triton.cdiv(columns, 32))](
        states, output, rows, columns, BLOCK_SIZE=32
    )
    return output


if triton is not None:

    @triton.jit
    def scatter_kernel(
        indices_pointer,
        updates_pointer,
        output_pointer,
        rows: tl.constexpr,
        width: tl.constexpr,
        PER_COLUMN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offsets = row * width + columns
        valid = columns < width
        if PER_COLUMN:
            destination = tl.load(indices_pointer + offsets, mask=valid, other=-1)
        else:
            destination = tl.load(indices_pointer + row)
        values = tl.load(updates_pointer + offsets, mask=valid, other=0.0)
        tl.store(
            output_pointer + destination * width + columns,
            values,
            mask=valid & (destination >= 0) & (destination < rows),
        )


def scatter(
    states: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Copy NPU rows into unique positions, preserving states and unselected slots.

    A matrix uses [M,N] row indices per column. A cache [pages,size,...]
    uses flattened slots and updates of shape [*slots,...].
    """
    require_backend()
    validate_vector_input(states)
    validate_vector_input(updates)
    if (
        states.ndim < 2
        or updates.device != states.device
        or updates.dtype != states.dtype
        or indices.dtype != torch.long
        or indices.device != states.device
    ):
        raise ValueError(
            "expected matching states, updates and colocated int64 indices"
        )
    if states.ndim == 2:
        if indices.shape != states.shape or updates.shape != states.shape:
            raise ValueError("expected dense permutation per column")
        rows, width = states.shape
    else:
        if updates.shape != (*indices.shape, *states.shape[2:]):
            raise ValueError("slots and update rows must have matching shapes")
        rows = states.size(0) * states.size(1)
        width = states.numel() // rows
    output = states.clone()
    scatter_kernel[(updates.numel() // width, triton.cdiv(width, 256))](
        indices.contiguous(),
        updates,
        output,
        rows,
        width,
        states.ndim == 2,
        BLOCK_SIZE=256,
    )
    return output
