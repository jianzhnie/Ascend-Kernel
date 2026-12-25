"""GLU activation kernels with autograd support for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend, validate_vector_input
from ascendkernel.triton.static_launch import launch

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as import_error:
    torch = None
    triton = None
    tl = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None

if triton is not None:

    @triton.jit
    def swiglu_kernel(
        input_pointer,
        output_pointer,
        row_count: tl.constexpr,
        output_width: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        for column_start in range(0, output_width, BLOCK_SIZE):
            column_indices = column_start + tl.arange(0, BLOCK_SIZE)
            mask = (row_indices[:, None] < row_count) & (
                column_indices[None, :] < output_width
            )
            input_rows = input_pointer + row_indices[:, None] * 2 * output_width
            input_rows += column_indices[None, :]
            values = tl.load(input_rows, mask=mask, other=0.0).to(tl.float32)
            gates = tl.load(input_rows + output_width, mask=mask, other=0.0).to(
                tl.float32
            )
            activated_gates = gates * tl.sigmoid(gates)
            tl.store(
                output_pointer
                + row_indices[:, None] * output_width
                + column_indices[None, :],
                values * activated_gates,
                mask=mask,
            )

    @triton.jit
    def swiglu_backward_kernel(
        grad_output_pointer,
        input_pointer,
        grad_input_pointer,
        output_width: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < output_width
        input_row = input_pointer + row_index * 2 * output_width
        grad_input_row = grad_input_pointer + row_index * 2 * output_width
        grad_output = tl.load(
            grad_output_pointer + row_index * output_width + column_indices,
            mask=column_mask,
            other=0.0,
        ).to(tl.float32)
        values = tl.load(input_row + column_indices, mask=column_mask, other=0.0).to(
            tl.float32
        )
        gates = tl.load(
            input_row + output_width + column_indices, mask=column_mask, other=0.0
        ).to(tl.float32)
        sigmoid = tl.sigmoid(gates)
        tl.store(
            grad_input_row + column_indices,
            grad_output * gates * sigmoid,
            mask=column_mask,
        )
        tl.store(
            grad_input_row + output_width + column_indices,
            grad_output * values * (sigmoid + gates * sigmoid * (1.0 - sigmoid)),
            mask=column_mask,
        )

    @triton.jit
    def clipped_swiglu_kernel(
        input_pointer,
        output_pointer,
        output_width: tl.constexpr,
        limit: tl.constexpr,
        alpha: tl.constexpr,
        bias: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < output_width
        input_row = input_pointer + row_index * 2 * output_width
        values = tl.load(input_row + column_indices, mask=column_mask, other=0.0).to(
            tl.float32
        )
        gates = tl.load(
            input_row + output_width + column_indices, mask=column_mask, other=0.0
        ).to(tl.float32)
        values = tl.minimum(tl.maximum(values, -limit), limit)
        gates = tl.minimum(gates, limit)
        activated = (values + bias) * gates * tl.sigmoid(gates * alpha)
        tl.store(
            output_pointer + row_index * output_width + column_indices,
            activated,
            mask=column_mask,
        )

    @triton.jit
    def clipped_swiglu_backward_kernel(
        grad_output_pointer,
        input_pointer,
        grad_input_pointer,
        output_width: tl.constexpr,
        limit: tl.constexpr,
        alpha: tl.constexpr,
        bias: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < output_width
        input_row = input_pointer + row_index * 2 * output_width
        grad_input_row = grad_input_pointer + row_index * 2 * output_width
        grad_output = tl.load(
            grad_output_pointer + row_index * output_width + column_indices,
            mask=column_mask,
            other=0.0,
        ).to(tl.float32)
        raw_values = tl.load(
            input_row + column_indices, mask=column_mask, other=0.0
        ).to(tl.float32)
        raw_gates = tl.load(
            input_row + output_width + column_indices, mask=column_mask, other=0.0
        ).to(tl.float32)
        values = tl.minimum(tl.maximum(raw_values, -limit), limit)
        gates = tl.minimum(raw_gates, limit)
        sigmoid = tl.sigmoid(gates * alpha)
        grad_values = grad_output * gates * sigmoid
        grad_values = tl.where(
            (raw_values > -limit) & (raw_values < limit), grad_values, 0.0
        )
        gate_derivative = (
            (values + bias) * sigmoid * (1.0 + alpha * gates * (1.0 - sigmoid))
        )
        grad_gates = tl.where(raw_gates < limit, grad_output * gate_derivative, 0.0)
        tl.store(grad_input_row + column_indices, grad_values, mask=column_mask)
        tl.store(
            grad_input_row + output_width + column_indices,
            grad_gates,
            mask=column_mask,
        )

    class SwiGLUFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            output_width = hidden_states.shape[-1] // 2
            output = torch.empty(
                (*hidden_states.shape[:-1], output_width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            row_count = output.numel() // output_width
            swiglu_kernel[(triton.cdiv(row_count, 32),)](
                hidden_states,
                output,
                row_count,
                output_width,
                BLOCK_SIZE=min(256, triton.next_power_of_2(output_width)),
                BLOCK_ROWS=32,
            )
            context.save_for_backward(hidden_states)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor]:
            (hidden_states,) = context.saved_tensors
            grad_input = torch.empty_like(hidden_states)
            output_width = hidden_states.shape[-1] // 2
            swiglu_backward_kernel[(grad_output.numel() // output_width,)](
                grad_output.contiguous(),
                hidden_states,
                grad_input,
                output_width,
                BLOCK_SIZE=triton.next_power_of_2(output_width),
            )
            return (grad_input,)

    class ClippedSwiGLUFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            limit: float,
            alpha: float,
            bias: float,
        ) -> torch.Tensor:
            output_width = hidden_states.shape[-1] // 2
            output = torch.empty(
                (*hidden_states.shape[:-1], output_width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            clipped_swiglu_kernel[(output.numel() // output_width,)](
                hidden_states,
                output,
                output_width,
                limit,
                alpha,
                bias,
                BLOCK_SIZE=triton.next_power_of_2(output_width),
            )
            context.save_for_backward(hidden_states)
            context.limit = limit
            context.alpha = alpha
            context.bias = bias
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, None, None, None]:
            (hidden_states,) = context.saved_tensors
            grad_input = torch.empty_like(hidden_states)
            output_width = hidden_states.shape[-1] // 2
            clipped_swiglu_backward_kernel[(grad_output.numel() // output_width,)](
                grad_output.contiguous(),
                hidden_states,
                grad_input,
                output_width,
                context.limit,
                context.alpha,
                context.bias,
                BLOCK_SIZE=triton.next_power_of_2(output_width),
            )
            return grad_input, None, None, None


def validate_activation_input(hidden_states: torch.Tensor) -> None:
    validate_vector_input(hidden_states)
    if hidden_states.shape[-1] % 2 != 0:
        raise ValueError("the input's last dimension must be even")


def swiglu(hidden_states: torch.Tensor) -> torch.Tensor:
    """Return values * silu(gates) with values before gates on the last axis."""
    require_backend()
    validate_activation_input(hidden_states)
    if torch.is_grad_enabled() and hidden_states.requires_grad:
        return SwiGLUFunction.apply(hidden_states)
    width = hidden_states.size(-1) // 2
    output = hidden_states.new_empty((*hidden_states.shape[:-1], width))
    rows = output.numel() // width
    block_width = min(512, triton.next_power_of_2(width))
    block_rows = 8
    launch(
        swiglu_kernel,
        (triton.cdiv(rows, block_rows), 1, 1),
        (hidden_states, output),
        (rows, width, block_width, block_rows),
    )
    return output


def clipped_swiglu(
    hidden_states: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    bias: float = 0.0,
) -> torch.Tensor:
    """Apply clipped SwiGLU with values before gates on the last axis.

    Gates are clamped above by limit and values are clamped to [-limit, limit].
    The result is (values + bias) * gates * sigmoid(alpha * gates).
    """
    require_backend()
    validate_activation_input(hidden_states)
    if limit <= 0:
        raise ValueError("limit must be positive")
    return ClippedSwiGLUFunction.apply(hidden_states, limit, alpha, bias)
