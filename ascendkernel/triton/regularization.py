"""Layer normalization and softmax with autograd for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.normalization import (
    require_backend,
    validate_vector_input,
    validate_weight,
)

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
    def layer_norm_kernel(
        input_pointer,
        weight_pointer,
        bias_pointer,
        output_pointer,
        mean_pointer,
        reciprocal_pointer,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < hidden_size
        offsets = row_index * hidden_size + columns
        hidden_states = tl.load(input_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        mean = tl.sum(hidden_states, axis=0) / hidden_size
        centered = tl.where(mask, hidden_states - mean, 0.0)
        variance = tl.sum(centered * centered, axis=0) / hidden_size
        reciprocal_std = tl.rsqrt(variance + epsilon)
        weight = tl.load(weight_pointer + columns, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_pointer + columns, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            output_pointer + offsets,
            centered * reciprocal_std * weight + bias,
            mask=mask,
        )
        tl.store(mean_pointer + row_index, mean)
        tl.store(reciprocal_pointer + row_index, reciprocal_std)

    @triton.jit
    def layer_norm_backward_kernel(
        grad_output_pointer,
        input_pointer,
        weight_pointer,
        mean_pointer,
        reciprocal_pointer,
        grad_input_pointer,
        grad_weight_pointer,
        grad_bias_pointer,
        hidden_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < hidden_size
        offsets = row_index * hidden_size + columns
        grad_output = tl.load(grad_output_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        hidden_states = tl.load(input_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        weight = tl.load(weight_pointer + columns, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_pointer + row_index)
        reciprocal_std = tl.load(reciprocal_pointer + row_index)
        normalized = (hidden_states - mean) * reciprocal_std
        weighted_gradient = grad_output * weight
        mean_gradient = tl.sum(weighted_gradient, axis=0) / hidden_size
        mean_normalized_gradient = (
            tl.sum(weighted_gradient * normalized, axis=0) / hidden_size
        )
        grad_input = reciprocal_std * (
            weighted_gradient - mean_gradient - normalized * mean_normalized_gradient
        )
        tl.store(grad_input_pointer + offsets, grad_input, mask=mask)
        tl.atomic_add(
            grad_weight_pointer + columns, grad_output * normalized, mask=mask
        )
        tl.atomic_add(grad_bias_pointer + columns, grad_output, mask=mask)

    @triton.jit
    def softmax_kernel(
        input_pointer,
        output_pointer,
        hidden_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < hidden_size
        offsets = row_index * hidden_size + columns
        hidden_states = tl.load(
            input_pointer + offsets, mask=mask, other=float("-inf")
        ).to(tl.float32)
        maximum = tl.max(hidden_states, axis=0)
        exponentials = tl.exp(hidden_states - maximum)
        probabilities = exponentials / tl.sum(exponentials, axis=0)
        tl.store(output_pointer + offsets, probabilities, mask=mask)

    @triton.jit
    def softmax_backward_kernel(
        grad_output_pointer,
        output_pointer,
        grad_input_pointer,
        scale: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < hidden_size
        offsets = row_index * hidden_size + columns
        grad_output = tl.load(grad_output_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        output = tl.load(output_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
        dot_product = tl.sum(grad_output * output, axis=0)
        tl.store(
            grad_input_pointer + offsets,
            output * (grad_output - dot_product) * scale,
            mask=mask,
        )

    class LayerNormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            epsilon: float,
        ) -> torch.Tensor:
            output = torch.empty_like(hidden_states)
            row_shape = hidden_states.shape[:-1]
            mean = torch.empty(
                row_shape, dtype=torch.float32, device=hidden_states.device
            )
            reciprocal_std = torch.empty_like(mean)
            layer_norm_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                weight,
                bias,
                output,
                mean,
                reciprocal_std,
                hidden_states.shape[-1],
                epsilon,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(hidden_states, weight, mean, reciprocal_std)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
            hidden_states, weight, mean, reciprocal_std = context.saved_tensors
            grad_input = torch.empty_like(hidden_states)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            grad_bias = torch.zeros_like(weight, dtype=torch.float32)
            layer_norm_backward_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                grad_output.contiguous(),
                hidden_states,
                weight,
                mean,
                reciprocal_std,
                grad_input,
                grad_weight,
                grad_bias,
                hidden_states.shape[-1],
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            return (
                grad_input,
                grad_weight.to(weight.dtype),
                grad_bias.to(weight.dtype),
                None,
            )

    class SoftmaxFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            output = torch.empty_like(hidden_states)
            softmax_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                output,
                hidden_states.shape[-1],
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(output)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor]:
            (output,) = context.saved_tensors
            return (softmax_gradient(grad_output, output, 1.0),)


def softmax_gradient(
    gradient: torch.Tensor, output: torch.Tensor, scale: float
) -> torch.Tensor:
    """Use saved probabilities for both ordinary and scaled masked softmax."""
    result = torch.empty_like(output)
    width = output.size(-1)
    softmax_backward_kernel[(output.numel() // width,)](
        gradient.contiguous(),
        output,
        result,
        scale,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return result


def layer_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    """Apply LayerNorm with FP32 statistics and autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_weight(weight, hidden_states)
    validate_weight(bias, hidden_states)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return LayerNormFunction.apply(hidden_states, weight, bias, epsilon)


def softmax(hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply softmax along the last dimension with autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    return SoftmaxFunction.apply(hidden_states)
