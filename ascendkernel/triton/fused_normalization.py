"""Dropout-residual and gated normalization for Ascend NPUs."""

from ascendkernel.triton.normalization import (
    require_backend,
    validate_vector_input,
    validate_weight,
)

try:
    import torch
    import triton
    import triton.language as tl

    from ascendkernel.triton.normalization import rms_norm_backward_kernel
except ImportError as import_error:
    torch = None
    triton = None
    tl = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def dropout_add_rms_norm_kernel(
        input_pointer,
        residual_pointer,
        weight_pointer,
        mask_pointer,
        output_pointer,
        sum_pointer,
        reciprocal_pointer,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        dropout_scale: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < hidden_size
        offsets = row_index * hidden_size + columns
        hidden_states = tl.load(input_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        residual = tl.load(residual_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        dropout_mask = tl.load(mask_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        summed = hidden_states * dropout_mask * dropout_scale + residual
        weight = tl.load(weight_pointer + columns, mask=mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(summed * summed, axis=0) / hidden_size
        reciprocal_rms = tl.rsqrt(mean_square + epsilon)
        tl.store(sum_pointer + offsets, summed, mask=mask)
        tl.store(
            output_pointer + offsets,
            summed * reciprocal_rms * weight,
            mask=mask,
        )
        tl.store(reciprocal_pointer + row_index, reciprocal_rms)

    @triton.jit
    def gated_rms_norm_kernel(
        input_pointer,
        gate_pointer,
        weight_pointer,
        output_pointer,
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
        gate = tl.load(gate_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_pointer + columns, mask=mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(hidden_states * hidden_states, axis=0) / hidden_size
        reciprocal_rms = tl.rsqrt(mean_square + epsilon)
        normalized = hidden_states * reciprocal_rms * weight
        tl.store(
            output_pointer + offsets,
            normalized * gate * tl.sigmoid(gate),
            mask=mask,
        )
        tl.store(reciprocal_pointer + row_index, reciprocal_rms)

    class DropoutAddRMSNormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: "torch.autograd.function.FunctionCtx",
            hidden_states: "torch.Tensor",
            residual: "torch.Tensor",
            weight: "torch.Tensor",
            epsilon: float,
            dropout_probability: float,
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            output = torch.empty_like(hidden_states)
            summed = torch.empty_like(hidden_states)
            reciprocal_rms = torch.empty(
                hidden_states.shape[:-1],
                dtype=torch.float32,
                device=hidden_states.device,
            )
            if dropout_probability > 0:
                random_values = torch.rand(
                    hidden_states.shape,
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                dropout_mask = (random_values >= dropout_probability).to(torch.float32)
                dropout_scale = 1.0 / (1.0 - dropout_probability)
            else:
                dropout_mask = torch.ones(
                    hidden_states.shape,
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
                dropout_scale = 1.0
            dropout_add_rms_norm_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                hidden_states,
                residual,
                weight,
                dropout_mask,
                output,
                summed,
                reciprocal_rms,
                hidden_states.shape[-1],
                epsilon,
                dropout_scale,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(summed, weight, reciprocal_rms, dropout_mask)
            context.dropout_scale = dropout_scale
            return output, summed

        @staticmethod
        def backward(
            context: "torch.autograd.function.FunctionCtx",
            grad_output: "torch.Tensor",
            grad_residual: "torch.Tensor",
        ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", None, None]:
            summed, weight, reciprocal_rms, dropout_mask = context.saved_tensors
            grad_total = torch.empty_like(summed)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            rms_norm_backward_kernel[(summed.numel() // summed.shape[-1],)](
                grad_output.contiguous(),
                grad_residual.contiguous(),
                summed,
                weight,
                reciprocal_rms,
                grad_total,
                grad_weight,
                summed.shape[-1],
                HAS_RESIDUAL_GRADIENT=True,
                BLOCK_SIZE=triton.next_power_of_2(summed.shape[-1]),
            )
            grad_hidden = grad_total * dropout_mask * context.dropout_scale
            return grad_hidden, grad_total, grad_weight.to(weight.dtype), None, None

    class GatedRMSNormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: "torch.autograd.function.FunctionCtx",
            hidden_states: "torch.Tensor",
            gate: "torch.Tensor",
            weight: "torch.Tensor",
            epsilon: float,
        ) -> "torch.Tensor":
            output = torch.empty_like(hidden_states)
            reciprocal_rms = torch.empty(
                hidden_states.shape[:-1],
                dtype=torch.float32,
                device=hidden_states.device,
            )
            gated_rms_norm_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                gate,
                weight,
                output,
                reciprocal_rms,
                hidden_states.shape[-1],
                epsilon,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(hidden_states, gate, weight, reciprocal_rms)
            return output

        @staticmethod
        def backward(
            context: "torch.autograd.function.FunctionCtx", grad_output: "torch.Tensor"
        ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", None]:
            hidden_states, gate, weight, reciprocal_rms = context.saved_tensors
            gate_float = gate.float()
            sigmoid = torch.sigmoid(gate_float)
            normalized = (
                hidden_states.float() * reciprocal_rms.unsqueeze(-1) * weight.float()
            )
            grad_gate = (
                grad_output.float()
                * normalized
                * (sigmoid + gate_float * sigmoid * (1.0 - sigmoid))
            )
            grad_hidden = torch.empty_like(hidden_states)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            adjusted_gradient = grad_output * (gate * sigmoid).to(gate.dtype)
            rms_norm_backward_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                adjusted_gradient.contiguous(),
                adjusted_gradient,
                hidden_states,
                weight,
                reciprocal_rms,
                grad_hidden,
                grad_weight,
                hidden_states.shape[-1],
                HAS_RESIDUAL_GRADIENT=False,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            return (
                grad_hidden,
                grad_gate.to(gate.dtype),
                grad_weight.to(weight.dtype),
                None,
            )


def validate_residual(hidden_states: "torch.Tensor", residual: "torch.Tensor") -> None:
    validate_vector_input(residual)
    if residual.shape != hidden_states.shape:
        raise ValueError("residual and input must have identical shapes")
    if residual.dtype != hidden_states.dtype or residual.device != hidden_states.device:
        raise ValueError("residual and input must have the same dtype and NPU")


def dropout_add_rms_norm(
    hidden_states: "torch.Tensor",
    residual: "torch.Tensor",
    weight: "torch.Tensor",
    dropout_probability: float = 0.0,
    epsilon: float = 1e-6,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Apply dropout before residual addition and RMSNorm with autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_residual(hidden_states, residual)
    validate_weight(weight, hidden_states)
    if not 0.0 <= dropout_probability < 1.0:
        raise ValueError("dropout_probability must be in [0, 1)")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return DropoutAddRMSNormFunction.apply(
        hidden_states, residual, weight, epsilon, dropout_probability
    )


def gated_rms_norm(
    hidden_states: "torch.Tensor",
    gate: "torch.Tensor",
    weight: "torch.Tensor",
    epsilon: float = 1e-6,
) -> "torch.Tensor":
    """Return RMSNorm(hidden_states) * silu(gate) with autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_residual(hidden_states, gate)
    validate_weight(weight, hidden_states)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return GatedRMSNormFunction.apply(hidden_states, gate, weight, epsilon)
