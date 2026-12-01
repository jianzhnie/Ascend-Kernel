"""Fused optimizer state updates for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend, validate_vector_input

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
    def adamw_update_kernel(
        parameter_pointer,
        gradient_pointer,
        first_moment_pointer,
        second_moment_pointer,
        element_count: tl.constexpr,
        learning_rate: tl.constexpr,
        beta1: tl.constexpr,
        beta2: tl.constexpr,
        epsilon: tl.constexpr,
        weight_decay: tl.constexpr,
        first_bias_correction: tl.constexpr,
        second_bias_correction: tl.constexpr,
        MAXIMIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < element_count
        parameter = tl.load(parameter_pointer + offsets, mask=mask, other=0.0)
        gradient = tl.load(gradient_pointer + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        first_moment = tl.load(first_moment_pointer + offsets, mask=mask, other=0.0)
        second_moment = tl.load(second_moment_pointer + offsets, mask=mask, other=0.0)
        if MAXIMIZE:
            gradient = -gradient
        first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
        second_moment = beta2 * second_moment + (1.0 - beta2) * gradient * gradient
        denominator = tl.sqrt(second_moment / second_bias_correction) + epsilon
        update = first_moment / first_bias_correction / denominator
        decayed = parameter.to(tl.float32) * (1.0 - learning_rate * weight_decay)
        parameter = decayed - learning_rate * update
        tl.store(parameter_pointer + offsets, parameter, mask=mask)
        tl.store(first_moment_pointer + offsets, first_moment, mask=mask)
        tl.store(second_moment_pointer + offsets, second_moment, mask=mask)


def adamw_update(
    parameters: list[torch.Tensor],
    gradients: list[torch.Tensor],
    first_moments: list[torch.Tensor],
    second_moments: list[torch.Tensor],
    step: int,
    learning_rate: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
    weight_decay: float = 0.01,
    maximize: bool = False,
) -> None:
    """Update parameters and FP32 moments in place with decoupled AdamW."""
    require_backend()
    tensor_groups = (parameters, gradients, first_moments, second_moments)
    if not parameters or any(len(group) != len(parameters) for group in tensor_groups):
        raise ValueError("optimizer tensor lists must be non-empty and equally sized")
    if step < 1:
        raise ValueError("step must be at least one")
    if learning_rate < 0 or weight_decay < 0 or epsilon <= 0:
        raise ValueError(
            "learning rate and decay must be non-negative; epsilon positive"
        )
    if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
        raise ValueError("beta values must be in [0,1)")
    first_bias_correction = 1.0 - beta1**step
    second_bias_correction = 1.0 - beta2**step
    for parameter, gradient, first_moment, second_moment in zip(
        *tensor_groups, strict=True
    ):
        validate_vector_input(parameter)
        validate_vector_input(gradient)
        if not parameter.is_contiguous() or not gradient.is_contiguous():
            raise ValueError("parameters and gradients must be contiguous")
        if parameter.shape != gradient.shape:
            raise ValueError("each gradient must match its parameter shape")
        if (
            first_moment.shape != parameter.shape
            or second_moment.shape != parameter.shape
        ):
            raise ValueError("moment shapes must match their parameter")
        if first_moment.dtype != torch.float32 or second_moment.dtype != torch.float32:
            raise ValueError("optimizer moments must use float32")
        if not first_moment.is_contiguous() or not second_moment.is_contiguous():
            raise ValueError("optimizer moments must be contiguous")
        tensors = (gradient, first_moment, second_moment)
        if any(tensor.device != parameter.device for tensor in tensors):
            raise ValueError("optimizer tensors must share the parameter NPU")
        adamw_update_kernel[(triton.cdiv(parameter.numel(), 1024),)](
            parameter,
            gradient,
            first_moment,
            second_moment,
            parameter.numel(),
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            first_bias_correction,
            second_bias_correction,
            MAXIMIZE=maximize,
            BLOCK_SIZE=1024,
        )
