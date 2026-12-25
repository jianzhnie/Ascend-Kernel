"""Normalization kernels with autograd support for Ascend NPUs."""

from __future__ import annotations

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


SUPPORTED_DTYPES = (
    (torch.float16, torch.bfloat16, torch.float32) if torch is not None else ()
)


def require_backend() -> None:
    if IMPORT_ERROR is not None:
        raise RuntimeError(
            "Triton kernels require torch and an Ascend-compatible Triton installation"
        ) from IMPORT_ERROR


def validate_vector_input(hidden_states: torch.Tensor) -> None:
    if hidden_states.ndim < 1 or hidden_states.numel() == 0:
        raise ValueError("input must have at least one non-empty dimension")
    if hidden_states.dtype not in SUPPORTED_DTYPES:
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    if hidden_states.device.type != "npu":
        raise ValueError("input must be on an Ascend NPU")
    if not hidden_states.is_contiguous():
        raise ValueError("input must be contiguous")


def validate_weight(weight: torch.Tensor, hidden_states: torch.Tensor) -> None:
    if weight.ndim != 1 or weight.size(0) != hidden_states.size(-1):
        raise ValueError("weight must be 1D and match the input's last dimension")
    if weight.dtype != hidden_states.dtype:
        raise ValueError("weight and input must have the same dtype")
    if weight.device != hidden_states.device or not weight.is_contiguous():
        raise ValueError("weight must be contiguous and on the input's NPU")


if triton is not None:

    @triton.jit
    def rms_norm_kernel(
        input_pointer,
        weight_pointer,
        output_pointer,
        reciprocal_pointer,
        row_count: tl.constexpr,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        SAVE_RMS: tl.constexpr,
    ):
        row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < hidden_size
        row_mask = row_indices < row_count
        offsets = row_indices[:, None] * hidden_size + column_indices[None, :]
        hidden_states = tl.load(
            input_pointer + offsets,
            mask=row_mask[:, None] & column_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(weight_pointer + column_indices, mask=column_mask, other=0.0)
        mean_square = tl.sum(hidden_states * hidden_states, axis=1) / hidden_size
        reciprocal_rms = tl.rsqrt(mean_square + epsilon)
        normalized = hidden_states * reciprocal_rms[:, None]
        normalized *= weight.to(tl.float32)[None, :]
        tl.store(
            output_pointer + offsets,
            normalized,
            mask=row_mask[:, None] & column_mask[None, :],
        )
        if SAVE_RMS:
            tl.store(reciprocal_pointer + row_indices, reciprocal_rms, mask=row_mask)

    @triton.jit
    def aligned_rms_norm_kernel(
        states, weight, output, epsilon: tl.constexpr, BLOCK_SIZE: tl.constexpr
    ):
        columns = tl.arange(0, BLOCK_SIZE)
        offsets = tl.program_id(0) * BLOCK_SIZE + columns
        values = tl.load(states + offsets).to(tl.float32)
        factors = tl.load(weight + columns).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(values * values, axis=0) / BLOCK_SIZE + epsilon)
        tl.store(output + offsets, values * inverse * factors)

    @triton.jit
    def wide_rms_norm_kernel(
        states,
        weight,
        output,
        width: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        lanes = tl.arange(0, BLOCK_SIZE)
        sums = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for start in range(0, width, BLOCK_SIZE):
            columns = start + lanes
            values = tl.load(
                states + row * width + columns, mask=columns < width, other=0.0
            ).to(tl.float32)
            sums += values * values
        scale = tl.rsqrt(tl.sum(sums, axis=0) / width + epsilon)
        for start in range(0, width, BLOCK_SIZE):
            columns = start + lanes
            offsets = row * width + columns
            values = tl.load(states + offsets, mask=columns < width, other=0.0)
            factors = tl.load(weight + columns, mask=columns < width, other=0.0)
            normalized = values.to(tl.float32) * scale * factors.to(tl.float32)
            tl.store(output + offsets, normalized, mask=columns < width)

    @triton.jit
    def add_rms_norm_kernel(
        input_pointer,
        residual_pointer,
        weight_pointer,
        output_pointer,
        sum_pointer,
        reciprocal_pointer,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < hidden_size
        offsets = row_index * hidden_size + column_indices
        hidden_states = tl.load(
            input_pointer + offsets, mask=column_mask, other=0.0
        ).to(tl.float32)
        residual = tl.load(residual_pointer + offsets, mask=column_mask, other=0.0).to(
            tl.float32
        )
        summed = hidden_states + residual
        weight = tl.load(weight_pointer + column_indices, mask=column_mask, other=0.0)
        mean_square = tl.sum(summed * summed, axis=0) / hidden_size
        reciprocal_rms = tl.rsqrt(mean_square + epsilon)
        tl.store(sum_pointer + offsets, summed, mask=column_mask)
        tl.store(
            output_pointer + offsets,
            summed * reciprocal_rms * weight.to(tl.float32),
            mask=column_mask,
        )
        tl.store(reciprocal_pointer + row_index, reciprocal_rms)

    @triton.jit
    def rms_norm_backward_kernel(
        grad_output_pointer,
        grad_residual_pointer,
        input_pointer,
        weight_pointer,
        reciprocal_pointer,
        grad_input_pointer,
        grad_weight_pointer,
        hidden_size: tl.constexpr,
        HAS_RESIDUAL_GRADIENT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < hidden_size
        offsets = row_index * hidden_size + column_indices
        grad_output = tl.load(
            grad_output_pointer + offsets, mask=column_mask, other=0.0
        ).to(tl.float32)
        hidden_states = tl.load(
            input_pointer + offsets, mask=column_mask, other=0.0
        ).to(tl.float32)
        weight = tl.load(
            weight_pointer + column_indices, mask=column_mask, other=0.0
        ).to(tl.float32)
        reciprocal_rms = tl.load(reciprocal_pointer + row_index)
        weighted_gradient = grad_output * weight
        dot_product = tl.sum(weighted_gradient * hidden_states, axis=0)
        grad_input = reciprocal_rms * weighted_gradient
        grad_input -= (
            hidden_states
            * reciprocal_rms
            * reciprocal_rms
            * reciprocal_rms
            * dot_product
            / hidden_size
        )
        if HAS_RESIDUAL_GRADIENT:
            grad_input += tl.load(
                grad_residual_pointer + offsets, mask=column_mask, other=0.0
            ).to(tl.float32)
        tl.store(grad_input_pointer + offsets, grad_input, mask=column_mask)
        tl.atomic_add(
            grad_weight_pointer + column_indices,
            grad_output * hidden_states * reciprocal_rms,
            mask=column_mask,
        )

    @triton.jit
    def l2_norm_kernel(
        input_pointer,
        output_pointer,
        reciprocal_pointer,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < hidden_size
        offsets = row_index * hidden_size + column_indices
        hidden_states = tl.load(
            input_pointer + offsets, mask=column_mask, other=0.0
        ).to(tl.float32)
        reciprocal_norm = tl.rsqrt(
            tl.sum(hidden_states * hidden_states, axis=0) + epsilon
        )
        tl.store(
            output_pointer + offsets,
            hidden_states * reciprocal_norm,
            mask=column_mask,
        )
        tl.store(reciprocal_pointer + row_index, reciprocal_norm)

    @triton.jit
    def l2_norm_backward_kernel(
        grad_output_pointer,
        output_pointer,
        reciprocal_pointer,
        grad_input_pointer,
        hidden_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        column_indices = tl.arange(0, BLOCK_SIZE)
        column_mask = column_indices < hidden_size
        offsets = row_index * hidden_size + column_indices
        grad_output = tl.load(
            grad_output_pointer + offsets, mask=column_mask, other=0.0
        ).to(tl.float32)
        output = tl.load(output_pointer + offsets, mask=column_mask, other=0.0).to(
            tl.float32
        )
        reciprocal_norm = tl.load(reciprocal_pointer + row_index)
        dot_product = tl.sum(grad_output * output, axis=0)
        grad_input = reciprocal_norm * grad_output
        grad_input -= reciprocal_norm * output * dot_product
        tl.store(grad_input_pointer + offsets, grad_input, mask=column_mask)

    class RMSNormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            weight: torch.Tensor,
            epsilon: float,
        ) -> torch.Tensor:
            output = torch.empty_like(hidden_states)
            reciprocal_rms = torch.empty(
                hidden_states.shape[:-1],
                dtype=torch.float32,
                device=hidden_states.device,
            )
            row_count = hidden_states.numel() // hidden_states.shape[-1]
            block_width = triton.next_power_of_2(hidden_states.size(-1))
            # Bound the FP32 working set on Ascend for wide latent projections.
            block_rows = max(1, min(16, 8192 // block_width))
            rms_norm_kernel[(triton.cdiv(row_count, block_rows),)](
                hidden_states,
                weight,
                output,
                reciprocal_rms,
                row_count,
                hidden_states.shape[-1],
                epsilon,
                BLOCK_SIZE=block_width,
                BLOCK_ROWS=block_rows,
                SAVE_RMS=True,
            )
            context.save_for_backward(hidden_states, weight, reciprocal_rms)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            hidden_states, weight, reciprocal_rms = context.saved_tensors
            grad_input = torch.empty_like(hidden_states)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            rms_norm_backward_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                grad_output.contiguous(),
                grad_output,
                hidden_states,
                weight,
                reciprocal_rms,
                grad_input,
                grad_weight,
                hidden_states.shape[-1],
                HAS_RESIDUAL_GRADIENT=False,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            return grad_input, grad_weight.to(weight.dtype), None

    class AddRMSNormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            epsilon: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            output = torch.empty_like(hidden_states)
            summed = torch.empty_like(hidden_states)
            reciprocal_rms = torch.empty(
                hidden_states.shape[:-1],
                dtype=torch.float32,
                device=hidden_states.device,
            )
            add_rms_norm_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                residual,
                weight,
                output,
                summed,
                reciprocal_rms,
                hidden_states.shape[-1],
                epsilon,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(summed, weight, reciprocal_rms)
            return output, summed

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx,
            grad_output: torch.Tensor,
            grad_residual: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
            summed, weight, reciprocal_rms = context.saved_tensors
            grad_input = torch.empty_like(summed)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            rms_norm_backward_kernel[(summed.numel() // summed.shape[-1],)](
                grad_output.contiguous(),
                grad_residual.contiguous(),
                summed,
                weight,
                reciprocal_rms,
                grad_input,
                grad_weight,
                summed.shape[-1],
                HAS_RESIDUAL_GRADIENT=True,
                BLOCK_SIZE=triton.next_power_of_2(summed.shape[-1]),
            )
            grad_weight = grad_weight.to(weight.dtype)
            return grad_input, grad_input.clone(), grad_weight, None

    class L2NormFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            epsilon: float,
        ) -> torch.Tensor:
            output = torch.empty_like(hidden_states)
            reciprocal_norm = torch.empty(
                hidden_states.shape[:-1],
                dtype=torch.float32,
                device=hidden_states.device,
            )
            l2_norm_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                output,
                reciprocal_norm,
                hidden_states.shape[-1],
                epsilon,
                BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(output, reciprocal_norm)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, None]:
            output, reciprocal_norm = context.saved_tensors
            grad_input = torch.empty_like(output)
            l2_norm_backward_kernel[(output.numel() // output.shape[-1],)](
                grad_output.contiguous(),
                output,
                reciprocal_norm,
                grad_input,
                output.shape[-1],
                BLOCK_SIZE=triton.next_power_of_2(output.shape[-1]),
            )
            return grad_input, None


def rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Normalize the last dimension in FP32 with autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_weight(weight, hidden_states)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if torch.is_grad_enabled() and (
        hidden_states.requires_grad or weight.requires_grad
    ):
        return RMSNormFunction.apply(hidden_states, weight, epsilon)
    width = hidden_states.size(-1)
    rows = hidden_states.numel() // width
    output = torch.empty_like(hidden_states)
    if width == 4096:
        launch(
            aligned_rms_norm_kernel,
            (rows, 1, 1),
            (hidden_states, weight, output),
            (epsilon, width),
        )
        return output
    if width > 4096:
        launch(
            wide_rms_norm_kernel,
            (rows, 1, 1),
            (hidden_states, weight, output),
            (width, epsilon, 4096),
        )
        return output
    block_width = triton.next_power_of_2(width)
    block_rows = max(1, min(8, 8192 // block_width))
    launch(
        rms_norm_kernel,
        (triton.cdiv(rows, block_rows), 1, 1),
        (hidden_states, weight, output, output),
        (rows, width, epsilon, block_width, block_rows, False),
    )
    return output


def rms_norm_without_weight(
    hidden_states: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Normalize the last dimension without a learned scale."""
    require_backend()
    validate_vector_input(hidden_states)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    weight = torch.ones(
        hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device
    )
    return RMSNormFunction.apply(hidden_states, weight, epsilon)


def add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return RMSNorm(hidden_states + residual) and the new residual."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_vector_input(residual)
    validate_weight(weight, hidden_states)
    if residual.shape != hidden_states.shape:
        raise ValueError("residual and input must have identical shapes")
    if residual.dtype != hidden_states.dtype or residual.device != hidden_states.device:
        raise ValueError("residual and input must have the same dtype and NPU")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return AddRMSNormFunction.apply(hidden_states, residual, weight, epsilon)


def l2_norm(hidden_states: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Normalize each row by its L2 norm with autograd support."""
    require_backend()
    validate_vector_input(hidden_states)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return L2NormFunction.apply(hidden_states, epsilon)
