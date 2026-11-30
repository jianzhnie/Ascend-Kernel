"""Causal depthwise convolution and decode state update for Ascend NPUs."""

from ascendkernel.triton.normalization import require_backend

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
    def causal_conv1d_kernel(
        input_pointer,
        weight_pointer,
        bias_pointer,
        residual_pointer,
        output_pointer,
        activation_input_pointer,
        sequence_length: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        ACTIVATE: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        batch_index = row_index // sequence_length
        sequence_index = row_index % sequence_length
        channel_indices = tl.arange(0, BLOCK_CHANNELS)
        channel_mask = channel_indices < channels
        output = tl.zeros((BLOCK_CHANNELS,), dtype=tl.float32)
        for tap in range(width):
            source_index = sequence_index + tap - width + 1
            valid = source_index >= 0
            input_values = tl.load(
                input_pointer
                + (batch_index * sequence_length + source_index) * channels
                + channel_indices,
                mask=channel_mask & valid,
                other=0.0,
            ).to(tl.float32)
            weights = tl.load(
                weight_pointer + tap * channels + channel_indices,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            output += input_values * weights
        if HAS_BIAS:
            output += tl.load(
                bias_pointer + channel_indices, mask=channel_mask, other=0.0
            )
        if ACTIVATE:
            tl.store(
                activation_input_pointer + row_index * channels + channel_indices,
                output,
                mask=channel_mask,
            )
            output = output * tl.sigmoid(output)
        if HAS_RESIDUAL:
            output += tl.load(
                residual_pointer + row_index * channels + channel_indices,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            output_pointer + row_index * channels + channel_indices,
            output,
            mask=channel_mask,
        )

    @triton.jit
    def causal_conv1d_backward_kernel(
        grad_output_pointer,
        input_pointer,
        weight_pointer,
        output_pointer,
        grad_input_pointer,
        grad_weight_pointer,
        grad_bias_pointer,
        grad_residual_pointer,
        sequence_length: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        ACTIVATE: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        batch_index = row_index // sequence_length
        sequence_index = row_index % sequence_length
        channel_indices = tl.arange(0, BLOCK_CHANNELS)
        channel_mask = channel_indices < channels
        grad_output = tl.load(
            grad_output_pointer + row_index * channels + channel_indices,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_RESIDUAL:
            tl.store(
                grad_residual_pointer + row_index * channels + channel_indices,
                grad_output,
                mask=channel_mask,
            )
        if ACTIVATE:
            output = tl.load(
                output_pointer + row_index * channels + channel_indices,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            sigmoid = tl.sigmoid(output)
            grad_output *= sigmoid + output * sigmoid * (1.0 - sigmoid)
        if HAS_BIAS:
            tl.atomic_add(
                grad_bias_pointer + channel_indices, grad_output, mask=channel_mask
            )
        for tap in range(width):
            source_index = sequence_index + tap - width + 1
            valid = source_index >= 0
            input_values = tl.load(
                input_pointer
                + (batch_index * sequence_length + source_index) * channels
                + channel_indices,
                mask=channel_mask & valid,
                other=0.0,
            ).to(tl.float32)
            weights = tl.load(
                weight_pointer + tap * channels + channel_indices,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            tl.atomic_add(
                grad_weight_pointer + tap * channels + channel_indices,
                grad_output * input_values,
                mask=channel_mask & valid,
            )
            grad_input = grad_output * weights
            tl.atomic_add(
                grad_input_pointer
                + (batch_index * sequence_length + source_index) * channels
                + channel_indices,
                grad_input,
                mask=channel_mask & valid,
            )

    @triton.jit
    def causal_conv1d_update_kernel(
        input_pointer,
        state_pointer,
        weight_pointer,
        bias_pointer,
        output_pointer,
        new_state_pointer,
        channels: tl.constexpr,
        width: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACTIVATE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        batch_index = row_index // channels
        channel_index = row_index % channels
        output = 0.0
        for tap in range(width):
            old_state_index = tap - width + 1
            if old_state_index < 0:
                value = tl.load(
                    state_pointer
                    + (batch_index * channels + channel_index) * (width - 1)
                    + old_state_index
                    + width
                    - 1
                )
            else:
                value = tl.load(input_pointer + batch_index * channels + channel_index)
            weight = tl.load(weight_pointer + channel_index * width + tap)
            output += value.to(tl.float32) * weight.to(tl.float32)
            if tap < width - 1:
                if tap + 1 < width - 1:
                    next_value = tl.load(
                        state_pointer
                        + (batch_index * channels + channel_index) * (width - 1)
                        + tap
                        + 1
                    )
                else:
                    next_value = tl.load(
                        input_pointer + batch_index * channels + channel_index
                    )
                tl.store(
                    new_state_pointer
                    + (batch_index * channels + channel_index) * (width - 1)
                    + tap,
                    next_value,
                )
        if HAS_BIAS:
            output += tl.load(bias_pointer + channel_index).to(tl.float32)
        if ACTIVATE:
            output = output * tl.sigmoid(output)
        tl.store(output_pointer + batch_index * channels + channel_index, output)

    class CausalConv1DFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: "torch.autograd.function.FunctionCtx",
            hidden_states: "torch.Tensor",
            weight: "torch.Tensor",
            bias: "torch.Tensor | None",
            residual: "torch.Tensor | None",
            activate: bool,
        ) -> "torch.Tensor":
            output = torch.empty_like(hidden_states)
            activation_input = torch.empty_like(hidden_states) if activate else output
            causal_conv1d_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
                hidden_states,
                weight,
                bias if bias is not None else weight,
                residual if residual is not None else weight,
                output,
                activation_input,
                hidden_states.shape[1],
                hidden_states.shape[2],
                weight.shape[0],
                HAS_BIAS=bias is not None,
                HAS_RESIDUAL=residual is not None,
                ACTIVATE=activate,
                BLOCK_CHANNELS=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            context.save_for_backward(
                hidden_states, weight, bias, residual, activation_input
            )
            context.activate = activate
            return output

        @staticmethod
        def backward(
            context: "torch.autograd.function.FunctionCtx", grad_output: "torch.Tensor"
        ) -> tuple[
            "torch.Tensor",
            "torch.Tensor",
            "torch.Tensor | None",
            "torch.Tensor | None",
            None,
        ]:
            hidden_states, weight, bias, residual, output = context.saved_tensors
            grad_input = torch.zeros_like(hidden_states)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            grad_bias = (
                torch.zeros_like(bias, dtype=torch.float32)
                if bias is not None
                else None
            )
            grad_residual = torch.empty_like(residual) if residual is not None else None
            causal_conv1d_backward_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                grad_output.contiguous(),
                hidden_states,
                weight,
                output,
                grad_input,
                grad_weight,
                grad_bias if grad_bias is not None else grad_weight,
                grad_residual if grad_residual is not None else grad_input,
                hidden_states.shape[1],
                hidden_states.shape[2],
                weight.shape[0],
                HAS_BIAS=bias is not None,
                HAS_RESIDUAL=residual is not None,
                ACTIVATE=context.activate,
                BLOCK_CHANNELS=triton.next_power_of_2(hidden_states.shape[-1]),
            )
            return (
                grad_input,
                grad_weight.to(weight.dtype),
                grad_bias.to(bias.dtype) if grad_bias is not None else None,
                grad_residual,
                None,
            )


def causal_conv1d(
    hidden_states: "torch.Tensor",
    weight: "torch.Tensor",
    bias: "torch.Tensor | None" = None,
    residual: "torch.Tensor | None" = None,
    activate: bool = True,
) -> "torch.Tensor":
    """Apply [B,T,D] depthwise causal convolution with [W,D] weights."""
    require_backend()
    if hidden_states.ndim != 3 or weight.ndim != 2:
        raise ValueError("hidden_states must be [B,T,D] and weight must be [W,D]")
    if min(hidden_states.shape) == 0 or min(weight.shape) == 0:
        raise ValueError("input dimensions must be non-empty")
    if hidden_states.shape[-1] != weight.shape[-1]:
        raise ValueError("weight channels must match the input channels")
    if hidden_states.device.type != "npu" or not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous and on an Ascend NPU")
    if weight.device != hidden_states.device or not weight.is_contiguous():
        raise ValueError("weight must be contiguous and on the input's NPU")
    if weight.dtype != hidden_states.dtype:
        raise ValueError("weight and input must have the same dtype")
    for tensor, name in ((bias, "bias"), (residual, "residual")):
        if tensor is not None:
            if tensor.device != hidden_states.device or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous and on the input's NPU")
            if tensor.dtype != hidden_states.dtype:
                raise ValueError(f"{name} and input must have the same dtype")
    if bias is not None and bias.shape != (hidden_states.shape[-1],):
        raise ValueError("bias must have one value per channel")
    if residual is not None and residual.shape != hidden_states.shape:
        raise ValueError("residual must match the input shape")
    return CausalConv1DFunction.apply(hidden_states, weight, bias, residual, activate)


def causal_conv1d_update(
    hidden_states: "torch.Tensor",
    conv_state: "torch.Tensor",
    weight: "torch.Tensor",
    bias: "torch.Tensor | None" = None,
    activate: bool = True,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Apply one [B,D,1] decode step and return a new [B,D,W-1] state."""
    require_backend()
    if hidden_states.ndim != 3 or hidden_states.shape[-1] != 1:
        raise ValueError("hidden_states must be [B,D,1]")
    batch_size, channels, _ = hidden_states.shape
    if conv_state.shape != (batch_size, channels, weight.shape[1] - 1):
        raise ValueError("conv_state must be [B,D,W-1]")
    if weight.shape != (channels, weight.shape[1]):
        raise ValueError("weight must be [D,W]")
    if weight.shape[1] < 2:
        raise ValueError("weight width must be at least two")
    if not hidden_states.is_contiguous() or not conv_state.is_contiguous():
        raise ValueError("input and conv_state must be contiguous")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    if hidden_states.device.type != "npu":
        raise ValueError("inputs must be on an Ascend NPU")
    output = torch.empty_like(hidden_states)
    new_state = torch.empty_like(conv_state)
    causal_conv1d_update_kernel[(batch_size * channels,)](
        hidden_states,
        conv_state,
        weight,
        bias if bias is not None else weight,
        output,
        new_state,
        channels,
        weight.shape[1],
        HAS_BIAS=bias is not None,
        ACTIVATE=activate,
    )
    return output, new_state
