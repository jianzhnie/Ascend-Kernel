"""RMS normalization and SwiGLU kernels for Ascend NPUs."""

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


SUPPORTED_DTYPES = ("float16", "bfloat16", "float32")


def require_backend() -> None:
    if IMPORT_ERROR is not None:
        raise RuntimeError(
            "Triton kernels require torch and an Ascend-compatible Triton installation"
        ) from IMPORT_ERROR


def validate_vector_input(hidden_states: "torch.Tensor") -> None:
    if hidden_states.ndim < 1 or hidden_states.numel() == 0:
        raise ValueError("input must have at least one non-empty dimension")
    if str(hidden_states.dtype).split(".")[-1] not in SUPPORTED_DTYPES:
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    if hidden_states.device.type != "npu":
        raise ValueError("input must be on an Ascend NPU")
    if not hidden_states.is_contiguous():
        raise ValueError("input must be contiguous")


if triton is not None:

    @triton.jit
    def rms_norm_kernel(
        input_pointer,
        weight_pointer,
        output_pointer,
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
        weight = tl.load(weight_pointer + column_indices, mask=column_mask, other=0.0)
        mean_square = tl.sum(hidden_states * hidden_states, axis=0) / hidden_size
        reciprocal_rms = tl.rsqrt(mean_square + epsilon)
        normalized = hidden_states * reciprocal_rms * weight.to(tl.float32)
        tl.store(output_pointer + offsets, normalized, mask=column_mask)

    @triton.jit
    def swiglu_kernel(
        input_pointer,
        output_pointer,
        output_width: tl.constexpr,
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
        activated_gates = gates * tl.sigmoid(gates)
        tl.store(
            output_pointer + row_index * output_width + column_indices,
            values * activated_gates,
            mask=column_mask,
        )


def rms_norm(
    hidden_states: "torch.Tensor",
    weight: "torch.Tensor",
    epsilon: float = 1e-6,
) -> "torch.Tensor":
    """Normalize the last dimension in FP32 and return a new input-dtype tensor."""
    require_backend()
    validate_vector_input(hidden_states)
    if weight.ndim != 1 or weight.shape[0] != hidden_states.shape[-1]:
        raise ValueError("weight must be 1D and match the input's last dimension")
    if weight.dtype != hidden_states.dtype:
        raise ValueError("weight and input must have the same dtype")
    if weight.device != hidden_states.device or not weight.is_contiguous():
        raise ValueError("weight must be contiguous and on the input's NPU")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    output = torch.empty_like(hidden_states)
    rms_norm_kernel[(hidden_states.numel() // hidden_states.shape[-1],)](
        hidden_states,
        weight,
        output,
        hidden_states.shape[-1],
        epsilon,
        BLOCK_SIZE=triton.next_power_of_2(hidden_states.shape[-1]),
    )
    return output


def swiglu(hidden_states: "torch.Tensor") -> "torch.Tensor":
    """Return values * sigmoid(gates) * gates along the last dimension.

    The input is [..., 2 * output_width], with values before gates.
    """
    require_backend()
    validate_vector_input(hidden_states)
    if hidden_states.shape[-1] % 2 != 0:
        raise ValueError("the input's last dimension must be even")
    output_width = hidden_states.shape[-1] // 2
    output = torch.empty(
        (*hidden_states.shape[:-1], output_width),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    swiglu_kernel[(output.numel() // output_width,)](
        hidden_states,
        output,
        output_width,
        BLOCK_SIZE=triton.next_power_of_2(output_width),
    )
    return output
