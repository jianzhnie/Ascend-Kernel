"""Sinkhorn normalization and HyperConnection mixing kernels."""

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
    def sinkhorn_kernel(
        logits_pointer,
        output_pointer,
        row_count: tl.constexpr,
        column_count: tl.constexpr,
        iterations: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
    ):
        matrix_index = tl.program_id(0)
        rows = tl.arange(0, BLOCK_ROWS)
        columns = tl.arange(0, BLOCK_COLUMNS)
        offsets = matrix_index * row_count * column_count
        offsets += rows[:, None] * column_count + columns[None, :]
        mask = (rows[:, None] < row_count) & (columns[None, :] < column_count)
        logits = tl.load(logits_pointer + offsets, mask=mask, other=float("-inf"))
        logits = logits.to(tl.float32)
        maximum = tl.max(logits, axis=1)
        normalized = tl.exp(logits - maximum[:, None]) + epsilon
        normalized = tl.where(mask, normalized, 0.0)
        row_sums = tl.sum(normalized, axis=1)
        normalized /= tl.maximum(row_sums, epsilon)[:, None]
        for _ in tl.static_range(iterations - 1):
            row_sums = tl.sum(normalized, axis=1)
            normalized /= tl.maximum(row_sums, epsilon)[:, None]
            column_sums = tl.sum(normalized, axis=0)
            normalized /= tl.maximum(column_sums, epsilon)[None, :]
        row_sums = tl.sum(normalized, axis=1)
        normalized /= tl.maximum(row_sums, epsilon)[:, None]
        tl.store(output_pointer + offsets, normalized, mask=mask)

    @triton.jit
    def mhc_post_kernel(
        hidden_states_pointer,
        residual_pointer,
        post_pointer,
        combine_pointer,
        output_pointer,
        outer_count: tl.constexpr,
        stream_count: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_HIDDEN: tl.constexpr,
        BLOCK_STREAMS: tl.constexpr,
        BLOCK_OUTER: tl.constexpr,
    ):
        output_streams = tl.arange(0, BLOCK_STREAMS)
        hidden_indices = tl.arange(0, BLOCK_HIDDEN)
        for outer_offset in tl.static_range(BLOCK_OUTER):
            outer_index = tl.program_id(0) * BLOCK_OUTER + outer_offset
            outer_valid = outer_index < outer_count
            mask = (
                outer_valid
                & (output_streams[:, None] < stream_count)
                & (hidden_indices[None, :] < hidden_size)
            )
            hidden = tl.load(
                hidden_states_pointer + outer_index * hidden_size + hidden_indices,
                mask=outer_valid & (hidden_indices < hidden_size),
                other=0.0,
            ).to(tl.float32)
            post = tl.load(
                post_pointer + outer_index * stream_count + output_streams,
                mask=outer_valid & (output_streams < stream_count),
                other=0.0,
            ).to(tl.float32)
            output = post[:, None] * hidden[None, :]
            for input_stream in tl.static_range(stream_count):
                coefficient = tl.load(
                    combine_pointer
                    + outer_index * stream_count * stream_count
                    + input_stream * stream_count
                    + output_streams,
                    mask=outer_valid & (output_streams < stream_count),
                    other=0.0,
                ).to(tl.float32)
                residual = tl.load(
                    residual_pointer
                    + (outer_index * stream_count + input_stream) * hidden_size
                    + hidden_indices,
                    mask=outer_valid & (hidden_indices < hidden_size),
                    other=0.0,
                ).to(tl.float32)
                output += coefficient[:, None] * residual[None, :]
            output_offsets = outer_index * stream_count * hidden_size
            output_offsets += (
                output_streams[:, None] * hidden_size + hidden_indices[None, :]
            )
            tl.store(output_pointer + output_offsets, output, mask=mask)


def sinkhorn_reference(
    logits: torch.Tensor, iterations: int, epsilon: float
) -> torch.Tensor:
    normalized = torch.softmax(logits.float(), dim=-1) + epsilon
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)
    for _ in range(iterations - 1):
        normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(
            min=epsilon
        )
        normalized = normalized / normalized.sum(dim=-2, keepdim=True).clamp(
            min=epsilon
        )
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)
    return normalized.to(logits.dtype)


if triton is not None:

    class SinkhornFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            logits: torch.Tensor,
            iterations: int,
            epsilon: float,
        ) -> torch.Tensor:
            output = torch.empty_like(logits)
            sinkhorn_kernel[(logits.numel() // logits.shape[-1] // logits.shape[-2],)](
                logits,
                output,
                logits.shape[-2],
                logits.shape[-1],
                iterations,
                epsilon,
                BLOCK_ROWS=triton.next_power_of_2(logits.shape[-2]),
                BLOCK_COLUMNS=triton.next_power_of_2(logits.shape[-1]),
            )
            context.save_for_backward(logits)
            context.iterations = iterations
            context.epsilon = epsilon
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, None, None]:
            (logits,) = context.saved_tensors
            with torch.enable_grad():
                reference_logits = logits.detach().requires_grad_(True)
                normalized = sinkhorn_reference(
                    reference_logits, context.iterations, context.epsilon
                )
                gradient = torch.autograd.grad(
                    normalized, reference_logits, grad_output.float()
                )[0]
            return gradient.to(logits.dtype), None, None

    class MhcPostFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            residual: torch.Tensor,
            post: torch.Tensor,
            combine: torch.Tensor,
        ) -> torch.Tensor:
            output = torch.empty(
                (*post.shape, hidden_states.shape[-1]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            stream_count = post.shape[-1]
            hidden_size = hidden_states.shape[-1]
            outer_count = post.numel() // stream_count
            mhc_post_kernel[(triton.cdiv(outer_count, 4),)](
                hidden_states,
                residual,
                post,
                combine,
                output,
                outer_count,
                stream_count,
                hidden_size,
                BLOCK_HIDDEN=triton.next_power_of_2(hidden_size),
                BLOCK_STREAMS=triton.next_power_of_2(stream_count),
                BLOCK_OUTER=4,
            )
            context.save_for_backward(hidden_states, residual, post, combine)
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            hidden_states, residual, post, combine = context.saved_tensors
            grad_output = grad_output.float()
            grad_hidden = (
                (grad_output * post.float().unsqueeze(-1))
                .sum(-2)
                .to(hidden_states.dtype)
            )
            grad_residual = (
                (grad_output.unsqueeze(-3) * combine.float().unsqueeze(-1))
                .sum(-2)
                .to(residual.dtype)
            )
            grad_post = (
                (grad_output * hidden_states.float().unsqueeze(-2))
                .sum(-1)
                .to(post.dtype)
            )
            grad_combine = (
                (grad_output.unsqueeze(-3) * residual.float().unsqueeze(-2))
                .sum(-1)
                .to(combine.dtype)
            )
            return grad_hidden, grad_residual, grad_post, grad_combine


def sinkhorn(
    logits: torch.Tensor, iterations: int = 20, epsilon: float = 1e-6
) -> torch.Tensor:
    """Normalize a matrix with a fused Triton path for tiles up to 64 by 64."""
    require_backend()
    validate_vector_input(logits)
    if logits.ndim < 2 or min(logits.shape[-2:]) == 0:
        raise ValueError("logits must have non-empty matrix dimensions")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if logits.shape[-2] > 64 or logits.shape[-1] > 64:
        return sinkhorn_reference(logits, iterations, epsilon)
    return SinkhornFunction.apply(logits, iterations, epsilon)


def mhc_pre_sinkhorn_premix(
    hidden_states: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    hc_mult: int = 4,
    iterations: int = 20,
    hc_epsilon: float = 1e-6,
    norm_epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mHC coefficients and collapse the current stream with premix."""
    require_backend()
    if hc_mult <= 0:
        raise ValueError("hc_mult must be positive")
    flattened = hidden_states.flatten(-2).float()
    inv_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + norm_epsilon)
    mixes = torch.nn.functional.linear(flattened, phi.float()) * inv_rms
    pre_weight, post_weight, combine_weight = mixes.split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_bias, post_bias, combine_bias = bias.float().split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_scale, post_scale, combine_scale = alpha.float().unbind(0)
    pre = torch.sigmoid(pre_weight * pre_scale + pre_bias) + hc_epsilon
    post = 2 * torch.sigmoid(post_weight * post_scale + post_bias)
    combine_logits = combine_weight.view(*combine_weight.shape[:-1], hc_mult, hc_mult)
    combine_logits = combine_logits * combine_scale + combine_bias.view(
        hc_mult, hc_mult
    )
    combine = torch.softmax(combine_logits, dim=-1) + hc_epsilon
    combine = combine / (combine.sum(dim=-2, keepdim=True) + hc_epsilon)
    for _ in range(iterations - 1):
        combine = combine / (combine.sum(dim=-1, keepdim=True) + hc_epsilon)
        combine = combine / (combine.sum(dim=-2, keepdim=True) + hc_epsilon)
    collapsed = (premix.float().unsqueeze(-1) * hidden_states.float()).sum(-2)
    return (
        collapsed.to(hidden_states.dtype),
        post.to(hidden_states.dtype),
        combine.to(hidden_states.dtype),
        pre.to(hidden_states.dtype),
    )


def mhc_post(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    combine: torch.Tensor,
) -> torch.Tensor:
    """Fuse mHC output and residual mixtures with FP32 accumulation."""
    require_backend()
    if hidden_states.ndim < 2 or residual.ndim != hidden_states.ndim + 1:
        raise ValueError("hidden_states must be [...,D] and residual [...,H,D]")
    if residual.shape[:-2] != hidden_states.shape[:-1]:
        raise ValueError("residual and hidden_states leading dimensions must match")
    if residual.shape[-1] != hidden_states.shape[-1]:
        raise ValueError("residual and hidden_states hidden sizes must match")
    stream_count = residual.shape[-2]
    if post.shape != (*hidden_states.shape[:-1], stream_count):
        raise ValueError("post must be [...,H]")
    if combine.shape != (*hidden_states.shape[:-1], stream_count, stream_count):
        raise ValueError("combine must be [...,H,H]")
    tensors = (hidden_states, residual, post, combine)
    for tensor in tensors:
        validate_vector_input(tensor)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("mhc_post inputs must be contiguous")
    if any(tensor.device != hidden_states.device for tensor in tensors):
        raise ValueError("mhc_post inputs must share the NPU")
    return MhcPostFunction.apply(hidden_states, residual, post, combine)
