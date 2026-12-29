"""Ascend C normalization, mHC, and loss compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import (
    core_program,
    gemm,
    matmul_ops,
    normalization_ops,
    rms_norm,
    rows,
    torch,
    vector_ops,
)


def rms_norm_without_weight(
    hidden_states: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Run unweighted RMS normalization through the Ascend C row kernel."""
    weight = hidden_states.new_ones(hidden_states.size(-1))
    return rms_norm(hidden_states, weight, epsilon)


def l2_norm(hidden_states: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Normalize rows by their L2 norm using the Ascend C reduction kernel."""
    return rows(core_program, hidden_states, "l2_norm", epsilon=epsilon).to(
        hidden_states.dtype
    )


def engram_gate(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    weight_xk_fused: torch.Tensor,
    weight_value: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    clamp_value: float = 1e-6,
) -> torch.Tensor:
    """Apply Engram gating with Ascend C RMS and reduction kernels."""
    if hidden_states.ndim != 3 or kv.ndim != 3:
        raise ValueError("hidden_states must be [N,H,D] and kv must be [N,H+1,D]")
    streams, hidden_size = hidden_states.shape[1], hidden_states.size(-1)
    if kv.shape != (hidden_states.size(0), streams + 1, hidden_size):
        raise ValueError("kv must contain one key per stream and one shared value")
    if weight_xk_fused.shape != hidden_states.shape[1:]:
        raise ValueError("weight_xk_fused must be [H,D]")
    normalized_hidden = rms_norm_without_weight(
        hidden_states.reshape(-1, hidden_size), epsilon
    ).reshape_as(hidden_states)
    normalized_key = rms_norm_without_weight(
        kv[:, :streams].reshape(-1, hidden_size), epsilon
    ).reshape_as(kv[:, :streams])
    weighted_product = (
        normalized_hidden.float() * weight_xk_fused.float() * normalized_key.float()
    )
    normalized_dot = rows(core_program, weighted_product, "sum").squeeze(-1)
    normalized_dot = normalized_dot * hidden_size**-0.5
    signed_root = (
        normalized_dot.sign() * normalized_dot.abs().clamp_min(clamp_value).sqrt()
    )
    gate = vector_ops.activation(core_program, signed_root, "sigmoid").unsqueeze(-1)
    value = kv[:, streams]
    if weight_value is not None:
        value = rms_norm_without_weight(value, epsilon) * weight_value
    return (hidden_states.float() + gate * value.float().unsqueeze(1)).to(
        hidden_states.dtype
    )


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
    """Build mHC coefficients with Ascend C normalization and projection."""
    if hc_mult <= 0 or iterations <= 0:
        raise ValueError("hc_mult and iterations must be positive")
    flattened = hidden_states.flatten(-2).contiguous()
    normalized = rms_norm_without_weight(flattened, norm_epsilon).float()
    mixes = matmul_ops.gemm(core_program, normalized, phi.float().mT)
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
    """Fuse mHC streams with Ascend C Cube products and FP32 accumulation."""
    if hidden_states.ndim < 2 or residual.ndim != hidden_states.ndim + 1:
        raise ValueError("hidden_states must be [...,D] and residual [...,H,D]")
    stream_count = residual.size(-2)
    if residual.shape[:-2] != hidden_states.shape[:-1]:
        raise ValueError("residual and hidden_states leading dimensions must match")
    if residual.size(-1) != hidden_states.size(-1):
        raise ValueError("residual and hidden_states hidden sizes must match")
    if post.shape != (*hidden_states.shape[:-1], stream_count):
        raise ValueError("post must be [...,H]")
    if combine.shape != (*hidden_states.shape[:-1], stream_count, stream_count):
        raise ValueError("combine must be [...,H,H]")
    leading_shape = hidden_states.shape[:-1]
    mixed = matmul_ops.bmm(
        core_program,
        combine.float().transpose(-1, -2).reshape(-1, stream_count, stream_count),
        residual.float().reshape(-1, stream_count, hidden_states.size(-1)),
    ).reshape(*leading_shape, stream_count, hidden_states.size(-1))
    return (post.float().unsqueeze(-1) * hidden_states.float() + mixed).to(
        hidden_states.dtype
    )


def dropout_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    dropout_probability: float = 0.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply dropout and residual addition before the Ascend C RMS kernel."""
    if not 0.0 <= dropout_probability < 1.0:
        raise ValueError("dropout_probability must be in [0, 1)")
    dropped = torch.nn.functional.dropout(
        hidden_states, p=dropout_probability, training=True
    )
    total = dropped + residual
    if hidden_states.size(-1) <= 4096 and (
        not torch.is_grad_enabled()
        or not any(tensor.requires_grad for tensor in (hidden_states, residual, weight))
    ):
        rows = total.numel() // total.size(-1)
        width = total.size(-1)
        output = torch.empty((rows, width), dtype=torch.float32, device=total.device)
        summed = torch.empty_like(output)
        core_program("fused_add_rms_norm", rows, width, epsilon)(
            dropped.float().contiguous().reshape(rows, width),
            residual.float().contiguous().reshape(rows, width),
            weight.float().contiguous(),
            output,
            summed,
        )
        return output.reshape_as(total).to(hidden_states.dtype), summed.reshape_as(
            total
        )
    return rms_norm(total, weight, epsilon), total


def gated_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Apply Ascend C RMS normalization followed by a SiLU gate."""
    if hidden_states.size(-1) <= 4096 and (
        not torch.is_grad_enabled()
        or not any(tensor.requires_grad for tensor in (hidden_states, gate, weight))
    ):
        rows = hidden_states.numel() // hidden_states.size(-1)
        width = hidden_states.size(-1)
        output = torch.empty(
            (rows, width), dtype=torch.float32, device=hidden_states.device
        )
        core_program("gated_rms_norm", rows, width, epsilon)(
            hidden_states.float().contiguous().reshape(rows, width),
            gate.float().contiguous().reshape(rows, width),
            weight.float().contiguous(),
            output,
        )
        return output.reshape_as(hidden_states).to(hidden_states.dtype)
    normalized = rms_norm(hidden_states, weight, epsilon)
    return normalized * vector_ops.activation(core_program, gate, "silu")


def cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute cross entropy from the Ascend C row softmax and reductions."""
    if logits.ndim < 2:
        raise ValueError("logits must have at least two dimensions")
    flattened_logits = logits.reshape(-1, logits.size(-1))
    flattened_labels = labels.reshape(-1)
    if flattened_labels.shape != (flattened_logits.size(0),):
        raise ValueError("labels must match the flattened logits rows")
    valid = flattened_labels != ignore_index
    safe_labels = flattened_labels.masked_fill(~valid, 0)
    target_logprob = normalization_ops.token_logprob(
        core_program, flattened_logits, safe_labels
    )
    losses = torch.where(valid, -target_logprob, torch.zeros_like(target_logprob))
    if reduction == "none":
        return losses.view(labels.shape)
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.sum() / valid.sum().clamp_min(1)
    raise ValueError("reduction must be none, mean, or sum")


def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    vocabulary_tile_size: int = 4096,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Project with Ascend C Cube and reduce cross entropy on device rows."""
    del vocabulary_tile_size
    return cross_entropy(gemm(hidden_states, weight.T), labels, ignore_index, reduction)


def chunk_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    row_chunk_size: int = 1024,
    vocabulary_tile_size: int = 4096,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Chunk projection work while using Ascend C Cube for every chunk."""
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    losses = [
        fused_linear_cross_entropy(
            hidden_states[start : start + row_chunk_size],
            weight,
            labels[start : start + row_chunk_size],
            vocabulary_tile_size,
            ignore_index,
            "none",
        )
        for start in range(0, hidden_states.size(0), row_chunk_size)
    ]
    output = torch.cat(losses) if losses else hidden_states.new_empty((0,))
    if reduction == "none":
        return output
    if reduction == "sum":
        return output.sum()
    if reduction == "mean":
        return output.sum() / (labels != ignore_index).sum().clamp_min(1)
    raise ValueError("reduction must be none, mean, or sum")
