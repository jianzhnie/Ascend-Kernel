"""Ascend C inference helpers for sampling, convolution, and updates."""

from __future__ import annotations

from ascendkernel.ascendc.device_attention import flash_attention
from ascendkernel.ascendc.device_common import (
    core_program,
    gemm,
    index_rows,
    torch,
    vector_ops,
)


def build_sparse_indices(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Build sparse indices from device-side TopK selection."""
    if topk <= 0 or topk > scores.size(-1):
        raise ValueError("topk must be in [1, scores.size(-1)]")
    rows = scores.numel() // scores.size(-1)
    values = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, topk), dtype=torch.long, device=scores.device)
    core_program("topk_rows", rows, scores.size(-1), topk)(
        scores.float().contiguous().reshape(rows, scores.size(-1)), values, indices
    )
    return indices.reshape(*scores.shape[:-1], topk)


def build_tree_attention_mask(parent_indices: torch.Tensor) -> torch.Tensor:
    """Build a tree ancestor mask on the NPU."""
    node_count = parent_indices.numel()
    mask = torch.zeros(
        (node_count, node_count), dtype=torch.bool, device=parent_indices.device
    )
    if not torch.is_grad_enabled() or not parent_indices.requires_grad:
        core_program("build_tree_mask", node_count)(
            parent_indices.to(torch.int64).contiguous(), mask
        )
        return mask
    for node_index in range(node_count):
        current = node_index
        while current >= 0:
            mask[node_index, current] = True
            current = int(parent_indices[current])
    return mask


def tree_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    parent_indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Run tree-masked attention through Ascend C Cube and vector kernels."""
    return flash_attention(
        query,
        key,
        value,
        scale=scale,
        attention_mask=build_tree_attention_mask(parent_indices).unsqueeze(0),
    )


def apply_lora(
    hidden_states: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    adapter_indices: torch.Tensor,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Apply each adapter with two Ascend C Cube products."""
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.shape[1] != hidden_states.shape[-1]
        or left.shape[2] != right.shape[1]
        or right.shape[2] != hidden_states.shape[-1]
    ):
        raise ValueError("LoRA dimensions are incompatible")
    if not torch.is_grad_enabled() or not any(
        tensor.requires_grad for tensor in (hidden_states, left, right)
    ):
        if hidden_states.ndim != 2 or adapter_indices.numel() != hidden_states.size(0):
            raise ValueError(
                "hidden_states must be [tokens, hidden] with one adapter per row"
            )
        output = torch.empty_like(hidden_states, dtype=torch.float32)
        core_program(
            "apply_lora",
            hidden_states.size(0),
            hidden_states.size(1),
            left.size(1),
            left.size(2),
            scaling,
        )(
            hidden_states.float().contiguous(),
            left.float().contiguous(),
            right.float().contiguous(),
            adapter_indices.to(torch.int64).contiguous(),
            output,
        )
        return output.to(hidden_states.dtype)
    output = torch.zeros_like(hidden_states)
    for adapter_index in range(left.size(0)):
        selected_mask = adapter_indices == adapter_index
        if not selected_mask.any():
            continue
        selected = hidden_states[selected_mask]
        projected = gemm(selected, left[adapter_index].contiguous())
        update = gemm(projected, right[adapter_index].contiguous())
        output[selected_mask] = update * scaling
    return output


def temperature_scale(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits on the NPU."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if torch.is_grad_enabled() and logits.requires_grad:
        return logits / temperature
    output = torch.empty_like(logits, dtype=torch.float32)
    core_program("scale_rows", logits.numel(), 1, 1.0 / temperature)(
        logits.float().contiguous().reshape(-1), output.reshape(-1)
    )
    return output.reshape_as(logits).to(logits.dtype)


def argmax_sample(logits: torch.Tensor) -> torch.Tensor:
    """Select the highest-logit token on the NPU."""
    if torch.is_grad_enabled() and logits.requires_grad:
        return logits.argmax(dim=-1)
    values = logits.float().contiguous().reshape(-1, logits.size(-1))
    output = torch.empty(values.size(0), dtype=torch.long, device=logits.device)
    core_program("argmax_rows", values.size(0), values.size(1))(values, output)
    return output.reshape(logits.shape[:-1])


def multinomial_sample(
    probabilities: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Sample one token from normalized NPU probabilities."""
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def topk_sample(
    logits: torch.Tensor, topk: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample from a TopK distribution on the NPU."""
    rows = logits.numel() // logits.size(-1)
    values = torch.empty((rows, topk), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, topk), dtype=torch.long, device=logits.device)
    core_program("topk_rows", rows, logits.size(-1), topk)(
        logits.float().contiguous().reshape(rows, logits.size(-1)), values, indices
    )
    values = values.reshape(*logits.shape[:-1], topk)
    indices = indices.reshape(*logits.shape[:-1], topk)
    sampled = multinomial_sample(torch.softmax(values.float(), -1), generator)
    return indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), sampled


def topp_sample(
    logits: torch.Tensor, topp: float, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample from a nucleus distribution on the NPU."""
    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
    probabilities = torch.softmax(sorted_logits.float(), -1)
    cumulative = probabilities.cumsum(-1)
    keep = cumulative - probabilities < topp
    keep[..., 0] = True
    sampled = multinomial_sample(
        torch.softmax(sorted_logits.masked_fill(~keep, -torch.inf), -1), generator
    )
    return sorted_indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), sampled


def apply_repetition_penalty(
    logits: torch.Tensor, previous_tokens: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Apply repetition penalty with NPU gather and scatter operations."""
    if penalty <= 0:
        raise ValueError("penalty must be positive")
    if torch.is_grad_enabled() and logits.requires_grad:
        output = logits.clone()
        values = output.gather(-1, previous_tokens)
        values = torch.where(values < 0, values * penalty, values / penalty)
        return output.scatter(-1, previous_tokens, values)
    rows = logits.numel() // logits.size(-1)
    width = logits.size(-1)
    values = logits.float().contiguous().reshape(rows, width)
    tokens = previous_tokens.to(torch.int64).contiguous().reshape(rows, -1)
    output = torch.empty_like(values)
    core_program("repetition_penalty", rows, width, tokens.size(1), penalty)(
        values, tokens, output
    )
    return output.reshape_as(logits).to(logits.dtype)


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
    """Update parameter lists with one Ascend C AdamW launch per tensor."""
    if maximize:
        gradients = [-gradient for gradient in gradients]
    for parameter, gradient, first, second in zip(
        parameters, gradients, first_moments, second_moments, strict=True
    ):
        value, updated_first, updated_second = vector_ops.adamw(
            core_program,
            parameter,
            gradient,
            first,
            second,
            step=step,
            learning_rate=learning_rate,
            decay=weight_decay,
        )
        parameter.copy_(value)
        first.copy_(updated_first)
        second.copy_(updated_second)


def chunk_local_cumsum(
    hidden_states: torch.Tensor, chunk_size: int = 64
) -> torch.Tensor:
    """Compute chunk-local cumulative sums on the NPU."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must be [batch, sequence, width]")
        output = torch.empty_like(hidden_states, dtype=torch.float32)
        core_program(
            "chunk_local_cumsum",
            hidden_states.size(0),
            hidden_states.size(1),
            hidden_states.size(2),
            chunk_size,
        )(hidden_states.float().contiguous(), output)
        return output.to(hidden_states.dtype)
    padded_length = (hidden_states.size(1) + chunk_size - 1) // chunk_size * chunk_size
    padding = padded_length - hidden_states.size(1)
    padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, padding))
    chunks = padded.reshape(
        hidden_states.size(0), -1, chunk_size, hidden_states.size(-1)
    )
    return chunks.cumsum(2).reshape_as(padded)[:, : hidden_states.size(1)]


def solve_tril(
    coefficients: torch.Tensor, right_hand_side: torch.Tensor
) -> torch.Tensor:
    """Solve lower triangular systems with the NPU linear algebra backend."""
    if coefficients.size(-1) != coefficients.size(-2):
        raise ValueError("coefficients must be square matrices")
    if torch.is_grad_enabled() and (
        coefficients.requires_grad or right_hand_side.requires_grad
    ):
        return torch.linalg.solve_triangular(coefficients, right_hand_side, upper=False)
    if coefficients.ndim != 3 or right_hand_side.ndim != 3:
        raise ValueError("expected batched matrices")
    batch, dimension, _ = coefficients.shape
    rhs_width = right_hand_side.size(-1)
    output = torch.empty_like(right_hand_side, dtype=torch.float32)
    core_program("solve_lower_triangular", batch, dimension, rhs_width)(
        coefficients.float().contiguous(), right_hand_side.float().contiguous(), output
    )
    return output.to(right_hand_side.dtype)


def lora_gather(
    hidden_states: torch.Tensor, token_indices: torch.Tensor
) -> torch.Tensor:
    """Gather LoRA rows through the Ascend C row-move kernel."""
    return index_rows(hidden_states, token_indices)


def lora_scatter(
    lora_output: torch.Tensor, token_indices: torch.Tensor, total_tokens: int
) -> torch.Tensor:
    """Scatter LoRA rows into a zero-initialized NPU result."""
    if torch.is_grad_enabled() and lora_output.requires_grad:
        output = torch.zeros(
            (total_tokens, lora_output.size(-1)),
            dtype=lora_output.dtype,
            device=lora_output.device,
        )
        return output.index_add(0, token_indices, lora_output)
    updates = lora_output.float().contiguous().reshape(-1, lora_output.size(-1))
    indices = token_indices.to(torch.int64).contiguous().reshape(-1)
    output = torch.empty(
        (total_tokens, lora_output.size(-1)),
        dtype=torch.float32,
        device=lora_output.device,
    )
    core_program("lora_scatter", updates.size(0), total_tokens, updates.size(1))(
        updates, indices, output
    )
    return output.to(lora_output.dtype)


def speculative_verify(
    draft_tokens: torch.Tensor, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify a draft prefix using NPU comparisons and reductions."""
    if not torch.is_grad_enabled() or not draft_tokens.requires_grad:
        if draft_tokens.shape != target_tokens.shape or draft_tokens.ndim < 2:
            raise ValueError("draft_tokens and target_tokens must have matching rows")
        width = draft_tokens.size(-1)
        rows = draft_tokens.numel() // width
        accepted = torch.empty(rows, dtype=torch.long, device=draft_tokens.device)
        correction = torch.empty_like(accepted)
        core_program("speculative_verify", rows, width)(
            draft_tokens.to(torch.int64).contiguous().reshape(rows, width),
            target_tokens.to(torch.int64).contiguous().reshape(rows, width),
            accepted,
            correction,
        )
        return accepted.reshape(draft_tokens.shape[:-1]), correction.reshape(
            draft_tokens.shape[:-1]
        )
    matches = draft_tokens == target_tokens
    mismatch = (~matches).to(torch.int8).argmax(-1)
    accepted = torch.where(matches.all(-1), draft_tokens.size(-1), mismatch)
    correction = target_tokens.gather(
        -1, mismatch.clamp(max=target_tokens.size(-1) - 1).unsqueeze(-1)
    ).squeeze(-1)
    return accepted, correction


def apply_grammar_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
    """Apply boolean or packed grammar masks on the NPU."""
    if not torch.is_grad_enabled() or not logits.requires_grad:
        rows = logits.numel() // logits.size(-1)
        width = logits.size(-1)
        values = logits.float().contiguous().reshape(rows, width)
        if bitmask.dtype == torch.bool:
            mask = bitmask.contiguous().reshape(rows, width).to(torch.uint8)
            mask_width = width
            packed = 0
        else:
            mask = bitmask.to(torch.int32).contiguous().reshape(rows, -1)
            mask_width = mask.size(1)
            packed = 1
        output = torch.empty_like(values)
        core_program("grammar_mask", rows, width, mask_width, packed)(
            values, mask, output
        )
        return output.reshape_as(logits).to(logits.dtype)
    if bitmask.dtype == torch.bool:
        return logits.masked_fill(~bitmask, float("-inf"))
    bits = torch.arange(32, device=logits.device, dtype=torch.int32)
    allowed = ((bitmask.unsqueeze(-1) >> bits) & 1).bool().reshape(bitmask.size(0), -1)
    return logits.masked_fill(~allowed[..., : logits.size(-1)], float("-inf"))


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    topk: int | None = None,
    topp: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply temperature and optional TopK/TopP sampling on the NPU."""
    scaled = temperature_scale(logits, temperature)
    if topk is not None:
        return topk_sample(scaled, topk, generator)[0]
    if topp is not None:
        return topp_sample(scaled, topp, generator)[0]
    return multinomial_sample(torch.softmax(scaled.float(), -1), generator)


def causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activate: bool = True,
) -> torch.Tensor:
    """Evaluate depthwise causal convolution on the NPU."""
    batch_size, sequence_length, channels = hidden_states.shape
    width = weight.size(0)
    if width <= 0 or weight.size(1) != channels:
        raise ValueError("weight must have shape [width, channels]")
    output = torch.empty(
        (batch_size, sequence_length, channels),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    core_program(
        "causal_conv", batch_size, sequence_length, channels, width, int(activate)
    )(
        hidden_states.float().contiguous(),
        weight.float().contiguous(),
        None if bias is None else bias.float().contiguous(),
        None if residual is None else residual.float().contiguous(),
        output,
    )
    return output.to(hidden_states.dtype)


def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one causal convolution decode step on the NPU."""
    batch_size, channels, _ = hidden_states.shape
    width = weight.size(1)
    if width < 2 or weight.size(0) != channels or conv_state.size(-1) != width - 1:
        raise ValueError("weight and conv_state have incompatible causal widths")
    output = torch.empty_like(hidden_states, dtype=torch.float32)
    new_state = torch.empty_like(conv_state, dtype=torch.float32)
    core_program("causal_conv_update", batch_size, channels, width, int(activate))(
        hidden_states.float().contiguous(),
        conv_state.float().contiguous(),
        weight.float().contiguous(),
        None if bias is None else bias.float().contiguous(),
        output,
        new_state,
    )
    return output.to(hidden_states.dtype), new_state.to(conv_state.dtype)
