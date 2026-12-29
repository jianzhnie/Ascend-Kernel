"""Ascend C inference helpers for sampling, convolution, and updates."""

from __future__ import annotations

from ascendkernel.ascendc.device_attention import flash_attention
from ascendkernel.ascendc.device_common import (
    core_program,
    gemm,
    index_rows,
    rows,
    torch,
    vector_ops,
)


def build_sparse_indices(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Build sparse indices from device-side TopK selection."""
    if topk <= 0 or topk > scores.size(-1):
        raise ValueError("topk must be in [1, scores.size(-1)]")
    return torch.topk(scores, topk, dim=-1, sorted=False).indices


def build_tree_attention_mask(parent_indices: torch.Tensor) -> torch.Tensor:
    """Build a tree ancestor mask on the NPU."""
    node_count = parent_indices.numel()
    mask = torch.zeros(
        (node_count, node_count), dtype=torch.bool, device=parent_indices.device
    )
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
    output = torch.zeros_like(hidden_states)
    for adapter_index in range(left.size(0)):
        selected_mask = adapter_indices == adapter_index
        if not selected_mask.any():
            continue
        selected = hidden_states[selected_mask]
        projected = gemm(selected, left[adapter_index].T.contiguous())
        update = gemm(projected, right[adapter_index].T.contiguous())
        output[selected_mask] = update * scaling
    return output


def temperature_scale(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits on the NPU."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def argmax_sample(logits: torch.Tensor) -> torch.Tensor:
    """Select the highest-logit token on the NPU."""
    return logits.argmax(dim=-1)


def multinomial_sample(
    probabilities: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Sample one token from normalized NPU probabilities."""
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def topk_sample(
    logits: torch.Tensor, topk: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample from a TopK distribution on the NPU."""
    values, indices = torch.topk(logits, topk, dim=-1)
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
    output = logits.clone()
    values = output.gather(-1, previous_tokens)
    values = torch.where(values < 0, values * penalty, values / penalty)
    return output.scatter(-1, previous_tokens, values)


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
    return torch.linalg.solve_triangular(coefficients, right_hand_side, upper=False)


def lora_gather(
    hidden_states: torch.Tensor, token_indices: torch.Tensor
) -> torch.Tensor:
    """Gather LoRA rows through the Ascend C row-move kernel."""
    return index_rows(hidden_states, token_indices)


def lora_scatter(
    lora_output: torch.Tensor, token_indices: torch.Tensor, total_tokens: int
) -> torch.Tensor:
    """Scatter LoRA rows into a zero-initialized NPU result."""
    output = torch.zeros(
        (total_tokens, lora_output.size(-1)),
        dtype=lora_output.dtype,
        device=lora_output.device,
    )
    return output.index_add(0, token_indices, lora_output)


def speculative_verify(
    draft_tokens: torch.Tensor, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify a draft prefix using NPU comparisons and reductions."""
    matches = draft_tokens == target_tokens
    mismatch = (~matches).to(torch.int8).argmax(-1)
    accepted = torch.where(matches.all(-1), draft_tokens.size(-1), mismatch)
    correction = target_tokens.gather(
        -1, mismatch.clamp(max=target_tokens.size(-1) - 1).unsqueeze(-1)
    ).squeeze(-1)
    return accepted, correction


def apply_grammar_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
    """Apply boolean or packed grammar masks on the NPU."""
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
    padded = torch.nn.functional.pad(hidden_states, (0, 0, width - 1, 0))
    products = torch.stack(
        [
            padded[:, tap : tap + sequence_length].float() * weight[tap]
            for tap in range(width)
        ],
        dim=-1,
    )
    output = rows(core_program, products, "sum").squeeze(-1)
    if bias is not None:
        output += bias
    if activate:
        output = vector_ops.activation(
            core_program, output.reshape(-1, channels), "silu"
        ).reshape(batch_size, sequence_length, channels)
    if residual is not None:
        output += residual
    return output.to(hidden_states.dtype)


def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one causal convolution decode step on the NPU."""
    sequence = torch.cat((conv_state, hidden_states), -1)
    output = rows(core_program, (sequence * weight.unsqueeze(0)).float(), "sum")
    if bias is not None:
        output += bias.unsqueeze(0).unsqueeze(-1)
    if activate:
        output = vector_ops.activation(
            core_program, output.reshape(-1, output.size(1)), "silu"
        ).reshape_as(output)
    return output.to(hidden_states.dtype), sequence[..., 1:]
