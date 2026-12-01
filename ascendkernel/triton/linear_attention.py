"""Chunk components and recurrent linear-attention baselines."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend, validate_vector_input
from ascendkernel.triton.specialized import chunk_gated_delta_rule

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def chunk_scaled_dot_kkt(key: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Compute causal K K^T blocks for [B,T,H,K] inputs."""
    require_backend()
    validate_vector_input(key)
    if key.ndim != 4:
        raise ValueError("key must be [B,T,H,K]")
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    scores = torch.einsum("bthd,bshd->bhts", key.float(), key.float()) * scale
    positions = torch.arange(key.shape[1], device=key.device)
    causal_mask = (positions[:, None] >= positions[None, :]).unsqueeze(0).unsqueeze(0)
    return scores.masked_fill(~causal_mask.expand_as(scores), 0.0)


def wy_fast(
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a compact WY representation with lower-triangular coefficients."""
    require_backend()
    validate_vector_input(key)
    validate_vector_input(value)
    if key.shape != value.shape or key.ndim != 4:
        raise ValueError("key and value must share [B,T,H,D] shapes")
    if beta.shape != key.shape[:3]:
        raise ValueError("beta must be [B,T,H]")
    weights = key.float() * beta.float().unsqueeze(-1)
    updated_values = value.float() * beta.float().unsqueeze(-1)
    coefficients = torch.einsum("bthd,bshd->bhts", weights, key.float())
    positions = torch.arange(key.shape[1], device=key.device)
    causal_mask = positions[:, None] >= positions[None, :]
    coefficients = coefficients.masked_fill(~causal_mask, 0.0)
    diagonal = torch.diagonal(coefficients, dim1=-2, dim2=-1)
    coefficients = coefficients + torch.diag_embed(torch.ones_like(diagonal))
    if decay is not None:
        coefficients = coefficients * decay.float().permute(0, 2, 1).unsqueeze(-1)
    return weights, updated_values, coefficients


def chunk_delta_h(
    key: torch.Tensor,
    weights: torch.Tensor,
    updated_values: torch.Tensor,
    decay: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate recurrent chunk states from WY terms."""
    require_backend()
    if key.shape != weights.shape or key.shape != updated_values.shape:
        raise ValueError("key, weights, and updated_values must share shapes")
    if decay.shape != key.shape[:3]:
        raise ValueError("decay must be [B,T,H]")
    if initial_state is None:
        state = torch.zeros(
            (key.shape[0], key.shape[2], key.shape[3], updated_values.shape[3]),
            dtype=torch.float32,
            device=key.device,
        )
    else:
        state = initial_state.float()
    states = []
    for sequence_index in range(key.shape[1]):
        decay_values = torch.exp(decay[:, sequence_index]).view(
            key.shape[0], key.shape[2], 1, 1
        )
        state = state * decay_values
        update = weights[:, sequence_index].unsqueeze(-1)
        update = update * updated_values[:, sequence_index].unsqueeze(-2)
        state = state + update
        states.append(state)
    return torch.stack(states, dim=1)


def chunk_o(
    query: torch.Tensor,
    key: torch.Tensor,
    updated_values: torch.Tensor,
    states: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Combine recurrent states and causal local value updates."""
    require_backend()
    if query.shape != key.shape or query.shape != updated_values.shape:
        raise ValueError("query, key, and updated_values must share shapes")
    if states.shape[:3] != query.shape[:3] or states.shape[3] != query.shape[3]:
        raise ValueError("states must match query batch, sequence, heads, and channels")
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    outputs = []
    for sequence_index in range(key.shape[1]):
        query_vector = query[:, sequence_index].float()
        output = (query_vector.unsqueeze(-2) @ states[:, sequence_index]).squeeze(-2)
        local_scores = query_vector @ key[:, : sequence_index + 1].float().transpose(
            -1, -2
        )
        local_output = (
            local_scores.unsqueeze(-2) @ updated_values[:, : sequence_index + 1].float()
        ).squeeze(-2)
        outputs.append(output + local_output * scale)
    return torch.stack(outputs, dim=1).to(query.dtype)


def varlen_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    cumulative_sequence_lengths: torch.Tensor,
    initial_states: torch.Tensor | None = None,
    scale: float | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate packed GDN/KDA sequences and return each final recurrent state."""
    require_backend()
    if query.ndim != 3 or key.shape != query.shape or value.ndim != 3:
        raise ValueError("query, key, and value must be packed TND tensors")
    if cumulative_sequence_lengths.ndim != 1:
        raise ValueError("cumulative_sequence_lengths must be one-dimensional")
    if cumulative_sequence_lengths.dtype != torch.int64:
        raise ValueError("cumulative_sequence_lengths must use int64")
    offsets = cumulative_sequence_lengths.cpu().tolist()
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != query.shape[0]:
        raise ValueError("cumulative lengths must start at zero and cover all tokens")
    batch_size = len(offsets) - 1
    if initial_states is not None and initial_states.shape != (
        batch_size,
        value.shape[1],
        key.shape[-1],
        value.shape[-1],
    ):
        raise ValueError("initial_states must be [B,HV,K,V]")
    outputs = []
    final_states = []
    for batch_index, (sequence_start, sequence_end) in enumerate(
        zip(offsets[:-1], offsets[1:], strict=True)
    ):
        if sequence_end < sequence_start:
            raise ValueError("cumulative lengths must be monotonically increasing")
        initial_state = (
            None if initial_states is None else initial_states[batch_index].unsqueeze(0)
        )
        if sequence_end == sequence_start:
            state = torch.zeros(
                (value.shape[1], key.shape[-1], value.shape[-1]),
                dtype=torch.float32,
                device=query.device,
            )
            final_states.append(state if initial_state is None else initial_state[0])
            continue
        output, state = chunk_gated_delta_rule(
            query[sequence_start:sequence_end].unsqueeze(0),
            key[sequence_start:sequence_end].unsqueeze(0),
            value[sequence_start:sequence_end].unsqueeze(0),
            decay[sequence_start:sequence_end].unsqueeze(0),
            beta[sequence_start:sequence_end].unsqueeze(0),
            scale,
            initial_state,
            chunk_size,
        )
        outputs.append(output[0])
        final_states.append(state[0])
    if outputs:
        packed_output = torch.cat(outputs)
    else:
        packed_output = query.new_zeros((0, value.shape[1], value.shape[-1]))
    return packed_output, torch.stack(final_states)


def gla_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate gated linear attention with unit update strength."""
    require_backend()
    beta = torch.ones_like(decay)
    return chunk_gated_delta_rule(query, key, value, decay, beta, scale, initial_state)


def retention_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate retention with per-head scalar decay."""
    require_backend()
    return gla_recurrence(query, key, value, decay, scale, initial_state)


def rwkv_time_mix(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    bonus: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a compact RWKV time-mix recurrence with a bonus term."""
    require_backend()
    validate_vector_input(query)
    validate_vector_input(key)
    validate_vector_input(value)
    if query.shape != key.shape or key.shape != value.shape:
        raise ValueError("query, key, and value must share [B,T,H,D] shapes")
    if decay.shape != query.shape[:3] or bonus.shape != query.shape[:3]:
        raise ValueError("decay and bonus must be [B,T,H]")
    if initial_state is None:
        state = torch.zeros(
            (query.shape[0], query.shape[2], query.shape[3], query.shape[3]),
            dtype=torch.float32,
            device=query.device,
        )
    else:
        state = initial_state.float()
    outputs = []
    for sequence_index in range(query.shape[1]):
        key_vector = key[:, sequence_index].float()
        value_vector = value[:, sequence_index].float()
        update = key_vector.unsqueeze(-1) * value_vector.unsqueeze(-2)
        state = state * torch.exp(decay[:, sequence_index]).unsqueeze(-1) + update
        query_vector = query[:, sequence_index].float()
        output = (query_vector.unsqueeze(-2) @ state).squeeze(-2)
        output = output + bonus[:, sequence_index].unsqueeze(-1) * update
        outputs.append(output)
    return torch.stack(outputs, dim=1).to(query.dtype), state
