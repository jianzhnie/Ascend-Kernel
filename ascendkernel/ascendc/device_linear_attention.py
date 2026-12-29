"""Ascend C linear-attention recurrence compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import (
    core_program,
    matmul_ops,
    torch,
    vector_ops,
)


def chunk_scaled_dot_kkt(key: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Build causal K K-transpose blocks with Ascend C Cube products."""
    batch_size, sequence_length, head_count, head_dimension = key.shape
    score_scale = head_dimension**-0.5 if scale is None else scale
    values = key.transpose(1, 2).reshape(
        batch_size * head_count, sequence_length, head_dimension
    )
    scores = matmul_ops.bmm(core_program, values, values.mT).reshape(
        batch_size, head_count, sequence_length, sequence_length
    )
    positions = torch.arange(sequence_length, device=key.device)
    mask = positions[:, None] >= positions[None, :]
    return (scores * score_scale).masked_fill(~mask, 0.0)


def wy_fast(
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build WY terms with Ascend C Cube products for coefficient blocks."""
    weights = key.float() * beta.float().unsqueeze(-1)
    updated_values = value.float() * beta.float().unsqueeze(-1)
    batch_size, sequence_length, head_count, head_dimension = key.shape
    weight_rows = weights.transpose(1, 2).reshape(
        batch_size * head_count, sequence_length, head_dimension
    )
    key_rows = (
        key.float()
        .transpose(1, 2)
        .reshape(batch_size * head_count, sequence_length, head_dimension)
    )
    coefficients = matmul_ops.bmm(core_program, weight_rows, key_rows.mT).reshape(
        batch_size, head_count, sequence_length, sequence_length
    )
    positions = torch.arange(sequence_length, device=key.device)
    coefficients = coefficients.masked_fill(
        ~(positions[:, None] >= positions[None, :]), 0.0
    )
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
    """Evaluate recurrent chunk states after device-side coefficient preparation."""
    if not torch.is_grad_enabled() or not any(
        tensor.requires_grad for tensor in (key, weights, updated_values, decay)
    ):
        batch_size, sequence_length, head_count, key_dimension = key.shape
        value_dimension = updated_values.size(-1)
        decay_width = 1 if decay.ndim == 3 else decay.size(-1)
        initial = (
            torch.zeros(
                (batch_size, head_count, key_dimension, value_dimension),
                dtype=torch.float32,
                device=key.device,
            )
            if initial_state is None
            else initial_state.float().contiguous()
        )
        states = torch.empty(
            (batch_size, sequence_length, head_count, key_dimension, value_dimension),
            dtype=torch.float32,
            device=key.device,
        )
        final_state = torch.empty_like(initial)
        core_program(
            "chunk_delta_state",
            batch_size,
            sequence_length,
            head_count,
            key_dimension,
            value_dimension,
            decay_width,
        )(
            key.float().contiguous(),
            weights.float().contiguous(),
            updated_values.float().contiguous(),
            decay.float().contiguous(),
            initial,
            states,
            final_state,
        )
        return states
    if initial_state is None:
        state = torch.zeros(
            (key.size(0), key.size(2), key.size(3), updated_values.size(3)),
            dtype=torch.float32,
            device=key.device,
        )
    else:
        state = initial_state.float()
    states = []
    for sequence_index in range(key.size(1)):
        decay_factor = torch.exp(decay[:, sequence_index]).view(
            key.size(0), key.size(2), 1, 1
        )
        outer_product = weights[:, sequence_index].unsqueeze(-1) * updated_values[
            :, sequence_index
        ].unsqueeze(-2)
        state = vector_ops.combine(
            core_program,
            state,
            decay_factor,
            outer_product,
            torch.ones_like(outer_product),
        )
        states.append(state)
    return torch.stack(states, dim=1)


def chunk_o(
    query: torch.Tensor,
    key: torch.Tensor,
    updated_values: torch.Tensor,
    states: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Combine recurrent state and local outputs with Ascend C Cube products."""
    score_scale = key.size(-1) ** -0.5 if scale is None else scale
    batch_size, sequence_length, head_count, head_dimension = query.shape
    outputs = []
    for sequence_index in range(sequence_length):
        query_vector = query[:, sequence_index].float()
        state_rows = states[:, sequence_index].float()
        recurrent = matmul_ops.bmm(
            core_program,
            query_vector.reshape(batch_size * head_count, 1, head_dimension),
            state_rows.reshape(batch_size * head_count, head_dimension, -1),
        ).reshape(batch_size, head_count, -1)
        key_rows = key[:, : sequence_index + 1].float().transpose(1, 2)
        scores = matmul_ops.bmm(
            core_program,
            query_vector.reshape(batch_size * head_count, 1, head_dimension),
            key_rows.reshape(
                batch_size * head_count, sequence_index + 1, head_dimension
            ).mT,
        )
        values = updated_values[:, : sequence_index + 1].float().transpose(1, 2)
        local = matmul_ops.bmm(
            core_program,
            scores,
            values.reshape(batch_size * head_count, sequence_index + 1, -1),
        ).reshape(batch_size, head_count, -1)
        outputs.append(recurrent + local * score_scale)
    return torch.stack(outputs, dim=1).to(query.dtype)


def rwkv_time_mix(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    bonus: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate RWKV recurrence with Cube-backed query/state products."""
    if not torch.is_grad_enabled() or not any(
        tensor.requires_grad for tensor in (query, key, value, decay, bonus)
    ):
        batch_size, sequence_length, head_count, dimension = query.shape
        initial = (
            torch.zeros(
                (batch_size, head_count, dimension, dimension),
                dtype=torch.float32,
                device=query.device,
            )
            if initial_state is None
            else initial_state.float().contiguous()
        )
        output = torch.empty(
            (batch_size, sequence_length, head_count, dimension),
            dtype=torch.float32,
            device=query.device,
        )
        final_state = torch.empty_like(initial)
        core_program(
            "rwkv_time_mix",
            batch_size,
            sequence_length,
            head_count,
            dimension,
            1.0,
        )(
            query.float().contiguous(),
            key.float().contiguous(),
            value.float().contiguous(),
            decay.float().contiguous(),
            bonus.float().contiguous(),
            initial,
            output,
            final_state,
        )
        return output.to(query.dtype), final_state
    if initial_state is None:
        state = torch.zeros(
            (query.size(0), query.size(2), query.size(3), query.size(3)),
            dtype=torch.float32,
            device=query.device,
        )
    else:
        state = initial_state.float()
    outputs = []
    for sequence_index in range(query.size(1)):
        key_vector = key[:, sequence_index].float()
        value_vector = value[:, sequence_index].float()
        decay_factor = torch.exp(decay[:, sequence_index]).unsqueeze(-1)
        outer_product = key_vector.unsqueeze(-1) * value_vector.unsqueeze(-2)
        state = vector_ops.combine(
            core_program,
            state,
            decay_factor,
            outer_product,
            torch.ones_like(outer_product),
        )
        output = matmul_ops.bmm(
            core_program,
            query[:, sequence_index].float().reshape(-1, 1, query.size(-1)),
            state.reshape(-1, query.size(-1), query.size(-1)),
        ).reshape(query.size(0), query.size(2), query.size(3))
        output = output + bonus[:, sequence_index].unsqueeze(-1) * (
            key_vector.unsqueeze(-1) * value_vector.unsqueeze(-2)
        ).sum(-2)
        outputs.append(output)
    return torch.stack(outputs, dim=1).to(query.dtype), state


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate GDN recurrence with Ascend C Cube output products."""
    del chunk_size
    value_heads = value.size(2)
    score_scale = key.size(-1) ** -0.5 if scale is None else scale
    if not torch.is_grad_enabled() or not any(
        tensor.requires_grad for tensor in (query, key, value, decay, beta)
    ):
        batch_size, sequence_length, query_heads, key_dimension = query.shape
        value_dimension = value.size(-1)
        key_heads = key.size(2)
        decay_width = 1 if decay.ndim == 3 else decay.size(-1)
        beta_width = 1 if beta.ndim == 3 else beta.size(-1)
        initial = (
            torch.zeros(
                (batch_size, value_heads, key_dimension, value_dimension),
                dtype=torch.float32,
                device=query.device,
            )
            if initial_state is None
            else initial_state.float().contiguous()
        )
        output = torch.empty(
            (batch_size, sequence_length, value_heads, value_dimension),
            dtype=torch.float32,
            device=query.device,
        )
        final_state = torch.empty_like(initial)
        core_program(
            "gated_delta_rule",
            batch_size,
            sequence_length,
            query_heads,
            key_heads,
            value_heads,
            key_dimension,
            value_dimension,
            decay_width,
            beta_width,
            score_scale,
        )(
            query.float().contiguous(),
            key.float().contiguous(),
            value.float().contiguous(),
            decay.float().contiguous(),
            beta.float().contiguous(),
            initial,
            output,
            final_state,
        )
        return output.to(query.dtype), final_state
    if initial_state is None:
        state = torch.zeros(
            (query.size(0), value_heads, key.size(-1), value.size(-1)),
            dtype=torch.float32,
            device=query.device,
        )
    else:
        state = initial_state.float()
    query_groups = value_heads // query.size(2)
    value_to_query_heads = (
        torch.arange(value_heads, device=query.device) // query_groups
    )
    outputs = []
    for sequence_index in range(query.size(1)):
        key_vectors = key[:, sequence_index, value_to_query_heads].float()
        value_vectors = value[:, sequence_index].float()
        decay_values = torch.exp(decay[:, sequence_index])
        if decay.ndim == 3:
            decay_values = decay_values.unsqueeze(-1).unsqueeze(-1)
        else:
            decay_values = decay_values.unsqueeze(-1)
        outer_product = key_vectors.unsqueeze(-1) * value_vectors.unsqueeze(-2)
        state = vector_ops.combine(
            core_program,
            state,
            decay_values,
            outer_product,
            beta[:, sequence_index].view(query.size(0), value_heads, 1, 1),
        )
        query_vectors = query[:, sequence_index, value_to_query_heads].float()
        output = matmul_ops.bmm(
            core_program,
            query_vectors.reshape(-1, 1, key.size(-1)),
            state.reshape(-1, key.size(-1), value.size(-1)),
        ).reshape(query.size(0), value_heads, value.size(-1))
        outputs.append(output * score_scale)
    return torch.stack(outputs, dim=1).to(query.dtype), state


def kda_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate KDA recurrence through the Ascend C GDN composition."""
    return chunk_gated_delta_rule(
        query, key, value, decay, beta, scale, initial_state, chunk_size
    )


def gla_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate gated linear attention with unit beta on the NPU."""
    return chunk_gated_delta_rule(
        query, key, value, decay, torch.ones_like(decay), scale, initial_state
    )


def retention_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate retention recurrence through the Ascend C GDN composition."""
    return gla_recurrence(query, key, value, decay, scale, initial_state)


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
    """Evaluate packed GDN sequences with Ascend C recurrence launches."""
    outputs = []
    states = []
    offsets = cumulative_sequence_lengths.tolist()
    for batch_index, (start, end) in enumerate(
        zip(offsets[:-1], offsets[1:], strict=False)
    ):
        initial_state = (
            None
            if initial_states is None
            else initial_states[batch_index : batch_index + 1]
        )
        if end == start:
            states.append(
                initial_state[0]
                if initial_state is not None
                else torch.zeros(
                    (value.size(1), key.size(-1), value.size(-1)),
                    dtype=torch.float32,
                    device=query.device,
                )
            )
            continue
        output, state = chunk_gated_delta_rule(
            query[start:end].unsqueeze(0),
            key[start:end].unsqueeze(0),
            value[start:end].unsqueeze(0),
            decay[start:end].unsqueeze(0),
            beta[start:end].unsqueeze(0),
            scale,
            initial_state,
            chunk_size,
        )
        outputs.append(output[0])
        states.append(state[0])
    packed_output = (
        torch.cat(outputs)
        if outputs
        else query.new_empty((0, value.size(1), value.size(-1)))
    )
    return packed_output, torch.stack(states)
