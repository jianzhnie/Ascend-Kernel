"""Rotary position embedding with autograd support for Ascend NPUs."""

from __future__ import annotations

from ascendkernel.triton.attention import require_backend, validate_attention_tensor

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
    def rotary_position_embedding_kernel(
        input_pointer,
        cosine_pointer,
        sine_pointer,
        output_pointer,
        sequence_length: tl.constexpr,
        heads: tl.constexpr,
        head_dimension: tl.constexpr,
        rotary_dimension: tl.constexpr,
        IS_INTERLEAVED: tl.constexpr,
        BLOCK_HALF_DIMENSION: tl.constexpr,
        BLOCK_REMAINING: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        sequence_index = (row_index // heads) % sequence_length
        half_dimension: tl.constexpr = rotary_dimension // 2
        pair_indices = tl.arange(0, BLOCK_HALF_DIMENSION)
        pair_mask = pair_indices < half_dimension
        if IS_INTERLEAVED:
            input_pair_offsets = pair_indices * 2
            second_offsets = row_index * head_dimension + input_pair_offsets + 1
        else:
            input_pair_offsets = pair_indices
            second_offsets = row_index * head_dimension + pair_indices + half_dimension
        first_offsets = row_index * head_dimension + input_pair_offsets
        table_offsets = sequence_index * rotary_dimension + input_pair_offsets
        first = tl.load(input_pointer + first_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        second = tl.load(input_pointer + second_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        cosine = tl.load(cosine_pointer + table_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        sine = tl.load(sine_pointer + table_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            output_pointer + first_offsets,
            first * cosine - second * sine,
            mask=pair_mask,
        )
        tl.store(
            output_pointer + second_offsets,
            second * cosine + first * sine,
            mask=pair_mask,
        )
        remaining_indices = rotary_dimension + tl.arange(0, BLOCK_REMAINING)
        remaining_mask = remaining_indices < head_dimension
        remaining_offsets = row_index * head_dimension + remaining_indices
        remaining = tl.load(
            input_pointer + remaining_offsets, mask=remaining_mask, other=0.0
        )
        tl.store(output_pointer + remaining_offsets, remaining, mask=remaining_mask)

    @triton.jit
    def rotary_position_embedding_sequence_kernel(
        input_pointer,
        cosine_pointer,
        sine_pointer,
        output_pointer,
        sequence_length: tl.constexpr,
        heads: tl.constexpr,
        head_dimension: tl.constexpr,
        IS_INTERLEAVED: tl.constexpr,
        BLOCK_HEADS: tl.constexpr,
        BLOCK_HALF_DIMENSION: tl.constexpr,
    ):
        sequence_index = tl.program_id(0) % sequence_length
        head_indices = tl.arange(0, BLOCK_HEADS)
        pair_indices = tl.arange(0, BLOCK_HALF_DIMENSION)
        half_dimension: tl.constexpr = head_dimension // 2
        if IS_INTERLEAVED:
            input_pair_offsets = pair_indices * 2
            second_channel_offsets = input_pair_offsets + 1
        else:
            input_pair_offsets = pair_indices
            second_channel_offsets = pair_indices + half_dimension
        sequence_offset = tl.program_id(0) * heads * head_dimension
        first_offsets = (
            sequence_offset
            + head_indices[:, None] * head_dimension
            + input_pair_offsets[None, :]
        )
        second_offsets = (
            sequence_offset
            + head_indices[:, None] * head_dimension
            + second_channel_offsets[None, :]
        )
        mask = (head_indices[:, None] < heads) & (
            pair_indices[None, :] < half_dimension
        )
        table_offsets = sequence_index * head_dimension + input_pair_offsets
        first = tl.load(input_pointer + first_offsets, mask=mask, other=0.0)
        second = tl.load(input_pointer + second_offsets, mask=mask, other=0.0)
        cosine = tl.load(
            cosine_pointer + table_offsets, mask=pair_indices < half_dimension
        )
        sine = tl.load(sine_pointer + table_offsets, mask=pair_indices < half_dimension)
        first = first.to(tl.float32)
        second = second.to(tl.float32)
        cosine = cosine.to(tl.float32)[None, :]
        sine = sine.to(tl.float32)[None, :]
        tl.store(
            output_pointer + first_offsets,
            first * cosine - second * sine,
            mask=mask,
        )
        tl.store(
            output_pointer + second_offsets,
            second * cosine + first * sine,
            mask=mask,
        )

    @triton.jit
    def rotary_position_embedding_backward_kernel(
        grad_output_pointer,
        cosine_pointer,
        sine_pointer,
        grad_input_pointer,
        sequence_length: tl.constexpr,
        heads: tl.constexpr,
        head_dimension: tl.constexpr,
        rotary_dimension: tl.constexpr,
        IS_INTERLEAVED: tl.constexpr,
        BLOCK_HALF_DIMENSION: tl.constexpr,
        BLOCK_REMAINING: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        sequence_index = (row_index // heads) % sequence_length
        half_dimension: tl.constexpr = rotary_dimension // 2
        pair_indices = tl.arange(0, BLOCK_HALF_DIMENSION)
        pair_mask = pair_indices < half_dimension
        if IS_INTERLEAVED:
            input_pair_offsets = pair_indices * 2
            second_offsets = row_index * head_dimension + input_pair_offsets + 1
        else:
            input_pair_offsets = pair_indices
            second_offsets = row_index * head_dimension + pair_indices + half_dimension
        first_offsets = row_index * head_dimension + input_pair_offsets
        table_offsets = sequence_index * rotary_dimension + input_pair_offsets
        grad_first = tl.load(
            grad_output_pointer + first_offsets, mask=pair_mask, other=0.0
        ).to(tl.float32)
        grad_second = tl.load(
            grad_output_pointer + second_offsets, mask=pair_mask, other=0.0
        ).to(tl.float32)
        cosine = tl.load(cosine_pointer + table_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        sine = tl.load(sine_pointer + table_offsets, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            grad_input_pointer + first_offsets,
            grad_first * cosine + grad_second * sine,
            mask=pair_mask,
        )
        tl.store(
            grad_input_pointer + second_offsets,
            grad_second * cosine - grad_first * sine,
            mask=pair_mask,
        )
        remaining_indices = rotary_dimension + tl.arange(0, BLOCK_REMAINING)
        remaining_mask = remaining_indices < head_dimension
        remaining_offsets = row_index * head_dimension + remaining_indices
        remaining = tl.load(
            grad_output_pointer + remaining_offsets, mask=remaining_mask, other=0.0
        )
        tl.store(grad_input_pointer + remaining_offsets, remaining, mask=remaining_mask)

    @triton.jit
    def rotary_table_backward_kernel(
        grad_output_pointer,
        input_pointer,
        grad_cosine_pointer,
        grad_sine_pointer,
        batch_size: tl.constexpr,
        sequence_length: tl.constexpr,
        heads: tl.constexpr,
        head_dimension: tl.constexpr,
        rotary_dimension: tl.constexpr,
        IS_INTERLEAVED: tl.constexpr,
        BLOCK_BATCH_HEADS: tl.constexpr,
    ):
        sequence_index = tl.program_id(0)
        pair_index = tl.program_id(1)
        batch_head_indices = tl.arange(0, BLOCK_BATCH_HEADS)
        batch_head_mask = batch_head_indices < batch_size * heads
        batch_indices = batch_head_indices // heads
        head_indices = batch_head_indices % heads
        row_indices = (batch_indices * sequence_length + sequence_index) * heads
        row_indices += head_indices
        if IS_INTERLEAVED:
            input_pair_offset = pair_index * 2
            second_offset = input_pair_offset + 1
        else:
            input_pair_offset = pair_index
            second_offset = pair_index + rotary_dimension // 2
        first_offsets = row_indices * head_dimension + input_pair_offset
        second_offsets = row_indices * head_dimension + second_offset
        grad_first = tl.load(
            grad_output_pointer + first_offsets, mask=batch_head_mask, other=0.0
        ).to(tl.float32)
        grad_second = tl.load(
            grad_output_pointer + second_offsets, mask=batch_head_mask, other=0.0
        ).to(tl.float32)
        first = tl.load(
            input_pointer + first_offsets, mask=batch_head_mask, other=0.0
        ).to(tl.float32)
        second = tl.load(
            input_pointer + second_offsets, mask=batch_head_mask, other=0.0
        ).to(tl.float32)
        table_offset = sequence_index * rotary_dimension + input_pair_offset
        second_table_offset = sequence_index * rotary_dimension + second_offset
        tl.store(grad_cosine_pointer + table_offset, tl.sum(grad_first * first))
        tl.store(grad_sine_pointer + table_offset, tl.sum(-grad_first * second))
        tl.store(
            grad_cosine_pointer + second_table_offset, tl.sum(grad_second * second)
        )
        tl.store(grad_sine_pointer + second_table_offset, tl.sum(grad_second * first))

    class RotaryPositionEmbeddingFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            cosine: torch.Tensor,
            sine: torch.Tensor,
            interleaved: bool,
            rotary_dimension: int,
            inplace: bool = False,
        ) -> torch.Tensor:
            original_states = hidden_states.clone() if inplace else hidden_states
            output = hidden_states if inplace else torch.empty_like(hidden_states)
            if inplace:
                context.mark_dirty(hidden_states)
            if rotary_dimension == hidden_states.shape[-1] and not interleaved:
                rotary_position_embedding_sequence_kernel[
                    (hidden_states.shape[0] * hidden_states.shape[1],)
                ](
                    hidden_states,
                    cosine,
                    sine,
                    output,
                    hidden_states.shape[1],
                    hidden_states.shape[2],
                    hidden_states.shape[-1],
                    IS_INTERLEAVED=interleaved,
                    BLOCK_HEADS=triton.next_power_of_2(hidden_states.shape[2]),
                    BLOCK_HALF_DIMENSION=triton.next_power_of_2(rotary_dimension // 2),
                )
            else:
                rotary_position_embedding_kernel[
                    (hidden_states.numel() // hidden_states.shape[-1],)
                ](
                    hidden_states,
                    cosine,
                    sine,
                    output,
                    hidden_states.shape[1],
                    hidden_states.shape[2],
                    hidden_states.shape[-1],
                    rotary_dimension,
                    IS_INTERLEAVED=interleaved,
                    BLOCK_HALF_DIMENSION=triton.next_power_of_2(rotary_dimension // 2),
                    BLOCK_REMAINING=triton.next_power_of_2(
                        max(1, hidden_states.shape[-1] - rotary_dimension)
                    ),
                )
            context.save_for_backward(original_states, cosine, sine)
            context.interleaved = interleaved
            context.rotary_dimension = rotary_dimension
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
            hidden_states, cosine, sine = context.saved_tensors
            grad_input = torch.empty_like(hidden_states)
            grad_cosine = torch.zeros_like(cosine, dtype=torch.float32)
            grad_sine = torch.zeros_like(sine, dtype=torch.float32)
            rotary_position_embedding_backward_kernel[
                (hidden_states.numel() // hidden_states.shape[-1],)
            ](
                grad_output.contiguous(),
                cosine,
                sine,
                grad_input,
                hidden_states.shape[1],
                hidden_states.shape[2],
                hidden_states.shape[-1],
                context.rotary_dimension,
                IS_INTERLEAVED=context.interleaved,
                BLOCK_HALF_DIMENSION=triton.next_power_of_2(
                    context.rotary_dimension // 2
                ),
                BLOCK_REMAINING=triton.next_power_of_2(
                    max(1, hidden_states.shape[-1] - context.rotary_dimension)
                ),
            )
            rotary_table_backward_kernel[
                (hidden_states.shape[1], context.rotary_dimension // 2)
            ](
                grad_output.contiguous(),
                hidden_states,
                grad_cosine,
                grad_sine,
                hidden_states.shape[0],
                hidden_states.shape[1],
                hidden_states.shape[2],
                hidden_states.shape[-1],
                context.rotary_dimension,
                IS_INTERLEAVED=context.interleaved,
                BLOCK_BATCH_HEADS=triton.next_power_of_2(
                    hidden_states.shape[0] * hidden_states.shape[2]
                ),
            )
            return (
                grad_input,
                grad_cosine.to(cosine.dtype),
                grad_sine.to(sine.dtype),
                None,
                None,
                None,
            )


def validate_rope_input(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    rotary_dimension: int | None,
) -> int:
    require_backend()
    validate_attention_tensor(hidden_states, "hidden_states")
    head_dimension = hidden_states.shape[-1]
    if min(hidden_states.shape) == 0:
        raise ValueError(
            "batch, sequence, head, and feature dimensions must be non-empty"
        )
    rotary_dimension = head_dimension if rotary_dimension is None else rotary_dimension
    if rotary_dimension <= 0 or rotary_dimension > head_dimension:
        raise ValueError("rotary_dimension must be in [1, head_dimension]")
    if rotary_dimension % 2 != 0:
        raise ValueError("rotary_dimension must be even")
    expected_shape = (hidden_states.shape[1], rotary_dimension)
    if cosine.shape != expected_shape or sine.shape != expected_shape:
        raise ValueError("cosine and sine must have shape [S, rotary_dimension]")
    for table in (cosine, sine):
        if table.dtype != hidden_states.dtype or table.device != hidden_states.device:
            raise ValueError("rotation tables must match the input dtype and NPU")
        if not table.is_contiguous():
            raise ValueError("rotation tables must be contiguous")
    return rotary_dimension


def rotary_position_embedding(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> torch.Tensor:
    """Apply out-of-place RoPE to BSHD input and preserve all gradients."""
    rotary_dimension = validate_rope_input(
        hidden_states, cosine, sine, rotary_dimension
    )
    return RotaryPositionEmbeddingFunction.apply(
        hidden_states, cosine, sine, interleaved, rotary_dimension
    )


def rotary_position_embedding_inplace(
    hidden_states: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> torch.Tensor:
    """Rotate BSHD input in place and return the same tensor."""
    rotary_dimension = validate_rope_input(
        hidden_states, cosine, sine, rotary_dimension
    )
    return RotaryPositionEmbeddingFunction.apply(
        hidden_states, cosine, sine, interleaved, rotary_dimension, True
    )


def rotary_position_embedding_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one RoPE table to query and key and preserve autograd for both."""
    require_backend()
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError(
            "query and key must share batch, sequence, and head dimensions"
        )
    if query.dtype != key.dtype or query.device != key.device:
        raise ValueError("query and key must have the same dtype and NPU")
    rotated_query = rotary_position_embedding(
        query, cosine, sine, interleaved, rotary_dimension
    )
    rotated_key = rotary_position_embedding(
        key, cosine, sine, interleaved, rotary_dimension
    )
    return rotated_query, rotated_key


def rotary_position_embedding_qk_inplace(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key in place with one shared rotation table."""
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError(
            "query and key must share batch, sequence, and head dimensions"
        )
    if query.dtype != key.dtype or query.device != key.device:
        raise ValueError("query and key must have the same dtype and NPU")
    rotary_dimension = validate_rope_input(query, cosine, sine, rotary_dimension)
    validate_rope_input(key, cosine, sine, rotary_dimension)
    rotated_query = RotaryPositionEmbeddingFunction.apply(
        query, cosine, sine, interleaved, rotary_dimension, True
    )
    rotated_key = RotaryPositionEmbeddingFunction.apply(
        key, cosine, sine, interleaved, rotary_dimension, True
    )
    return rotated_query, rotated_key
