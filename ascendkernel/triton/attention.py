"""Online-softmax attention and rotary position embedding for Ascend NPUs."""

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


def validate_attention_tensor(tensor: "torch.Tensor", name: str) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be a 4D BSHD tensor")
    if str(tensor.dtype).split(".")[-1] not in SUPPORTED_DTYPES:
        raise ValueError(f"{name} dtype must be float16, bfloat16, or float32")
    if tensor.device.type != "npu" or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous and on an Ascend NPU")


if triton is not None:

    @triton.jit
    def flash_attention_kernel(
        query_pointer,
        key_pointer,
        value_pointer,
        output_pointer,
        query_length: tl.constexpr,
        key_length: tl.constexpr,
        head_dimension: tl.constexpr,
        value_dimension: tl.constexpr,
        query_heads: tl.constexpr,
        key_value_heads: tl.constexpr,
        scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        BLOCK_HEAD: tl.constexpr,
        BLOCK_VALUE: tl.constexpr,
    ):
        query_tile_id = tl.program_id(0)
        batch_head_index = tl.program_id(1)
        batch_index = batch_head_index // query_heads
        query_head_index = batch_head_index % query_heads
        key_value_head_index = query_head_index // (query_heads // key_value_heads)
        query_indices = query_tile_id * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        head_indices = tl.arange(0, BLOCK_HEAD)
        value_indices = tl.arange(0, BLOCK_VALUE)
        query_base = (
            query_pointer + batch_index * query_length * query_heads * head_dimension
        )
        query_base += query_head_index * head_dimension
        query = tl.load(
            query_base
            + query_indices[:, None] * query_heads * head_dimension
            + head_indices[None, :],
            mask=(query_indices[:, None] < query_length)
            & (head_indices[None, :] < head_dimension),
            other=0.0,
        )
        key_base = (
            key_pointer + batch_index * key_length * key_value_heads * head_dimension
        )
        key_base += key_value_head_index * head_dimension
        value_base = (
            value_pointer + batch_index * key_length * key_value_heads * value_dimension
        )
        value_base += key_value_head_index * value_dimension
        running_maximum = tl.full((BLOCK_QUERIES,), float("-inf"), dtype=tl.float32)
        running_sum = tl.zeros((BLOCK_QUERIES,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_QUERIES, BLOCK_VALUE), dtype=tl.float32)
        for key_start in range(0, key_length, BLOCK_KEYS):
            key_indices = key_start + tl.arange(0, BLOCK_KEYS)
            key = tl.load(
                key_base
                + key_indices[:, None] * key_value_heads * head_dimension
                + head_indices[None, :],
                mask=(key_indices[:, None] < key_length)
                & (head_indices[None, :] < head_dimension),
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(key)) * scale
            score_mask = key_indices[None, :] < key_length
            if IS_CAUSAL:
                diagonal_offset = key_length - query_length
                score_mask = score_mask & (
                    key_indices[None, :] <= query_indices[:, None] + diagonal_offset
                )
            scores = tl.where(score_mask, scores, float("-inf"))
            block_maximum = tl.max(scores, axis=1)
            new_maximum = tl.maximum(running_maximum, block_maximum)
            correction = tl.exp(running_maximum - new_maximum)
            probabilities = tl.exp(scores - new_maximum[:, None])
            running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
            value = tl.load(
                value_base
                + key_indices[:, None] * key_value_heads * value_dimension
                + value_indices[None, :],
                mask=(key_indices[:, None] < key_length)
                & (value_indices[None, :] < value_dimension),
                other=0.0,
            )
            accumulator = accumulator * correction[:, None]
            accumulator = tl.dot(probabilities.to(value.dtype), value, accumulator)
            running_maximum = new_maximum
        output = accumulator / running_sum[:, None]
        output_base = (
            output_pointer + batch_index * query_length * query_heads * value_dimension
        )
        output_base += query_head_index * value_dimension
        tl.store(
            output_base
            + query_indices[:, None] * query_heads * value_dimension
            + value_indices[None, :],
            output,
            mask=(query_indices[:, None] < query_length)
            & (value_indices[None, :] < value_dimension),
        )

    @triton.jit
    def rotary_position_embedding_kernel(
        input_pointer,
        cosine_pointer,
        sine_pointer,
        output_pointer,
        sequence_length: tl.constexpr,
        heads: tl.constexpr,
        head_dimension: tl.constexpr,
        IS_INTERLEAVED: tl.constexpr,
        BLOCK_HALF_DIMENSION: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        sequence_index = (row_index // heads) % sequence_length
        half_dimension: tl.constexpr = head_dimension // 2
        pair_indices = tl.arange(0, BLOCK_HALF_DIMENSION)
        pair_mask = pair_indices < half_dimension
        if IS_INTERLEAVED:
            input_pair_offsets = pair_indices * 2
            second_offsets = row_index * head_dimension + input_pair_offsets + 1
        else:
            input_pair_offsets = pair_indices
            second_offsets = row_index * head_dimension + pair_indices + half_dimension
        first_offsets = row_index * head_dimension + input_pair_offsets
        table_offsets = sequence_index * head_dimension + input_pair_offsets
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


def flash_attention(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    scale: float | None = None,
    is_causal: bool = False,
) -> "torch.Tensor":
    """Compute BSHD attention with online FP32 softmax and GQA/MQA support.

    query is [B, Sq, Hq, D], key is [B, Sk, Hkv, D], and value is
    [B, Sk, Hkv, Dv]. Inputs are contiguous and are not modified. For causal
    decode, query positions are aligned to the right edge of the KV sequence.
    """
    require_backend()
    validate_attention_tensor(query, "query")
    validate_attention_tensor(key, "key")
    validate_attention_tensor(value, "value")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("query, key, and value must have the same dtype")
    if query.device != key.device or query.device != value.device:
        raise ValueError("query, key, and value must be on the same NPU")
    if query.shape[0] != key.shape[0] or key.shape[:3] != value.shape[:3]:
        raise ValueError("batch and key/value sequence dimensions must match")
    if query.shape[3] != key.shape[3]:
        raise ValueError("query and key head dimensions must match")
    if min(query.shape) == 0 or min(key.shape) == 0 or min(value.shape) == 0:
        raise ValueError(
            "batch, sequence, head, and feature dimensions must be non-empty"
        )
    if query.shape[2] % key.shape[2] != 0:
        raise ValueError("query heads must be divisible by key/value heads")
    if is_causal and query.shape[1] > key.shape[1]:
        raise ValueError("causal attention requires query_length <= key_length")
    scale = query.shape[3] ** -0.5 if scale is None else scale
    output = torch.empty(
        (*query.shape[:3], value.shape[3]), dtype=query.dtype, device=query.device
    )
    flash_attention_kernel[
        (triton.cdiv(query.shape[1], 32), query.shape[0] * query.shape[2])
    ](
        query,
        key,
        value,
        output,
        query.shape[1],
        key.shape[1],
        query.shape[3],
        value.shape[3],
        query.shape[2],
        key.shape[2],
        scale,
        IS_CAUSAL=is_causal,
        BLOCK_QUERIES=32,
        BLOCK_KEYS=32,
        BLOCK_HEAD=triton.next_power_of_2(query.shape[3]),
        BLOCK_VALUE=triton.next_power_of_2(value.shape[3]),
    )
    return output


def rotary_position_embedding(
    hidden_states: "torch.Tensor",
    cosine: "torch.Tensor",
    sine: "torch.Tensor",
    interleaved: bool = False,
) -> "torch.Tensor":
    """Apply half-split or interleaved RoPE to contiguous [B, S, H, D] tensors.

    cosine and sine are [S, D] tables. Half-split tables repeat their first
    half; interleaved tables repeat every value in adjacent pairs. D must be
    even. Inputs retain their values and dtype.
    """
    require_backend()
    validate_attention_tensor(hidden_states, "hidden_states")
    head_dimension = hidden_states.shape[-1]
    if min(hidden_states.shape) == 0:
        raise ValueError(
            "batch, sequence, head, and feature dimensions must be non-empty"
        )
    if head_dimension % 2 != 0:
        raise ValueError("head dimension must be positive and even")
    expected_shape = (hidden_states.shape[1], head_dimension)
    if cosine.shape != expected_shape or sine.shape != expected_shape:
        raise ValueError("cosine and sine must both have shape [S, D]")
    for table in (cosine, sine):
        if table.dtype != hidden_states.dtype or table.device != hidden_states.device:
            raise ValueError("rotation tables must match the input dtype and NPU")
        if not table.is_contiguous():
            raise ValueError("rotation tables must be contiguous")
    output = torch.empty_like(hidden_states)
    rotary_position_embedding_kernel[(hidden_states.numel() // head_dimension,)](
        hidden_states,
        cosine,
        sine,
        output,
        hidden_states.shape[1],
        hidden_states.shape[2],
        head_dimension,
        IS_INTERLEAVED=interleaved,
        BLOCK_HALF_DIMENSION=triton.next_power_of_2(head_dimension // 2),
    )
    return output
