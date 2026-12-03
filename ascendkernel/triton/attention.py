"""Online-softmax attention and rotary position embedding for Ascend NPUs."""

from __future__ import annotations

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


def validate_attention_tensor(tensor: torch.Tensor, name: str) -> None:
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
        log_sum_exp_pointer,
        attention_mask_pointer,
        query_length: tl.constexpr,
        key_length: tl.constexpr,
        head_dimension: tl.constexpr,
        value_dimension: tl.constexpr,
        query_heads: tl.constexpr,
        key_value_heads: tl.constexpr,
        scale: tl.constexpr,
        HAS_ATTENTION_MASK: tl.constexpr,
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
        key_end = key_length
        if IS_CAUSAL:
            diagonal_offset = key_length - query_length
            key_end = tl.minimum(
                key_length, (query_tile_id + 1) * BLOCK_QUERIES + diagonal_offset + 1
            )
        for key_start in range(0, key_end, BLOCK_KEYS):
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
            if HAS_ATTENTION_MASK:
                score_mask &= tl.load(
                    attention_mask_pointer
                    + batch_index * query_length * key_length
                    + query_indices[:, None] * key_length
                    + key_indices[None, :]
                ).to(tl.int1)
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
        log_sum_exp = running_maximum + tl.log(running_sum)
        tl.store(
            log_sum_exp_pointer + batch_head_index * query_length + query_indices,
            log_sum_exp,
            mask=query_indices < query_length,
        )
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


def flash_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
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
    if query.shape[0] != key.shape[0] or tuple(key.shape[:3]) != tuple(value.shape[:3]):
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
    if attention_mask is not None:
        if attention_mask.numel() != query.shape[0] * query.shape[1] * key.shape[1]:
            raise ValueError("attention_mask must have shape [B,Sq,Sk]")
        if attention_mask.dtype != torch.bool or attention_mask.device != query.device:
            raise ValueError("attention_mask must be bool and on the query NPU")
        if not attention_mask.is_contiguous():
            raise ValueError("attention_mask must be contiguous")
    scale = query.shape[3] ** -0.5 if scale is None else scale
    output = torch.empty(
        (*query.shape[:3], value.shape[3]), dtype=query.dtype, device=query.device
    )
    log_sum_exp = torch.empty(
        (query.shape[0], query.shape[2], query.shape[1]),
        dtype=torch.float32,
        device=query.device,
    )
    query_block_size = 64 if query.shape[1] <= 64 else 256
    key_block_size = 64
    flash_attention_kernel[
        (
            triton.cdiv(query.shape[1], query_block_size),
            query.shape[0] * query.shape[2],
        )
    ](
        query,
        key,
        value,
        output,
        log_sum_exp,
        attention_mask if attention_mask is not None else query,
        query.shape[1],
        key.shape[1],
        query.shape[3],
        value.shape[3],
        query.shape[2],
        key.shape[2],
        scale,
        HAS_ATTENTION_MASK=attention_mask is not None,
        IS_CAUSAL=is_causal,
        BLOCK_QUERIES=query_block_size,
        BLOCK_KEYS=key_block_size,
        BLOCK_HEAD=triton.next_power_of_2(query.shape[3]),
        BLOCK_VALUE=triton.next_power_of_2(value.shape[3]),
    )
    return output, log_sum_exp


if triton is not None:

    @triton.jit
    def attention_query_backward_kernel(
        query_pointer,
        key_pointer,
        value_pointer,
        grad_output_pointer,
        log_sum_exp_pointer,
        delta_pointer,
        grad_query_pointer,
        attention_mask_pointer,
        query_length: tl.constexpr,
        key_length: tl.constexpr,
        head_dimension: tl.constexpr,
        value_dimension: tl.constexpr,
        query_heads: tl.constexpr,
        key_value_heads: tl.constexpr,
        scale: tl.constexpr,
        HAS_ATTENTION_MASK: tl.constexpr,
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
        query_mask = query_indices < query_length
        query_base = (
            query_pointer + batch_index * query_length * query_heads * head_dimension
        )
        query_base += query_head_index * head_dimension
        grad_output_base = (
            grad_output_pointer
            + batch_index * query_length * query_heads * value_dimension
        )
        grad_output_base += query_head_index * value_dimension
        query = tl.load(
            query_base
            + query_indices[:, None] * query_heads * head_dimension
            + head_indices,
            mask=query_mask[:, None] & (head_indices[None, :] < head_dimension),
            other=0.0,
        )
        grad_output = tl.load(
            grad_output_base
            + query_indices[:, None] * query_heads * value_dimension
            + value_indices,
            mask=query_mask[:, None] & (value_indices[None, :] < value_dimension),
            other=0.0,
        )
        log_sum_exp = tl.load(
            log_sum_exp_pointer + batch_head_index * query_length + query_indices,
            mask=query_mask,
            other=0.0,
        )
        delta = tl.load(
            delta_pointer + batch_head_index * query_length + query_indices,
            mask=query_mask,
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
        grad_query = tl.zeros((BLOCK_QUERIES, BLOCK_HEAD), dtype=tl.float32)
        for key_start in range(0, key_length, BLOCK_KEYS):
            key_indices = key_start + tl.arange(0, BLOCK_KEYS)
            key = tl.load(
                key_base
                + key_indices[:, None] * key_value_heads * head_dimension
                + head_indices,
                mask=(key_indices[:, None] < key_length)
                & (head_indices[None, :] < head_dimension),
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(key)) * scale
            score_mask = key_indices[None, :] < key_length
            if HAS_ATTENTION_MASK:
                score_mask &= tl.load(
                    attention_mask_pointer
                    + batch_index * query_length * key_length
                    + query_indices[:, None] * key_length
                    + key_indices[None, :]
                ).to(tl.int1)
            if IS_CAUSAL:
                score_mask &= key_indices[None, :] <= (
                    query_indices[:, None] + key_length - query_length
                )
            probabilities = tl.exp(scores - log_sum_exp[:, None])
            probabilities = tl.where(score_mask, probabilities, 0.0)
            value = tl.load(
                value_base
                + key_indices[:, None] * key_value_heads * value_dimension
                + value_indices,
                mask=(key_indices[:, None] < key_length)
                & (value_indices[None, :] < value_dimension),
                other=0.0,
            )
            grad_probabilities = tl.dot(grad_output, tl.trans(value))
            grad_scores = probabilities * (grad_probabilities - delta[:, None]) * scale
            grad_query = tl.dot(grad_scores.to(key.dtype), key, grad_query)
        tl.store(
            grad_query_pointer
            + batch_index * query_length * query_heads * head_dimension
            + query_head_index * head_dimension
            + query_indices[:, None] * query_heads * head_dimension
            + head_indices,
            grad_query,
            mask=query_mask[:, None] & (head_indices[None, :] < head_dimension),
        )

    class FlashAttentionFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            scale: float | None,
            is_causal: bool,
            attention_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            output, log_sum_exp = flash_attention_forward(
                query, key, value, scale, is_causal, attention_mask
            )
            context.save_for_backward(query, key, value, output, log_sum_exp)
            context.scale = query.shape[-1] ** -0.5 if scale is None else scale
            context.is_causal = is_causal
            context.attention_mask = attention_mask
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
            query, key, value, output, log_sum_exp = context.saved_tensors
            grad_output = grad_output.contiguous()
            delta = (
                (grad_output.float() * output.float())
                .sum(-1)
                .permute(0, 2, 1)
                .contiguous()
            )
            if key.shape[1] == 1:
                grad_query = torch.zeros_like(query)
            else:
                grad_query = torch.empty_like(query)
                attention_query_backward_kernel[
                    (triton.cdiv(query.shape[1], 32), query.shape[0] * query.shape[2])
                ](
                    query,
                    key,
                    value,
                    grad_output,
                    log_sum_exp,
                    delta,
                    grad_query,
                    grad_output
                    if context.attention_mask is None
                    else context.attention_mask,
                    query.shape[1],
                    key.shape[1],
                    query.shape[3],
                    value.shape[3],
                    query.shape[2],
                    key.shape[2],
                    context.scale,
                    HAS_ATTENTION_MASK=context.attention_mask is not None,
                    IS_CAUSAL=context.is_causal,
                    BLOCK_QUERIES=32,
                    BLOCK_KEYS=32,
                    BLOCK_HEAD=triton.next_power_of_2(query.shape[3]),
                    BLOCK_VALUE=triton.next_power_of_2(value.shape[3]),
                )
            grad_key = torch.zeros_like(key)
            grad_value = torch.zeros_like(value)
            query_groups = query.shape[2] // key.shape[2]
            for batch_index in range(query.shape[0]):
                for key_head_index in range(key.shape[2]):
                    key_float = key[batch_index, :, key_head_index].float()
                    value_float = value[batch_index, :, key_head_index].float()
                    for group_index in range(query_groups):
                        query_head_index = key_head_index * query_groups + group_index
                        query_float = query[batch_index, :, query_head_index].float()
                        scores = query_float @ key_float.t() * context.scale
                        if context.attention_mask is not None:
                            scores = scores.masked_fill(
                                ~context.attention_mask[batch_index], float("-inf")
                            )
                        if context.is_causal:
                            query_positions = torch.arange(
                                query.shape[1], device=query.device
                            )[:, None]
                            key_positions = torch.arange(
                                key.shape[1], device=key.device
                            )[None, :]
                            scores = scores.masked_fill(
                                key_positions
                                > query_positions + key.shape[1] - query.shape[1],
                                float("-inf"),
                            )
                        probabilities = torch.exp(
                            scores
                            - log_sum_exp[batch_index, query_head_index].unsqueeze(-1)
                        )
                        head_grad_output = grad_output[
                            batch_index, :, query_head_index
                        ].float()
                        grad_value[batch_index, :, key_head_index] += (
                            probabilities.t() @ head_grad_output
                        )
                        grad_probabilities = head_grad_output @ value_float.t()
                        grad_scores = probabilities * (
                            grad_probabilities
                            - delta[batch_index, query_head_index].unsqueeze(-1)
                        )
                        grad_scores *= context.scale
                        grad_key[batch_index, :, key_head_index] += (
                            grad_scores.t() @ query_float
                        )
            return grad_query, grad_key, grad_value, None, None, None


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute BSHD attention with online FP32 softmax and autograd support."""
    require_backend()
    validate_attention_tensor(query, "query")
    validate_attention_tensor(key, "key")
    validate_attention_tensor(value, "value")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("query, key, and value must have the same dtype")
    if query.device != key.device or query.device != value.device:
        raise ValueError("query, key, and value must be on the same NPU")
    if query.shape[0] != key.shape[0] or tuple(key.shape[:3]) != tuple(value.shape[:3]):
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
    if attention_mask is not None:
        if attention_mask.numel() != query.shape[0] * query.shape[1] * key.shape[1]:
            raise ValueError("attention_mask must have shape [B,Sq,Sk]")
        if attention_mask.dtype != torch.bool or attention_mask.device != query.device:
            raise ValueError("attention_mask must be bool and on the query NPU")
        if not attention_mask.is_contiguous():
            raise ValueError("attention_mask must be contiguous")
    return FlashAttentionFunction.apply(
        query, key, value, scale, is_causal, attention_mask
    )
