"""Ascend inference routing, token expansion and route-weighted reduction."""

from __future__ import annotations

from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.matmul import grouped_gemm_forward_validated
from ascendkernel.triton.normalization import require_backend, validate_vector_input
from ascendkernel.triton.regularization import softmax

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:
    torch = None
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def best_two(scores, columns):
        maximum = tl.max(scores, axis=0)
        first = tl.min(tl.where(scores == maximum, columns, 2147483647), axis=0)
        others = tl.where(columns == first, float("-inf"), scores)
        second = tl.min(
            tl.where(others == tl.max(others, axis=0), columns, 2147483647), axis=0
        )
        return first, second

    @triton.jit
    def route_kernel(
        scores_pointer,
        bias_pointer,
        weights_pointer,
        indices_pointer,
        experts: tl.constexpr,
        NORMALIZE: tl.constexpr,
        GROUPED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        scores = tl.load(
            scores_pointer + row * experts + columns,
            mask=columns < experts,
            other=float("-inf"),
        ).to(tl.float32)
        if GROUPED:
            probabilities = tl.sigmoid(scores)
            ranking = probabilities + tl.load(bias_pointer + columns).to(tl.float32)
            group_scores = tl.sum(tl.reshape(ranking, (4, 2)), axis=1)
            group_first, group_second = best_two(group_scores, tl.arange(0, 4))
            eligible = ((columns // 2) == group_first) | (
                (columns // 2) == group_second
            )
            ranking = tl.where(eligible, ranking, float("-inf"))
        else:
            ranking = scores
            probabilities = tl.exp(scores - tl.max(scores, axis=0))
        first, second = best_two(ranking, columns)
        left = tl.sum(tl.where(columns == first, probabilities, 0.0), axis=0)
        right = tl.sum(tl.where(columns == second, probabilities, 0.0), axis=0)
        if NORMALIZE or GROUPED:
            denominator = tl.maximum(left + right, 1.0e-30)
        else:
            denominator = tl.sum(probabilities, axis=0)
        tl.store(indices_pointer + row * 2, first)
        tl.store(indices_pointer + row * 2 + 1, second)
        tl.store(weights_pointer + row * 2, left / denominator)
        tl.store(weights_pointer + row * 2 + 1, right / denominator)

    @triton.jit
    def count_kernel(
        indices_pointer, counts_pointer, routes: tl.constexpr, BLOCK_SIZE: tl.constexpr
    ):
        expert = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_SIZE)
        indices = tl.load(indices_pointer + offsets, mask=offsets < routes, other=-1)
        tl.store(
            counts_pointer + expert, tl.sum((indices == expert).to(tl.int32), axis=0)
        )

    @triton.jit
    def route_rows_kernel(
        states_pointer,
        order_pointer,
        weight_pointer,
        output_pointer,
        width: tl.constexpr,
        choices: tl.constexpr,
        COMBINE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = columns < width
        if COMBINE:
            output = tl.zeros((BLOCK_SIZE,), tl.float32)
            for choice in range(choices):
                index = row * choices + choice
                source = tl.load(order_pointer + index).to(tl.int32)
                weight = tl.load(weight_pointer + index).to(tl.float32)
                values = tl.load(
                    states_pointer + source * width + columns, mask=mask, other=0.0
                )
                output += values.to(tl.float32) * weight
        else:
            source = tl.load(order_pointer + row).to(tl.int32) // choices
            output = tl.load(
                states_pointer + source * width + columns, mask=mask, other=0.0
            )
        tl.store(output_pointer + row * width + columns, output, mask=mask)


def route_two(
    scores: torch.Tensor, bias: torch.Tensor | None = None, *, normalize: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select two experts from finite NPU rows, resolving ties by smaller ID.

    Bias enables sigmoid scoring with four pairs and two retained groups.
    """
    require_backend()
    validate_vector_input(scores)
    if scores.ndim != 2 or not 2 <= scores.size(1) <= 4096:
        raise ValueError("expected [tokens,2..4096] expert scores")
    if bias is not None:
        validate_vector_input(bias)
        if (
            scores.size(1) != 8
            or bias.shape != (8,)
            or bias.device != scores.device
            or bias.dtype != scores.dtype
        ):
            raise ValueError("grouped routing needs eight matching bias entries")
    weights = scores.new_empty((scores.size(0), 2))
    indices = torch.empty_like(weights, dtype=torch.long)
    route_kernel[(scores.size(0),)](
        scores,
        bias,
        weights,
        indices,
        scores.size(1),
        normalize,
        bias is not None,
        BLOCK_SIZE=triton.next_power_of_2(scores.size(1)),
    )
    return weights, indices


def expert_load(
    indices: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram up to 8192 contiguous int64 route IDs and return prefix offsets."""
    require_backend()
    if (
        indices.ndim != 2
        or indices.device.type != "npu"
        or indices.dtype != torch.long
        or not indices.is_contiguous()
        or not 1 <= indices.numel() <= 8192
        or experts < 1
    ):
        raise ValueError("expected nonempty contiguous NPU IDs and positive experts")
    counts = indices.new_empty(experts)
    count_kernel[(experts,)](
        indices,
        counts,
        indices.numel(),
        BLOCK_SIZE=triton.next_power_of_2(indices.numel()),
    )
    return counts, torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def permute_tokens(
    states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable sort of [tokens,choices] routes followed by a tiled NPU gather."""
    require_backend()
    validate_vector_input(states)
    if (
        states.ndim != 2
        or indices.ndim != 2
        or indices.size(0) != states.size(0)
        or not indices.size(1)
        or indices.device != states.device
        or indices.dtype != torch.long
    ):
        raise ValueError("expected [T,D] states and int64 [T,K] routes")
    order = indices.flatten().argsort(stable=True)
    output = states.new_empty((indices.numel(), states.size(1)))
    route_rows_kernel[(output.size(0), triton.cdiv(output.size(1), 256))](
        states,
        order,
        None,
        output,
        states.size(1),
        indices.size(1),
        False,
        BLOCK_SIZE=256,
    )
    return output, order


def combine_tokens(
    outputs: torch.Tensor, order: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Invert a route permutation and sum expert rows in FP32 without atomics."""
    require_backend()
    validate_vector_input(outputs)
    validate_vector_input(weights)
    if (
        weights.ndim != 2
        or outputs.ndim != 2
        or outputs.size(0) != weights.numel()
        or order.shape != (weights.numel(),)
        or order.dtype != torch.long
        or order.device != outputs.device
        or weights.device != outputs.device
    ):
        raise ValueError(
            "expected [T*K,D] expert outputs, int64 permutation and [T,K] weights"
        )
    inverse = order.argsort()
    result = outputs.new_empty((weights.size(0), outputs.size(1)))
    route_rows_kernel[(result.size(0), triton.cdiv(outputs.size(1), 256))](
        outputs,
        inverse,
        weights,
        result,
        outputs.size(1),
        weights.size(1),
        True,
        BLOCK_SIZE=256,
    )
    return result


def expert_ffn(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Group routed NPU rows, project twice and restore the weighted token order."""
    require_backend()
    for tensor in (states, up, down, weights):
        validate_vector_input(tensor)
        if tensor.device != states.device or tensor.dtype != states.dtype:
            raise ValueError("expected matching projection and state types")
    if (
        down.ndim != 3
        or down.size(2) != states.size(-1)
        or up.shape != (down.size(0), states.size(-1), down.size(1) * 2)
        or weights.shape != indices.shape
    ):
        raise ValueError("expected [E,D,2F] and [E,F,D] projections")
    expanded, order = permute_tokens(states, indices)
    counts, _ = expert_load(indices, up.size(0))
    packed = grouped_gemm_forward_validated(expanded, up, counts)
    outputs = grouped_gemm_forward_validated(swiglu(packed), down, counts)
    return combine_tokens(outputs, order, weights)


def topk_topp(logits: torch.Tensor, topk: int, topp: float) -> torch.Tensor:
    """Stable Top-K then inclusive nucleus filtering with Triton FP32 softmax."""
    require_backend()
    validate_vector_input(logits)
    if logits.ndim != 2 or not 1 <= topk <= logits.size(1) or not 0 < topp <= 1:
        raise ValueError("invalid top-k or probability")
    indices = logits.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    probabilities = softmax(logits.float().gather(1, indices))
    keep = probabilities.cumsum(-1) - probabilities < topp
    filtered = probabilities * keep
    return torch.zeros_like(logits, dtype=torch.float32).scatter(
        1, indices, filtered / filtered.sum(-1, keepdim=True)
    )
