"""Stable token layouts for native router, dispatch and combine operators."""

import torch

from ascendkernel.torch_npu.runtime import HALF, backend, require_indices
from ascendkernel.torch_npu.vector import swiglu


def moe_topk_route(
    scores: torch.Tensor, topk: int, *, normalize: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k softmax weights for finite [T,E] scores, optionally renormalize."""
    if scores.ndim != 2 or not 1 <= topk <= scores.size(1):
        raise ValueError("invalid router shape or top-k")
    extension = backend(scores)
    weights, indices, _ = extension.npu_moe_gating_top_k_softmax(scores.float(), k=topk)
    if normalize:
        weights = weights / weights.sum(-1, keepdim=True)
    return weights.to(scores.dtype), indices.long()


def grouped_topk(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    groups: int,
    selected_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Biased sigmoid routing with top-two group scores and normalized weights."""
    if (
        scores.ndim != 2
        or groups < 1
        or scores.size(1) % groups
        or scores.size(1) // groups < 2
        or not 1 <= selected_groups <= groups
        or not 1 <= topk <= selected_groups * (scores.size(1) // groups)
        or bias.shape != scores.shape[1:]
    ):
        raise ValueError("incompatible expert groups, bias or top-k")
    extension = backend(scores, bias)
    weights, indices, _ = extension.npu_moe_gating_top_k(
        scores.float(),
        topk,
        bias=bias.float(),
        group_count=groups,
        k_group=selected_groups,
        group_select_mode=1,
        norm_type=1,
    )
    return weights.to(scores.dtype), indices.long()


def permute_tokens(
    states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return expanded rows and the sorted-to-original flattened route permutation."""
    require_indices(states, indices)
    if (
        states.ndim != 2
        or indices.ndim != 2
        or indices.size(0) != states.size(0)
        or not indices.size(1)
    ):
        raise ValueError("expected [T,H] states and [T,K] routes")
    tokens, order = backend(states, dtypes=HALF).npu_moe_token_permute(
        states, indices.int()
    )
    return tokens, order.argsort()


def init_routing(
    states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert the kernel's expert-major inverse map to [T,K] flat route IDs."""
    require_indices(states, indices)
    if (
        states.ndim != 2
        or indices.ndim != 2
        or indices.size(0) != states.size(0)
        or not indices.size(1)
    ):
        raise ValueError("expected [T,H] states and [T,K] routes")
    rows, choices = indices.shape
    row_ids = (
        torch.arange(indices.numel(), device=states.device, dtype=torch.int32)
        .view(choices, rows)
        .T.contiguous()
    )
    tokens, inverse, _ = backend(states).npu_moe_init_routing(
        states, row_ids, indices.int(), rows
    )
    order = inverse.reshape(choices, rows).T.flatten().argsort()
    return tokens, order


def finalize_routing(
    outputs: torch.Tensor, order: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Combine expert outputs using the raw sorted-to-original route map."""
    require_indices(outputs, order)
    if (
        weights.ndim != 2
        or order.shape != (weights.numel(),)
        or outputs.ndim != 2
        or outputs.size(0) != order.numel()
    ):
        raise ValueError("invalid route count")
    inverse = order.argsort().reshape_as(weights).T.contiguous().flatten().int()
    return backend(outputs, weights).npu_moe_finalize_routing(
        outputs, None, None, None, weights, inverse, None
    )


def unpermute_tokens(
    outputs: torch.Tensor, order: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    require_indices(outputs, order)
    if (
        weights.ndim != 2
        or order.shape != (weights.numel(),)
        or outputs.ndim != 2
        or outputs.size(0) != order.numel()
    ):
        raise ValueError("invalid route count")
    return backend(outputs, weights, dtypes=HALF).npu_moe_token_unpermute(
        outputs, order.argsort().int(), probs=weights.float()
    )


def expert_load(
    indices: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count routes per expert and include the leading zero in prefix offsets."""
    if indices.ndim != 2 or experts < 1:
        raise ValueError("expected [tokens,topk] routes and positive expert count")
    extension = backend(indices, dtypes=(torch.int32, torch.int64))
    sorted_ids = indices.flatten().int().sort().values
    ends = extension.npu_moe_compute_expert_tokens(sorted_ids, experts).long()
    offsets = torch.cat((ends.new_zeros(1), ends))
    return offsets.diff(), offsets


def expert_ffn(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Stable routing, grouped up and down projections and a route-weighted sum."""
    if (
        down.ndim != 3
        or up.shape != (down.size(0), states.size(-1), 2 * down.size(1))
        or down.size(-1) != states.size(-1)
        or weights.shape != indices.shape
    ):
        raise ValueError("invalid expert projections or routing weights")
    extension = backend(states, weights, up, down, dtypes=HALF)
    packed, order = permute_tokens(states, indices)
    _, offsets = expert_load(indices, up.size(0))

    def project(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return extension.npu_grouped_matmul(
            [x], [w], group_list=offsets[1:].contiguous(), split_item=2, group_type=0
        )[0]

    activated = swiglu(project(packed, up))
    return unpermute_tokens(project(activated, down), order, weights)
