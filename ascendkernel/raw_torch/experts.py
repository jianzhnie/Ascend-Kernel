"""Group-limited routing and differentiable expert dispatch in eager PyTorch."""

import torch

from ascendkernel.raw_torch.quantization import dequantize, quantize
from ascendkernel.raw_torch.vector import swiglu, validate_inputs


def grouped_topk(
    scores: torch.Tensor,
    topk: int,
    groups: int,
    selected_groups: int,
    *,
    bias: torch.Tensor | None = None,
    sigmoid: bool = False,
    normalize: bool = True,
    group_score_count: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select groups by top-score sums, then experts by biased score, ties by ID."""
    validate_inputs(scores)
    if (
        scores.ndim != 2
        or groups < 1
        or scores.size(1) % groups
        or not 1 <= selected_groups <= groups
    ):
        raise ValueError("invalid expert group count")
    width = scores.size(1) // groups
    if not 1 <= topk <= selected_groups * width or not 1 <= group_score_count <= width:
        raise ValueError("invalid expert selection size")
    weights = scores.float().sigmoid() if sigmoid else scores.float().softmax(-1)
    ranking = weights
    if bias is not None:
        if bias.shape != scores.shape[-1:]:
            raise ValueError("expected one bias per expert")
        ranking = ranking + bias.float()
    group_scores = (
        ranking.unflatten(-1, (groups, width))
        .topk(group_score_count, -1)
        .values.sum(-1)
    )
    kept = group_scores.argsort(dim=-1, descending=True, stable=True)[
        :, :selected_groups
    ]
    allowed = (
        torch.zeros_like(group_scores).scatter(1, kept, 1.0).repeat_interleave(width, 1)
    )
    eligible = ranking.masked_fill(allowed == 0, -torch.inf)
    indices = eligible.argsort(dim=-1, descending=True, stable=True)[
        :, :topk
    ].contiguous()
    selected = weights.gather(1, indices)
    if normalize:
        selected = selected / selected.sum(-1, keepdim=True).clamp_min(1e-30)
    return selected.to(scores.dtype), indices


def expert_load(
    indices: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int64 counts and exclusive boundaries including empty experts."""
    if indices.ndim != 2 or indices.dtype != torch.long or experts <= 0:
        raise ValueError("expected [T,K] int64 choices and positive expert count")
    counts = indices.new_zeros(experts).scatter_add(
        0, indices.flatten(), torch.ones_like(indices).flatten()
    )
    return counts, torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def balance_loss(scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return the mean-probability times assignment-frequency auxiliary loss."""
    counts, _ = expert_load(indices, scores.size(1))
    return (scores.float().softmax(-1).mean(0) * counts.float()).sum() * (
        scores.size(1) / indices.numel()
    )


def balance_bias(bias: torch.Tensor, counts: torch.Tensor, step: float) -> torch.Tensor:
    """Shift selection biases toward underloaded experts without in-place writes."""
    if step < 0 or counts.shape != bias.shape:
        raise ValueError("expected matched counts and nonnegative step")
    return (bias.float() + step * (counts.float().mean() - counts.float()).sign()).to(
        bias.dtype
    )


def permute_tokens(
    states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand [T,D] states in stable expert order and return original route IDs."""
    if (
        states.ndim != 2
        or indices.ndim != 2
        or indices.size(0) != states.size(0)
        or indices.dtype != torch.long
        or indices.size(1) == 0
    ):
        raise ValueError("expected [T,D] states and [T,K] int64 experts")
    order = indices.flatten().argsort(stable=True)
    return states.index_select(0, order // indices.size(1)), order


def combine_tokens(
    outputs: torch.Tensor, order: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Restore [T,K,D] contributions and combine in FP32 using [T,K] weights."""
    if (
        outputs.ndim != 2
        or weights.ndim != 2
        or order.shape != (weights.numel(),)
        or outputs.size(0) != order.numel()
    ):
        raise ValueError("invalid routing permutation or weight count")
    restored = outputs.index_select(0, order.argsort()).unflatten(0, weights.shape)
    return (restored.float() * weights.float().unsqueeze(-1)).sum(1).to(outputs.dtype)


def expert_ffn(
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    quantized: bool = False,
) -> torch.Tensor:
    """Compute routed SwiGLU experts using [E,D,2F] and [E,F,D] projections."""
    validate_inputs(states, weights, up, down)
    if (
        indices.shape != weights.shape
        or up.ndim != 3
        or down.ndim != 3
        or up.shape != (down.size(0), states.size(-1), 2 * down.size(1))
        or down.size(-1) != states.size(-1)
    ):
        raise ValueError("invalid expert projections or routing weights")
    packed, order = permute_tokens(states, indices)
    experts = indices.flatten().index_select(0, order)
    if quantized:
        packed = dequantize(*quantize(packed))
    projected = torch.bmm(
        packed.float().unsqueeze(1), up.index_select(0, experts).float()
    ).squeeze(1)
    activated = swiglu(projected)
    if quantized:
        activated = dequantize(*quantize(activated))
    outputs = torch.bmm(
        activated.unsqueeze(1), down.index_select(0, experts).float()
    ).squeeze(1)
    return combine_tokens(outputs, order, weights).to(states.dtype)
