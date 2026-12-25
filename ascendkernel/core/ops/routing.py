"""Stable two-expert routing, grouped projections and token sampling."""

from __future__ import annotations

from ascendkernel.core.ops.matmul import grouped_gemm
from ascendkernel.core.ops.normalization import rows, softmax
from ascendkernel.core.ops.vector import activation, combine, index_rows, point
from ascendkernel.core.runtime import Program, torch, validate


def route_two(
    program: Program,
    scores: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select two experts, resolving ties by ID, optionally from two of four pairs."""
    validate(scores)
    if scores.ndim != 2 or not 2 <= scores.size(1) <= 2048:
        raise ValueError("expected [tokens,2..2048] scores")
    if bias is None:
        probability = softmax(program, scores)
        ranking = scores
    else:
        validate(scores, bias)
        if scores.size(1) != 8 or bias.shape != (8,):
            raise ValueError("group routing expects eight experts")
        probability = point(program, scores, "sigmoid")
        ranking = probability + bias.float()
        groups = ranking.reshape(-1, 4, 2).sum(-1)
        selected = groups.argsort(dim=-1, descending=True, stable=True)[:, :2]
        eligible = torch.zeros_like(groups).scatter_(1, selected, 1)
        ranking = ranking.masked_fill(
            eligible.repeat_interleave(2, -1) == 0, -torch.inf
        )
    indices = ranking.argsort(dim=-1, descending=True, stable=True)[:, :2].contiguous()
    weights = probability.gather(1, indices)
    if normalize or bias is not None:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
    return weights.to(scores.dtype), indices


def expert_load(
    program: Program, indices: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count up to 2048 valid route IDs per histogram and prefix the int64 counts."""
    if (
        indices.dtype != torch.long
        or indices.device.type != "npu"
        or indices.ndim != 2
        or not 1 <= indices.numel() <= 2048
        or experts <= 0
    ):
        raise ValueError("expected 1..2048 NPU int64 routes")
    owners = torch.arange(experts, device=indices.device)
    matches = owners[:, None] == indices.reshape(1, -1)
    counts = rows(program, matches.float(), "sum").flatten().long()
    return counts, torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def permute_tokens(
    program: Program, states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [tokens,width] into stable expert order and return the route permutation."""
    if (
        indices.ndim != 2
        or indices.size(0) != states.size(0)
        or indices.dtype != torch.long
        or not indices.size(1)
    ):
        raise ValueError("expected [tokens,choices] expert IDs")
    order = indices.flatten().argsort(stable=True)
    return index_rows(program, states, order // indices.size(1)), order


def combine_tokens(
    program: Program, outputs: torch.Tensor, order: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Restore two routes per token and reduce their weighted vectors in FP32."""
    validate(outputs, weights)
    if (
        weights.ndim != 2
        or weights.size(1) != 2
        or order.shape != (weights.numel(),)
        or outputs.size(0) != weights.numel()
    ):
        raise ValueError("expected two weighted routes per output")
    restored = index_rows(program, outputs, order.argsort())
    return combine(
        program, restored[::2], weights[:, :1], restored[1::2], weights[:, 1:]
    ).to(outputs.dtype)


def expert_ffn(
    program: Program,
    states: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Local grouped two-layer expert projections and Top-2 reduction."""
    packed, order = permute_tokens(program, states, indices)
    counts, _ = expert_load(program, indices, up.size(0))
    projected = grouped_gemm(program, packed.float(), up.float(), counts)
    outputs = grouped_gemm(
        program, activation(program, projected, "swiglu"), down.float(), counts
    )
    return combine_tokens(program, outputs, order, weights.float()).to(states.dtype)


def topk_topp(
    program: Program, logits: torch.Tensor, topk: int, topp: float
) -> torch.Tensor:
    """Keep the first token crossing the nucleus threshold in stable top-k order."""
    validate(logits)
    if logits.ndim != 2 or not 1 <= topk <= logits.size(1) or not 0 < topp <= 1:
        raise ValueError("invalid top-k or probability")
    indices = logits.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    probability = softmax(program, logits.gather(1, indices))
    kept = probability * (probability.cumsum(-1) - probability < topp)
    return torch.zeros_like(logits, dtype=torch.float32).scatter_(
        1, indices, kept / kept.sum(-1, keepdim=True)
    )
