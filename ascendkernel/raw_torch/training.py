"""Eager matrix, local expert and vocabulary baselines with native autograd."""

from typing import Literal

import torch

from ascendkernel.raw_torch.vector import validate_inputs


def grouped_gemm(
    left: torch.Tensor, right: torch.Tensor, group_row_counts: torch.Tensor
) -> torch.Tensor:
    """Multiply packed [M,K] by [G,K,N] using host int64 [G] sizes, including zeros."""
    validate_inputs(left, right)
    if left.ndim != 2 or right.ndim != 3 or left.shape[1] != right.shape[1]:
        raise ValueError("expected [M,K] and [G,K,N] matrices with matching K")
    if (
        group_row_counts.device.type != "cpu"
        or group_row_counts.dtype != torch.int64
        or group_row_counts.shape != right.shape[:1]
    ):
        raise ValueError("group_row_counts must be a CPU int64 vector of length G")
    counts = group_row_counts.tolist()
    if min(counts) < 0 or sum(counts) != left.shape[0]:
        raise ValueError("group sizes must be non-negative and sum to M")
    groups = left.split(counts, dim=0)
    return torch.cat(
        [rows @ weights for rows, weights in zip(groups, right.unbind(), strict=True)]
    )


def moe_topk_route(
    scores: torch.Tensor, topk: int, *, normalize: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [T,K] weights and int64 experts for finite [T,E] logits, ties by ID."""
    validate_inputs(scores)
    if scores.ndim != 2 or not 1 <= topk <= scores.shape[1]:
        raise ValueError("expected [tokens, experts] and topk in [1, experts]")
    logits = scores.float()
    order = logits.argsort(dim=-1, descending=True, stable=True)
    indices = order[:, :topk].contiguous()
    if normalize:
        weights = logits.gather(1, indices).softmax(-1)
    else:
        weights = logits.softmax(-1).gather(1, indices)
    return weights.to(scores.dtype), indices


def selective_log_softmax(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return FP32 target log probabilities for [..., V] and int64 [...] labels."""
    validate_inputs(logits)
    if logits.ndim < 2 or labels.shape != logits.shape[:-1]:
        raise ValueError("labels must match the leading dimensions of [..., V]")
    if labels.dtype != torch.int64 or labels.device != logits.device:
        raise ValueError("labels must be int64 on the logits device")
    log_probabilities = logits.float().log_softmax(dim=-1)
    return log_probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Compute last-axis FP32 CE, returning zero for an entirely ignored batch."""
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be none, mean or sum")
    ignored = labels == ignore_index
    targets = labels.masked_fill(ignored, 0)
    losses = -selective_log_softmax(logits, targets).masked_fill(ignored, 0.0)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (~ignored).sum().clamp_min(1)


def linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Materialize FP32 logits for [..., H] states and a [V, H] vocabulary matrix."""
    validate_inputs(hidden_states, weight)
    if (
        hidden_states.ndim < 2
        or weight.ndim != 2
        or weight.shape[1] != hidden_states.shape[-1]
    ):
        raise ValueError("expected [..., H] states and [V, H] vocabulary weight")
    logits = hidden_states.float() @ weight.float().T
    return cross_entropy(logits, labels, ignore_index, reduction)
