"""BF16 TopK expert routing with deterministic ties and value gradients."""

from typing import Literal

import torch


def routing_reference(
    scores: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = torch.softmax(scores.cpu().double(), dim=-1)
    sorted_probabilities, sorted_indices = torch.sort(
        probabilities, dim=-1, descending=True, stable=True
    )
    return (
        sorted_probabilities[..., :topk].bfloat16().contiguous(),
        sorted_indices[..., :topk].contiguous(),
    )


def moe_topk_route(
    scores: torch.Tensor,
    topk: int,
    backend: Literal["reference", "cann"] = "cann",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return softmax weights and lower-index-first expert IDs for tied scores."""
    if scores.ndim != 2 or scores.dtype != torch.bfloat16:
        raise ValueError("scores must be a rank-2 BF16 tensor")
    if not scores.is_contiguous():
        raise ValueError("scores must be contiguous")
    if scores.shape[1] == 0 or not 1 <= topk <= scores.shape[1]:
        raise ValueError("topk must be in [1, expert_count]")
    if not torch.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    if backend == "reference":
        return routing_reference(scores, topk)
    if backend != "cann":
        raise ValueError("backend must be reference or cann")
    if scores.device.type != "npu" or not torch.npu.is_available():
        raise RuntimeError(
            "CANN routing requires an available NPU; no fallback occurred"
        )
    probabilities = torch.softmax(scores.float(), dim=-1)
    sorted_probabilities, sorted_indices = torch.sort(
        probabilities, dim=-1, descending=True, stable=True
    )
    return (
        sorted_probabilities[:, :topk].to(scores.dtype).contiguous(),
        sorted_indices[:, :topk].contiguous(),
    )
