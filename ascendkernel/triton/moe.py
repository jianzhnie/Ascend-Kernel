"""Token routing and weighted combination for local MoE layers."""

from __future__ import annotations

from ascendkernel.triton.normalization import require_backend

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def validate_routing_inputs(
    hidden_states: torch.Tensor, topk_indices: torch.Tensor, num_experts: int
) -> None:
    if hidden_states.ndim != 2 or topk_indices.ndim != 2:
        raise ValueError("hidden_states and topk_indices must be 2D")
    if hidden_states.shape[0] != topk_indices.shape[0]:
        raise ValueError("topk_indices must have one row per token")
    if hidden_states.device.type != "npu" or not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous and on an Ascend NPU")
    if topk_indices.dtype != torch.int64 or topk_indices.device != hidden_states.device:
        raise ValueError("topk_indices must be int64 and on the hidden states' NPU")
    if not topk_indices.is_contiguous():
        raise ValueError("topk_indices must be contiguous")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if topk_indices.numel() == 0 or hidden_states.shape[1] == 0:
        raise ValueError("token and hidden dimensions must be non-empty")
    if int(topk_indices.min()) < 0 or int(topk_indices.max()) >= num_experts:
        raise ValueError("topk_indices contains an out-of-range expert")


def moe_token_permute(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort token-expert pairs by expert and return states, indices, and counts.

    The gather and its scatter-add backward use native NPU tensor operations.
    """
    require_backend()
    validate_routing_inputs(hidden_states, topk_indices, num_experts)
    sorted_experts, sorted_indices = torch.sort(
        topk_indices.flatten().float(), stable=True
    )
    expert_row_counts = torch.bincount(sorted_experts.long(), minlength=num_experts)
    repeated_states = hidden_states.repeat_interleave(topk_indices.shape[1], dim=0)
    permuted_states = repeated_states.index_select(0, sorted_indices)
    return permuted_states, sorted_indices, expert_row_counts


def moe_token_unpermute(
    permuted_states: torch.Tensor,
    sorted_indices: torch.Tensor,
    topk: int,
    topk_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restore token order and optionally combine expert outputs by TopK weights."""
    require_backend()
    if permuted_states.ndim != 2 or sorted_indices.ndim != 1:
        raise ValueError("permuted_states must be 2D and sorted_indices must be 1D")
    if sorted_indices.numel() != permuted_states.shape[0]:
        raise ValueError("sorted_indices must have one entry per permuted row")
    if topk <= 0 or sorted_indices.numel() % topk != 0:
        raise ValueError("topk must be positive and divide the permuted row count")
    if permuted_states.device.type != "npu" or not permuted_states.is_contiguous():
        raise ValueError("permuted_states must be contiguous and on an Ascend NPU")
    if (
        sorted_indices.dtype != torch.int64
        or sorted_indices.device != permuted_states.device
    ):
        raise ValueError("sorted_indices must be int64 and on the permuted states' NPU")
    if topk_weights is not None:
        if topk_weights.shape != sorted_indices.shape:
            raise ValueError("topk_weights must match sorted_indices")
        if topk_weights.device != permuted_states.device:
            raise ValueError("topk_weights must be on the permuted states' NPU")
        if not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous")
    inverse_indices = torch.argsort(sorted_indices.float(), stable=True)
    token_count = sorted_indices.numel() // topk
    hidden_size = permuted_states.shape[-1]
    gathered = permuted_states.index_select(0, inverse_indices)
    gathered = gathered.reshape(token_count, topk, hidden_size)
    if topk_weights is not None:
        gathered = gathered * topk_weights.reshape(token_count, topk, 1)
    return gathered.sum(dim=1)
