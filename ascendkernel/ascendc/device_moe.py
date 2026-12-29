"""Ascend C grouped GEMM and MoE routing compositions."""

from __future__ import annotations

from ascendkernel.ascendc.device_common import (
    core_program,
    expert_load,
    grouped_gemm,
    index_rows,
    matmul_ops,
    permute_tokens,
    torch,
    vector_ops,
)


def contiguous_grouped_gemm(
    left: torch.Tensor, right: torch.Tensor, group_row_counts: torch.Tensor
) -> torch.Tensor:
    """Run grouped projections with one Ascend C Cube launch per nonempty group."""
    return grouped_gemm(left, right, group_row_counts)


def masked_grouped_gemm(
    left: torch.Tensor, right: torch.Tensor, group_row_counts: torch.Tensor
) -> torch.Tensor:
    """Run masked grouped projections through the Ascend C grouped path."""
    return grouped_gemm(left, right, group_row_counts)


def moe_token_permute(
    hidden_states: torch.Tensor, topk_indices: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute routes with Ascend C row gather and count routes with reductions."""
    permuted, order = permute_tokens(hidden_states, topk_indices)
    counts, _ = expert_load(topk_indices, num_experts)
    return permuted, order, counts


def moe_token_unpermute(
    permuted_states: torch.Tensor,
    sorted_indices: torch.Tensor,
    topk: int,
    topk_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restore expert routes with Ascend C row gather and weighted reduction."""
    if permuted_states.ndim != 2 or sorted_indices.ndim != 1:
        raise ValueError("permuted_states must be 2D and sorted_indices must be 1D")
    if sorted_indices.numel() != permuted_states.size(0):
        raise ValueError("sorted_indices must have one entry per permuted row")
    if topk <= 0 or sorted_indices.numel() % topk:
        raise ValueError("topk must be positive and divide the permuted row count")
    if topk_weights is not None and topk_weights.shape != sorted_indices.shape:
        raise ValueError("topk_weights must match sorted_indices")
    if not torch.is_grad_enabled() or not permuted_states.requires_grad:
        token_count = sorted_indices.numel() // topk
        width = permuted_states.size(-1)
        weights = (
            torch.ones(
                sorted_indices.numel(),
                dtype=torch.float32,
                device=sorted_indices.device,
            )
            if topk_weights is None
            else topk_weights.float().contiguous()
        )
        output = torch.empty(
            (token_count, width), dtype=torch.float32, device=permuted_states.device
        )
        core_program(
            "moe_unpermute",
            sorted_indices.numel(),
            token_count,
            topk,
            width,
            int(topk_weights is not None),
        )(
            permuted_states.float().contiguous(),
            sorted_indices.to(torch.int64).contiguous(),
            weights,
            output,
        )
        return output.to(permuted_states.dtype)
    inverse_indices = torch.argsort(sorted_indices.float(), stable=True)
    token_count = sorted_indices.numel() // topk
    gathered = index_rows(permuted_states, inverse_indices).reshape(
        token_count, topk, permuted_states.size(-1)
    )
    ones = torch.ones_like(gathered[:, 0])
    if topk_weights is None:
        result = gathered[:, 0]
        for route_index in range(1, topk):
            result = vector_ops.combine(
                core_program, result, ones, gathered[:, route_index], ones
            )
        return result
    weights = topk_weights.reshape(token_count, topk, 1).to(gathered.dtype)
    result = gathered[:, 0] * weights[:, 0]
    for route_index in range(1, topk):
        result = vector_ops.combine(
            core_program,
            result,
            ones,
            gathered[:, route_index],
            weights[:, route_index],
        )
    return result


def lightning_indexer_score(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute weighted ReLU indexer scores with Ascend C Cube products."""
    score_scale = query.size(-1) ** -0.5 if scale is None else scale
    products = matmul_ops.bmm(
        core_program,
        query.flatten(1, 2).float(),
        pool_keys.float().transpose(1, 2),
    ).view(query.size(0), query.size(1), query.size(2), pool_keys.size(1))
    return (products.mul(score_scale).relu() * weights.unsqueeze(-1)).sum(2)


def moe_align_block_size(
    topk_indices: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Align expert routes to fixed blocks on the NPU."""
    sorted_experts, sorted_indices = torch.sort(topk_indices.flatten())
    padded_indices: list[torch.Tensor] = []
    padded_experts: list[torch.Tensor] = []
    for expert_id in range(int(sorted_experts.max()) + 1):
        expert_indices = sorted_indices[sorted_experts == expert_id]
        padding = (-expert_indices.numel()) % block_size
        padded_indices.append(expert_indices)
        padded_experts.append(torch.full_like(expert_indices, expert_id))
        if padding:
            padded_indices.append(
                torch.full((padding,), -1, dtype=torch.long, device=topk_indices.device)
            )
            padded_experts.append(
                torch.full(
                    (padding,), expert_id, dtype=torch.long, device=topk_indices.device
                )
            )
    return (
        torch.cat(padded_indices),
        torch.cat(padded_experts),
        sum(value.numel() for value in padded_indices),
    )


def moe_permute_with_padding(
    hidden_states: torch.Tensor, padded_indices: torch.Tensor, topk: int
) -> torch.Tensor:
    """Gather padded expert rows and zero invalid routes on the NPU."""
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        if hidden_states.ndim != 2 or padded_indices.ndim != 1:
            raise ValueError("hidden_states must be 2D and padded_indices must be 1D")
        output = torch.empty(
            (padded_indices.numel(), hidden_states.size(-1)),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        core_program(
            "moe_permute_padding",
            padded_indices.numel(),
            hidden_states.size(0),
            topk,
            hidden_states.size(-1),
        )(
            hidden_states.float().contiguous(),
            padded_indices.to(torch.int64).contiguous(),
            output,
        )
        return output.to(hidden_states.dtype)
    safe_indices = padded_indices.clamp_min(0)
    repeated = hidden_states.repeat_interleave(topk, dim=0)
    output = repeated.index_select(0, safe_indices)
    return output * (padded_indices >= 0).unsqueeze(-1).to(output.dtype)
