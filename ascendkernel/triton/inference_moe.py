"""MoE inference layouts and fused RoPE cache update."""

from ascendkernel.triton.kv_cache import write_paged_kv_cache
from ascendkernel.triton.matmul import grouped_gemm
from ascendkernel.triton.normalization import require_backend
from ascendkernel.triton.rope import rotary_position_embedding_qk

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def contiguous_grouped_gemm(
    left: "torch.Tensor",
    right: "torch.Tensor",
    group_row_counts: "torch.Tensor",
) -> "torch.Tensor":
    """Run the contiguous M-axis Grouped GEMM contract without padding."""
    require_backend()
    return grouped_gemm(left, right, group_row_counts)


def masked_grouped_gemm(
    left: "torch.Tensor",
    right: "torch.Tensor",
    group_row_counts: "torch.Tensor",
) -> "torch.Tensor":
    """Run padded [G,max_rows,K] Grouped GEMM and zero invalid rows."""
    require_backend()
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("left and right must be 3D")
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[1]:
        raise ValueError("group, K, and N dimensions must match")
    group_count, maximum_rows, reduction_size = left.shape
    output = grouped_gemm(
        left.reshape(group_count * maximum_rows, reduction_size),
        right,
        torch.full(
            (group_count,),
            maximum_rows,
            dtype=torch.int64,
            device=left.device,
        ),
    ).reshape(group_count, maximum_rows, right.shape[-1])
    valid_mask = torch.arange(maximum_rows, device=left.device).unsqueeze(0)
    valid_mask = valid_mask < group_row_counts.to(left.device).unsqueeze(1)
    return output * valid_mask.unsqueeze(-1).to(output.dtype)


def moe_align_block_size(
    topk_indices: "torch.Tensor", block_size: int
) -> tuple["torch.Tensor", "torch.Tensor", int]:
    """Align sorted token-expert pairs and return padded indices and expert IDs.

    Padding entries use -1. The third result is the padded row count.
    """
    require_backend()
    if topk_indices.ndim != 2 or block_size <= 0:
        raise ValueError("topk_indices must be [tokens,topk] and block_size positive")
    sorted_experts, sorted_indices = torch.sort(topk_indices.flatten())
    padded_indices = []
    padded_experts = []
    for expert_id in range(int(sorted_experts.max()) + 1):
        expert_indices = sorted_indices[sorted_experts == expert_id]
        padding = (-expert_indices.numel()) % block_size
        padded_indices.append(expert_indices)
        padded_experts.append(
            torch.full(
                (expert_indices.numel(),),
                expert_id,
                dtype=torch.int64,
                device=topk_indices.device,
            )
        )
        if padding:
            padded_indices.append(
                torch.full(
                    (padding,), -1, dtype=torch.int64, device=topk_indices.device
                )
            )
            padded_experts.append(
                torch.full(
                    (padding,), expert_id, dtype=torch.int64, device=topk_indices.device
                )
            )
    return (
        torch.cat(padded_indices),
        torch.cat(padded_experts),
        sum(indices.numel() for indices in padded_indices),
    )


def moe_permute_with_padding(
    hidden_states: "torch.Tensor", padded_indices: "torch.Tensor", topk: int
) -> "torch.Tensor":
    """Gather aligned rows and map -1 padding to zero vectors."""
    require_backend()
    valid_mask = padded_indices >= 0
    safe_indices = padded_indices.clamp(min=0)
    repeated = hidden_states.repeat_interleave(topk, dim=0)
    gather_weights = torch.nn.functional.one_hot(
        safe_indices, num_classes=repeated.shape[0]
    ).to(repeated.dtype)
    output = gather_weights @ repeated
    return output * valid_mask.unsqueeze(-1).to(output.dtype)


def rotary_qk_cache_update(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    cosine: "torch.Tensor",
    sine: "torch.Tensor",
    key_cache: "torch.Tensor",
    value_cache: "torch.Tensor",
    block_table: "torch.Tensor",
    positions: "torch.Tensor",
    interleaved: bool = False,
    rotary_dimension: int | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Apply RoPE to Q/K, update paged KV, and return Q and new caches."""
    require_backend()
    rotated_query, rotated_key = rotary_position_embedding_qk(
        query, key, cosine, sine, interleaved, rotary_dimension
    )
    updated_key_cache, updated_value_cache = write_paged_kv_cache(
        key_cache,
        value_cache,
        rotated_key,
        value,
        block_table,
        positions,
    )
    return rotated_query, updated_key_cache, updated_value_cache
