"""Speculative decoding, grammar masks, and LoRA inference helpers."""

from __future__ import annotations

from ascendkernel.triton.attention import flash_attention
from ascendkernel.triton.normalization import require_backend

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


def build_tree_attention_mask(parent_indices: torch.Tensor) -> torch.Tensor:
    """Build a node-by-node ancestor mask from parent indices with root -1."""
    require_backend()
    if parent_indices.ndim != 1:
        raise ValueError("parent_indices must be [nodes]")
    node_count = parent_indices.numel()
    mask = torch.zeros(
        (node_count, node_count), dtype=torch.bool, device=parent_indices.device
    )
    for node_index in range(node_count):
        current = node_index
        while current >= 0:
            mask[node_index, current] = True
            current = int(parent_indices[current])
    return mask


def tree_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    parent_indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Apply tree-structured causal attention."""
    require_backend()
    if query.shape[0] != 1:
        raise ValueError("tree_attention currently supports one tree per call")
    mask = build_tree_attention_mask(parent_indices).unsqueeze(0)
    return flash_attention(query, key, value, scale=scale, attention_mask=mask)


def speculative_verify(
    draft_tokens: torch.Tensor, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept the longest matching prefix and return the first target correction."""
    require_backend()
    if draft_tokens.shape != target_tokens.shape:
        raise ValueError("draft and target tokens must have identical shapes")
    matches = draft_tokens == target_tokens
    mismatch = (~matches).to(torch.int8).argmax(dim=-1)
    accepted = torch.where(matches.all(dim=-1), draft_tokens.shape[-1], mismatch)
    correction = target_tokens.gather(
        -1, mismatch.clamp(max=target_tokens.shape[-1] - 1).unsqueeze(-1)
    ).squeeze(-1)
    return accepted, correction


def apply_grammar_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
    """Mask disallowed tokens using a boolean or packed int32 grammar bitmask."""
    require_backend()
    if bitmask.dtype == torch.bool:
        if bitmask.shape != logits.shape:
            raise ValueError("boolean bitmask must match logits")
        return logits.masked_fill(~bitmask, float("-inf"))
    if bitmask.dtype != torch.int32:
        raise ValueError("bitmask must be bool or int32")
    bits = torch.arange(32, device=logits.device, dtype=torch.int32)
    allowed = (bitmask.unsqueeze(-1) >> bits) & 1
    allowed = allowed.to(torch.bool).reshape(bitmask.shape[0], -1)
    allowed = allowed[..., : logits.shape[-1]]
    return logits.masked_fill(~allowed, float("-inf"))


def lora_gather(
    hidden_states: torch.Tensor, token_indices: torch.Tensor
) -> torch.Tensor:
    """Gather rows selected for a LoRA adapter."""
    require_backend()
    return hidden_states.index_select(0, token_indices)


def lora_scatter(
    lora_output: torch.Tensor, token_indices: torch.Tensor, total_tokens: int
) -> torch.Tensor:
    """Scatter-add adapter outputs into a [total_tokens,D] tensor."""
    require_backend()
    output = torch.zeros(
        (total_tokens, lora_output.shape[-1]),
        dtype=lora_output.dtype,
        device=lora_output.device,
    )
    return output.index_add_(0, token_indices, lora_output)


def apply_lora(
    hidden_states: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    adapter_indices: torch.Tensor,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Apply low-rank LoRA updates for each adapter index."""
    require_backend()
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("left and right must be [adapters,D,R] and [adapters,R,D]")
    if left.shape[0] != right.shape[0]:
        raise ValueError("left and right adapter counts must match")
    if adapter_indices.numel() > 0:
        if (
            int(adapter_indices.min()) < 0
            or int(adapter_indices.max()) >= left.shape[0]
        ):
            raise ValueError("adapter_indices contains an out-of-range adapter")
    if left.shape[1] != hidden_states.shape[-1] or left.shape[2] != right.shape[1]:
        raise ValueError("LoRA dimensions are incompatible")
    output = torch.zeros_like(hidden_states)
    for adapter_index in range(left.shape[0]):
        selected = hidden_states[adapter_indices == adapter_index]
        if selected.numel() == 0:
            continue
        update = selected @ left[adapter_index] @ right[adapter_index] * scaling
        output[adapter_indices == adapter_index] = update
    return output
