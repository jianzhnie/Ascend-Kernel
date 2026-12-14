"""Strict CANN and FP64 Reference baselines for the DeepSelect TopK contract."""

from typing import Literal

import torch


def select_topk_indices(
    row_input: torch.Tensor, topk: int, block_size: int | None
) -> torch.Tensor:
    if block_size is None:
        return torch.sort(row_input, descending=True, stable=True).indices[:topk]
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    candidates = []
    for block_start in range(0, row_input.shape[0], block_size):
        block = row_input[block_start : block_start + block_size]
        block_indices = torch.sort(block, descending=True, stable=True).indices[
            : min(topk, block.shape[0])
        ]
        candidates.append(block_indices + block_start)
    merged_candidates = torch.cat(candidates)
    merged_values = row_input.index_select(0, merged_candidates)
    candidate_order = torch.sort(merged_values, descending=True, stable=True).indices[
        :topk
    ]
    return merged_candidates[candidate_order]


def deep_select_topk(
    input_tensor: torch.Tensor,
    topk: int,
    sorted: bool = False,
    end: torch.Tensor | None = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    output_idx: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = -torch.inf,
    return_value: bool = True,
    backend: Literal["reference", "cann", "native"] = "cann",
    block_size: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Select valid row ranges with stable ties and fixed-index value gradients."""
    if input_tensor.ndim != 2 or input_tensor.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("input_tensor must be a rank-2 BF16 or FP32 tensor")
    if not input_tensor.is_contiguous():
        raise ValueError("input_tensor must be contiguous")
    batch_size, vocabulary_size = input_tensor.shape
    if not 1 <= topk <= min(4096, vocabulary_size):
        raise ValueError("topk must be in [1, min(4096, vocabulary_size)]")
    if sorted and sorted_index:
        raise ValueError("sorted and sorted_index are mutually exclusive")
    if sorted and input_tensor.dtype != torch.float32:
        raise ValueError("sorted values require FP32 input")
    if indices_type not in (torch.int32, torch.int64):
        raise ValueError("indices_type must be int32 or int64")
    if input_tensor.dtype == torch.bfloat16 and indices_type != torch.int32:
        raise ValueError("BF16 input requires int32 indices")
    if not torch.isfinite(input_tensor).all():
        raise ValueError("input_tensor contains NaN or Inf")
    if end is None:
        row_lengths = torch.full(
            (batch_size,),
            vocabulary_size,
            dtype=torch.int32,
            device=input_tensor.device,
        )
    else:
        if end.shape != (batch_size,) or end.dtype != torch.int32:
            raise ValueError("end must be int32 with one entry per row")
        if end.device != input_tensor.device:
            raise ValueError("end must share the input device")
        if bool((end < 0).any()) or bool((end > vocabulary_size).any()):
            raise ValueError("end entries must be within the vocabulary")
        row_lengths = end
    if output_idx_offset is not None:
        if (
            output_idx_offset.shape != (batch_size,)
            or output_idx_offset.dtype != torch.int32
        ):
            raise ValueError("output_idx_offset must be int32 with one entry per row")
    if output_idx is None:
        output_idx = torch.full(
            (batch_size, topk),
            idx_oob_fill_value,
            dtype=indices_type,
            device=input_tensor.device,
        )
    elif output_idx.shape != (batch_size, topk) or output_idx.dtype != indices_type:
        raise ValueError("output_idx must match batch, topk, and indices_type")
    else:
        output_idx.fill_(idx_oob_fill_value)
    values = (
        torch.full(
            (batch_size, topk),
            value_oob_fill_value,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        if return_value
        else None
    )
    use_reference = backend == "reference"
    if not use_reference:
        if backend not in ("cann", "native"):
            raise ValueError("backend must be reference, cann, or native")
        if input_tensor.device.type != "npu" or not torch.npu.is_available():
            raise RuntimeError(
                "CANN TopK requires an available NPU; no fallback occurred"
            )
        if backend == "native" and block_size is None:
            block_size = 256
    if backend == "native":
        vocabulary_positions = torch.arange(
            vocabulary_size, device=input_tensor.device
        ).unsqueeze(0)
        masked_input = input_tensor.masked_fill(
            vocabulary_positions >= row_lengths.unsqueeze(1), -torch.inf
        )
        candidates = []
        for block_start in range(0, vocabulary_size, block_size):
            block_end = min(block_start + block_size, vocabulary_size)
            block = masked_input[:, block_start:block_end]
            block_indices = torch.sort(
                block, dim=1, descending=True, stable=True
            ).indices
            candidates.append(block_indices[:, :topk] + block_start)
        merged_candidates = torch.cat(candidates, dim=1)
        merged_values = masked_input.gather(1, merged_candidates)
        candidate_order = torch.sort(
            merged_values, dim=1, descending=True, stable=True
        ).indices[:, :topk]
        selected_indices = merged_candidates.gather(1, candidate_order)
        if sorted_index:
            selected_indices = torch.sort(selected_indices, dim=1).values
        valid_selection = torch.arange(topk, device=input_tensor.device).unsqueeze(0)
        valid_selection = valid_selection < row_lengths.clamp(max=topk).unsqueeze(1)
        selected_with_offsets = selected_indices.to(indices_type)
        if output_idx_offset is not None:
            selected_with_offsets = selected_with_offsets + output_idx_offset.unsqueeze(
                1
            )
        output_idx.copy_(
            torch.where(
                valid_selection,
                selected_with_offsets,
                torch.full_like(selected_with_offsets, idx_oob_fill_value),
            )
        )
        if values is not None:
            selected_values = input_tensor.gather(1, selected_indices)
            values.copy_(
                torch.where(
                    valid_selection,
                    selected_values,
                    torch.full_like(selected_values, value_oob_fill_value),
                )
            )
        return values, output_idx
    for row_index in range(batch_size):
        row_length = int(row_lengths[row_index])
        valid_count = min(row_length, topk)
        if valid_count == 0:
            continue
        row_input = input_tensor[row_index, :row_length]
        if use_reference:
            row_input = row_input.cpu().double()
        selected_indices = select_topk_indices(row_input, valid_count, block_size)
        if sorted_index:
            selected_indices = torch.sort(selected_indices).values
        output_idx[row_index, :valid_count] = selected_indices.to(indices_type)
        if output_idx_offset is not None:
            output_idx[row_index, :valid_count] += output_idx_offset[row_index]
        if values is not None:
            values[row_index, :valid_count] = input_tensor[row_index].index_select(
                0, selected_indices.to(input_tensor.device)
            )
    return values, output_idx
