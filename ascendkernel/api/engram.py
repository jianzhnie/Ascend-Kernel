"""Differentiable Engram table lookup with repeated-index gradient accumulation."""

from typing import Literal

import torch


def engram_lookup(
    table: torch.Tensor,
    indices: torch.Tensor,
    backend: Literal["reference", "cann", "native"] = "cann",
) -> torch.Tensor:
    """Gather BF16 rows and accumulate repeated indices in Embedding backward."""
    if table.ndim != 2 or table.dtype != torch.bfloat16:
        raise ValueError("table must be a rank-2 BF16 tensor")
    if not table.is_contiguous():
        raise ValueError("table must be contiguous")
    if indices.dtype != torch.int64 or indices.device != table.device:
        raise ValueError("indices must be int64 and share the table device")
    if indices.numel() and (
        int(indices.min()) < 0 or int(indices.max()) >= table.shape[0]
    ):
        raise ValueError("indices are outside the table")
    if backend == "reference":
        return (table.cpu().double()[indices.cpu()]).bfloat16()
    if backend not in ("cann", "native"):
        raise ValueError("backend must be reference, cann, or native")
    if table.device.type != "npu" or not torch.npu.is_available():
        raise RuntimeError("NPU Engram lookup requires an NPU; no fallback occurred")
    if backend == "native":
        from ascendkernel.triton.engram_lookup import engram_lookup_native

        return engram_lookup_native(table, indices)
    return table.index_select(0, indices.flatten()).reshape(
        *indices.shape, table.shape[1]
    )
