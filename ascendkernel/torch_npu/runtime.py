"""Lazy access to the Ascend extension. No device initialization on import."""

from importlib import import_module
from types import ModuleType

import torch

HALF = (torch.float16, torch.bfloat16)
FLOAT = (*HALF, torch.float32)


def backend(
    first: torch.Tensor, *others: torch.Tensor, dtypes: tuple[torch.dtype, ...] = FLOAT
) -> ModuleType:
    """Reject incompatible devices and formats before an operator is launched."""
    if first.device.type != "npu":
        raise ValueError("torch-npu operators require Ascend NPU tensors")
    if first.dtype not in dtypes:
        raise ValueError(f"expected one of {dtypes}, got {first.dtype}")
    for tensor in (first, *others):
        if tensor.device != first.device or tensor.dtype != first.dtype:
            raise ValueError("inputs must share dtype and NPU device")
        if tensor.layout != torch.strided or tensor.numel() == 0:
            raise ValueError("expected nonempty dense tensors")
    try:
        return import_module("torch_npu")
    except ImportError as error:
        raise RuntimeError("torch_npu is required by the native backend") from error


def require_indices(values: torch.Tensor, indices: torch.Tensor) -> None:
    if indices.device != values.device or indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("expected integer indices on the input device")
