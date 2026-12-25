"""Input contract for dense BF16 matrix multiplication."""

from dataclasses import dataclass

import torch

from ascendkernel.core.contracts.common import is_finite


@dataclass(frozen=True, kw_only=True)
class GemmContract:
    """Validate Y = input @ weight.T without mutating either input."""

    supported_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,)

    def validate(self, input_tensor: torch.Tensor, weight: torch.Tensor) -> None:
        if input_tensor.ndim != 2 or weight.ndim != 2:
            raise ValueError("input_tensor and weight must be rank-2 tensors")
        if input_tensor.shape[1] != weight.shape[1]:
            raise ValueError("input_tensor and weight must have the same K dimension")
        if (
            input_tensor.dtype not in self.supported_dtypes
            or weight.dtype != input_tensor.dtype
        ):
            raise ValueError("input_tensor and weight must share BF16 dtype")
        if input_tensor.device != weight.device:
            raise ValueError("input_tensor and weight must be on the same device")
        if input_tensor.device.type not in ("cpu", "npu"):
            raise ValueError("input_tensor and weight must be on CPU or Ascend NPU")
        if not input_tensor.is_contiguous() or not weight.is_contiguous():
            raise ValueError(
                "input_tensor and weight must be contiguous row-major tensors"
            )
        if not is_finite(input_tensor) or not is_finite(weight):
            raise ValueError("input_tensor and weight must contain only finite values")


@dataclass(frozen=True, kw_only=True)
class GroupedGemmContract:
    """Validate packed expert inputs without changing their order or storage."""

    supported_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,)

    def validate(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> None:
        if input_tensor.ndim != 2 or weight.ndim != 3:
            raise ValueError("input_tensor must be rank 2 and weight must be rank 3")
        if weight.shape[0] == 0:
            raise ValueError("weight must contain at least one expert")
        if input_tensor.shape[1] != weight.shape[2]:
            raise ValueError("input_tensor and weight must have the same K dimension")
        if (
            input_tensor.dtype not in self.supported_dtypes
            or weight.dtype != input_tensor.dtype
        ):
            raise ValueError("input_tensor and weight must share BF16 dtype")
        if input_tensor.device != weight.device:
            raise ValueError("input_tensor and weight must be on the same device")
        if input_tensor.device.type not in ("cpu", "npu"):
            raise ValueError("input_tensor and weight must be on CPU or Ascend NPU")
        if not input_tensor.is_contiguous() or not weight.is_contiguous():
            raise ValueError("input_tensor and weight must be contiguous row-major")
        if (
            group_sizes.device.type not in ("cpu", "npu")
            or (
                group_sizes.device.type == "npu"
                and group_sizes.device != input_tensor.device
            )
            or group_sizes.dtype != torch.int64
            or group_sizes.shape != (weight.shape[0],)
        ):
            raise ValueError("group_sizes must be CPU int64 or match the input NPU")
        if (
            bool((group_sizes < 0).any())
            or int(group_sizes.sum()) != input_tensor.shape[0]
        ):
            raise ValueError("group_sizes must be non-negative and sum to total tokens")
        if not is_finite(input_tensor) or not is_finite(weight):
            raise ValueError("input_tensor and weight must contain only finite values")
