"""Native GEMM backend backed by the existing Triton implementation."""

import torch

from ascendkernel.triton.matmul import IMPORT_ERROR, gemm_forward


class NativeGemmBackend:
    def is_available(self, device_type: str) -> bool:
        return (
            device_type == "npu"
            and IMPORT_ERROR is None
            and hasattr(torch, "npu")
            and torch.npu.is_available()
        )

    def forward(self, input_tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if min(input_tensor.shape[0], weight.shape[0]) == 0:
            return torch.empty(
                (input_tensor.shape[0], weight.shape[0]),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        if input_tensor.shape[1] == 0:
            return torch.zeros(
                (input_tensor.shape[0], weight.shape[0]),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        return gemm_forward(input_tensor, weight.T.contiguous())

    def input_gradient(
        self, output_gradient: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        if output_gradient.shape[0] == 0 or weight.shape[1] == 0:
            return torch.empty(
                (output_gradient.shape[0], weight.shape[1]),
                dtype=output_gradient.dtype,
                device=output_gradient.device,
            )
        if output_gradient.shape[1] == 0:
            return torch.zeros(
                (output_gradient.shape[0], weight.shape[1]),
                dtype=output_gradient.dtype,
                device=output_gradient.device,
            )
        return gemm_forward(output_gradient.contiguous(), weight)

    def weight_gradient(
        self, output_gradient: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        if output_gradient.shape[1] == 0 or input_tensor.shape[1] == 0:
            return torch.empty(
                (output_gradient.shape[1], input_tensor.shape[1]),
                dtype=output_gradient.dtype,
                device=output_gradient.device,
            )
        if output_gradient.shape[0] == 0:
            return torch.zeros(
                (output_gradient.shape[1], input_tensor.shape[1]),
                dtype=output_gradient.dtype,
                device=output_gradient.device,
            )
        return gemm_forward(output_gradient.T.contiguous(), input_tensor)
