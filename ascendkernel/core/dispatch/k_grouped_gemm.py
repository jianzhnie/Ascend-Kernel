"""Reference, CANN, and Native backends for K-grouped BF16 GEMM."""

from typing import Literal, Protocol

import torch

from ascendkernel.core.dispatch.native_gemm import NativeGemmBackend
from ascendkernel.triton.k_grouped_gemm import (
    k_grouped_gemm_forward,
    k_grouped_gemm_input_backward,
    k_grouped_gemm_weight_backward,
)


class KGroupedGemmBackend(Protocol):
    def is_available(self, device_type: str) -> bool: ...

    def forward(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor: ...

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor: ...

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor: ...


class ReferenceKGroupedGemmBackend:
    def is_available(self, device_type: str) -> bool:
        return device_type == "cpu"

    def forward(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        outputs = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            outputs.append(
                (
                    input_tensor[:, column_start:column_end].double()
                    @ weight[expert_index, :column_count].double()
                ).to(input_tensor.dtype)
            )
            column_start = column_end
        return torch.stack(outputs)

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        input_gradients = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            input_gradients.append(
                (
                    output_gradient[expert_index].double()
                    @ weight[expert_index, :column_count].double().T
                ).to(output_gradient.dtype)
            )
            column_start = column_end
        return torch.cat(input_gradients, dim=1)

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        weight_gradient = output_gradient.new_zeros(
            (
                group_sizes.numel(),
                max(group_sizes.tolist(), default=0),
                output_gradient.shape[2],
            )
        )
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            weight_gradient[expert_index, :column_count] = (
                input_tensor[:, column_start:column_end].double().T
                @ output_gradient[expert_index].double()
            ).to(output_gradient.dtype)
            column_start = column_end
        return weight_gradient


class CannKGroupedGemmBackend:
    def is_available(self, device_type: str) -> bool:
        if device_type != "npu" or not hasattr(torch, "npu"):
            return False
        return torch.npu.is_available()

    def forward(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        outputs = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            outputs.append(
                input_tensor[:, column_start:column_end]
                @ weight[expert_index, :column_count]
            )
            column_start = column_end
        return torch.stack(outputs)

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        input_gradients = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            input_gradients.append(
                output_gradient[expert_index] @ weight[expert_index, :column_count].T
            )
            column_start = column_end
        return torch.cat(input_gradients, dim=1)

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        weight_gradient = output_gradient.new_zeros(
            (
                group_sizes.numel(),
                max(group_sizes.tolist(), default=0),
                output_gradient.shape[2],
            )
        )
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            weight_gradient[expert_index, :column_count] = (
                input_tensor[:, column_start:column_end].T
                @ output_gradient[expert_index]
            )
            column_start = column_end
        return weight_gradient


class NativeKGroupedGemmBackend:
    def __init__(self) -> None:
        self.dense_backend = NativeGemmBackend()

    def is_available(self, device_type: str) -> bool:
        return self.dense_backend.is_available(device_type)

    def forward(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if min(input_tensor.shape[0], weight.shape[2], int(group_sizes.sum())) != 0:
            return k_grouped_gemm_forward(input_tensor, weight, group_sizes)
        outputs = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            outputs.append(
                self.dense_backend.forward(
                    input_tensor[:, column_start:column_end].contiguous(),
                    weight[expert_index, :column_count].T.contiguous(),
                )
            )
            column_start = column_end
        return torch.stack(outputs)

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if (
            min(
                output_gradient.shape[0],
                output_gradient.shape[1],
                output_gradient.shape[2],
                int(group_sizes.sum()),
            )
            != 0
        ):
            return k_grouped_gemm_input_backward(
                output_gradient.contiguous(), weight, group_sizes
            )
        input_gradients = []
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            input_gradients.append(
                self.dense_backend.input_gradient(
                    output_gradient[expert_index],
                    weight[expert_index, :column_count].T.contiguous(),
                )
            )
            column_start = column_end
        return torch.cat(input_gradients, dim=1)

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if (
            min(
                output_gradient.shape[1],
                output_gradient.shape[2],
                int(group_sizes.sum()),
            )
            != 0
        ):
            return k_grouped_gemm_weight_backward(
                input_tensor, output_gradient.contiguous(), group_sizes
            )
        weight_gradient = output_gradient.new_zeros(
            (
                group_sizes.numel(),
                max(group_sizes.tolist(), default=0),
                output_gradient.shape[2],
            )
        )
        column_start = 0
        for expert_index, column_count in enumerate(group_sizes.tolist()):
            column_end = column_start + column_count
            weight_gradient[expert_index, :column_count] = (
                self.dense_backend.weight_gradient(
                    output_gradient[expert_index],
                    input_tensor[:, column_start:column_end].contiguous(),
                ).T.contiguous()
            )
            column_start = column_end
        return weight_gradient


def select_k_grouped_gemm_backend(
    requested: Literal["auto", "reference", "cann", "native"],
    device_type: str,
    strict: bool,
) -> KGroupedGemmBackend:
    reference_backend = ReferenceKGroupedGemmBackend()
    cann_backend = CannKGroupedGemmBackend()
    native_backend = NativeKGroupedGemmBackend()
    candidates = {
        "reference": (reference_backend,),
        "cann": (cann_backend,),
        "native": (native_backend,) if strict else (native_backend, cann_backend),
        "auto": (cann_backend, native_backend)
        if device_type == "npu"
        else (reference_backend,),
    }[requested]
    for backend in candidates:
        if backend.is_available(device_type):
            return backend
    raise RuntimeError(
        f"backend {requested} is unavailable for device {device_type}; "
        "no fallback occurred"
    )
