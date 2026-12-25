"""Reference, CANN, and Native backends for M-grouped BF16 GEMM."""

from typing import Literal, Protocol

import torch

from ascendkernel.core.dispatch.native_gemm import NativeGemmBackend
from ascendkernel.triton.matmul import (
    grouped_gemm_forward_validated,
    grouped_gemm_weight_backward,
)


class GroupedGemmBackend(Protocol):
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


class ReferenceGroupedGemmBackend:
    def is_available(self, device_type: str) -> bool:
        return device_type == "cpu"

    def forward(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        outputs = []
        row_start = 0
        for expert_index, row_count in enumerate(group_sizes.tolist()):
            row_end = row_start + row_count
            outputs.append(
                (
                    input_tensor[row_start:row_end].double()
                    @ weight[expert_index].double().T
                ).to(input_tensor.dtype)
            )
            row_start = row_end
        return torch.cat(outputs)

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        input_gradients = []
        row_start = 0
        for expert_index, row_count in enumerate(group_sizes.tolist()):
            row_end = row_start + row_count
            input_gradients.append(
                (
                    output_gradient[row_start:row_end].double()
                    @ weight[expert_index].double()
                ).to(output_gradient.dtype)
            )
            row_start = row_end
        return torch.cat(input_gradients)

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        weight_gradients = []
        row_start = 0
        for row_count in group_sizes.tolist():
            row_end = row_start + row_count
            weight_gradients.append(
                (
                    output_gradient[row_start:row_end].double().T
                    @ input_tensor[row_start:row_end].double()
                ).to(output_gradient.dtype)
            )
            row_start = row_end
        return torch.stack(weight_gradients)


class CannGroupedGemmBackend:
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
        if input_tensor.shape[0] == 0:
            return input_tensor.new_empty((0, weight.shape[1]))
        if input_tensor.shape[1] == 0:
            return input_tensor.new_zeros((input_tensor.shape[0], weight.shape[1]))
        import torch_npu

        return torch_npu.npu_grouped_matmul(
            [input_tensor],
            [weight.transpose(1, 2)],
            group_list=group_sizes.cumsum(0).to(input_tensor.device),
            split_item=2,
            group_type=0,
        )[0]

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if output_gradient.shape[0] == 0:
            return output_gradient.new_empty((0, weight.shape[2]))
        if output_gradient.shape[1] == 0:
            return output_gradient.new_zeros(
                (output_gradient.shape[0], weight.shape[2])
            )
        import torch_npu

        return torch_npu.npu_grouped_matmul(
            [output_gradient],
            [weight],
            group_list=group_sizes.cumsum(0).to(output_gradient.device),
            split_item=2,
            group_type=0,
        )[0]

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if output_gradient.shape[1] == 0 or input_tensor.shape[1] == 0:
            return output_gradient.new_zeros(
                (group_sizes.numel(), output_gradient.shape[1], input_tensor.shape[1])
            )
        import torch_npu

        weight_gradients = []
        row_start = 0
        for row_count in group_sizes.tolist():
            row_end = row_start + row_count
            if row_count == 0:
                weight_gradients.append(
                    output_gradient.new_zeros(
                        (output_gradient.shape[1], input_tensor.shape[1])
                    )
                )
            else:
                transposed_gradient = output_gradient.new_empty(
                    (output_gradient.shape[1], row_count)
                )
                transposed_gradient.copy_(output_gradient[row_start:row_end].T)
                weight_gradients.append(
                    torch_npu.npu_grouped_matmul(
                        [transposed_gradient],
                        [input_tensor[row_start:row_end]],
                        group_list=None,
                        split_item=0,
                        group_type=-1,
                    )[0]
                )
            row_start = row_end
        return torch.stack(weight_gradients)


class NativeGroupedGemmBackend:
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
        if min(input_tensor.shape[0], input_tensor.shape[1], weight.shape[1]) != 0:
            return grouped_gemm_forward_validated(
                input_tensor, weight.transpose(1, 2).contiguous(), group_sizes
            )
        outputs = []
        row_start = 0
        for expert_index, row_count in enumerate(group_sizes.tolist()):
            row_end = row_start + row_count
            outputs.append(
                self.dense_backend.forward(
                    input_tensor[row_start:row_end], weight[expert_index]
                )
            )
            row_start = row_end
        return torch.cat(outputs)

    def input_gradient(
        self,
        output_gradient: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if (
            min(output_gradient.shape[0], output_gradient.shape[1], weight.shape[2])
            != 0
        ):
            return grouped_gemm_forward_validated(
                output_gradient.contiguous(), weight, group_sizes
            )
        input_gradients = []
        row_start = 0
        for expert_index, row_count in enumerate(group_sizes.tolist()):
            row_end = row_start + row_count
            input_gradients.append(
                self.dense_backend.input_gradient(
                    output_gradient[row_start:row_end], weight[expert_index]
                )
            )
            row_start = row_end
        return torch.cat(input_gradients)

    def weight_gradient(
        self,
        output_gradient: torch.Tensor,
        input_tensor: torch.Tensor,
        group_sizes: torch.Tensor,
    ) -> torch.Tensor:
        if (
            min(
                output_gradient.shape[0],
                output_gradient.shape[1],
                input_tensor.shape[1],
            )
            == 0
        ):
            return output_gradient.new_zeros(
                (group_sizes.numel(), output_gradient.shape[1], input_tensor.shape[1])
            )
        weight_gradient = output_gradient.new_empty(
            (group_sizes.numel(), output_gradient.shape[1], input_tensor.shape[1])
        )
        return grouped_gemm_weight_backward(
            output_gradient.contiguous(), input_tensor, weight_gradient, group_sizes
        )


def select_grouped_gemm_backend(
    requested: Literal["auto", "reference", "cann", "native"],
    device_type: str,
    strict: bool,
) -> GroupedGemmBackend:
    reference_backend = ReferenceGroupedGemmBackend()
    cann_backend = CannGroupedGemmBackend()
    native_backend = NativeGroupedGemmBackend()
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
