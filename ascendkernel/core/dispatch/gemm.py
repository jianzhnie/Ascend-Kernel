"""Strict backend selection for the unified dense GEMM contract."""

from enum import Enum
from typing import Literal, Protocol

import torch

from ascendkernel.core.dispatch.native_gemm import NativeGemmBackend


class Backend(str, Enum):
    AUTO = "auto"
    REFERENCE = "reference"
    CANN = "cann"
    NATIVE = "native"


class GemmBackend(Protocol):
    def is_available(self, device_type: str) -> bool: ...

    def forward(
        self, input_tensor: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor: ...

    def input_gradient(
        self, output_gradient: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor: ...

    def weight_gradient(
        self, output_gradient: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor: ...


class ReferenceGemmBackend:
    def is_available(self, device_type: str) -> bool:
        return device_type == "cpu"

    def forward(self, input_tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return (input_tensor.double() @ weight.double().T).to(input_tensor.dtype)

    def input_gradient(
        self, output_gradient: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return (output_gradient.double() @ weight.double()).to(output_gradient.dtype)

    def weight_gradient(
        self, output_gradient: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        return (output_gradient.double().T @ input_tensor.double()).to(
            output_gradient.dtype
        )


class CannGemmBackend:
    def is_available(self, device_type: str) -> bool:
        if device_type != "npu" or not hasattr(torch, "npu"):
            return False
        return torch.npu.is_available()

    def forward(self, input_tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return input_tensor @ weight.T

    def input_gradient(
        self, output_gradient: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return output_gradient @ weight

    def weight_gradient(
        self, output_gradient: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        return output_gradient.T @ input_tensor


GEMM_BACKENDS: dict[Backend, GemmBackend] = {
    Backend.REFERENCE: ReferenceGemmBackend(),
    Backend.CANN: CannGemmBackend(),
    Backend.NATIVE: NativeGemmBackend(),
}


def register_gemm_backend(backend: Backend, implementation: GemmBackend) -> None:
    if backend in (Backend.AUTO, Backend.REFERENCE, Backend.CANN):
        raise ValueError(f"cannot replace built-in backend {backend.value}")
    GEMM_BACKENDS[backend] = implementation


def select_gemm_backend(
    requested: Literal["auto", "reference", "cann", "native"],
    device_type: str,
    strict: bool = True,
) -> GemmBackend:
    requested_backend = Backend(requested)
    if requested_backend == Backend.AUTO:
        candidates = (
            (Backend.CANN, Backend.NATIVE)
            if device_type == "npu"
            else (Backend.REFERENCE,)
        )
    elif requested_backend == Backend.NATIVE and not strict:
        candidates = (Backend.NATIVE, Backend.CANN)
    else:
        candidates = (requested_backend,)
    for candidate in candidates:
        implementation = GEMM_BACKENDS.get(candidate)
        if implementation is not None and implementation.is_available(device_type):
            return implementation
    raise RuntimeError(
        f"backend {requested} is unavailable for device {device_type}; "
        "no fallback occurred"
    )
