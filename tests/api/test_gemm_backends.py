"""Tests for strict GEMM backend selection and reference semantics."""

import pytest
import torch

from ascendkernel.core.dispatch.gemm import (
    CannGemmBackend,
    NativeGemmBackend,
    select_gemm_backend,
)


def test_reference_backend_computes_hand_checked_product() -> None:
    backend = select_gemm_backend("reference", "cpu")
    input_tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    weight = torch.tensor([[5, 6], [7, 8]], dtype=torch.bfloat16)
    actual = backend.forward(input_tensor, weight)
    expected = torch.tensor([[17, 23], [39, 53]], dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_strict_cann_request_never_falls_back_to_cpu() -> None:
    with pytest.raises(RuntimeError, match="no fallback"):
        select_gemm_backend("cann", "cpu", strict=True)


def test_auto_cpu_selection_uses_reference() -> None:
    backend = select_gemm_backend("auto", "cpu")
    input_tensor = torch.ones((2, 3), dtype=torch.bfloat16)
    weight = torch.ones((4, 3), dtype=torch.bfloat16)
    assert backend.forward(input_tensor, weight).shape == (2, 4)


def test_unavailable_native_backend_fails_visibly() -> None:
    with pytest.raises(RuntimeError, match="no fallback"):
        select_gemm_backend("native", "cpu", strict=True)


def test_auto_npu_selection_prefers_measured_cann_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CannGemmBackend, "is_available", lambda self, device_type: True)
    monkeypatch.setattr(
        NativeGemmBackend, "is_available", lambda self, device_type: True
    )
    backend = select_gemm_backend("auto", "npu", strict=True)
    assert isinstance(backend, CannGemmBackend)
    assert isinstance(
        select_gemm_backend("native", "npu", strict=True), NativeGemmBackend
    )
