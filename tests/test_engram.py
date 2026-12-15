"""Engram lookup and gate gradient tests."""

import pytest
import torch

from ascendkernel.api.engram import engram_lookup
from ascendkernel.triton import engram_gate


def check_repeated_lookup_gradient(backend: str, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(42)
    table = torch.randn(
        (7, 5), dtype=torch.bfloat16, device=device, generator=generator
    )
    table.requires_grad_()
    indices = torch.tensor([[2, 2, 1], [2, 0, 1]], dtype=torch.int64, device=device)
    output = engram_lookup(table, indices, backend=backend)
    output_gradient = torch.randn_like(output)
    table_gradient = torch.autograd.grad(output, table, output_gradient)[0]
    expected_gradient = torch.zeros_like(table)
    expected_gradient.index_add_(
        0, indices.flatten(), output_gradient.reshape(-1, table.shape[1])
    )
    torch.testing.assert_close(table_gradient, expected_gradient, rtol=0, atol=0)
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_repeated_lookup_gradient() -> None:
    check_repeated_lookup_gradient("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_repeated_lookup_gradient(backend: str) -> None:
    check_repeated_lookup_gradient(backend, torch.device("npu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_empty_lookup_gradient() -> None:
    table = torch.randn((3, 5), dtype=torch.bfloat16, device="npu").requires_grad_()
    indices = torch.empty((0, 2), dtype=torch.int64, device="npu")
    output = engram_lookup(table, indices, backend="native")
    gradient = torch.autograd.grad(output.sum(), table)[0]
    assert output.shape == (0, 2, 5)
    torch.testing.assert_close(gradient, torch.zeros_like(table), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_engram_gate_gradients() -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    hidden_states = torch.randn(
        (3, 2, 8), dtype=torch.float32, device="npu", generator=generator
    ).requires_grad_()
    kv = torch.randn(
        (3, 3, 8), dtype=torch.float32, device="npu", generator=generator
    ).requires_grad_()
    weight = torch.randn(
        (2, 8), dtype=torch.float32, device="npu", generator=generator
    ).requires_grad_()
    actual = engram_gate(hidden_states, kv, weight)
    gradient = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(
        actual, (hidden_states, kv, weight), gradient
    )
    reciprocal_x = torch.rsqrt(hidden_states.square().mean(-1) + 1e-6)
    reciprocal_key = torch.rsqrt(kv[:, :2].square().mean(-1) + 1e-6)
    raw_dot = (hidden_states * weight * kv[:, :2]).sum(-1)
    normalized = raw_dot * reciprocal_x * reciprocal_key / 8**0.5
    gate = torch.sigmoid(normalized.sign() * normalized.abs().clamp(min=1e-6).sqrt())
    expected = hidden_states + gate.unsqueeze(-1) * kv[:, 2].unsqueeze(1)
    expected_gradients = torch.autograd.grad(
        expected, (hidden_states, kv, weight), gradient
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient, expected_gradient, rtol=1e-4, atol=1e-4
        )
