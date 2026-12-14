"""DeepSelect variable-length, tie, mask, and gradient tests."""

import pytest
import torch

from ascendkernel.api.deep_select import deep_select_topk


def check_deep_select(backend: str, device: torch.device) -> None:
    input_tensor = torch.tensor(
        [[1, 3, 3, 2, 0], [4, -1, 2, 2, 5], [1, 1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    ).requires_grad_()
    end = torch.tensor([5, 2, 0], dtype=torch.int32, device=device)
    values, indices = deep_select_topk(
        input_tensor,
        4,
        sorted=True,
        end=end,
        indices_type=torch.int64,
        idx_oob_fill_value=-1,
        value_oob_fill_value=-99,
        backend=backend,
    )
    assert indices.cpu().tolist() == [[1, 2, 3, 0], [0, 1, -1, -1], [-1, -1, -1, -1]]
    assert values is not None
    assert values[2].cpu().tolist() == [-99, -99, -99, -99]
    output_gradient = torch.randn_like(values)
    input_gradient = torch.autograd.grad(values, input_tensor, output_gradient)[0]
    reference_input = input_tensor.detach().clone().requires_grad_()
    reference_values = torch.zeros_like(values)
    reference_values[0] = reference_input[0, torch.tensor([1, 2, 3, 0])]
    reference_values[1, :2] = reference_input[1, torch.tensor([0, 1])]
    expected_gradient = torch.autograd.grad(
        reference_values, reference_input, output_gradient
    )[0]
    torch.testing.assert_close(input_gradient, expected_gradient, rtol=0, atol=0)
    if device.type == "npu":
        torch.npu.synchronize()


def test_reference_deep_select_and_gradients() -> None:
    check_deep_select("reference", torch.device("cpu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_cann_deep_select_and_gradients() -> None:
    check_deep_select("cann", torch.device("npu"))


def test_sorted_indices_offsets_and_value_skipping() -> None:
    input_tensor = torch.tensor([[2, 1, 3, 3]], dtype=torch.bfloat16)
    output_idx = torch.empty((1, 3), dtype=torch.int32)
    offset = torch.tensor([10], dtype=torch.int32)
    values, indices = deep_select_topk(
        input_tensor,
        3,
        sorted_index=True,
        indices_type=torch.int32,
        output_idx=output_idx,
        output_idx_offset=offset,
        return_value=False,
        backend="reference",
    )
    assert values is None
    assert indices is output_idx
    assert indices.tolist() == [[10, 12, 13]]


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_sorted_indices_offsets_and_value_skipping() -> None:
    input_tensor = torch.tensor([[2, 1, 3, 3]], dtype=torch.bfloat16, device="npu")
    output_idx = torch.empty((1, 3), dtype=torch.int32, device="npu")
    offset = torch.tensor([10], dtype=torch.int32, device="npu")
    values, indices = deep_select_topk(
        input_tensor,
        3,
        sorted_index=True,
        indices_type=torch.int32,
        output_idx=output_idx,
        output_idx_offset=offset,
        return_value=False,
        backend="native",
    )
    assert values is None
    assert indices is output_idx
    assert indices.cpu().tolist() == [[10, 12, 13]]
    torch.npu.synchronize()


def test_bf16_contract_rejects_int64_indices() -> None:
    input_tensor = torch.ones((1, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="int32"):
        deep_select_topk(input_tensor, 2, backend="reference")


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_cann_bf16_topk_matches_reference() -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    input_tensor = torch.randn(
        (4, 97), dtype=torch.bfloat16, device="npu", generator=generator
    )
    values, indices = deep_select_topk(
        input_tensor, 97, indices_type=torch.int32, backend="cann"
    )
    expected_values, expected_indices = deep_select_topk(
        input_tensor.cpu(), 97, indices_type=torch.int32, backend="reference"
    )
    torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(values.cpu(), expected_values, rtol=0, atol=0)
    torch.npu.synchronize()


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_blocked_topk_matches_cann() -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    input_tensor = torch.randint(
        0,
        4,
        (3, 517),
        dtype=torch.int16,
        device="npu",
        generator=generator,
    ).bfloat16()
    expected_values, expected_indices = deep_select_topk(
        input_tensor, 37, indices_type=torch.int32, backend="cann"
    )
    actual_values, actual_indices = deep_select_topk(
        input_tensor, 37, indices_type=torch.int32, backend="native", block_size=32
    )
    torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(actual_values, expected_values, rtol=0, atol=0)
    torch.npu.synchronize()


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_variable_lengths_and_gradients() -> None:
    check_deep_select("native", torch.device("npu"))


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_native_sorted_indices_and_padding() -> None:
    input_tensor = torch.tensor(
        [[2, 1, 3, 3], [4, 2, 1, 0]], dtype=torch.bfloat16, device="npu"
    )
    end = torch.tensor([4, 1], dtype=torch.int32, device="npu")
    actual_values, actual_indices = deep_select_topk(
        input_tensor,
        3,
        end=end,
        sorted_index=True,
        indices_type=torch.int32,
        backend="native",
    )
    expected_values, expected_indices = deep_select_topk(
        input_tensor.cpu(),
        3,
        end=end.cpu(),
        sorted_index=True,
        indices_type=torch.int32,
        backend="reference",
    )
    torch.testing.assert_close(actual_indices.cpu(), expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(actual_values.cpu(), expected_values, rtol=0, atol=0)
