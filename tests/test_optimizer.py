"""Numerical tests for fused optimizer updates."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import adamw_update

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.npu.synchronize()
    tolerance = 2e-5 if actual.dtype == torch.float32 else 2e-3
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


def random_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int
) -> torch.Tensor:
    generator = torch.Generator(device="npu").manual_seed(seed)
    return torch.randn(shape, device="npu", dtype=dtype, generator=generator)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_adamw_update_matches_decoupled_reference(dtype: torch.dtype) -> None:
    parameter = random_tensor((1031,), dtype, 700)
    gradient = random_tensor(parameter.shape, dtype, 701)
    first_moment = random_tensor(parameter.shape, torch.float32, 702).abs()
    second_moment = random_tensor(parameter.shape, torch.float32, 703).abs()
    expected_parameter = parameter.float().clone()
    expected_first = first_moment.clone()
    expected_second = second_moment.clone()
    adamw_update(
        [parameter],
        [gradient],
        [first_moment],
        [second_moment],
        step=3,
        learning_rate=0.01,
        weight_decay=0.1,
    )
    expected_first.mul_(0.9).add_(gradient.float(), alpha=0.1)
    expected_second.mul_(0.999).addcmul_(
        gradient.float(), gradient.float(), value=0.001
    )
    denominator = (expected_second / (1 - 0.999**3)).sqrt() + 1e-8
    expected_parameter.mul_(1 - 0.01 * 0.1)
    expected_parameter.addcdiv_(expected_first / (1 - 0.9**3), denominator, value=-0.01)
    expected_parameter = expected_parameter.to(dtype)
    assert_close(parameter, expected_parameter)
    assert_close(first_moment, expected_first)
    assert_close(second_moment, expected_second)


def test_adamw_maximize_and_second_step() -> None:
    parameter = random_tensor((17, 33), torch.float32, 704)
    gradient = random_tensor(parameter.shape, torch.float32, 705)
    first_moment = torch.zeros_like(parameter)
    second_moment = torch.zeros_like(parameter)
    expected_parameter = parameter.clone()
    for step in (1, 2):
        adamw_update(
            [parameter],
            [gradient],
            [first_moment],
            [second_moment],
            step=step,
            maximize=True,
        )
        expected_first = first_moment.clone()
        expected_second = second_moment.clone()
        expected_parameter.mul_(1 - 1e-3 * 0.01)
        denominator = (expected_second / (1 - 0.999**step)).sqrt() + 1e-8
        expected_parameter.addcdiv_(
            expected_first / (1 - 0.9**step), denominator, value=-1e-3
        )
    assert_close(parameter, expected_parameter)
