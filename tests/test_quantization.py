"""Numerical tests for quantization.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import fp4_gemm, fp8_gemm, int8_gemm, quantized_flash_attention

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


def assert_close(
    actual: torch.Tensor, expected: torch.Tensor, tolerance: float = 0.15
) -> None:
    torch.npu.synchronize()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=tolerance, atol=tolerance
    )


def random_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int
) -> torch.Tensor:
    generator = torch.Generator(device="npu").manual_seed(seed)
    return torch.randn(shape, device="npu", dtype=dtype, generator=generator)


def test_int8_gemm_native() -> None:
    left = torch.randint(-5, 5, (4, 16), dtype=torch.int8, device="npu")
    right = torch.randint(-5, 5, (16, 8), dtype=torch.int8, device="npu")
    scale = torch.full((8,), 0.02, dtype=torch.float32, device="npu")
    actual = int8_gemm(left, right, scale)
    expected = (left.float() @ right.float()) * 0.02
    assert_close(actual, expected, tolerance=1e-2)


def test_fp8_fp4_gemm() -> None:
    left = random_tensor((3, 8), torch.bfloat16, 524)
    right = random_tensor((8, 4), torch.bfloat16, 525)
    for gemm_function, levels in ((fp8_gemm, 448.0), (fp4_gemm, 7.0)):
        left_scale = left.float().abs().amax(-1).clamp(min=1e-8) / levels
        right_scale = right.float().abs().amax(-1).clamp(min=1e-8) / levels
        left_quantized = torch.round(left.float() / left_scale.unsqueeze(-1))
        right_quantized = torch.round(right.float() / right_scale.unsqueeze(-1))
        expected = (left_quantized * left_scale.unsqueeze(-1)) @ (
            right_quantized * right_scale.unsqueeze(-1)
        )
        assert_close(gemm_function(left, right), expected, tolerance=0.2)


def test_quantized_attention() -> None:
    query = random_tensor((1, 4, 2, 16), torch.bfloat16, 526)
    key = random_tensor((1, 6, 2, 16), torch.bfloat16, 527)
    value = random_tensor((1, 6, 2, 16), torch.bfloat16, 528)
    actual = quantized_flash_attention(query, key, value, precision="fp8")
    query_scale = query.float().abs().amax(-1).clamp(min=1e-8) / 448.0
    key_scale = key.float().abs().amax(-1).clamp(min=1e-8) / 448.0
    value_scale = value.float().abs().amax(-1).clamp(min=1e-8) / 448.0
    query_normalized = query.float() / query_scale.unsqueeze(-1)
    key_normalized = key.float() / key_scale.unsqueeze(-1)
    value_normalized = value.float() / value_scale.unsqueeze(-1)
    query_dequantized = query_normalized.cpu().to(torch.float8_e4m3fn).to(query.dtype)
    key_dequantized = key_normalized.cpu().to(torch.float8_e4m3fn).to(key.dtype)
    value_dequantized = value_normalized.cpu().to(torch.float8_e4m3fn).to(value.dtype)
    query_dequantized = query_dequantized.npu() * query_scale.to(query.dtype).unsqueeze(
        -1
    )
    key_dequantized = key_dequantized.npu() * key_scale.to(key.dtype).unsqueeze(-1)
    value_dequantized = value_dequantized.npu() * value_scale.to(value.dtype).unsqueeze(
        -1
    )
    scores = query_dequantized.float().permute(0, 2, 1, 3)
    scores = scores @ key_dequantized.float().permute(0, 2, 1, 3).transpose(-1, -2)
    scores = scores * 16**-0.5
    expected = torch.softmax(scores, -1) @ value_dequantized.float().permute(0, 2, 1, 3)
    expected = expected.permute(0, 2, 1, 3)
    assert_close(actual, expected, tolerance=0.2)
