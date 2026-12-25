"""Exercise first and cached inference launches on different streams."""

import shutil
from importlib.util import find_spec

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from validation.ascendc import candidates as ascendc
from validation.tilelang_ascend import candidates as tilelang
from validation.triton_ascend import candidates as triton

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]


@pytest.fixture(params=["triton", "tilelang", "ascendc"])
def operations(request, dtype):
    backend = request.param
    if backend == "triton":
        pytest.importorskip("triton")
        return {name: item[1] for name, item in triton(dtype).items()}
    if backend == "tilelang":
        if find_spec("tilelang") is None:
            pytest.skip("requires TileLang-Ascend")
        return tilelang(dtype)
    if not shutil.which("bisheng"):
        pytest.skip("requires CANN compiler")
    return ascendc(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 67, 512, 768, 4096, 4097])
def test_packed_inference(operations, dtype, width):
    generator = torch.Generator().manual_seed(43)
    for stream in (torch.npu.current_stream(), torch.npu.Stream()):
        states = torch.randn((3, 5, width), generator=generator, dtype=dtype)
        weight = torch.randn(width, generator=generator, dtype=dtype)
        packed = torch.randn((3, 5, 2 * width), generator=generator, dtype=dtype)
        expected = torch.nn.functional.rms_norm(
            states.double(), (width,), weight.double(), eps=1e-6
        )
        values, gates = packed.double().chunk(2, -1)
        with torch.npu.stream(stream), torch.no_grad():
            x, w, pair = (t.to("npu") for t in (states, weight, packed))
            normalized = operations["rms_norm"](x, w)
            gated = operations["swiglu"](pair)
        torch.npu.synchronize()
        for result, target in (
            (normalized, expected),
            (gated, values * torch.nn.functional.silu(gates)),
        ):
            assert result.shape == states.shape and result.is_contiguous()
            assert result.dtype == dtype
            error = (result.cpu().double() - target).norm() / target.norm()
            assert error < max(torch.finfo(dtype).eps, 2e-5)
        assert torch.equal(x.cpu(), states)
        assert torch.equal(w.cpu(), weight)
        assert torch.equal(pair.cpu(), packed)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(17, 67, 67), (384, 128, 1024), (1, 32, 65536)])
def test_gemm_inference(operations, dtype, shape):
    m, k, n = shape
    generator = torch.Generator().manual_seed(41)
    for offset in (0, 0, 1):
        left = torch.randn(m * k + offset, generator=generator, dtype=dtype)
        right = torch.randn(k, n, generator=generator, dtype=dtype)
        reference = left[offset:].view(m, k).double() @ right.double()
        with torch.npu.stream(torch.npu.Stream()), torch.no_grad():
            a = left.to("npu")[offset:].view(m, k)
            b = right.to("npu")
            result = operations["gemm"](a, b)
        torch.npu.synchronize()
        assert result.shape == (m, n) and result.is_contiguous()
        assert result.dtype == dtype
        error = (result.cpu().double() - reference).norm() / reference.norm()
        assert error < max(torch.finfo(dtype).eps, 2e-5)
        assert torch.equal(a.cpu().flatten(), left[offset:])
        assert torch.equal(b.cpu(), right)
