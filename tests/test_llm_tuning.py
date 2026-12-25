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
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (1, 1024, 2048),
        (8, 256, 512),
        (16, 129, 65),
        (17, 67, 67),
        (33, 32, 128),
        (64, 96, 64),
        (384, 128, 1024),
        (385, 257, 1025),
        (1, 32, 65536),
    ],
)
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [8192, 12288, 16384])
def test_wide_rms(operations, dtype: torch.dtype, width: int) -> None:
    generator = torch.Generator().manual_seed(81)
    states = torch.randn(49, width, dtype=dtype, generator=generator)
    weight = torch.randn(width, dtype=dtype, generator=generator)
    states[0].zero_()
    states[1, :-1].zero_()
    states[1, -1] = 20
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        inputs, scales = states.to("npu"), weight.to("npu")
        result = operations["rms_norm"](inputs, scales, 1e-5)
    torch.npu.synchronize()
    expected = torch.nn.functional.rms_norm(
        states.double(), (width,), weight.double(), eps=1e-5
    )
    assert result.shape == states.shape and result.is_contiguous()
    assert result.dtype == dtype
    error = (result.cpu().double() - expected).norm(dim=1)
    limit = max(torch.finfo(dtype).eps, 2e-5) * expected.norm(dim=1)
    assert (error <= limit).all()
    assert torch.equal(inputs.cpu(), states)
    assert torch.equal(scales.cpu(), weight)


@pytest.mark.parametrize("backend", ["tilelang", "ascendc"])
@pytest.mark.parametrize("shape", [(1, 1024, 2048), (17, 67, 67), (128, 256, 256)])
def test_fp32_weight_updates(backend: str, shape: tuple[int, int, int]) -> None:
    if backend == "tilelang" and find_spec("tilelang") is None:
        pytest.skip("requires TileLang-Ascend")
    if backend == "ascendc" and not shutil.which("bisheng"):
        pytest.skip("requires CANN compiler")
    gemm = (tilelang if backend == "tilelang" else ascendc)(torch.float32)["gemm"]
    rows, depth, columns = shape
    generator = torch.Generator().manual_seed(17)
    states = torch.randn(rows, depth, generator=generator)
    weight = torch.randn(depth, columns, generator=generator)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        left = states.to("npu")
        right = weight.to("npu")
        packed = right.mT.contiguous().mT
        for delta in (0.0, 0.125):
            right.add_(delta)
            packed.add_(delta)
            outputs = gemm(left, right), gemm(left, packed)
            torch.npu.synchronize()
            reference = states.double() @ (weight + delta).double()
            for output in outputs:
                error = (output.cpu().double() - reference).norm() / reference.norm()
                assert error < 2e-5
