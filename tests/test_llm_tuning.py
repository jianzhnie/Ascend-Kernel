"""Exercise first and cached inference launches on different streams."""

import shutil
from importlib.util import find_spec
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from ascendkernel.llm import host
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
        (1, 1025, 513),
        (1, 1152, 2048),
        (16, 1280, 2051),
        (15, 255, 127),
        (16, 129, 65),
        (17, 67, 67),
        (32, 256, 256),
        (33, 129, 65),
        (33, 32, 128),
        (64, 96, 64),
        (256, 512, 512),
        (384, 128, 1024),
        (384, 384, 1024),
        (384, 512, 1024),
        (129, 2051, 257),
        (128, 2047, 256),
        (128, 2048, 256),
        (384, 4096, 1024),
        (384, 2051, 1024),
        (8, 4096, 512),
        (385, 256, 1024),
        (512, 2048, 1024),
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
@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        (torch.float32, (1, 1024, 2048)),
        (torch.float32, (17, 67, 67)),
        (torch.float32, (128, 256, 256)),
        (torch.float32, (384, 1024, 1152)),
        (torch.float32, (129, 2051, 257)),
        (torch.float32, (384, 2051, 1024)),
        (torch.float16, (385, 256, 1024)),
        (torch.bfloat16, (385, 256, 1024)),
    ],
)
def test_weight_updates(
    backend: str, dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    if backend == "tilelang" and find_spec("tilelang") is None:
        pytest.skip("requires TileLang-Ascend")
    if backend == "ascendc" and not shutil.which("bisheng"):
        pytest.skip("requires CANN compiler")
    gemm = (tilelang if backend == "tilelang" else ascendc)(dtype)["gemm"]
    rows, depth, columns = shape
    generator = torch.Generator().manual_seed(17)
    states = torch.randn(rows, depth, generator=generator, dtype=dtype)
    weight = torch.randn(depth, columns, generator=generator, dtype=dtype)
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
                assert error < max(torch.finfo(dtype).eps, 2e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [4095, 4096, 4097])
def test_rms_transition(operations, dtype: torch.dtype, width: int) -> None:
    """Check true row counts, epsilon specialization and the last valid lane."""
    generator = torch.Generator().manual_seed(103)
    for rows, epsilon in ((1, 1e-6), (48, 1e-4), (49, 1e-6)):
        states = torch.randn(rows, width, generator=generator, dtype=dtype)
        weight = torch.randn(width, generator=generator, dtype=dtype)
        states[0].zero_()
        states[0, -1] = 0.125
        if rows > 1:
            states[-1].zero_()
        expected = torch.nn.functional.rms_norm(
            states.double(), (width,), weight.double(), eps=epsilon
        )
        with torch.npu.stream(torch.npu.Stream()), torch.no_grad():
            inputs, scales = states.to("npu"), weight.to("npu")
            result = operations["rms_norm"](inputs, scales, epsilon)
        torch.npu.synchronize()
        assert result.shape == states.shape and result.dtype == dtype
        assert result.is_contiguous() and result.data_ptr() != inputs.data_ptr()
        error = (result.cpu().double() - expected).norm(dim=1)
        assert (error <= max(torch.finfo(dtype).eps, 2e-5) * expected.norm(dim=1)).all()
        assert torch.equal(inputs.cpu(), states)
        assert torch.equal(scales.cpu(), weight)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_projection_reuse(operations, dtype: torch.dtype) -> None:
    """Reuse geometry across streams with fresh and offset allocations."""
    generator = torch.Generator().manual_seed(85)
    outputs = []
    for offset in (0, 0, 1):
        states = torch.randn(16, 128, generator=generator, dtype=dtype)
        weight = torch.randn(128 * 64 + offset, generator=generator, dtype=dtype)
        expected = states.double() @ weight[offset:].reshape(128, 64).double()
        with torch.npu.stream(torch.npu.Stream()), torch.no_grad():
            left = states.to("npu")
            right = weight.to("npu")[offset:].view(128, 64)
            result = operations["gemm"](left, right)
        outputs.append((left, right, result, expected))
    torch.npu.synchronize()
    for left, right, result, expected in outputs:
        assert result.data_ptr() not in (left.data_ptr(), right.data_ptr())
        assert result.dtype == dtype and result.is_contiguous()
        error = (result.cpu().double() - expected).norm() / expected.norm()
        assert error < max(torch.finfo(dtype).eps, 2e-5)


@pytest.mark.parametrize("backend", ["tilelang", "ascendc"])
@pytest.mark.parametrize("depth", [127, 128, 129, 513, 2048])
def test_fp32_panel_coordinates(backend: str, depth: int) -> None:
    """Select rows of an offset weight matrix, including both sides of a panel."""
    if backend == "tilelang" and find_spec("tilelang") is None:
        pytest.skip("requires TileLang-Ascend")
    if backend == "ascendc" and not shutil.which("bisheng"):
        pytest.skip("requires CANN compiler")
    gemm = (tilelang if backend == "tilelang" else ascendc)(torch.float32)["gemm"]
    columns = 192
    selected = [0, 7, 8, 15, 16, 63, 64, depth - 2, depth - 1]
    states = torch.zeros(len(selected), depth * 2)
    states[range(len(selected)), [2 * index for index in selected]] = 1
    weight = torch.arange(depth * columns + 1, dtype=torch.float32)
    matrix = weight[1:].view(depth, columns)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        left = states.to("npu")[:, ::2]
        right = weight.to("npu")[1:].view(depth, columns)
        packed = right.mT.contiguous().mT
        for offset in (0.0, 0.5):
            right.add_(offset)
            packed.add_(offset)
            expected = matrix[selected] + offset
            outputs = gemm(left, right), gemm(left, packed)
            torch.npu.synchronize()
            for result in outputs:
                assert result.dtype == torch.float32 and result.is_contiguous()
                assert torch.equal(result.cpu(), expected)


def test_cached_triton_launch_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hook installed after compilation still observes the next launch."""
    compiler = pytest.importorskip("triton.compiler")
    gemm = triton(torch.float32)["gemm"][1]
    left = torch.eye(16, dtype=torch.float32)
    right = torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32)
    launches = []
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        inputs = left.to("npu"), right.to("npu")
        results = [gemm(*inputs), gemm(*inputs)]
        with monkeypatch.context() as patch:
            patch.setattr(compiler.CompiledKernel, "launch_enter_hook", launches.append)
            results.append(gemm(*inputs))
        results.append(gemm(*inputs))
    torch.npu.synchronize()
    assert len(launches) == 1
    assert all(torch.equal(result.cpu(), right) for result in results)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "depth", [255, 256, 257, 383, 384, 385, 513, 1023, 1025, 1153, 1279, 1281, 2051]
)
def test_gemm_last_panel(operations, dtype: torch.dtype, depth: int) -> None:
    """Only the final reduction element contributes, including on partial panels."""
    left = torch.zeros(17, depth, dtype=dtype)
    right = torch.ones(depth, 67, dtype=dtype)
    left[:, -1] = torch.arange(1, 18, dtype=dtype)
    right[-1] = torch.arange(67, dtype=dtype) % 7 - 3
    expected = left.double() @ right.double()
    with torch.npu.stream(torch.npu.Stream()), torch.no_grad():
        inputs, weights = left.to("npu"), right.to("npu")
        product = operations["gemm"](inputs, weights)
        inputs[:, -1].zero_()
        cleared = operations["gemm"](inputs, weights)
    torch.npu.synchronize()
    assert product.dtype == dtype and product.is_contiguous()
    assert torch.equal(product.cpu().double(), expected)
    assert torch.count_nonzero(cleared.cpu()) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gemm_submission_order(operations, dtype: torch.dtype) -> None:
    """A queued GEMM must observe preceding writes and finish before its consumer."""
    gemm = operations["gemm"]
    generator = torch.Generator().manual_seed(67)
    states = torch.randn(8, 256, dtype=dtype, generator=generator)
    weights = torch.randn(256, 512, dtype=dtype, generator=generator)
    results = []
    for stream in (torch.npu.current_stream(), torch.npu.Stream()):
        with torch.npu.stream(stream), torch.no_grad():
            left = states.to("npu")
            right = torch.nn.Parameter(weights.to("npu"))
            first = gemm(left, right)
            right.neg_()
            second = gemm(left, right)
            consumed = first - second
            right.zero_()
            cleared = gemm(left, right)
            results.append((first, second, consumed, cleared))
    torch.npu.synchronize()
    reference = states.double() @ weights.double()
    for first, second, consumed, cleared in results:
        assert not first.requires_grad
        assert len({item.data_ptr() for item in (first, second, cleared)}) == 3
        for output, scale in ((first, 1), (second, -1), (consumed, 2)):
            expected = reference * scale
            error = (output.cpu().double() - expected).norm() / expected.norm()
            assert error < max(torch.finfo(dtype).eps, 2e-5)
        assert torch.count_nonzero(cleared.cpu()) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gemm_host_fallback(operations, dtype: torch.dtype) -> None:
    """Disabling the extension must preserve a cached projection and reject bad K."""
    gemm = operations["gemm"]
    with torch.no_grad():
        left = torch.eye(16, device="npu", dtype=dtype)
        right = torch.arange(64, device="npu", dtype=dtype).repeat(16, 1)
        first = gemm(left, right)
        with patch.object(host, "gemm_host", return_value=None):
            portable = gemm(left, right)
        with pytest.raises(ValueError):
            gemm(left, right[:-1])
        with pytest.raises(ValueError):
            gemm(left, right.half())
        with pytest.raises(ValueError):
            gemm(left[:0], right)
        again = gemm(left, right)
    torch.npu.synchronize()
    reference = right.cpu()
    for result in (first, portable, again):
        assert result.dtype == dtype
        assert torch.equal(result.cpu(), reference)


@pytest.mark.parametrize(
    "backend,entry,dtype,shape",
    [
        ("triton", "triton", torch.float32, (1, 1024, 2048)),
        ("tilelang", "tilelang", torch.bfloat16, (8, 256, 512)),
        ("ascendc", "cube", torch.bfloat16, (8, 256, 512)),
    ],
)
def test_gemm_host_dispatch(backend, entry, dtype, shape):
    """Verify that warm inference actually reaches the optional native launcher."""
    if backend == "triton":
        if pytest.importorskip("triton").__version__ != "3.2.0":
            pytest.skip("requires the Triton 3.2 launcher")
        gemm = triton(dtype)["gemm"][1]
    elif backend == "tilelang":
        if find_spec("tilelang") is None:
            pytest.skip("requires TileLang-Ascend")
        gemm = tilelang(dtype)["gemm"]
    else:
        if not shutil.which("bisheng"):
            pytest.skip("requires CANN compiler")
        gemm = ascendc(dtype)["gemm"]
    module = host.gemm_host()
    if module is None:
        pytest.skip("optional GEMM host extension unavailable")
    rows, depth, columns = shape
    left = torch.ones(rows, depth, device="npu", dtype=dtype)
    right = torch.ones(depth, columns, device="npu", dtype=dtype)
    with torch.no_grad():
        gemm(left, right)
        with patch.object(module, entry, wraps=getattr(module, entry)) as launch:
            product = gemm(left, right)
            launch.assert_called_once()
        shifted = torch.empty(left.numel() + 1, device="npu", dtype=dtype)[1:].view_as(
            left
        )
        assert host.host_projection(shifted, right) is None
    torch.npu.synchronize()
    assert torch.all(product.cpu() == depth)

    if backend != "triton":
        # No live results. The current stream can reuse the same output allocation.
        with torch.no_grad():
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            for _ in range(32):
                gemm(left, right)
            torch.npu.synchronize()
            peak = torch.npu.max_memory_allocated() - base
            assert peak <= 2 * (product.nbytes + 512)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gemm_revisit_shape(operations, dtype):
    """Revisit cached dimensions after changing K, dtype, storage offset and stream."""
    op = operations["gemm"]
    alternate = torch.float32 if dtype != torch.float32 else torch.bfloat16
    products = []
    with torch.no_grad():
        for depth, kind in [
            (1025, dtype),
            (1027, dtype),
            (1025, alternate),
            (1025, dtype),
        ]:
            with torch.npu.stream(torch.npu.Stream()):
                left = torch.zeros(9, depth, dtype=kind)
                right = torch.ones(depth, 65, dtype=kind)
                left[1:, -1] = torch.arange(1, 9, dtype=kind)
                right[-1] = torch.arange(65, dtype=kind) % 5 - 2
                if len(products) == 3:
                    right.neg_()
                expected = left[1:].double() @ right.double()
                storage = torch.zeros(8 * depth + 16, dtype=kind, device="npu")
                states = storage[16:].view(8, depth)
                states.copy_(left[1:])
                result = op(states, right.to("npu"))
                products.append((result, expected, kind))
    torch.npu.synchronize()
    for result, expected, kind in products:
        assert result.dtype == kind
        assert torch.equal(result.cpu().double(), expected)
