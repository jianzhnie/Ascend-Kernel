"""Four-way device validation, shared TileLang and Ascend C boundary tests."""

import csv
import json
import shutil
import sys
from functools import partial
from importlib.util import find_spec

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from ascendkernel import ascendc, tilelang
from ascendkernel.tilelang.runtime import capture_launches
from benchmarks.torch_npu import main, measure_pair
from benchmarks.triton_report import export
from validation.raw_examples import Examples
from validation.tilelang_ascend import candidates
from validation.torch_npu import check_pair, local_pairs

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]
requires_tilelang = pytest.mark.skipif(
    find_spec("tilelang") is None, reason="requires TileLang-Ascend"
)


@pytest.fixture(params=["tilelang", "ascendc"])
def backend(request):
    if request.param == "tilelang":
        if find_spec("tilelang") is None:
            pytest.skip("requires TileLang-Ascend")
        return tilelang
    if not shutil.which("bisheng"):
        pytest.skip("requires CANN compiler")
    return ascendc


DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [False, True])
@requires_tilelang
def test_four_backends(dtype: torch.dtype, boundary: bool) -> None:
    pytest.importorskip("triton")
    from validation.triton_ascend import candidates as triton_candidates

    cases = Examples(
        device=torch.device("npu"), dtype=dtype, seed=2026, boundary=boundary
    )
    tilelang = candidates(dtype)
    triton = triton_candidates(dtype)
    checked = set()
    for pair in local_pairs(cases):
        name = pair.raw.name
        with capture_launches() as launches:
            metrics = check_pair(
                pair,
                triton=partial(triton[name][1], *pair.raw.inputs),
                tilelang=partial(tilelang[name], *pair.raw.inputs),
            )
        assert launches, name
        for baseline in ("raw", "native", "triton"):
            assert all(
                m.finite_mask_matches for m in metrics[f"tilelang_vs_{baseline}"]
            ), name
        checked.add(name)
    if dtype == torch.bfloat16 and not boundary:
        assert checked == tilelang.keys() - {
            "expert_parallel",
            "gemm_all_reduce",
            "gemm_reduce_scatter",
            "all_gather_gemm",
        }


def check_gradient(
    actual: torch.Tensor,
    expected: torch.Tensor,
    inputs: list[torch.Tensor],
    references: list[torch.Tensor],
) -> None:
    upstream = torch.randn(
        expected.shape, dtype=actual.dtype, generator=torch.Generator().manual_seed(12)
    )
    gradients = torch.autograd.grad(actual, inputs, upstream.to("npu"))
    targets = torch.autograd.grad(expected, references, upstream.double())
    torch.npu.synchronize()
    for result, reference in zip(
        (actual, *gradients), (expected, *targets), strict=True
    ):
        relative = (
            result.cpu().double() - reference
        ).norm() / reference.norm().clamp_min(1e-10)
        assert relative < max(2 * torch.finfo(result.dtype).eps, 2e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [67, 4097])
def test_rms_norm_strided_tail(backend, dtype: torch.dtype, width: int) -> None:
    generator = torch.Generator().manual_seed(13)
    host = [
        torch.randn(1, 2 * width, generator=generator, dtype=dtype),
        torch.randn(width, generator=generator, dtype=dtype),
    ]
    inputs = [
        host[0].to("npu")[:, ::2].requires_grad_(),
        host[1].to("npu").requires_grad_(),
    ]
    references = [
        host[0][:, ::2].double().requires_grad_(),
        host[1].double().requires_grad_(),
    ]
    expected = torch.nn.functional.rms_norm(
        references[0], (width,), references[1], eps=1e-6
    )
    check_gradient(backend.rms_norm(*inputs), expected, inputs, references)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "kind", ["silu", "gelu_tanh", "swiglu", "geglu", "masked_softmax"]
)
def test_activation_and_mask_gradients(backend, dtype: torch.dtype, kind: str) -> None:
    generator = torch.Generator().manual_seed(29)
    width = 1026 if kind in ("geglu", "swiglu") else 513
    host = torch.randn((3, width), generator=generator, dtype=dtype)
    states = host.to("npu").requires_grad_()
    reference = host.double().requires_grad_()
    if kind == "masked_softmax":
        mask = torch.rand(host.shape, generator=generator) > 0.5
        mask[0] = False
        actual = backend.scaled_masked_softmax(states, 0.25, mask.to("npu"))
        expected = (
            (reference * 0.25)
            .masked_fill(~mask, -1e30)
            .softmax(-1)
            .masked_fill(~mask, 0)
        )
    else:
        actual = backend.activation(states, kind)
        if kind in ("geglu", "swiglu"):
            values, gates = reference.chunk(2, -1)
            expected = values * (
                torch.nn.functional.gelu(gates)
                if kind == "geglu"
                else torch.nn.functional.silu(gates)
            )
        elif kind == "silu":
            expected = torch.nn.functional.silu(reference)
        else:
            expected = torch.nn.functional.gelu(reference, approximate="tanh")
    check_gradient(actual, expected, [states], [reference])


@pytest.mark.parametrize("dtype", DTYPES)
def test_strided_cube_and_masked_gqa(backend, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(23)
    host = [
        torch.randn(shape, dtype=dtype, generator=generator)
        for shape in ((2, 33, 7), (2, 33, 17))
    ]
    inputs = [host[0].to("npu").mT.requires_grad_(), host[1].to("npu").requires_grad_()]
    refs = [host[0].double().mT.requires_grad_(), host[1].double().requires_grad_()]
    check_gradient(backend.bmm(*inputs), torch.bmm(*refs), inputs, refs)
    host = [
        torch.randn(shape, dtype=dtype, generator=generator)
        for shape in ((1, 7, 4, 18), (1, 69, 2, 18), (1, 69, 2, 21))
    ]
    inputs = [x.to("npu").requires_grad_() for x in host]
    refs = [x.double().requires_grad_() for x in host]
    mask = torch.rand((1, 7, 69), generator=generator) > 0.25
    mask[:, 0] = False
    actual = backend.dense_attention(*inputs, keep=mask.to("npu"))
    expected = torch.nn.functional.scaled_dot_product_attention(
        refs[0].transpose(1, 2),
        refs[1].repeat_interleave(2, 2).transpose(1, 2),
        refs[2].repeat_interleave(2, 2).transpose(1, 2),
        attn_mask=mask[:, None],
    ).transpose(1, 2)
    check_gradient(actual, expected, inputs, refs)


@pytest.mark.parametrize("dtype", DTYPES)
def test_index_rounding_and_ties(backend, dtype: torch.dtype) -> None:
    states = torch.tensor(
        [[254.0, 1.0, 3.0, 5.0, -1.0, -3.0, -5.0], [0.0] * 7], dtype=dtype, device="npu"
    )
    codes, scale = backend.dynamic_quant(states, transpose=True)
    weights, ids = backend.route_two(
        torch.zeros((5, 7), device="npu", dtype=dtype), normalize=True
    )
    indices = torch.arange(14).reshape(2, 7) % 2
    zeros = torch.zeros_like(states)
    copied = backend.scatter(zeros, indices.to("npu"), states)
    torch.npu.synchronize()
    assert codes.cpu().T.tolist() == [[127, 0, 2, 2, 0, -2, -2], [0] * 7]
    assert scale.cpu().tolist() == [[2.0, 1.0]]
    assert ids.cpu().tolist() == [[0, 1]] * 5
    assert weights.cpu().tolist() == [[0.5, 0.5]] * 5
    assert zeros.cpu().count_nonzero() == 0
    torch.testing.assert_close(
        copied.cpu(), zeros.cpu().scatter(0, indices, states.cpu()), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quant_projection_unaligned(backend, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(39)
    x = torch.randint(-16, 16, (3, 65), generator=generator, dtype=torch.int8)
    w = torch.randint(-16, 16, (19, 65), generator=generator, dtype=torch.int8)
    scales = torch.full((19, 1), 0.125, device="npu")
    output = backend.quant_matmul(
        x.to("npu"), w.to("npu"), scales[:3], scales, output_dtype=dtype
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.cpu(), ((x.double() @ w.double().T) / 64).to(dtype), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_wide_reductions_and_empty_indexed_attention(
    backend, dtype: torch.dtype
) -> None:
    values = (torch.arange(3 * 2049).reshape(3, -1) % 13 - 6).to(dtype)
    values[0].zero_()
    values[1, -1] = -127
    values[2, 0] = 127
    states = values.to("npu")
    probabilities = backend.softmax(states)
    codes, scales = backend.dynamic_quant(states)
    query = states[:, :16].contiguous().view(1, 3, 1, 16)
    sparse = backend.indexed_attention(
        query, query, query, torch.full((1, 3, 7), -1, device="npu")
    )
    paged = backend.indexed_attention(
        query[:, :1],
        query,
        query,
        torch.zeros((1, 1), dtype=torch.long, device="npu"),
        torch.zeros(1, dtype=torch.long, device="npu"),
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        probabilities.cpu(), values.double().softmax(-1).float(), rtol=2e-5, atol=1e-8
    )
    assert torch.equal(codes.cpu(), values.to(torch.int8))
    assert torch.equal(scales.cpu(), torch.ones(3, 1))
    assert sparse.cpu().count_nonzero() == paged.cpu().count_nonzero() == 0


def test_invalid_inputs(backend) -> None:
    states = torch.ones(3, 7, device="npu")
    with pytest.raises(ValueError, match="NPU"):
        backend.bmm(torch.ones(3, 7, 1), torch.ones(3, 1, 7))
    with pytest.raises(ValueError, match="weight"):
        backend.rms_norm(states, states[0, :4])
    with pytest.raises(ValueError, match="even"):
        backend.activation(states, "geglu")
    with pytest.raises(ValueError, match="mask"):
        backend.scaled_masked_softmax(states, 1.0, states)
    with pytest.raises(ValueError, match="eight"):
        backend.route_two(states, states[0])


@requires_tilelang
def test_four_way_cli_and_export(tmp_path, monkeypatch) -> None:
    pytest.importorskip("triton")
    from validation.triton_ascend import candidates as triton_candidates

    path = tmp_path / "four.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmarks.torch_npu",
            "--tilelang",
            "--operator",
            "gemm",
            "--dtype",
            "float16",
            "--profile",
            "boundary",
            "--iterations",
            "3",
            "--warmup",
            "1",
            "--output",
            str(path),
        ],
    )
    main()
    record = json.loads(path.read_text())
    assert record["tilelang_target"] == "ascendc"
    assert record["tilelang"]["launches"][0]["tile"] == [32, 32, 128]
    target = tmp_path / "four.csv"
    export([path], target)
    with target.open() as stream:
        row = next(csv.DictReader(stream))
    assert row["tilelang_tiles"] == "32x32x128"
    for name in ("raw", "native", "triton"):
        ratio = (
            record[name]["latency"]["p50_microseconds"]
            / record["tilelang"]["latency"]["p50_microseconds"]
        )
        assert float(row[f"tilelang_speedup_vs_{name}"]) == pytest.approx(
            ratio, abs=1e-6
        )
    pair = next(
        local_pairs(
            Examples(
                device=torch.device("npu"),
                dtype=torch.float16,
                seed=2026,
                boundary=True,
            )
        )
    )
    with pytest.raises(RuntimeError, match="did not launch a TileLang"):
        measure_pair(
            pair,
            1,
            3,
            triton_candidate=triton_candidates(torch.float16)["gemm"],
            tilelang_candidate=torch.mm,
        )
