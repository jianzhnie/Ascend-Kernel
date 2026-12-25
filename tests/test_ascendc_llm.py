"""Validate Ascend C without requiring the Triton or TileLang compilers."""

import csv
import json
import shutil
import sys
from functools import partial
from importlib.util import find_spec

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from ascendkernel import ascendc
from ascendkernel.ascendc.runtime import capture_launches
from benchmarks.torch_npu import main, measure_pair
from benchmarks.triton_report import export
from validation.ascendc import candidates
from validation.raw_examples import Examples
from validation.torch_npu import check_pair, local_pairs

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
    pytest.mark.skipif(not shutil.which("bisheng"), reason="requires CANN compiler"),
]
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [False, True])
def test_ascendc_pairs(dtype: torch.dtype, boundary: bool):
    examples = Examples(
        device=torch.device("npu"), dtype=dtype, seed=2026, boundary=boundary
    )
    implementations = candidates(dtype)
    checked = set()
    for pair in local_pairs(examples):
        name = pair.raw.name
        operation = partial(implementations[name], *pair.raw.inputs)
        with capture_launches() as launches:
            metrics = check_pair(pair, ascendc=operation)
        assert launches, name
        assert all(item.finite_mask_matches for item in metrics["ascendc_vs_native"])
        checked.add(name)
    if dtype == torch.bfloat16 and not boundary:
        assert checked == implementations.keys() - {
            "expert_parallel",
            "gemm_all_reduce",
            "all_gather_gemm",
            "gemm_reduce_scatter",
        }


@pytest.mark.parametrize("dtype", DTYPES)
def test_projection_backward_on_user_stream(dtype):
    """Packing NK after draining the current stream used stale FP16 panels."""
    generator = torch.Generator().manual_seed(27)
    a, b = [
        torch.randn(*shape, generator=generator, dtype=dtype)
        for shape in [(65, 97), (97, 56)]
    ]
    left = a.double().requires_grad_()
    right = b.double().requires_grad_()
    reference = left @ right
    upstream = torch.randn(65, 56, generator=generator, dtype=dtype)
    targets = torch.autograd.grad(reference, (left, right), upstream.double())
    stream = torch.npu.Stream()
    with torch.npu.stream(stream), capture_launches() as launches:
        x = a.to("npu").requires_grad_()
        w = b.to("npu").requires_grad_()
        actual = ascendc.gemm(x, w)
        gradients = torch.autograd.grad(actual, (x, w), upstream.to("npu"))
        copied = ascendc.transpose_copy(actual)
    torch.npu.synchronize()
    assert [entry.kernel for entry in launches].count("cube_product") == 3
    assert torch.equal(copied.cpu(), actual.cpu().T)
    for result, expected in zip(
        (actual, *gradients), (reference, *targets), strict=True
    ):
        assert (result.cpu().double() - expected).norm() / expected.norm() < max(
            torch.finfo(dtype).eps, 2e-5
        )


def test_cube_rejects_unsupported_stride():
    with pytest.raises(ValueError, match="stride"):
        ascendc.gemm(
            torch.empty(1, 65536, device="npu"), torch.empty(65536, 1, device="npu")
        )


@pytest.mark.skipif(find_spec("tilelang") is None, reason="requires TileLang-Ascend")
def test_five_way_cli(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    from validation.tilelang_ascend import candidates as tilelang
    from validation.triton_ascend import candidates as triton

    source = tmp_path / "gemm.jsonl"
    target = tmp_path / "gemm.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmarks.torch_npu",
            "--ascendc",
            "--operator",
            "gemm",
            "--dtype",
            "float16",
            "--profile",
            "boundary",
            "--warmup",
            "1",
            "--iterations",
            "3",
            "--output",
            str(source),
        ],
    )
    main()
    result = json.loads(source.read_text())
    export([source], target)
    with target.open() as file:
        row = next(csv.DictReader(file))
    assert row["ascendc_kernels"] == "cube_product"
    assert int(row["ascendc_blocks"]) > 0
    for name in ("raw", "native", "triton", "tilelang"):
        ratio = (
            result[name]["latency"]["p50_microseconds"]
            / result["ascendc"]["latency"]["p50_microseconds"]
        )
        assert float(row["ascendc_speedup_vs_" + name]) == pytest.approx(
            ratio, abs=1e-6
        )
        assert float(row["ascendc_vs_" + name + "_l2"]) >= 0
    examples = Examples(
        device=torch.device("npu"), dtype=torch.float16, seed=2026, boundary=True
    )
    pair = next(local_pairs(examples))
    with pytest.raises(RuntimeError, match="did not launch an Ascend C"):
        measure_pair(
            pair,
            1,
            3,
            triton_candidate=triton(examples.dtype)["gemm"],
            tilelang_candidate=tilelang(examples.dtype)["gemm"],
            ascendc_candidate=torch.mm,
        )
