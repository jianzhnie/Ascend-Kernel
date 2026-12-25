"""Cross-backend LLM comparisons and independent gradient and boundary checks."""

import json
import sys
from functools import partial

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton.llm_decode import indexed_attention
from ascendkernel.triton.llm_quantization import (
    dynamic_quant,
    quant_matmul,
    weight_only_gemm,
)
from ascendkernel.triton.llm_routing import route_two
from ascendkernel.triton.llm_vector import activation, scaled_masked_softmax
from ascendkernel.triton.matmul import bmm
from benchmarks.torch_npu import main, measure_pair
from benchmarks.triton_report import export
from validation.raw_examples import Examples
from validation.torch_npu import check_pair, local_pairs
from validation.triton_ascend import candidates

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable"),
]
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [True, False])
def test_three_backends(dtype: torch.dtype, boundary: bool) -> None:
    examples = Examples(
        device=torch.device("npu"), dtype=dtype, seed=2026, boundary=boundary
    )
    operators = candidates(dtype)
    checked = set()
    for pair in local_pairs(examples):
        name = pair.raw.name
        _, operation = operators[name]
        metrics = check_pair(pair, triton=partial(operation, *pair.raw.inputs))
        for comparison in ("triton_vs_raw", "triton_vs_native"):
            assert all(output.finite_mask_matches for output in metrics[comparison]), (
                name
            )
        checked.add(name)
    if dtype == torch.bfloat16 and not boundary:
        assert checked - {"sinkhorn"} == operators.keys() - {
            "sinkhorn",
            "gemm_all_reduce",
            "all_gather_gemm",
            "gemm_reduce_scatter",
            "expert_parallel",
        }


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "kind", ["silu", "geglu", "gelu_tanh", "gelu", "masked_softmax"]
)
def test_vector_gradients(dtype: torch.dtype, kind: str) -> None:
    generator = torch.Generator().manual_seed(235)
    width = 1026 if kind == "geglu" else 513
    states = torch.randn((3, width), generator=generator, dtype=dtype)
    inputs = states.to("npu").requires_grad_()
    reference = states.double().requires_grad_()
    if kind == "masked_softmax":
        keep = torch.rand(states.shape, generator=generator) > 0.33
        keep[0] = False
        expected = (
            (reference * 0.5)
            .masked_fill(~keep, -1e30)
            .softmax(-1)
            .masked_fill(~keep, 0)
        )
        actual = scaled_masked_softmax(inputs, 0.5, keep.to("npu"))
    else:
        actual = activation(inputs, kind)
        if kind == "geglu":
            values, gates = reference.chunk(2, -1)
            expected = values * torch.nn.functional.gelu(gates)
        elif kind == "silu":
            expected = torch.nn.functional.silu(reference)
        else:
            expected = torch.nn.functional.gelu(
                reference, approximate="tanh" if kind == "gelu_tanh" else "none"
            )
    upstream = torch.randn(expected.shape, generator=generator, dtype=dtype)
    gradient = torch.autograd.grad(actual, inputs, upstream.to("npu"))[0]
    target = torch.autograd.grad(expected, reference, upstream.double())[0]
    torch.npu.synchronize()
    for output, oracle in ((actual, expected), (gradient, target)):
        assert output.dtype == dtype
        assert (output.cpu().double() - oracle).norm() / oracle.norm() < max(
            torch.finfo(dtype).eps * 2, 2e-5
        )
    if kind == "masked_softmax":
        assert gradient[0].cpu().count_nonzero() == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_integer_rounding_and_ties(dtype: torch.dtype) -> None:
    states = torch.tensor(
        [[254.0, 1.0, 3.0, 5.0, -1.0, -3.0, -5.0], [0.0] * 7], dtype=dtype, device="npu"
    )
    codes, scale = dynamic_quant(states, transpose=True)
    weights, indices = route_two(
        torch.zeros(5, 7, dtype=dtype, device="npu"), normalize=True
    )
    torch.npu.synchronize()
    assert codes.cpu().T.tolist() == [[127, 0, 2, 2, 0, -2, -2], [0] * 7]
    assert scale.cpu().tolist() == [[2.0, 1.0]]
    assert indices.cpu().tolist() == [[0, 1]] * 5
    assert weights.cpu().tolist() == [[0.5, 0.5]] * 5


@pytest.mark.parametrize("dtype", DTYPES)
def test_sparse_padding_and_empty_rows(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(237)
    query = torch.randn(2, 2, 4, 19, generator=generator, dtype=dtype)
    key = torch.randn(2, 21, 2, 19, generator=generator, dtype=dtype)
    value = torch.randn(key.shape, generator=generator, dtype=dtype)
    indices = torch.full((2, 2, 17), -1, dtype=torch.long)
    indices[:, 1, :3] = torch.tensor([0, 17, 4])
    keep = torch.zeros((2, 1, 2, 21), dtype=torch.bool)
    keep[:, :, 1, [0, 17, 4]] = True
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.double().transpose(1, 2),
        key.double().repeat_interleave(2, 2).transpose(1, 2),
        value.double().repeat_interleave(2, 2).transpose(1, 2),
        attn_mask=keep,
    ).transpose(1, 2)
    actual = indexed_attention(
        query.to("npu"), key.to("npu"), value.to("npu"), indices.to("npu")
    )
    torch.npu.synchronize()
    assert actual[:, 0].cpu().count_nonzero() == 0
    assert (actual.cpu().double() - expected).norm() / expected.norm() < max(
        torch.finfo(dtype).eps, 2e-5
    )


def test_invalid_inputs_are_rejected() -> None:
    states = torch.ones(3, 7, device="npu")
    with pytest.raises(ValueError, match="gate|even"):
        activation(states, "geglu")
    with pytest.raises(ValueError, match="width"):
        dynamic_quant(states, swiglu=True)
    with pytest.raises(ValueError, match="INT8"):
        quant_matmul(states, states, states, states, output_dtype=torch.float16)
    with pytest.raises(ValueError, match="mask"):
        scaled_masked_softmax(states, 1.0, states)
    with pytest.raises(ValueError, match="NPU"):
        bmm(torch.ones(2, 3, 4), torch.ones(2, 4, 5))
    with pytest.raises(ValueError, match="eight"):
        route_two(states, states[0])


def test_triton_record_contains_real_launches(tmp_path, monkeypatch) -> None:
    examples = Examples(
        device=torch.device("npu"), dtype=torch.float16, seed=2026, boundary=True
    )
    pair = next(local_pairs(examples))
    path = tmp_path / "gemm.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmarks.torch_npu",
            "--triton",
            "--operator",
            pair.raw.name,
            "--dtype",
            "float16",
            "--profile",
            "boundary",
            "--warmup",
            "1",
            "--iterations",
            "3",
            "--output",
            str(path),
        ],
    )
    main()
    record = json.loads(path.read_text())
    assert isinstance(record["triton_version"], str)
    export([path], tmp_path / "gemm.csv")
    measured = record["triton"]
    assert measured["launches"][0]["constants"]["BLOCK_REDUCTION"] > 0
    for backend in ("raw", "native"):
        assert measured[f"speedup_vs_{backend}"] == pytest.approx(
            record[backend]["latency"]["p50_microseconds"]
            / measured["latency"]["p50_microseconds"]
        )
    with pytest.raises(RuntimeError, match="did not launch"):
        measure_pair(pair, 1, 3, triton_candidate=("aten", torch.mm))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_integer_projection_tail_tiles(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(239)
    left = torch.randint(-16, 16, (3, 65), generator=generator, dtype=torch.int8)
    right = torch.randint(-8, 8, (19, 65), generator=generator, dtype=torch.int8)
    left_scale = torch.arange(1, 4, dtype=torch.float32)[:, None] / 8
    right_scale = torch.arange(1, 20, dtype=torch.float32)[:, None] / 32
    expected = (left.double() @ right.double().T) * left_scale * right_scale.T
    actual = quant_matmul(
        left.to("npu"),
        right.to("npu"),
        left_scale.to("npu"),
        right_scale.to("npu"),
        output_dtype=dtype,
    )
    weights = right[:, :34].contiguous()
    packed = ((weights[:, ::2] & 15) | (weights[:, 1::2] << 4)).to(torch.uint8)
    states = left[:, :34].to(dtype)
    reference = states.double() @ (weights.double() * right_scale).T
    outputs = [
        weight_only_gemm(states.to("npu"), codes.to("npu"), right_scale.to("npu"))
        for codes in (packed, weights)
    ]
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
    for output in outputs:
        torch.testing.assert_close(output.cpu(), reference.to(dtype), rtol=0, atol=0)
