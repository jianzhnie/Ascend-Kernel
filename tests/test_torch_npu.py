"""Contract tests, raw CPU oracles and pairwise numerical checks for Ascend."""

import pytest

torch = pytest.importorskip("torch")
from ascendkernel import torch_npu as native
from benchmarks.torch_npu import measure_pair
from validation.raw_examples import Examples
from validation.raw_torch import check_outputs
from validation.torch_npu import Pair, check_pair, local_pairs

DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.fixture
def device() -> torch.device:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [True, False])
def test_pair_references(dtype: torch.dtype, boundary: bool) -> None:
    examples = Examples(
        device=torch.device("cpu"), dtype=dtype, seed=2026, boundary=boundary
    )
    names = set()
    for pair in local_pairs(examples):
        assert pair.raw.name not in names
        names.add(pair.raw.name)
        check_outputs(pair.raw)
    assert {"gemm", "swiglu", "rms_norm", "scatter", "moe_topk_route"}.issubset(names)
    if dtype == torch.bfloat16:
        assert {
            "grouped_gemm",
            "mla_prolog",
            "mha",
            "prompt",
            "inference",
            "mqa_decode",
            "attention_backward",
            "sparse_attention",
            "lightning_indexer",
            "w4a16",
            "w8a16",
            "add_rms_norm_quant",
            "dynamic_quant",
            "swiglu_quant",
        }.issubset(names)


def test_reject_invalid_shapes_and_cpu() -> None:
    states = torch.ones(3, 8)
    with pytest.raises(ValueError, match="Ascend NPU"):
        native.gemm(states, states.T)
    with pytest.raises(ValueError, match="residual"):
        native.add_rms_norm(states, states[:1], states[0])
    with pytest.raises(ValueError, match="even"):
        native.swiglu_quant(states[:, :7])
    with pytest.raises(ValueError, match="divisible"):
        native.flash_attention(
            torch.ones(1, 2, 3, 8), torch.ones(1, 2, 2, 8), torch.ones(1, 2, 2, 8)
        )
    with pytest.raises(ValueError, match="counts"):
        native.grouped_gemm(states, torch.ones(2, 8, 4), torch.tensor([2, 2]))
    with pytest.raises(ValueError, match="INT4"):
        native.weight_int4_gemm(
            states, torch.ones(4, 4, dtype=torch.uint8), torch.ones(4, 1)
        )
    with pytest.raises(RuntimeError, match="HCCL"):
        native.HcclGroup.current(states.device)


def test_pair_rejects_changed_input_and_wrong_answer() -> None:
    examples = Examples(
        device=torch.device("cpu"), dtype=torch.float32, seed=2, boundary=True
    )
    raw = examples.case("identity", torch.clone, (torch.ones(3),), torch.ones(3))
    with pytest.raises(AssertionError, match="identity"):
        check_pair(Pair(raw, "incorrect", torch.neg))

    def mutate(x: torch.Tensor) -> torch.Tensor:
        output = x.clone()
        x.zero_()
        return output

    with pytest.raises(AssertionError, match="mutated"):
        check_pair(Pair(raw, "mutating", mutate))


@pytest.mark.npu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [True, False])
def test_native_pairs(device: torch.device, dtype: torch.dtype, boundary: bool) -> None:
    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    for pair in local_pairs(examples):
        metrics = check_pair(pair)
        assert all(item.finite_mask_matches for item in metrics["vs_raw"])


@pytest.mark.npu
@pytest.mark.parametrize("dtype", DTYPES)
def test_strided_rms_gradients(device: torch.device, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(75)
    states = torch.randn(2, 7, 64, generator=generator).to(dtype)
    weight = torch.randn(32, generator=generator).to(dtype)
    x = states.to(device)[..., ::2].requires_grad_()
    w = weight.to(device).requires_grad_()
    grad = torch.randn(x.shape, generator=generator).to(dtype)
    actual = torch.autograd.grad(native.rms_norm(x, w), (x, w), grad.to(device))
    ref = states[..., ::2].double().requires_grad_()
    scale = weight.double().requires_grad_()
    expected = torch.autograd.grad(
        torch.nn.functional.rms_norm(ref, (32,), scale, 1e-6),
        (ref, scale),
        grad.double(),
    )
    torch.npu.synchronize(device)
    for result, target in zip(actual, expected, strict=True):
        assert result.dtype == dtype
        error = (result.cpu().double() - target).norm() / target.norm()
        assert error < max(2 * torch.finfo(dtype).eps, 2e-5)


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zeros_and_ignored_targets(device: torch.device, dtype: torch.dtype) -> None:
    x = torch.zeros(3, 256, dtype=dtype, device=device)
    labels = torch.full((3,), -100, dtype=torch.long, device=device)
    loss = native.cross_entropy(x, labels)
    for codes, scales in (
        native.swiglu_quant(x),
        native.add_rms_norm_quant(x, x, x[0])[:2],
        native.dynamic_quant(x),
    ):
        torch.npu.synchronize(device)
        assert codes.cpu().count_nonzero() == 0
        torch.testing.assert_close(scales.cpu(), torch.ones(3, 1), rtol=0, atol=0)
    assert loss.cpu().item() == 0


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hot_and_empty_experts(device: torch.device, dtype: torch.dtype) -> None:
    ids = torch.tensor([[1, 2], [1, 2], [1, 0], [2, 1], [1, 0]])
    states = torch.arange(5 * 32, dtype=dtype).reshape(5, 32)
    expected = ids.flatten().argsort(stable=True)
    counts, offsets = native.expert_load(ids.to(device), 4)
    for permute in (native.permute_tokens, native.init_routing):
        packed, order = permute(states.to(device), ids.to(device))
        torch.npu.synchronize(device)
        assert torch.equal(order.cpu(), expected)
        assert torch.equal(packed.cpu(), states[expected // 2])
    assert counts.cpu().tolist() == [2, 5, 3, 0]
    assert offsets.cpu().tolist() == [0, 2, 7, 10, 10]


@pytest.mark.npu
def test_paired_benchmark(device: torch.device) -> None:
    examples = Examples(device=device, dtype=torch.float16, seed=2026, boundary=True)
    pair = next(local_pairs(examples))
    record = measure_pair(pair, 1, 3)
    assert record["speedup"] == pytest.approx(
        record["raw"]["latency"]["p50_microseconds"]
        / record["native"]["latency"]["p50_microseconds"]
    )
    for label in ("raw", "native"):
        assert record[label]["latency"]["measured_iterations"] == 3
        assert record[label]["peak_extra_bytes"] >= 0
        assert record[label]["accuracy"][0]["finite_mask_matches"]
    assert record["vs_raw"][0]["finite_mask_matches"]
