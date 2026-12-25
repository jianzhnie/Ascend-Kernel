"""Raw PyTorch family checks, continuation, routing and gradient contracts."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as functional

from ascendkernel import raw_torch as raw
from validation.raw_examples import Examples
from validation.raw_extended import FAMILIES
from validation.raw_torch import check_outputs

DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.fixture(params=["cpu", pytest.param("npu", marks=pytest.mark.npu)])
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param == "npu" and (
        not hasattr(torch, "npu") or not torch.npu.is_available()
    ):
        pytest.skip("Ascend NPU unavailable")
    return torch.device(request.param)


def synchronize(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize(device)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [True, False])
def test_extended_contracts(
    device: torch.device, dtype: torch.dtype, boundary: bool, family: str
) -> None:
    examples = Examples(device=device, dtype=dtype, seed=2026, boundary=boundary)
    for case in FAMILIES[family](examples):
        originals = tuple(value.clone() for value in case.inputs)
        check_outputs(case)
        for original, value in zip(originals, case.inputs, strict=True):
            torch.testing.assert_close(
                value.cpu(), original.cpu(), rtol=0, atol=0, msg=case.name
            )


@pytest.mark.parametrize("dtype", DTYPES)
def test_quantization_rounding_and_padding(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = torch.tensor(
        [[0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 8.0, -8.0, 0.0]], dtype=dtype, device=device
    )
    codes, _ = raw.quantize(values, 4, scale=torch.ones((), device=device))
    nibbles = torch.arange(-8, 8, device=device).to(torch.int8)
    restored = raw.unpack_int4(raw.pack_int4(nibbles), 16)
    rounded = raw.float_grid(values, "e2m1")
    zeros, scales = raw.quantize(torch.zeros_like(values), block_size=5)
    synchronize(device)
    assert codes.cpu().tolist() == [[0, 2, 2, 0, -2, -2, 7, -7, 0]]
    assert restored.cpu().tolist() == list(range(-8, 8))
    assert rounded.cpu().tolist() == [[0.5, 1.5, 2.0, -0.5, -1.5, -2.0, 6.0, -6.0, 0.0]]
    assert not zeros.cpu().any() and scales.cpu().tolist() == [[1.0, 1.0]]


def test_empty_support_and_rejection(device: torch.device) -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 3.0]], device=device)
    keep = torch.tensor([[False] * 3, [True] * 3], device=device)
    distribution = raw.sampling_probabilities(logits, allowed=keep, topk=1)
    samples = raw.categorical(distribution, torch.tensor([0.2, 0.999], device=device))
    draft = torch.tensor([[[0.9, 0.1], [0.9, 0.1]]], device=device)
    target = torch.tensor([[[0.9, 0.1], [0.1, 0.9], [0.7, 0.3]]], device=device)
    count, token = raw.speculative_verify(
        target,
        draft,
        torch.tensor([[0, 0]], device=device),
        torch.tensor([[0.8, 0.2]], device=device),
        torch.tensor([0.1], device=device),
    )
    synchronize(device)
    assert samples.cpu().tolist() == [-1, 0]
    assert count.cpu().tolist() == [1] and token.cpu().tolist() == [1]


@pytest.mark.parametrize("dtype", DTYPES)
def test_carry_state_matches_full_sequence(
    device: torch.device, dtype: torch.dtype
) -> None:
    examples = Examples(device=device, dtype=dtype, seed=17, boundary=True)
    q, k, v = [examples.sample(1, 7, 2, 3).to(device) for _ in range(3)]
    gate = -q.abs()
    beta = q[..., 0].sigmoid()
    result, state = raw.recurrent_attention(q, k, v, log_decay=gate, beta=beta)
    first, carry = raw.recurrent_attention(
        q[:, :3], k[:, :3], v[:, :3], log_decay=gate[:, :3], beta=beta[:, :3]
    )
    last, final = raw.recurrent_attention(
        q[:, 3:],
        k[:, 3:],
        v[:, 3:],
        log_decay=gate[:, 3:],
        beta=beta[:, 3:],
        initial_state=carry,
    )
    kernel = examples.sample(3, 4).to(device)
    convolved, _ = raw.causal_convolution(v[:, :, 0], kernel)
    _, history = raw.causal_convolution(v[:, :6, 0], kernel)
    update, _ = raw.causal_convolution(v[:, 6:, 0], kernel, history)
    synchronize(device)
    torch.testing.assert_close(torch.cat((first.cpu(), last.cpu()), 1), result.cpu())
    torch.testing.assert_close(final.cpu(), state.cpu())
    torch.testing.assert_close(update.cpu(), convolved.cpu()[:, -1:])


@pytest.mark.parametrize("dtype", DTYPES)
def test_projection_and_vocab_gradients(
    device: torch.device, dtype: torch.dtype
) -> None:
    sample = Examples(device=device, dtype=dtype, seed=71, boundary=True).sample
    states, weight = sample(5, 7), sample(13, 7)
    labels = torch.tensor([0, 5, -100, 6, 12])
    inputs = tuple(x.to(device).requires_grad_() for x in (states, weight))
    reference = tuple(x.double().requires_grad_() for x in (states, weight))
    expected = functional.cross_entropy(reference[0] @ reference[1].T, labels)
    gradients = torch.autograd.grad(expected, reference)
    for loss in (
        raw.cut_cross_entropy(*inputs, labels.to(device), 4),
        raw.vocab_parallel_ce(
            (inputs[0].float() @ inputs[1].float().T).split(4, -1), labels.to(device)
        ),
    ):
        actual = torch.autograd.grad(loss, inputs)
        synchronize(device)
        for result, target in zip(actual, gradients, strict=True):
            tolerance = max(torch.finfo(dtype).eps, 1e-6)
            torch.testing.assert_close(
                result.cpu().double(), target, atol=tolerance, rtol=tolerance
            )


@pytest.mark.parametrize("dtype", DTYPES)
def test_duplicate_and_empty_sparse_gradients(
    device: torch.device, dtype: torch.dtype
) -> None:
    source = torch.tensor(
        [[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]],
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    query = torch.ones(1, 2, 1, 2, device=device, dtype=dtype)
    ids = torch.tensor([[[1, 1, -1], [-1, -1, -1]]], device=device)
    output = raw.sparse_attention(query, source, source, ids)
    gradient = torch.autograd.grad(output.float().sum(), source)[0]
    lookup = raw.unique_lookup(
        source.reshape(3, 2), torch.tensor([1, 1, 0], device=device)
    )
    accumulated = torch.autograd.grad(lookup.float().sum(), source)[0]
    synchronize(device)
    assert output.cpu().flatten().tolist() == [3, 4, 0, 0]
    assert gradient.cpu().flatten().tolist() == [0, 0, 1, 1, 0, 0]
    assert accumulated.cpu().flatten().tolist() == [1, 1, 2, 2, 0, 0]


def test_expert_round_trip_and_ties(device: torch.device) -> None:
    indices = torch.tensor([[3, 1], [1, 3], [1, 2]], device=device)
    weights = torch.tensor([[0.5, 0.5], [0.75, 0.25], [0.25, 0.75]], device=device)
    states = (
        torch.arange(15, device=device, dtype=torch.float32)
        .reshape(5, 3)
        .T.requires_grad_()
    )
    packed, order = raw.permute_tokens(states, indices)
    output = raw.combine_tokens(packed, order, weights)
    gradient = torch.autograd.grad(output.square().sum(), states)[0]
    _, chosen = raw.grouped_topk(torch.zeros(3, 8, device=device), 3, 4, 2)
    synchronize(device)
    torch.testing.assert_close(output.cpu(), states.cpu())
    torch.testing.assert_close(gradient.cpu(), 2 * states.cpu())
    assert chosen.cpu().tolist() == [[0, 1, 2]] * 3


def test_mixing_gradients_and_marginals(device: torch.device) -> None:
    generator = torch.Generator().manual_seed(9)
    streams = torch.randn(4, 3, 5, generator=generator).to(device).requires_grad_()
    matrix = (
        (0.04 * torch.randn(15, 15, generator=generator)).to(device).requires_grad_()
    )
    mixed, post, mixer = raw.mhc_pre(streams, matrix)
    result = raw.mhc_post(streams, mixed, post, mixer)
    gradients = torch.autograd.grad(result.square().mean(), (streams, matrix))
    synchronize(device)
    for axis in (1, 2):
        torch.testing.assert_close(mixer.cpu().sum(axis), torch.ones(4, 3))
    assert all(
        torch.isfinite(g.cpu()).all() and g.cpu().abs().sum() > 0 for g in gradients
    )


def test_nonfinite_and_all_ignored(device: torch.device) -> None:
    values = torch.tensor([1.0, float("nan"), float("inf")], device=device)
    flag, unscaled = raw.unscale_check((values,), 2.0)
    states = torch.ones(2, 3, device=device, requires_grad=True)
    loss = raw.cut_cross_entropy(
        states, states, torch.full((2,), -100, device=device), 1
    )
    gradient = torch.autograd.grad(loss, states)[0]
    synchronize(device)
    assert flag.cpu().item() and unscaled.cpu()[0] == 0.5
    assert loss.cpu().item() == 0 and not gradient.cpu().any()


def test_invalid_contracts() -> None:
    x = torch.ones(3, 4)
    with pytest.raises(ValueError, match="block"):
        raw.quantize(x, block_size=0)
    with pytest.raises(ValueError, match="width"):
        raw.unpack_int4(x.byte(), 3)
    with pytest.raises(ValueError, match="group"):
        raw.grouped_topk(x, 1, 3, 1)
    with pytest.raises(ValueError, match="top-k"):
        raw.sampling_probabilities(x, topp=0)
    with pytest.raises(ValueError, match="history"):
        raw.causal_convolution(x[None], x.T, x[None])
    with pytest.raises(ValueError, match="square"):
        raw.sinkhorn(x)
    with pytest.raises(ValueError, match="Adam"):
        raw.adam(x, x, x, x, 0, 0.01)
    with pytest.raises(ValueError, match="chunk"):
        raw.cut_cross_entropy(x, x, torch.zeros(3, dtype=torch.long), 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dynamic_scale_half_steps(device: torch.device, dtype: torch.dtype) -> None:
    """Rounding the stored FP32 scale first changed exact half-step codes."""
    maxima = torch.arange(1, 129, dtype=torch.float32) / 128
    values = (
        torch.stack((maxima, -maxima, maxima / 2, -maxima / 2), dim=1)
        .to(dtype)
        .to(device)
    )
    narrow, _ = raw.quantize(values, bits=4)
    wide, _ = raw.quantize(values, bits=8)
    synchronize(device)
    assert narrow.cpu().tolist() == [[7, -7, 4, -4]] * 128
    assert wide.cpu().tolist() == [[127, -127, 64, -64]] * 128


def test_dropout_rms_and_policy_mask_gradients(device: torch.device) -> None:
    states = torch.tensor([[2.0, 4.0], [1.0, 3.0]], device=device, requires_grad=True)
    weight = torch.ones(2, device=device)
    uniform = torch.tensor([[0.1, 0.8], [0.9, 0.4]], device=device)
    normalized, total = raw.dropout_add_norm(states, uniform, states, weight, None, 0.5)
    valid = torch.tensor([[False, True], [True, False]], device=device)
    logprobs = states.log_softmax(-1)
    loss = raw.policy_loss(logprobs, logprobs.detach(), weight, valid, 0.2)
    gradient = torch.autograd.grad(loss, logprobs)[0]
    synchronize(device)
    expected = torch.tensor([[2.0, 12.0], [3.0, 3.0]])
    torch.testing.assert_close(total.cpu(), expected)
    torch.testing.assert_close(
        normalized.cpu(), functional.rms_norm(expected, (2,), eps=1e-6)
    )
    torch.testing.assert_close(gradient.cpu(), torch.tensor([[0.0, -0.5], [-0.5, 0.0]]))
