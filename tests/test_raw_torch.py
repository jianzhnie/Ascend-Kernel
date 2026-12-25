"""Eager baseline contracts, independent forward checks and gradient comparisons."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as functional

from ascendkernel import raw_torch
from validation.raw_torch import baseline_cases, check_outputs

DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DEVICES = [
    "cpu",
    pytest.param("npu", marks=pytest.mark.npu),
]


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param == "npu" and (
        not hasattr(torch, "npu") or not torch.npu.is_available()
    ):
        pytest.skip("Ascend NPU unavailable")
    return torch.device(request.param)


def compare_gradients(
    actual: torch.Tensor,
    expected: torch.Tensor,
    inputs: tuple[torch.Tensor, ...],
    reference_inputs: tuple[torch.Tensor, ...],
) -> None:
    upstream = torch.linspace(-0.7, 0.9, actual.numel()).reshape(actual.shape)
    upstream = upstream.to(actual.dtype)
    gradients = torch.autograd.grad(actual, inputs, upstream.to(actual.device))
    reference_gradients = torch.autograd.grad(
        expected, reference_inputs, upstream.double()
    )
    if actual.device.type == "npu":
        torch.npu.synchronize(actual.device)
    for gradient, reference in zip(gradients, reference_gradients, strict=True):
        # The backward path rounds both propagated and accumulated gradients.
        tolerance = max(3 * torch.finfo(gradient.dtype).eps, 1e-5)
        torch.testing.assert_close(
            gradient.cpu().double(), reference, rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("boundary", [True, False])
def test_forward_cases(
    device: torch.device, dtype: torch.dtype, boundary: bool
) -> None:
    for case in baseline_cases(device, dtype, 2026, boundary=boundary):
        originals = [tensor.clone() for tensor in case.inputs]
        check_outputs(case)
        for original, tensor in zip(originals, case.inputs, strict=True):
            torch.testing.assert_close(original.cpu(), tensor.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_packed_experts_with_empty_group(
    device: torch.device, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(41)
    states = torch.randn(3, 5, generator=generator).to(dtype)
    experts = torch.randn(3, 5, 7, generator=generator).to(dtype)
    inputs = tuple(t.to(device).requires_grad_() for t in (states, experts))
    references = tuple(t.double().requires_grad_() for t in (states, experts))
    output = raw_torch.grouped_gemm(*inputs, torch.tensor([2, 0, 1]))
    expected = torch.einsum("tk,tkn->tn", references[0], references[1][[0, 0, 2]])
    compare_gradients(output, expected, inputs, references)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gqa_masked_decode_gradients(device: torch.device, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(66)
    tensors = [
        torch.randn(1, *shape, generator=generator).to(dtype)
        for shape in [(2, 4, 5), (4, 2, 5), (4, 2, 3)]
    ]
    inputs = tuple(t.to(device).requires_grad_() for t in tensors)
    references = tuple(t.double().requires_grad_() for t in tensors)
    mask = torch.tensor([[[True, False, True, True], [False] * 4]])
    output = raw_torch.attention(
        *inputs, is_causal=True, attention_mask=mask.to(device)
    )
    allowed = torch.tensor([[True, False, True, False], [False] * 4])
    expected = functional.scaled_dot_product_attention(
        references[0].transpose(1, 2),
        references[1].transpose(1, 2).repeat_interleave(2, dim=1),
        references[2].transpose(1, 2).repeat_interleave(2, dim=1),
        attn_mask=allowed,
    ).transpose(1, 2)
    compare_gradients(output, expected, inputs, references)
    torch.testing.assert_close(output.cpu().double(), expected, rtol=0.005, atol=1e-6)
    assert torch.count_nonzero(output.cpu()[:, 1]) == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interleaved", [True, False])
def test_partial_rotation(
    device: torch.device, dtype: torch.dtype, interleaved: bool
) -> None:
    states = torch.arange(14, dtype=dtype).view(1, 1, 2, 7)
    cosine = torch.zeros(1, 4, dtype=dtype)
    sine = torch.ones_like(cosine)
    inputs = tuple(t.to(device).requires_grad_() for t in (states, cosine, sine))
    output = raw_torch.rotary_position_embedding(*inputs, interleaved, 4)
    reference, cosine64, sine64 = [
        t.double().requires_grad_() for t in (states, cosine, sine)
    ]
    permutation = [1, 0, 3, 2] if interleaved else [2, 3, 0, 1]
    signs = [-1, 1, -1, 1] if interleaved else [-1, -1, 1, 1]
    rotated = reference[..., permutation] * torch.tensor(signs)
    prefix = reference[..., :4] * cosine64 + rotated * sine64
    expected = torch.cat((prefix, reference[..., 4:]), -1)
    compare_gradients(output, expected, inputs, (reference, cosine64, sine64))
    torch.testing.assert_close(output.cpu().double(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_and_gate_gradients(device: torch.device, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(9)
    states = torch.randn(2, 12, generator=generator).to(dtype).T
    residual = torch.randn(12, 2, generator=generator).to(dtype)
    weight = torch.tensor([1.5, 0.5], dtype=dtype)
    inputs = tuple(t.to(device).requires_grad_() for t in (states, residual, weight))
    references = tuple(t.double().requires_grad_() for t in (states, residual, weight))
    normalized, added = raw_torch.add_rms_norm(*inputs)
    summed = references[0] + references[1]
    expected = functional.rms_norm(summed, (2,), references[2], eps=1e-6)
    compare_gradients(
        normalized.float() + added.float(), expected + summed, inputs, references
    )
    packed = torch.cat((inputs[0], inputs[1]), dim=-1)
    activated = raw_torch.swiglu(packed)
    compare_gradients(
        activated,
        references[0] * functional.silu(references[1]),
        inputs[:2],
        references[:2],
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
def test_linear_loss_gradients(
    device: torch.device, dtype: torch.dtype, reduction: str
) -> None:
    generator = torch.Generator().manual_seed(21)
    states = torch.randn(2, 3, 5, generator=generator).to(dtype)
    weight = torch.randn(7, 5, generator=generator).to(dtype)
    labels = torch.tensor([[0, -100, 6], [1, 3, -100]])
    inputs = tuple(t.to(device).requires_grad_() for t in (states, weight))
    references = tuple(t.double().requires_grad_() for t in (states, weight))
    output = raw_torch.linear_cross_entropy(
        *inputs, labels.to(device), reduction=reduction
    )
    expected = functional.cross_entropy(
        functional.linear(*references).transpose(1, 2), labels, reduction=reduction
    )
    compare_gradients(output, expected, inputs, references)
    torch.testing.assert_close(output.cpu().double(), expected, rtol=1e-5, atol=1e-5)


def test_ignored_loss_and_extreme_logits(device: torch.device) -> None:
    logits = torch.full((2, 3), 1e8, device=device, requires_grad=True)
    labels = torch.tensor([0, 2], device=device)
    loss = raw_torch.cross_entropy(logits, labels)
    empty = raw_torch.cross_entropy(logits, torch.full_like(labels, -100))
    gradient = torch.autograd.grad(empty, logits)[0]
    if device.type == "npu":
        torch.npu.synchronize(device)
    torch.testing.assert_close(loss.cpu(), torch.tensor(3.0).log())
    assert empty.cpu().item() == 0
    assert gradient.cpu().count_nonzero() == 0


def test_tied_topk_and_renormalization(device: torch.device) -> None:
    scores = torch.tensor([[2.0, 2.0, 1.0, 2.0]], device=device)
    weights, indices = raw_torch.moe_topk_route(scores, 2, normalize=True)
    if device.type == "npu":
        torch.npu.synchronize(device)
    torch.testing.assert_close(indices.cpu(), torch.tensor([[0, 1]]))
    torch.testing.assert_close(weights.cpu(), torch.tensor([[0.5, 0.5]]))


def test_tied_embedding_decoder_step(device: torch.device) -> None:
    """Repeated tokens and the output projection must contribute to one gradient."""
    generator = torch.Generator().manual_seed(98)
    token_ids = torch.tensor([[1, 4, 1], [2, 2, 6]])
    parameters = [
        torch.randn(shape, generator=generator) * 0.2
        for shape in [(7, 8), (24, 8), (12, 8), (8, 6)]
    ]
    inputs = tuple(parameter.to(device).requires_grad_() for parameter in parameters)
    table, projection, gate_up, down = inputs
    states = raw_torch.embedding(token_ids.to(device), table)
    projected = raw_torch.linear(raw_torch.rms_norm(states), projection)
    query, key, value = projected.reshape(2, 3, 3, 2, 4).unbind(2)
    context = raw_torch.attention(query, key, value, is_causal=True)
    residual = states + context.flatten(-2)
    packed = raw_torch.linear(raw_torch.rms_norm(residual), gate_up)
    output = residual + raw_torch.linear(raw_torch.swiglu(packed), down)
    loss = raw_torch.linear_cross_entropy(
        output[:, :-1], table, token_ids[:, 1:].to(device)
    )

    references = tuple(parameter.double().requires_grad_() for parameter in parameters)
    table64, projection64, gate_up64, down64 = references
    embeddings = table64[token_ids]
    normalized = functional.rms_norm(embeddings, (8,), eps=1e-6)
    heads = [
        (normalized @ weight.T).reshape(2, 3, 2, 4).transpose(1, 2)
        for weight in projection64.chunk(3)
    ]
    attended = functional.scaled_dot_product_attention(*heads, is_causal=True)
    summed = embeddings + attended.transpose(1, 2).flatten(-2)
    normalized = functional.rms_norm(summed, (8,), eps=1e-6)
    values, gates = (normalized @ gate_up64.T).chunk(2, dim=-1)
    logits = (summed + (values * functional.silu(gates)) @ down64.T) @ table64.T
    expected = functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), token_ids[:, 1:]
    )
    compare_gradients(loss, expected, inputs, references)
    torch.testing.assert_close(loss.cpu().double(), expected, rtol=1e-5, atol=1e-5)


def test_invalid_inputs() -> None:
    states = torch.ones(2, 3)
    with pytest.raises(ValueError, match="dtype"):
        raw_torch.rms_norm(states, torch.ones(3).half())
    with pytest.raises(ValueError, match="shape"):
        raw_torch.layer_norm(states, torch.ones(3), torch.ones(1, 3))
    with pytest.raises(ValueError, match="epsilon"):
        raw_torch.l2_norm(states, -1)
    with pytest.raises(ValueError, match="nonempty"):
        raw_torch.softmax(torch.empty(1, 0))
    with pytest.raises(ValueError, match="even"):
        raw_torch.swiglu(states)
    with pytest.raises(ValueError, match="sum"):
        raw_torch.grouped_gemm(states, torch.ones(2, 3, 4), torch.tensor([3, -1]))
    with pytest.raises(ValueError, match="broadcast"):
        raw_torch.scaled_masked_softmax(states, 1.0, torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="int64"):
        raw_torch.cross_entropy(states, torch.ones(2))
    with pytest.raises(ValueError, match="divisible"):
        raw_torch.attention(torch.ones(1, 2, 3, 4), *[torch.ones(1, 2, 2, 4)] * 2)
    with pytest.raises(ValueError, match="even"):
        raw_torch.rotary_position_embedding(states[None, None], states, states)
