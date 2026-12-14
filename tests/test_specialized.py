"""Numerical and gradient tests for specialized.py."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from ascendkernel.triton import (
    chunk_gated_delta_rule,
    chunk_local_cumsum,
    engram_gate,
    mhc_post,
    mhc_pre_sinkhorn_premix,
    sinkhorn,
    solve_tril,
    varlen_gated_delta_rule,
)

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


def test_cumsum_and_solve_tril() -> None:
    hidden_states = random_tensor((2, 5, 3), torch.float32, 508)
    actual = chunk_local_cumsum(hidden_states, chunk_size=2)
    expected = hidden_states.clone()
    expected[:, 0:2] = hidden_states[:, 0:2].cumsum(1)
    expected[:, 2:4] = hidden_states[:, 2:4].cumsum(1)
    expected[:, 4:5] = hidden_states[:, 4:5]
    assert_close(actual, expected, tolerance=1e-5)
    coefficients = torch.tensor(
        [[[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, -1.0, 1.0]]],
        device="npu",
    )
    right_hand_side = torch.tensor([[[2.0], [5.0], [1.0]]], device="npu")
    actual_solution = solve_tril(coefficients, right_hand_side)
    assert_close(actual_solution, torch.linalg.solve(coefficients, right_hand_side))


def test_gated_delta_rule_forward_and_backward() -> None:
    query = random_tensor((1, 3, 1, 2), torch.float32, 509).requires_grad_()
    key = random_tensor((1, 3, 1, 2), torch.float32, 510).requires_grad_()
    value = random_tensor((1, 3, 2, 3), torch.float32, 511).requires_grad_()
    decay = torch.nn.functional.logsigmoid(random_tensor((1, 3, 2), torch.float32, 512))
    beta = torch.sigmoid(random_tensor((1, 3, 2), torch.float32, 513))
    actual, final_state = chunk_gated_delta_rule(query, key, value, decay, beta)
    state = torch.zeros((1, 2, 2, 3), device="npu")
    expected_parts = []
    for timestep in range(3):
        state = state * torch.exp(decay[:, timestep]).view(-1, 1, 1)
        state = state + beta[:, timestep].view(-1, 1, 1) * (
            key[:, timestep, 0].unsqueeze(-1) * value[:, timestep].unsqueeze(-2)
        )
        expected_part = (query[:, timestep, 0].unsqueeze(-2) @ state).squeeze(-2)
        expected_parts.append(expected_part * 2**-0.5)
    expected = torch.stack(expected_parts, dim=1)
    assert_close(actual, expected, tolerance=1e-4)
    assert_close(final_state, state, tolerance=1e-4)
    gradient = random_tensor(actual.shape, actual.dtype, 514)
    actual_gradient = torch.autograd.grad(actual, (query, key, value), gradient)[0]
    expected_gradient = torch.autograd.grad(expected, (query, key, value), gradient)[0]
    assert_close(actual_gradient, expected_gradient, tolerance=1e-3)


def test_varlen_gated_delta_rule_states_and_gradient() -> None:
    query = random_tensor((5, 1, 2), torch.float32, 525).requires_grad_()
    key = random_tensor((5, 1, 2), torch.float32, 526)
    value = random_tensor((5, 2, 3), torch.float32, 527)
    decay = torch.nn.functional.logsigmoid(random_tensor((5, 2), torch.float32, 528))
    beta = torch.sigmoid(random_tensor((5, 2), torch.float32, 529))
    initial_states = random_tensor((3, 2, 2, 3), torch.float32, 530)
    actual, final_states = varlen_gated_delta_rule(
        query,
        key,
        value,
        decay,
        beta,
        torch.tensor([0, 2, 2, 5], device="npu"),
        initial_states,
        chunk_size=2,
    )
    expected_parts = []
    expected_states = []
    for batch_index, (start, end) in enumerate(((0, 2), (2, 2), (2, 5))):
        state = initial_states[batch_index].clone()
        outputs = []
        for sequence_index in range(start, end):
            state = state * torch.exp(decay[sequence_index]).view(2, 1, 1)
            update = key[sequence_index, 0].unsqueeze(-1)
            update = update * value[sequence_index].unsqueeze(-2)
            state = state + beta[sequence_index].view(2, 1, 1) * update
            output = query[sequence_index, 0].unsqueeze(-2) @ state
            outputs.append(output.squeeze(-2) * 2**-0.5)
        if outputs:
            expected_parts.append(torch.stack(outputs))
        expected_states.append(state)
    expected = torch.cat(expected_parts)
    assert_close(actual, expected, tolerance=1e-4)
    assert_close(final_states, torch.stack(expected_states), tolerance=1e-4)
    gradient = random_tensor(actual.shape, actual.dtype, 531)
    actual_gradient = torch.autograd.grad(actual, query, gradient)[0]
    expected_gradient = torch.autograd.grad(expected, query, gradient)[0]
    assert_close(actual_gradient, expected_gradient, tolerance=1e-3)


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.float32, 1e-3), (torch.bfloat16, 2e-2)],
)
def test_sinkhorn_rows_columns_and_gradient(
    dtype: torch.dtype, tolerance: float
) -> None:
    logits = random_tensor((3, 4), dtype, 515).requires_grad_()
    actual = sinkhorn(logits, iterations=200)
    assert_close(
        actual.sum(-2), torch.full((4,), 0.75, device="npu"), tolerance=tolerance
    )
    assert_close(actual.sum(-1), torch.ones(3, device="npu"), tolerance=tolerance)
    reference = logits.detach().clone().requires_grad_()
    expected = torch.softmax(reference.float(), dim=-1) + 1e-6
    expected = expected / expected.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    for _ in range(199):
        expected = expected / expected.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        expected = expected / expected.sum(dim=-2, keepdim=True).clamp(min=1e-6)
    expected = expected / expected.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    gradient = random_tensor(actual.shape, actual.dtype, 516)
    actual_gradient = torch.autograd.grad((actual * gradient).sum(), logits)[0]
    expected_gradient = torch.autograd.grad(
        (expected * gradient.float()).sum(), reference
    )[0]
    assert_close(actual_gradient, expected_gradient, tolerance=tolerance)


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)],
)
def test_mhc_pre_post(dtype: torch.dtype, tolerance: float) -> None:
    hidden_states = random_tensor((2, 2, 4, 8), dtype, 517)
    phi = random_tensor((24, 32), dtype, 518)
    alpha = random_tensor((3,), dtype, 519)
    bias = random_tensor((24,), dtype, 520)
    premix = torch.rand((2, 2, 4), device="npu")
    collapsed, post, combine, pre = mhc_pre_sinkhorn_premix(
        hidden_states, phi, alpha, bias, premix, hc_mult=4, iterations=3
    )
    flattened = hidden_states.flatten(-2).float()
    inv_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + 1e-6)
    mixes = torch.nn.functional.linear(flattened, phi.float()) * inv_rms
    pre_w, post_w, comb_w = mixes.split([4, 4, 16], dim=-1)
    pre_b, post_b, comb_b = bias.split([4, 4, 16], dim=-1)
    pre_scale, post_scale, comb_scale = alpha.unbind(0)
    expected_pre = torch.sigmoid(pre_w * pre_scale + pre_b) + 1e-6
    expected_post = 2 * torch.sigmoid(post_w * post_scale + post_b)
    comb = (
        torch.softmax(comb_w.view(2, 2, 4, 4) * comb_scale + comb_b.view(4, 4), -1)
        + 1e-6
    )
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(2):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    expected_collapsed = (premix.float().unsqueeze(-1) * hidden_states.float()).sum(-2)
    assert_close(collapsed, expected_collapsed, tolerance=tolerance)
    assert_close(post, expected_post, tolerance=tolerance)
    assert_close(combine, comb, tolerance=tolerance)
    assert_close(pre, expected_pre, tolerance=tolerance)
    collapsed = collapsed.detach().requires_grad_()
    residual = hidden_states.detach().requires_grad_()
    post = post.detach().requires_grad_()
    combine = combine.detach().requires_grad_()
    output = mhc_post(collapsed, residual, post, combine)
    mixed = (combine.unsqueeze(-1) * residual.unsqueeze(-2)).sum(-3)
    expected_output = post.unsqueeze(-1) * collapsed.unsqueeze(-2) + mixed
    assert_close(output, expected_output, tolerance=tolerance)
    post_gradient = random_tensor(output.shape, output.dtype, 524)
    actual_gradients = torch.autograd.grad(
        output, (collapsed, residual, post, combine), post_gradient
    )
    expected_gradients = torch.autograd.grad(
        expected_output, (collapsed, residual, post, combine), post_gradient
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert_close(actual_gradient, expected_gradient, tolerance=tolerance)


def test_engram_gate() -> None:
    hidden_states = random_tensor((3, 2, 16), torch.float32, 521)
    kv = random_tensor((3, 3, 16), torch.float32, 522)
    weight = random_tensor((2, 16), torch.float32, 523)
    actual = engram_gate(hidden_states, kv, weight)
    reciprocal_x = torch.rsqrt(hidden_states.square().mean(-1) + 1e-6)
    reciprocal_key = torch.rsqrt(kv[:, :2].square().mean(-1) + 1e-6)
    raw_dot = (hidden_states * weight * kv[:, :2]).sum(-1)
    normalized = raw_dot * reciprocal_x * reciprocal_key / 4
    gate = torch.sigmoid(normalized.sign() * normalized.abs().clamp(min=1e-6).sqrt())
    expected = hidden_states + gate.unsqueeze(-1) * kv[:, 2].unsqueeze(1)
    assert_close(actual, expected, tolerance=1e-4)


def test_sinkhorn_extreme_logits_remain_stable() -> None:
    logits = torch.tensor(
        [[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]],
        dtype=torch.float32,
        device="npu",
        requires_grad=True,
    )
    actual = sinkhorn(logits, iterations=5)
    assert torch.isfinite(actual).all()
    assert_close(actual.sum(-1), torch.ones(2, device="npu"), tolerance=1e-3)
    actual.sum().backward()
    assert torch.isfinite(logits.grad).all()
