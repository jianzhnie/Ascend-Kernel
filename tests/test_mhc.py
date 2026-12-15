"""mHC mixing tests against an independent FP64 reference."""

import pytest
import torch

from ascendkernel.triton.mhc import mhc_post, mhc_pre_sinkhorn_premix, sinkhorn


def mhc_post_reference(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    combine: torch.Tensor,
) -> torch.Tensor:
    return post.unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.einsum(
        "...io,...id->...od", combine, residual
    )


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize(
    ("dtype", "relative_tolerance", "absolute_tolerance"),
    [(torch.float32, 1e-4, 1e-5), (torch.bfloat16, 0.05, 0.05)],
)
def test_mhc_post_forward_and_gradients(
    dtype: torch.dtype, relative_tolerance: float, absolute_tolerance: float
) -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    arguments = tuple(
        torch.randn(
            shape, dtype=dtype, device="npu", generator=generator
        ).requires_grad_()
        for shape in ((2, 3, 5), (2, 3, 4, 5), (2, 3, 4), (2, 3, 4, 4))
    )
    output_gradient = torch.randn(
        (2, 3, 4, 5), dtype=dtype, device="npu", generator=generator
    )
    output = mhc_post(*arguments)
    gradients = torch.autograd.grad(output, arguments, output_gradient)

    reference_arguments = tuple(
        tensor.detach().cpu().double().requires_grad_() for tensor in arguments
    )
    reference_output = mhc_post_reference(*reference_arguments)
    reference_gradients = torch.autograd.grad(
        reference_output, reference_arguments, output_gradient.cpu().double()
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.cpu().double(),
        reference_output.detach(),
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )
    for gradient, reference_gradient in zip(
        gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(
            gradient.cpu().double(),
            reference_gradient,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
        )


def sinkhorn_reference(
    logits: torch.Tensor, iterations: int, epsilon: float
) -> torch.Tensor:
    normalized = torch.softmax(logits, dim=-1) + epsilon
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)
    for _ in range(iterations - 1):
        normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp(
            min=epsilon
        )
        normalized = normalized / normalized.sum(dim=-2, keepdim=True).clamp(
            min=epsilon
        )
    return normalized / normalized.sum(dim=-1, keepdim=True).clamp(min=epsilon)


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize(
    ("dtype", "relative_tolerance", "absolute_tolerance"),
    [(torch.float32, 1e-4, 1e-5), (torch.bfloat16, 0.05, 0.005)],
)
def test_sinkhorn_forward_and_gradient(
    dtype: torch.dtype, relative_tolerance: float, absolute_tolerance: float
) -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    logits = torch.randn(
        (2, 3, 5), dtype=dtype, device="npu", generator=generator
    ).requires_grad_()
    output_gradient = torch.randn(
        (2, 3, 5), dtype=dtype, device="npu", generator=generator
    )
    output = sinkhorn(logits, iterations=4)
    gradient = torch.autograd.grad(output, logits, output_gradient)[0]
    reference_logits = logits.detach().cpu().double().requires_grad_()
    reference_output = sinkhorn_reference(reference_logits, 4, 1e-6)
    reference_gradient = torch.autograd.grad(
        reference_output, reference_logits, output_gradient.cpu().double()
    )[0]
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.cpu().double(),
        reference_output.detach(),
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )
    torch.testing.assert_close(
        gradient.cpu().double(),
        reference_gradient,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    )


def mhc_pre_reference(
    hidden_states: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    stream_count: int,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flattened = hidden_states.flatten(-2)
    inverse_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + 1e-6)
    mixes = torch.nn.functional.linear(flattened, phi) * inverse_rms
    pre_weight, post_weight, combine_weight = mixes.split(
        [stream_count, stream_count, stream_count * stream_count], dim=-1
    )
    pre_bias, post_bias, combine_bias = bias.split(
        [stream_count, stream_count, stream_count * stream_count], dim=-1
    )
    pre_scale, post_scale, combine_scale = alpha.unbind(0)
    pre = torch.sigmoid(pre_weight * pre_scale + pre_bias) + 1e-6
    post = 2 * torch.sigmoid(post_weight * post_scale + post_bias)
    combine_logits = combine_weight.view(
        *combine_weight.shape[:-1], stream_count, stream_count
    )
    combine_logits = combine_logits * combine_scale + combine_bias.view(
        stream_count, stream_count
    )
    combine = torch.softmax(combine_logits, dim=-1) + 1e-6
    combine = combine / (combine.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(iterations - 1):
        combine = combine / (combine.sum(dim=-1, keepdim=True) + 1e-6)
        combine = combine / (combine.sum(dim=-2, keepdim=True) + 1e-6)
    collapsed = (premix.unsqueeze(-1) * hidden_states).sum(-2)
    return collapsed, post, combine, pre


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize(
    ("dtype", "relative_tolerance", "absolute_tolerance"),
    [(torch.float32, 1e-4, 1e-5), (torch.bfloat16, 0.05, 0.005)],
)
def test_mhc_pre_forward_and_gradients(
    dtype: torch.dtype, relative_tolerance: float, absolute_tolerance: float
) -> None:
    generator = torch.Generator(device="npu").manual_seed(42)
    shapes = ((2, 4, 8), (24, 32), (3,), (24,), (2, 4))
    arguments = tuple(
        torch.randn(
            shape, dtype=dtype, device="npu", generator=generator
        ).requires_grad_()
        for shape in shapes
    )
    outputs = mhc_pre_sinkhorn_premix(*arguments)
    output_gradients = tuple(
        torch.randn(output.shape, dtype=dtype, device="npu", generator=generator)
        for output in outputs
    )
    gradients = torch.autograd.grad(outputs, arguments, output_gradients)
    reference_arguments = tuple(
        tensor.detach().cpu().double().requires_grad_() for tensor in arguments
    )
    reference_outputs = mhc_pre_reference(*reference_arguments, 4, 20)
    reference_gradients = torch.autograd.grad(
        reference_outputs,
        reference_arguments,
        tuple(gradient.cpu().double() for gradient in output_gradients),
    )
    torch.npu.synchronize()
    for output, reference_output in zip(outputs, reference_outputs, strict=True):
        torch.testing.assert_close(
            output.cpu().double(),
            reference_output.detach(),
            rtol=relative_tolerance,
            atol=absolute_tolerance,
        )
    for gradient, reference_gradient in zip(
        gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(
            gradient.cpu().double(),
            reference_gradient,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
        )
