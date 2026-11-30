"""Run stage-two training, MoE, convolution, and attention backward passes."""

import torch
import torch_npu

from ascendkernel.triton import (
    causal_conv1d,
    cross_entropy,
    flash_attention,
    fused_linear_cross_entropy,
    grouped_gemm,
    moe_token_permute,
    moe_token_unpermute,
)


def main() -> None:
    if not torch.npu.is_available():
        raise RuntimeError("an Ascend NPU is required")
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(2026)

    hidden_states = torch.randn(
        (8, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    classifier = torch.randn(
        (32, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    labels = torch.randint(0, 32, (8,), device=device)
    loss = fused_linear_cross_entropy(
        hidden_states, classifier, labels, vocabulary_tile_size=11
    )
    logits = hidden_states @ classifier.t()
    loss = loss + cross_entropy(logits, labels)

    topk_indices = torch.tensor(
        [[0, 1], [1, 2], [0, 0], [2, 1], [0, 2], [1, 0], [2, 2], [0, 1]],
        device=device,
    )
    topk_weights = torch.rand((8, 2), device=device, dtype=dtype).requires_grad_()
    permuted, sorted_indices, counts = moe_token_permute(hidden_states, topk_indices, 3)
    expert_weights = torch.randn(
        (3, 16, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    expert_output = grouped_gemm(permuted, expert_weights, counts)
    moe_output = moe_token_unpermute(
        expert_output, sorted_indices, 2, topk_weights.flatten()
    )
    loss = loss + moe_output.float().mean()

    sequence = torch.randn(
        (2, 7, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    convolution_weight = torch.randn(
        (4, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    loss = loss + causal_conv1d(sequence, convolution_weight).float().mean()

    query = torch.randn(
        (2, 7, 4, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    key = torch.randn(
        (2, 11, 2, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    value = torch.randn(
        (2, 11, 2, 16), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    attention_output = flash_attention(query, key, value, is_causal=True)
    loss = loss + attention_output.float().mean()

    loss.backward()
    torch.npu.synchronize()
    print(f"torch_npu: {torch_npu.__version__}")
    print(f"loss: {loss.item():.6f}")
    print(f"expert counts: {counts.cpu().tolist()}")
    print(f"classifier gradient: {tuple(classifier.grad.shape)}")
    print(f"expert gradient: {tuple(expert_weights.grad.shape)}")
    print(f"query gradient: {tuple(query.grad.shape)}")


if __name__ == "__main__":
    main()
