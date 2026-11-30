"""Run stage-one training kernels and their backward passes on Ascend."""

import torch
import torch_npu

from ascendkernel.triton import (
    add_rms_norm,
    clipped_swiglu,
    l2_norm,
    rms_norm,
    rotary_position_embedding_qk,
    swiglu,
)


def main() -> None:
    if not torch.npu.is_available():
        raise RuntimeError("an Ascend NPU is required")
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(2026)
    hidden_states = torch.randn(
        (2, 7, 32), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    residual = torch.randn(
        (2, 7, 32), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    weight = torch.randn((32,), device=device, dtype=dtype, generator=generator)
    weight.requires_grad_()

    normalized = rms_norm(hidden_states, weight)
    added, new_residual = add_rms_norm(hidden_states, residual, weight)
    l2_normalized = l2_norm(hidden_states)
    gated_states = torch.randn(
        (2, 7, 64), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    activated = swiglu(gated_states)
    clipped = clipped_swiglu(gated_states, limit=2.0, alpha=1.7, bias=0.3)

    query = torch.randn(
        (2, 7, 4, 32), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    key = torch.randn(
        (2, 7, 2, 32), device=device, dtype=dtype, generator=generator
    ).requires_grad_()
    positions = torch.arange(7, device=device, dtype=torch.float32)
    frequencies = torch.arange(8, device=device, dtype=torch.float32) / 8
    angles = positions[:, None] * frequencies[None, :]
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
    rotated_query, rotated_key = rotary_position_embedding_qk(
        query, key, cosine, sine, rotary_dimension=16
    )

    loss = normalized.float().mean() + added.float().mean()
    loss += new_residual.float().mean() + l2_normalized.float().mean()
    loss += activated.float().mean() + clipped.float().mean()
    loss += rotated_query.float().mean() + rotated_key.float().mean()
    loss.backward()
    torch.npu.synchronize()
    print(f"torch_npu: {torch_npu.__version__}")
    print(f"loss: {loss.item():.6f}")
    print(f"hidden gradient: {tuple(hidden_states.grad.shape)}")
    print(f"residual gradient: {tuple(residual.grad.shape)}")
    print(f"query gradient: {tuple(query.grad.shape)}")
    print(f"key gradient: {tuple(key.grad.shape)}")


if __name__ == "__main__":
    main()
