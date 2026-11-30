"""Run all public Triton kernels on one Ascend NPU."""

import torch
import torch_npu

from ascendkernel.triton import (
    flash_attention,
    gemm,
    grouped_gemm,
    rms_norm,
    rotary_position_embedding,
    swiglu,
)


def main() -> None:
    if not torch.npu.is_available():
        raise RuntimeError("an Ascend NPU is required")
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(2026)

    left = torch.randn((37, 64), device=device, dtype=dtype, generator=generator)
    right = torch.randn((64, 48), device=device, dtype=dtype, generator=generator)
    dense_output = gemm(left, right)

    grouped_weights = torch.randn(
        (2, 64, 48), device=device, dtype=dtype, generator=generator
    )
    group_row_counts = torch.tensor([20, 17], dtype=torch.int64)
    grouped_output = grouped_gemm(left, grouped_weights, group_row_counts)

    query = torch.randn((2, 17, 4, 32), device=device, dtype=dtype, generator=generator)
    key = torch.randn((2, 33, 2, 32), device=device, dtype=dtype, generator=generator)
    value = torch.randn((2, 33, 2, 32), device=device, dtype=dtype, generator=generator)
    attention_output = flash_attention(query, key, value, is_causal=True)

    hidden_states = torch.randn(
        (8, 64), device=device, dtype=dtype, generator=generator
    )
    norm_weight = torch.randn((64,), device=device, dtype=dtype, generator=generator)
    normalized_output = rms_norm(hidden_states, norm_weight)

    gated_states = torch.randn(
        (8, 128), device=device, dtype=dtype, generator=generator
    )
    swiglu_output = swiglu(gated_states)

    rope_states = torch.randn(
        (2, 17, 4, 32), device=device, dtype=dtype, generator=generator
    )
    positions = torch.arange(17, device=device, dtype=torch.float32)
    frequencies = torch.arange(16, device=device, dtype=torch.float32) / 16
    angles = positions[:, None] * frequencies[None, :]
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
    rope_output = rotary_position_embedding(rope_states, cosine, sine)

    torch.npu.synchronize()
    outputs = {
        "gemm": dense_output,
        "grouped_gemm": grouped_output,
        "flash_attention": attention_output,
        "rms_norm": normalized_output,
        "swiglu": swiglu_output,
        "rope": rope_output,
    }
    print(f"torch_npu: {torch_npu.__version__}")
    for name, output in outputs.items():
        print(f"{name}: shape={tuple(output.shape)}, dtype={output.dtype}")


if __name__ == "__main__":
    main()
