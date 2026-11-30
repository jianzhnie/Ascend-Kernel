"""Run stage-four sparse, specialized, and quantized kernels."""

import torch
import torch_npu

from ascendkernel.triton import (
    engram_gate,
    fp8_gemm,
    lightning_indexer_score,
    mhc_post,
    mhc_pre_sinkhorn_premix,
    sparse_mla,
)


def main() -> None:
    if not torch.npu.is_available():
        raise RuntimeError("an Ascend NPU is required")
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(2026)
    query = torch.randn((1, 4, 2, 16), device=device, dtype=dtype, generator=generator)
    keys = torch.randn((1, 6, 16), device=device, dtype=dtype, generator=generator)
    weights = torch.randn((1, 4, 2), device=device, dtype=dtype, generator=generator)
    scores = lightning_indexer_score(query, keys, weights)

    latent_key = torch.randn(
        (1, 6, 1, 16), device=device, dtype=dtype, generator=generator
    )
    latent_value = torch.randn(
        (1, 6, 1, 16), device=device, dtype=dtype, generator=generator
    )
    indices = torch.tensor([[[3], [0], [5], [2]]], device=device)
    attention_output = sparse_mla(query, latent_key, latent_value, indices)

    hidden_states = torch.randn((1, 2, 4, 8), device=device, dtype=torch.float32)
    phi = torch.randn((24, 32), device=device, dtype=torch.float32)
    alpha = torch.randn((3,), device=device, dtype=torch.float32)
    bias = torch.randn((24,), device=device, dtype=torch.float32)
    premix = torch.rand((1, 2, 4), device=device)
    collapsed, post, combine, _ = mhc_pre_sinkhorn_premix(
        hidden_states, phi, alpha, bias, premix, iterations=3
    )
    mhc_output = mhc_post(collapsed, hidden_states, post, combine)

    engram_states = torch.randn((2, 4, 8), device=device, dtype=torch.float32)
    kv = torch.randn((2, 5, 8), device=device, dtype=torch.float32)
    engram_weight = torch.randn((4, 8), device=device, dtype=torch.float32)
    engram_output = engram_gate(engram_states, kv, engram_weight)

    left = torch.randn((4, 16), device=device, dtype=dtype, generator=generator)
    right = torch.randn((16, 8), device=device, dtype=dtype, generator=generator)
    gemm_output = fp8_gemm(left, right)

    torch.npu.synchronize()
    print(f"torch_npu: {torch_npu.__version__}")
    print(
        f"indexer: {tuple(scores.shape)}, sparse MLA: {tuple(attention_output.shape)}"
    )
    print(f"mHC: {tuple(mhc_output.shape)}, Engram: {tuple(engram_output.shape)}")
    print(f"FP8 reference GEMM: {tuple(gemm_output.shape)}")


if __name__ == "__main__":
    main()
