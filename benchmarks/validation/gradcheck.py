"""Independent FP64 gradient checks for differentiable operators."""

import torch


def check_dense_gemm_gradients(seed: int = 42) -> None:
    generator = torch.Generator().manual_seed(seed)
    input_tensor = torch.randn((3, 4), dtype=torch.float64, generator=generator)
    weight = torch.randn((2, 4), dtype=torch.float64, generator=generator)
    input_tensor.requires_grad_()
    weight.requires_grad_()
    torch.autograd.gradcheck(
        lambda current_input, current_weight: current_input @ current_weight.T,
        (input_tensor, weight),
    )
