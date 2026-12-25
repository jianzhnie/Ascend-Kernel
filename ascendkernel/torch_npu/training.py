"""Ascend loss, sampling and functional AdamW kernels."""

import torch

from ascendkernel.torch_npu.runtime import backend, require_indices


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Unreduced FP32 CE on [T,V], including zeros for ignored targets."""
    if (
        logits.ndim != 2
        or labels.shape != logits.shape[:1]
        or labels.dtype != torch.long
    ):
        raise ValueError("expected [T,V] scores and int64 [T] labels")
    require_indices(logits, labels)
    return backend(logits).npu_cross_entropy_loss(
        logits.float(), labels, reduction="none"
    )[0]


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    losses = token_loss(logits, labels)
    return losses.sum() / (labels != -100).sum().clamp_min(1)


def linear_cross_entropy(
    states: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    extension = backend(states, weight)
    return cross_entropy(extension.npu_linear(states.float(), weight.float()), labels)


def adamw(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    step: int,
    learning_rate: float,
    decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clone the optimizer state to keep all measured updates independent."""
    if (
        step < 1
        or any(tensor.shape != parameter.shape for tensor in (gradient, first, second))
        or not all(0 <= beta < 1 for beta in betas)
        or min(learning_rate, decay) < 0
        or epsilon <= 0
    ):
        raise ValueError("invalid AdamW parameters")
    extension = backend(parameter, gradient)
    if any(
        t.device != parameter.device or t.dtype != torch.float32
        for t in (first, second)
    ):
        raise ValueError("expected colocated FP32 optimizer states")
    updated = parameter.float().clone()
    mean, variance = first.clone(), second.clone()
    beta1, beta2 = betas
    extension.npu_apply_adam_w(
        beta1 ** (step - 1),
        beta2 ** (step - 1),
        learning_rate,
        decay,
        beta1,
        beta2,
        epsilon,
        gradient.float(),
        None,
        False,
        False,
        out=(updated, mean, variance),
    )
    return updated.to(parameter.dtype), mean, variance


def topk_topp(logits: torch.Tensor, topk: int, topp: float) -> torch.Tensor:
    """Filter distinct [B,V] scores and produce FP32 sampling probabilities."""
    if (
        logits.ndim != 2
        or not 1 <= topk <= min(logits.size(1), 1024)
        or not 0 < topp <= 1
    ):
        raise ValueError("invalid top-k/top-p filter")
    extension = backend(logits)
    p = logits.new_full((logits.size(0),), topp, dtype=torch.float32)
    k = logits.new_full(p.shape, topk, dtype=torch.int32)
    return extension.npu_top_k_top_p(logits.float(), p, k).softmax(-1)


def sinkhorn(logits: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    if (
        logits.ndim not in (3, 4)
        or logits.size(-1) not in (4, 6, 8)
        or logits.size(-1) != logits.size(-2)
        or not 1 <= iterations <= 100
    ):
        raise ValueError("expected square 4/6/8-way stream logits and 1-100 iterations")
    return backend(logits).npu_mhc_sinkhorn(
        logits.float(), eps=1e-6, num_iters=iterations
    )[0]
