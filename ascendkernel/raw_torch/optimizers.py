"""Functional optimizer steps with FP32 state and no parameter mutation."""

import torch


def clip_gradients(
    gradients: tuple[torch.Tensor, ...], maximum: float
) -> tuple[torch.Tensor, ...]:
    """Return global L2 norm followed by globally clipped gradients."""
    if not gradients or maximum < 0:
        raise ValueError("expected gradients and nonnegative maximum norm")
    norm = (
        torch.stack([gradient.float().square().sum() for gradient in gradients])
        .sum()
        .sqrt()
    )
    coefficient = (maximum / (norm + 1e-6)).clamp_max(1)
    return (
        norm,
        *[
            (gradient.float() * coefficient).to(gradient.dtype)
            for gradient in gradients
        ],
    )


def unscale_check(
    gradients: tuple[torch.Tensor, ...], scale: float
) -> tuple[torch.Tensor, ...]:
    """Return a scalar nonfinite flag followed by unscaled FP32 gradients."""
    if not gradients or scale <= 0:
        raise ValueError("expected gradients and positive loss scale")
    outputs = tuple(gradient.float() / scale for gradient in gradients)
    return (
        ~torch.stack([torch.isfinite(gradient).all() for gradient in outputs]).all(),
        *outputs,
    )


def sgd(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    velocity: torch.Tensor,
    learning_rate: float,
    *,
    momentum: float = 0.0,
    decay: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update a matching momentum buffer with coupled L2 regularization."""
    if (
        parameter.shape != gradient.shape
        or velocity.shape != parameter.shape
        or min(learning_rate, momentum, decay) < 0
    ):
        raise ValueError("invalid SGD shapes or hyperparameters")
    updated = velocity.float() * momentum + gradient.float() + decay * parameter.float()
    return (parameter.float() - learning_rate * updated).to(parameter.dtype), updated


def adam(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    step: int,
    learning_rate: float,
    *,
    betas: tuple[float, float] = (0.9, 0.999),
    epsilon: float = 1e-8,
    decay: float = 0.0,
    decoupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return parameter and corrected-step Adam or AdamW moment states."""
    if (
        any(tensor.shape != parameter.shape for tensor in (gradient, first, second))
        or step < 1
        or min(learning_rate, decay) < 0
        or epsilon <= 0
        or not all(0 <= rate < 1 for rate in betas)
    ):
        raise ValueError("invalid Adam parameters")
    beta1, beta2 = betas
    values = parameter.float()
    update = gradient.float()
    if decoupled:
        values = values * (1 - learning_rate * decay)
    else:
        update = update + decay * values
    mean = first.float() * beta1 + update * (1 - beta1)
    variance = second.float() * beta2 + update.square() * (1 - beta2)
    denominator = (variance / (1 - beta2**step)).sqrt() + epsilon
    result = values - learning_rate * (mean / (1 - beta1**step)) / denominator
    return result.to(parameter.dtype), mean, variance


def adafactor(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    row_variance: torch.Tensor,
    column_variance: torch.Tensor,
    learning_rate: float,
    *,
    beta: float = 0.99,
    epsilon: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matrix Adafactor with fixed decay, unit RMS clipping and absolute step."""
    if (
        parameter.ndim != 2
        or parameter.shape != gradient.shape
        or row_variance.shape != parameter.shape[:1]
        or column_variance.shape != parameter.shape[1:]
        or not 0 <= beta < 1
        or epsilon <= 0
        or learning_rate < 0
    ):
        raise ValueError("invalid Adafactor parameters")
    squares = gradient.float().square() + epsilon
    rows = beta * row_variance.float() + (1 - beta) * squares.mean(1)
    columns = beta * column_variance.float() + (1 - beta) * squares.mean(0)
    variance = (rows / rows.mean())[:, None] * columns
    update = gradient.float() * variance.rsqrt()
    update = update / update.square().mean().sqrt().clamp_min(1.0)
    return (
        (parameter.float() - learning_rate * update).to(parameter.dtype),
        rows,
        columns,
    )


def newton_schulz(matrix: torch.Tensor, iterations: int = 5) -> torch.Tensor:
    """Quintic Muon iteration on the shorter dimension with FP32 products."""
    if matrix.ndim != 2 or iterations < 1:
        raise ValueError("expected a matrix and positive iteration count")
    transpose = matrix.size(0) > matrix.size(1)
    x = matrix.T.float() if transpose else matrix.float()
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(iterations):
        gram = x @ x.T
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return x.T if transpose else x


def muon(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    velocity: torch.Tensor,
    learning_rate: float,
    momentum: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nesterov Muon update with an unadjusted learning rate."""
    if (
        parameter.ndim != 2
        or parameter.shape != gradient.shape
        or velocity.shape != parameter.shape
        or not 0 <= momentum < 1
        or learning_rate < 0
    ):
        raise ValueError("invalid Muon inputs")
    updated = momentum * velocity.float() + (1 - momentum) * gradient.float()
    direction = (1 - momentum) * gradient.float() + momentum * updated
    return (parameter.float() - learning_rate * newton_schulz(direction)).to(
        parameter.dtype
    ), updated
