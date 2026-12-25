"""Out-of-place eager vector baselines for dense FP16, BF16 and FP32 tensors."""

import math

import torch


def validate_inputs(first: torch.Tensor, *others: torch.Tensor) -> None:
    """Require nonempty strided tensors with a shared floating dtype and device."""
    if first.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected float16, bfloat16 or float32")
    for tensor in (first, *others):
        if tensor.dtype != first.dtype or tensor.device != first.device:
            raise ValueError("all inputs must share dtype and device")
        if tensor.layout != torch.strided or tensor.ndim == 0 or tensor.numel() == 0:
            raise ValueError("expected nonempty dense tensors of rank at least one")


def validate_normalization(
    hidden_states: torch.Tensor, epsilon: float, *parameters: torch.Tensor
) -> None:
    validate_inputs(hidden_states, *parameters)
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and non-negative")
    if any(parameter.shape != hidden_states.shape[-1:] for parameter in parameters):
        raise ValueError("affine parameters must have shape [hidden_size]")


def rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Normalize [..., H] in FP32 with optional [H] scale and restore input dtype."""
    parameters = () if weight is None else (weight,)
    validate_normalization(hidden_states, epsilon, *parameters)
    states = hidden_states.float()
    normalized = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + epsilon)
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(hidden_states.dtype)


def add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and summed [..., H] tensors, rounding after FP32 addition."""
    validate_inputs(hidden_states, residual, weight)
    if hidden_states.shape != residual.shape:
        raise ValueError("residual and hidden states must have the same shape")
    summed = hidden_states.float() + residual.float()
    normalized = rms_norm(summed, weight.float(), epsilon)
    return normalized.to(hidden_states.dtype), summed.to(hidden_states.dtype)


def layer_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    """Normalize [..., H] with FP32 population variance and [H] scale and bias."""
    validate_normalization(hidden_states, epsilon, weight, bias)
    states = hidden_states.float()
    centered = states - states.mean(-1, keepdim=True)
    variance = centered.square().mean(-1, keepdim=True)
    normalized = centered * torch.rsqrt(variance + epsilon)
    return (normalized * weight.float() + bias.float()).to(hidden_states.dtype)


def l2_norm(hidden_states: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Normalize each [..., H] row by sqrt(sum(x²) + epsilon) in FP32."""
    validate_normalization(hidden_states, epsilon)
    states = hidden_states.float()
    inverse_norm = torch.rsqrt(states.square().sum(-1, keepdim=True) + epsilon)
    return (states * inverse_norm).to(hidden_states.dtype)


def swiglu(hidden_states: torch.Tensor) -> torch.Tensor:
    """Map [..., 2H] packed as [values, gates] to values times SiLU(gates)."""
    validate_inputs(hidden_states)
    if hidden_states.shape[-1] % 2:
        raise ValueError("SwiGLU requires an even last dimension")
    values, gates = hidden_states.float().chunk(2, dim=-1)
    return (values * (gates * torch.sigmoid(gates))).to(hidden_states.dtype)


def geglu(hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply exact GELU to the gate half of [..., 2H] in FP32."""
    validate_inputs(hidden_states)
    if hidden_states.shape[-1] % 2:
        raise ValueError("GeGLU requires an even last dimension")
    values, gates = hidden_states.float().chunk(2, dim=-1)
    activated = 0.5 * gates * (1.0 + torch.erf(gates / math.sqrt(2.0)))
    return (values * activated).to(hidden_states.dtype)


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Compute stable probabilities over the last axis of finite [..., V] rows."""
    validate_inputs(logits)
    return torch.softmax(logits.float(), dim=-1).to(logits.dtype)
