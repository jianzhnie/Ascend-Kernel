"""Native vector operators adapted to the eager residual and gate conventions."""

import torch

from ascendkernel.raw_torch.vector import validate_normalization
from ascendkernel.torch_npu.runtime import HALF, backend, require_indices


def rms_norm(
    states: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    validate_normalization(states, epsilon, weight)
    return backend(states, weight).npu_rms_norm(states, weight, epsilon)[0]


def gemma_rms_norm(
    states: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    validate_normalization(states, epsilon, weight)
    return backend(states, weight).npu_gemma_rms_norm(states, weight, epsilon)[0]


def add_rms_norm(
    states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized output and new residual, excluding inverse RMS."""
    validate_normalization(states, epsilon, weight)
    if residual.shape != states.shape:
        raise ValueError("residual shape mismatch")
    extension = backend(states, residual, weight)
    normalized, _, summed = extension.npu_add_rms_norm(
        states, residual, weight, epsilon
    )
    return normalized, summed


def add_rms_norm_quant(
    states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse residual, RMS and dynamic INT8 rounding before the output cast."""
    validate_normalization(states, epsilon, weight)
    if states.shape != residual.shape:
        raise ValueError("residual shape mismatch")
    extension = backend(states, residual, weight, dtypes=HALF)
    codes, _, summed, scales, _ = extension.npu_add_rms_norm_dynamic_quant(
        states, residual, weight, epsilon=epsilon, output_mask=[True, True]
    )
    return codes, torch.where(scales == 0, 1.0, scales).unsqueeze(-1), summed


def layer_norm(
    states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    validate_normalization(states, epsilon, weight, bias)
    return backend(states, weight, bias).npu_layer_norm_eval(
        states, [states.size(-1)], weight, bias, epsilon
    )


def add_layer_norm(
    states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_normalization(states, epsilon, weight, bias)
    if states.shape != residual.shape:
        raise ValueError("residual shape mismatch")
    output, _, _, summed = backend(states, residual, weight, bias).npu_add_layer_norm(
        states, residual, weight, bias, epsilon, True
    )
    return output, summed


def swap_gates(packed: torch.Tensor) -> torch.Tensor:
    """Exchange [value,gate] and [gate,value] halves."""
    if packed.ndim == 0 or packed.size(-1) % 2:
        raise ValueError("packed gating requires an even feature dimension")
    values, gates = packed.chunk(2, -1)
    return torch.cat((gates, values), -1)


def swiglu(packed: torch.Tensor) -> torch.Tensor:
    return backend(packed).npu_swiglu(swap_gates(packed), -1)


def swiglu_backward(packed: torch.Tensor, upstream: torch.Tensor) -> torch.Tensor:
    """Compute d[value,gate] from dY without allocating an autograd graph."""
    if packed.shape != (*upstream.shape[:-1], 2 * upstream.size(-1)):
        raise ValueError("expected half-width upstream gradient")
    result = backend(packed, upstream).npu_swiglu_backward(
        upstream, swap_gates(packed), -1
    )
    return swap_gates(result)


def swiglu_quant(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if packed.ndim < 2 or packed.size(-1) % 2 or packed.size(-1) > 8192:
        raise ValueError("expected even gate width up to 8192")
    # CANN requires a smoothing row and its group boundary even for unit scaling.
    codes, scales = backend(packed, dtypes=HALF).npu_swiglu_quant(
        packed,
        smooth_scales=packed.new_ones((1, packed.size(-1) // 2), dtype=torch.float32),
        group_index=packed.new_full(
            (1,), packed.numel() // packed.size(-1), dtype=torch.int32
        ),
        activate_left=False,
        quant_mode=1,
    )
    return codes, torch.where(
        (scales > 0) & scales.isfinite(), scales.reciprocal(), 1.0
    ).unsqueeze(-1)


def geglu(packed: torch.Tensor) -> torch.Tensor:
    if packed.ndim == 0 or packed.size(-1) % 2:
        raise ValueError("GeGLU requires an even feature dimension")
    return backend(packed).npu_geglu(
        packed, dim=-1, approximate=0, activate_left=False
    )[0]


def scaled_masked_softmax(
    scores: torch.Tensor, scale: float, keep: torch.Tensor
) -> torch.Tensor:
    """Interpret True as valid and zero fully masked rows, including gradients."""
    if keep.dtype != torch.bool or keep.device != scores.device or scores.ndim < 2:
        raise ValueError("expected a boolean mask on the score device")
    extension = backend(scores)
    valid = keep.expand_as(scores)
    nonempty = valid.any(dim=-1, keepdim=True)
    blocked = (~valid & nonempty).reshape(-1, 1, *scores.shape[-2:])
    output = extension.npu_scaled_masked_softmax(
        scores.reshape_as(blocked), blocked, scale
    )
    return output.reshape_as(scores).masked_fill(~valid, 0.0)


def scatter(
    states: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Out-of-place row scatter for a full int64 permutation per column."""
    require_indices(states, indices)
    if (
        states.ndim != 2
        or indices.shape != states.shape
        or updates.shape != states.shape
    ):
        raise ValueError("expected matched row scatter matrices")
    columns = torch.arange(
        states.size(1), dtype=torch.int32, device=states.device
    ).expand_as(indices)
    coordinates = torch.stack((indices.int(), columns), -1)
    return backend(states, updates).npu_scatter_nd_update(
        states.clone(), coordinates, updates
    )


def cache_write(
    cache: torch.Tensor, slots: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Replace unique flattened page slots, preserving the original cache."""
    require_indices(cache, slots)
    if cache.ndim < 3 or updates.shape != (*slots.shape, *cache.shape[2:]):
        raise ValueError("incompatible slots or cache updates")
    extension = backend(cache, updates)
    flat = cache.flatten(0, 1).clone()
    output = extension.npu_scatter_nd_update(
        flat, slots.reshape(-1, 1).int(), updates.reshape(-1, *cache.shape[2:])
    )
    return output.reshape_as(cache)


def silu(states: torch.Tensor) -> torch.Tensor:
    return backend(states).npu_silu(states)


def gelu_tanh(states: torch.Tensor) -> torch.Tensor:
    return backend(states).npu_gelu(states, approximate="tanh")


def transpose_copy(states: torch.Tensor) -> torch.Tensor:
    if states.ndim != 2:
        raise ValueError("expected a matrix")
    return backend(states).npu_transpose(states, [1, 0], True)
