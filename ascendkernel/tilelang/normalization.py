"""TileLang normalization kernels for Ascend NPUs."""

from __future__ import annotations

try:
    import tilelang
    import tilelang.language as T
    import torch
except ImportError as import_error:
    torch = None
    tilelang = None
    T = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


if tilelang is not None:

    @tilelang.jit
    def rms_norm_kernel(hidden_size: int, epsilon: float):
        @T.prim_func
        def kernel(
            hidden_states: T.Tensor[(1, hidden_size), T.float32],
            weight: T.Tensor[(hidden_size,), T.float32],
            output: T.Tensor[(1, hidden_size), T.float32],
        ):
            with T.Kernel(1) as row:
                states_local = T.alloc_local((hidden_size,), T.float32)
                weight_local = T.alloc_local((hidden_size,), T.float32)
                sum_square = T.alloc_local((1,), T.float32)
                T.copy(hidden_states[row, :], states_local)
                T.copy(weight, weight_local)
                sum_square[0] = 0.0
                for index in T.serial(hidden_size):
                    sum_square[0] += states_local[index] * states_local[index]
                reciprocal_rms = 1.0 / T.sqrt(sum_square[0] / hidden_size + epsilon)
                for index in T.serial(hidden_size):
                    states_local[index] *= reciprocal_rms * weight_local[index]
                T.copy(states_local, output[row, :])

        return kernel


def rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Apply one-row FP32 RMSNorm using the TileLang backend."""
    if IMPORT_ERROR is not None:
        raise RuntimeError("TileLang is required for this backend") from IMPORT_ERROR
    if hidden_states.ndim != 2 or hidden_states.shape[0] != 1:
        raise ValueError("the current TileLang kernel supports one FP32 row")
    if hidden_states.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("hidden_states and weight must be FP32")
    output = torch.empty_like(hidden_states)
    rms_norm_kernel(hidden_states.shape[-1], epsilon)(hidden_states, weight, output)
    return output
