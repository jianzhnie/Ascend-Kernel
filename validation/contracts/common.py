"""Shared input-contract helpers."""

import weakref

import torch

FINITE_RESULTS: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, bool]] = {}


def is_finite(input_tensor: torch.Tensor) -> bool:
    cache_key = id(input_tensor)
    version = input_tensor._version
    cached_result = FINITE_RESULTS.get(cache_key)
    if (
        cached_result is not None
        and cached_result[0]() is input_tensor
        and cached_result[1] == version
    ):
        return cached_result[2]
    result = bool(torch.isfinite(input_tensor).all())

    def remove_cached_result(reference: weakref.ReferenceType[torch.Tensor]) -> None:
        del reference
        FINITE_RESULTS.pop(cache_key, None)

    FINITE_RESULTS[cache_key] = (
        weakref.ref(input_tensor, remove_cached_result),
        version,
        result,
    )
    return result
