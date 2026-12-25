"""Versioned numerical comparison with explicit rejection reasons."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True, kw_only=True)
class NumericalTolerance:
    version: int
    relative_l2_max: float
    cosine_min: float
    max_absolute_error_max: float
    p99_absolute_error_max: float
    rtol: float
    atol: float
    epsilon: float


@dataclass(frozen=True, kw_only=True)
class ComparisonMetrics:
    relative_l2: float
    cosine: float
    max_absolute_error: float
    p99_absolute_error: float
    finite_mask_matches: bool


def load_tolerance(path: Path) -> NumericalTolerance:
    raw_values: object = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("tolerance configuration must be a JSON object")
    required = {
        "version",
        "relative_l2_max",
        "cosine_min",
        "max_absolute_error_max",
        "p99_absolute_error_max",
        "rtol",
        "atol",
        "epsilon",
    }
    if raw_values.keys() != required:
        raise ValueError("tolerance configuration has missing or unknown fields")
    numeric_values: dict[str, float] = {}
    for name in required - {"version"}:
        value = raw_values[name]
        if not isinstance(value, int | float):
            raise ValueError(f"tolerance {name} must be numeric")
        numeric_values[name] = float(value)
    version = raw_values["version"]
    if not isinstance(version, int):
        raise ValueError("tolerance version must be an integer")
    return NumericalTolerance(version=version, **numeric_values)


def compare_tensors(
    actual: torch.Tensor, reference: torch.Tensor, epsilon: float = 1e-12
) -> ComparisonMetrics:
    if actual.shape != reference.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {reference.shape}")
    actual_float = actual.detach().cpu().double()
    reference_float = reference.detach().cpu().double()
    finite_mask_matches = bool(
        torch.equal(torch.isfinite(actual_float), torch.isfinite(reference_float))
    )
    difference = actual_float - reference_float
    absolute_error = difference.abs().flatten()
    reference_norm = torch.linalg.vector_norm(reference_float).item()
    difference_norm = torch.linalg.vector_norm(difference).item()
    actual_norm = torch.linalg.vector_norm(actual_float).item()
    denominator = max(reference_norm, epsilon)
    if reference_norm > epsilon and actual_norm > epsilon:
        cosine = torch.nn.functional.cosine_similarity(
            actual_float.flatten(), reference_float.flatten(), dim=0, eps=epsilon
        ).item()
    elif reference_norm <= epsilon and actual_norm <= epsilon:
        cosine = 1.0
    else:
        cosine = 0.0
    return ComparisonMetrics(
        relative_l2=difference_norm / denominator,
        cosine=cosine,
        max_absolute_error=absolute_error.max().item()
        if absolute_error.numel()
        else 0.0,
        p99_absolute_error=(
            torch.quantile(absolute_error, 0.99).item()
            if absolute_error.numel()
            else 0.0
        ),
        finite_mask_matches=finite_mask_matches,
    )


def assert_numerically_close(
    actual: torch.Tensor,
    reference: torch.Tensor,
    tolerance: NumericalTolerance,
) -> ComparisonMetrics:
    metrics = compare_tensors(actual, reference, tolerance.epsilon)
    failures = []
    if not metrics.finite_mask_matches:
        failures.append("NaN/Inf classification differs")
    if (
        not math.isfinite(metrics.relative_l2)
        or metrics.relative_l2 > tolerance.relative_l2_max
    ):
        failures.append(
            f"relative L2 {metrics.relative_l2} exceeds {tolerance.relative_l2_max}"
        )
    if not math.isfinite(metrics.cosine) or metrics.cosine < tolerance.cosine_min:
        failures.append(f"cosine {metrics.cosine} is below {tolerance.cosine_min}")
    if metrics.max_absolute_error > tolerance.max_absolute_error_max:
        failures.append(
            f"maximum absolute error {metrics.max_absolute_error} exceeds "
            f"{tolerance.max_absolute_error_max}"
        )
    if metrics.p99_absolute_error > tolerance.p99_absolute_error_max:
        failures.append(
            f"P99 absolute error {metrics.p99_absolute_error} exceeds "
            f"{tolerance.p99_absolute_error_max}"
        )
    try:
        torch.testing.assert_close(
            actual.cpu().double(),
            reference.cpu().double(),
            rtol=tolerance.rtol,
            atol=tolerance.atol,
            equal_nan=False,
        )
    except AssertionError as error:
        failures.append(str(error))
    if failures:
        raise AssertionError("; ".join(failures))
    return metrics
