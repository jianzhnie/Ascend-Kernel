"""Deterministic latency-regression checks with an explicit noise budget."""

import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class LatencyComparison:
    baseline_microseconds: float
    candidate_microseconds: float
    speedup: float
    regression_percent: float
    accepted: bool


def compare_latency(
    baseline_microseconds: float,
    candidate_microseconds: float,
    max_regression_percent: float = 5.0,
) -> LatencyComparison:
    if (
        not math.isfinite(baseline_microseconds)
        or not math.isfinite(candidate_microseconds)
        or baseline_microseconds <= 0
        or candidate_microseconds <= 0
    ):
        raise ValueError("baseline and candidate latency must be finite and positive")
    if not math.isfinite(max_regression_percent) or max_regression_percent < 0:
        raise ValueError("regression budget must be finite and non-negative")
    speedup = baseline_microseconds / candidate_microseconds
    regression_percent = (candidate_microseconds / baseline_microseconds - 1) * 100
    return LatencyComparison(
        baseline_microseconds=baseline_microseconds,
        candidate_microseconds=candidate_microseconds,
        speedup=speedup,
        regression_percent=regression_percent,
        accepted=candidate_microseconds
        <= baseline_microseconds * (1 + max_regression_percent / 100),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-us", type=float, required=True)
    parser.add_argument("--candidate-us", type=float, required=True)
    parser.add_argument("--max-regression-percent", type=float, default=5.0)
    arguments = parser.parse_args()
    try:
        comparison = compare_latency(
            arguments.baseline_us,
            arguments.candidate_us,
            arguments.max_regression_percent,
        )
    except ValueError as error:
        parser.error(str(error))
    print(
        f"speedup={comparison.speedup:.6f}x "
        f"regression={comparison.regression_percent:.3f}% "
        f"accepted={comparison.accepted}"
    )
    return 0 if comparison.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
