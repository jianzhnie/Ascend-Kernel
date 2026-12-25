"""Eager reference cases and output checks shared by all backends."""

from benchmarks.validation.raw_torch.baseline import (
    BaselineCase,
    baseline_cases,
    check_outputs,
)

__all__ = ["BaselineCase", "baseline_cases", "check_outputs"]
