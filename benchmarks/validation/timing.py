"""Synchronized latency measurements through public operator callables."""

import time
from dataclasses import dataclass
from typing import Protocol

import torch


class BenchmarkOperation(Protocol):
    def __call__(self) -> torch.Tensor | tuple[torch.Tensor, ...]: ...


@dataclass(frozen=True, kw_only=True)
class LatencyStatistics:
    warmup_iterations: int
    measured_iterations: int
    p50_microseconds: float
    p95_microseconds: float
    p99_microseconds: float


def measure_latency(
    operation: BenchmarkOperation,
    device_type: str,
    warmup_iterations: int = 10,
    measured_iterations: int = 50,
) -> LatencyStatistics:
    if warmup_iterations < 0 or measured_iterations < 3:
        raise ValueError(
            "warmup must be non-negative and at least 3 samples are required"
        )
    for _ in range(warmup_iterations):
        operation()
    if device_type == "npu":
        torch.npu.synchronize()
    samples_microseconds = []
    for _ in range(measured_iterations):
        start_time = time.perf_counter_ns()
        operation()
        if device_type == "npu":
            torch.npu.synchronize()
        samples_microseconds.append((time.perf_counter_ns() - start_time) / 1_000)
    samples = torch.tensor(samples_microseconds, dtype=torch.float64)
    return LatencyStatistics(
        warmup_iterations=warmup_iterations,
        measured_iterations=measured_iterations,
        p50_microseconds=torch.quantile(samples, 0.50).item(),
        p95_microseconds=torch.quantile(samples, 0.95).item(),
        p99_microseconds=torch.quantile(samples, 0.99).item(),
    )
