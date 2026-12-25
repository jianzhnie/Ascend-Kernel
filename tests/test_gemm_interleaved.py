"""Check the two revision orders independently of device timings."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from benchmarks import gemm_interleaved
from validation.benchmark import LatencyStatistics


def test_alternating_measurements(monkeypatch):
    order = []
    samples = iter([(12, 15), (9, 14), (10, 17), (10, 16)])

    def measure(operation, device, warmup, iterations):
        assert (device, warmup, iterations) == ("npu", 3, 20)
        order.append(operation())
        p50, p95 = next(samples)
        return LatencyStatistics(
            warmup_iterations=warmup,
            measured_iterations=iterations,
            p50_microseconds=p50,
            p95_microseconds=p95,
            p99_microseconds=19,
        )

    monkeypatch.setattr(gemm_interleaved, "measure_latency", measure)
    row = gemm_interleaved.paired_latency([lambda: "old", lambda: "new"], 2, 3, 20)
    assert order == ["old", "new", "new", "old"]
    assert row["before_p50_us"] == 11
    assert row["after_p50_us"] == 9.5
    assert row["p50_speedup"] == pytest.approx(11 / 9.5)
    assert row["p95_speedup"] == 1
    assert row["before_p95_2_us"] == 16
    assert row["after_p95_2_us"] == 17
    assert row["p50_wins"] == row["p95_wins"] == 1
