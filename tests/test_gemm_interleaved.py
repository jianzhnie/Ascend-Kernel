"""Check the two revision orders independently of device timings."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torch_npu")

from benchmarks import gemm_interleaved
from validation.benchmark import LatencyStatistics


@pytest.mark.parametrize("group", [1, 4])
def test_alternating_measurements(monkeypatch: pytest.MonkeyPatch, group: int) -> None:
    order = []
    samples = iter([(12, 15), (9, 14), (10, 17), (10, 16)])

    def measure(operation, device, warmup, iterations):
        assert (device, warmup, iterations) == ("npu", 3, 20)
        operation()
        p50, p95 = next(samples)
        return LatencyStatistics(
            warmup_iterations=warmup,
            measured_iterations=iterations,
            p50_microseconds=p50 * group,
            p95_microseconds=p95 * group,
            p99_microseconds=19 * group,
        )

    monkeypatch.setattr(gemm_interleaved, "measure_latency", measure)
    calls = [lambda: order.append("old"), lambda: order.append("new")]
    row = gemm_interleaved.paired_latency(calls, 2, 3, 20, group)
    assert order == ["old"] * group + ["new"] * (2 * group) + ["old"] * group
    assert row["before_p50_us"] == 11
    assert row["after_p50_us"] == 9.5
    assert row["p50_speedup"] == pytest.approx(11 / 9.5)
    assert row["p95_speedup"] == 1
    assert row["p50_paired_delta_us"] == -1.5
    assert row["p95_paired_delta_us"] == 0
    assert row["before_p95_2_us"] == 16
    assert row["after_p95_2_us"] == 17
    assert row["p50_wins"] == row["p95_wins"] == 1
