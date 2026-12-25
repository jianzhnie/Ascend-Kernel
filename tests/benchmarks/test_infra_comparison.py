"""Exercise the offline comparison CLI with temporary, synthetic measurements."""

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".agents/skills/ai-infra-optimization/scripts/compare_runs.py"


@pytest.fixture
def reports(tmp_path):
    common = {
        "profile": "decode",
        "dtype": "float32",
        "backend": "triton",
        "input_shapes": "1x4;4x8",
        "before_kernels": "gemm",
        "after_kernels": "gemm",
        "before_tiles": "16x64",
        "after_tiles": "16x64",
        "before_cpu_relative_l2": 1e-6,
        "after_cpu_relative_l2": 2e-6,
    }
    paths = []
    for name, before, after in (
        ("primary", [10, 12], [8, 10]),
        ("reverse", [11, 13], [12, 17]),
        ("paired", [10, 11, 12, 13, 14, 15, 16, 17], [9, 10, 9, 10, 12, 13, 14, 15]),
    ):
        row = dict(common)
        if name == "paired":
            row.update(pairs=len(before), calls_per_sample=1)
        else:
            row.update(gap_reduction_us=1, p95_gap_reduction_us=-1)
        for revision, values in (("before", before), ("after", after)):
            for i, value in enumerate(values, 1):
                row[f"{revision}_p50_{i}_us"] = value
                row[f"{revision}_p95_{i}_us"] = value + 5
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            writer.writerow({**row, "profile": "small", "backend": "tilelang"})
        paths.append(path)
    return paths


def run(*paths: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, paths)],
        text=True,
        capture_output=True,
        check=False,
    )


def test_compare_reproduces_process_reversal(reports):
    result = run(*reports)
    assert result.returncode == 0, result.stderr
    measurements = list(csv.DictReader(io.StringIO(result.stdout)))
    assert len(measurements) == 4
    (row,) = [
        row
        for row in measurements
        if row["profile"] == "decode"
        and row["backend"] == "triton"
        and row["dtype"] == "float32"
        and row["percentile"] == "p50"
    ]
    assert float(row["primary_delta_us"]) == -2
    assert float(row["reverse_delta_us"]) == 2.5
    assert float(row["paired_median_delta_us"]) == -2
    assert row["wins"] == row["pairs"] == "8"
    assert float(row["before_range_us"]) == 3
    assert float(row["after_range_us"]) == 9
    assert float(row["after_max_cpu_relative_l2"]) == 2e-6
    assert [float(item["primary_gap_reduction_us"]) for item in measurements] == [
        1,
        -1,
        1,
        -1,
    ]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("calls_per_sample", "16", "grouped timings"),
        ("pairs", "6", "pair count"),
        ("before_p95_2_us", "nan", "latencies"),
        ("after_cpu_relative_l2", "inf", "relative L2"),
        ("backend", "unknown", "unmatched"),
    ],
)
def test_compare_rejects_incompatible_data(reports, field, value, reason):
    damaged = reports[-1]
    with damaged.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[-1][field] = value
    with damaged.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    result = run(*reports)
    assert result.returncode != 0
    assert not result.stdout
    assert reason in result.stderr
