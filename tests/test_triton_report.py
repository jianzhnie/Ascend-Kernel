"""Device-independent validation of multi-backend reports."""

import csv
import json

import pytest

from benchmarks.gemm_process_report import read_runs, summarize
from benchmarks.triton_report import export
from benchmarks.tuning_report import paired_rows


def measurement(rank: int) -> dict:
    metrics = [
        {"relative_l2": 0.001, "max_absolute_error": 0.01, "finite_mask_matches": True}
    ]
    result = {
        "accuracy": metrics,
        "latency": {
            "warmup_iterations": 1,
            "measured_iterations": 3,
            "p50_microseconds": 20.0,
            "p95_microseconds": 30.0,
            "p99_microseconds": 40.0,
        },
        "peak_extra_bytes": 128,
    }
    return {
        "seed": 1,
        "torch": "test",
        "torch_npu": "test",
        "cann": "test",
        "device_name": "test",
        "triton_ascend": "test",
        "triton_version": "test",
        "mode": "eager",
        "threads": 2,
        "suite": "distributed",
        "profile": "standard",
        "operator": "all_gather_gemm",
        "direction": "forward",
        "dtype": "float16",
        "world_size": 2,
        "rank": rank,
        "inputs": [{"shape": [3, 7]}],
        "native_api": "npu_all_gather_base_mm",
        "raw": result,
        "native": result,
        "vs_raw": metrics,
        "triton": {
            **result,
            "latency": {**result["latency"], "p50_microseconds": 10.0},
            "vs_raw": metrics,
            "vs_native": metrics,
            "speedup_vs_raw": 2.0,
            "speedup_vs_native": 2.0,
            "path": "HCCL+gemm",
            "launches": [{"kernel": "gemm_kernel", "constants": {"BLOCK_ROWS": 16}}],
        },
    }


def test_report_keeps_both_ranks(tmp_path):
    source = tmp_path / "records.jsonl"
    target = tmp_path / "report.csv"
    source.write_text("\n".join(json.dumps(measurement(rank)) for rank in range(2)))
    export([source], target)
    with target.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["rank"] for row in rows] == ["0", "1"]
    assert rows[0]["triton_tiles"] == "BLOCK_ROWS=16"
    assert float(rows[1]["speedup_vs_raw"]) == 2.0
    assert float(rows[1]["triton_calls_per_second"]) == 100000


@pytest.mark.parametrize(
    "error",
    [
        "duplicate rank",
        "incomplete rank",
        "incompatible benchmark",
        "missing Triton",
        "speedup",
    ],
)
def test_report_rejects_inconsistent_records(tmp_path, error):
    records = [measurement(0), measurement(1)]
    if error == "duplicate rank":
        records[1]["rank"] = 0
    elif error == "incomplete rank":
        records.pop()
    elif error == "incompatible benchmark":
        records[1]["triton_version"] = "different"
    elif error == "missing Triton":
        records[0]["triton"]["launches"] = []
    else:
        records[1]["triton"]["speedup_vs_native"] = 0.5
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(map(json.dumps, records)))
    target = tmp_path / "report.csv"
    with pytest.raises(ValueError, match=error):
        export([source], target)
    assert not target.exists()


def tilelang_records():
    records = [measurement(0), measurement(1)]
    for record in records:
        record.update(
            tilelang_version="0.1.4",
            tilelang_target="ascendc",
            tilelang_build="test",
            tilelang={
                **record["triton"],
                "launches": [
                    {
                        "kernel": "cube_product",
                        "tile": [64, 64, 32],
                        "dtype": "float16",
                        "jit_ms": 1.125,
                    }
                ],
                "vs_triton": record["vs_raw"],
                "speedup_vs_triton": 1.0,
            },
        )
    return records


def test_tilelang_report_checks_launch_and_build(tmp_path):
    records = tilelang_records()
    source = tmp_path / "records.jsonl"
    target = tmp_path / "report.csv"

    def convert():
        source.write_text("\n".join(map(json.dumps, records)))
        export([source], target)

    convert()
    with target.open() as stream:
        row = next(csv.DictReader(stream))
    assert row["tilelang_tiles"] == "64x64x32"
    assert float(row["tilelang_jit_ms"]) == 1.125
    assert float(row["tilelang_speedup_vs_triton"]) == 1
    assert float(row["triton_speedup_vs_native"]) == 2
    records[1]["tilelang_build"] = "other"
    with pytest.raises(ValueError, match="incompatible benchmark"):
        convert()
    records[1]["tilelang_build"] = "test"
    tilelang = records[1]["tilelang"]
    tilelang["launches"][0]["jit_ms"] = float("nan")
    with pytest.raises(ValueError, match="invalid TileLang JIT"):
        convert()
    tilelang["launches"] = []
    with pytest.raises(ValueError, match="missing TileLang"):
        convert()
    del records[1]["tilelang"]
    with pytest.raises(ValueError, match="incompatible benchmark"):
        convert()


def five_way_records():
    records = tilelang_records()
    for rank, record in enumerate(records):
        measurement = record["tilelang"]
        record.update(
            ascendc_compiler="bisheng",
            ascendc_arch="dav-2201",
            ascendc_compile_ms=2500 + rank,
            ascendc={
                **measurement,
                "launches": [{**measurement["launches"][0], "blocks": 4}],
                "vs_tilelang": record["vs_raw"],
                "speedup_vs_tilelang": 1.0,
            },
        )
    return records


@pytest.mark.parametrize(
    "error",
    [
        "missing Ascend C",
        "speedup",
        "invalid Ascend C compile",
        "incompatible benchmark",
        "missing or invalid output metrics",
        "missing TileLang baseline",
    ],
)
def test_five_way_report_requires_complete_evidence(tmp_path, error):
    records = five_way_records()
    source = tmp_path / "records.jsonl"
    target = tmp_path / "report.csv"
    source.write_text("\n".join(map(json.dumps, records)))
    export([source], target)
    with target.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r["ascendc_compile_ms"]) for r in rows] == [2500, 2501]
    broken = records[0]["ascendc"]
    if error == "missing Ascend C":
        broken["launches"] = []
    elif error == "speedup":
        broken["speedup_vs_tilelang"] = 1.25
    elif error == "invalid Ascend C compile":
        records[0]["ascendc_compile_ms"] = float("nan")
    elif error == "incompatible benchmark":
        records[1]["ascendc_compiler"] = "other"
    elif error == "missing TileLang baseline":
        del records[0]["tilelang"]
    else:
        broken["vs_tilelang"] = []
    source.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match=error):
        export([source], target)


def test_paired_tuning_summary(tmp_path):
    files = [tmp_path / f"run{i}.jsonl" for i in range(4)]
    record = five_way_records()[0]
    record.update(
        host="test",
        suite="local",
        world_size=1,
        operator="gemm",
        input_hashes=["a" * 64],
    )
    for index, path in enumerate(files):
        if index >= 2:
            for name in ("triton", "tilelang", "ascendc"):
                record[name]["vs_before"] = record["vs_raw"][0]
                record[name]["latency"]["p50_microseconds"] = 5.0
                record[name]["speedup_vs_raw"] = 4.0
                record[name]["speedup_vs_native"] = 4.0
        path.write_text(json.dumps(record))

    def compare():
        return paired_rows(files[:2], files[2:])

    rows = compare()
    assert [row["speedup"] for row in rows] == [1, 1, 2, 2, 2]
    assert rows[0]["gap_reduction_us"] == 0
    assert rows[2]["before_gap_vs_raw_us"] == -10
    assert rows[2]["after_ratio_to_raw"] == 0.25
    assert rows[2]["gap_reduction_us"] == 5
    assert rows[2]["p50_faster_both"] is True
    assert rows[2]["p95_faster_both"] is False
    assert rows[2]["p95_speedup"] == 1
    assert rows[2]["p95_gap_reduction_us"] == 0
    assert rows[0]["vs_before_relative_l2"] == ""
    assert float(rows[3]["vs_before_relative_l2"]) == 0.001

    # If raw also saves five microseconds, the absolute gap is unchanged.
    for path, raw_time in zip(files[2:], (14, 16), strict=True):
        shifted = json.loads(path.read_text())
        shifted["raw"]["latency"]["p50_microseconds"] = raw_time
        shifted["raw"]["latency"]["p95_microseconds"] = 28
        shifted["triton"]["latency"]["p95_microseconds"] = 20 if raw_time == 14 else 32
        for name in ("triton", "tilelang", "ascendc"):
            shifted[name]["speedup_vs_raw"] = raw_time / 5
        path.write_text(json.dumps(shifted))
    changed = compare()[2]
    assert changed["gap_reduction_us"] == 0
    assert changed["p95_gap_reduction_us"] == 2
    assert changed["p95_speedup"] == pytest.approx(30 / 26)
    assert changed["p95_faster_both"] is False
    for path in files[2:]:
        path.write_text(json.dumps(record))
    for key, value in (
        ("host", "different"),
        ("cpu_affinity", [2, 3]),
        ("input_hashes", ["b" * 64]),
        ("profile", "boundary"),
    ):
        files[-1].write_text(json.dumps({**record, key: value}))
        with pytest.raises(ValueError):
            compare()
    files[-1].write_text("\n".join([json.dumps(record)] * 2))
    with pytest.raises(ValueError, match="duplicate"):
        compare()
    record["ascendc"]["vs_before"] = dict(record["vs_raw"][0], relative_l2=float("inf"))
    files[-1].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="prior outputs"):
        compare()


def test_tuning_report_marks_unavailable_baseline(tmp_path):
    records = [five_way_records()[0] for _ in range(4)]
    paths = [tmp_path / f"r{i}.jsonl" for i in range(4)]
    for index, record in enumerate(records):
        record.update(
            host="test",
            suite="local",
            world_size=1,
            operator="rms_norm",
            profile="rms_long",
            input_hashes=["a" * 64],
        )
        if index < 2:
            record.pop("triton")
            record["triton_unavailable"] = "ub overflow"
        else:
            for name in ("tilelang", "ascendc"):
                record[name]["vs_before"] = record["vs_raw"][0]
        paths[index].write_text(json.dumps(record))
    rows = paired_rows(paths[:2], paths[2:])
    assert rows[2]["baseline_status"] == "ub overflow"
    assert rows[2]["speedup"] == rows[2]["vs_before_relative_l2"] == ""
    assert rows[2]["after_p50_us"] == 10.0
    assert rows[2]["gap_reduction_us"] == ""
    assert rows[2]["p95_speedup"] == rows[2]["p95_gap_reduction_us"] == ""
    assert rows[2]["p50_faster_both"] == rows[2]["p95_faster_both"] == ""
    assert rows[2]["after_gap_vs_raw_us"] == -10
    assert rows[3]["speedup"] == 1.0
    paths[-1].write_text(json.dumps(records[0]))
    with pytest.raises(ValueError, match="unexpected missing"):
        paired_rows(paths[:2], paths[2:])


def test_tuning_report_separates_weight_preparation(tmp_path):
    paths = [tmp_path / f"r{i}.jsonl" for i in range(4)]
    record = five_way_records()[0]
    record.update(
        host="test",
        suite="local",
        world_size=1,
        operator="gemm",
        dtype="float32",
        inputs=[{"shape": [1, 7]}, {"shape": [7, 8]}],
        input_hashes=["a" * 64, "b" * 64],
        pack_nk=record["raw"]["latency"],
    )
    for name in ("triton", "tilelang", "ascendc"):
        record[name]["vs_before"] = record["vs_raw"][0]
    for name in ("tilelang", "ascendc"):
        record[name]["prepared_nk"] = {
            "latency": record[name]["latency"],
            "stride": [1, 7],
            "accuracy": record["vs_raw"][0],
        }
    for path in paths:
        path.write_text(json.dumps(record))
    rows = paired_rows(paths[:2], paths[2:])
    assert rows[2]["after_nk_pack_us"] == ""
    assert rows[4]["after_nk_pack_us"] == 20
    assert rows[4]["after_nk_p50_us"] == 10
    assert rows[4]["after_nk_first_faster_call"] == ""
    prepared = record["tilelang"]["prepared_nk"]
    prepared["latency"] = dict(prepared["latency"], p50_microseconds=5.0)
    for path in paths[2:]:
        path.write_text(json.dumps(record))
    rows = paired_rows(paths[:2], paths[2:])
    assert rows[3]["after_nk_first_faster_call"] == 5
    assert rows[3]["before_nk_first_faster_call"] == ""
    assert rows[3]["after_nk_p95_us"] == prepared["latency"]["p95_microseconds"]
    without_pack = record.copy()
    without_pack.pop("pack_nk")
    paths[-1].write_text(json.dumps(without_pack))
    with pytest.raises(ValueError, match="inconsistent weight"):
        paired_rows(paths[:2], paths[2:])
    record["tilelang"]["prepared_nk"]["stride"] = [8, 1]
    paths[-1].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="prepared weight layout"):
        paired_rows(paths[:2], paths[2:])


def test_process_dispersion_and_matching(tmp_path):
    """A common timing shift should vanish in the gap to the same process's raw call."""
    paths = [tmp_path / f"{index}.csv" for index in range(2)]
    for index, path in enumerate(paths):
        rows = []
        for backend in ("raw", "native", "triton", "tilelang", "ascendc"):
            row = dict(
                profile="small",
                dtype="bfloat16",
                backend=backend,
                host_id="test",
                device_name="npu",
                cpu_affinity="0 1",
                seed=1,
                warmup=1,
                iterations=10,
                pairs=4,
                calls_per_sample=1,
                require_gemm_host=True,
                pid=index + 1,
                input_hashes="left right",
                before_cpu_relative_l2=0.001,
                after_cpu_relative_l2=0.001,
            )
            for p, offset in [("p50", 0), ("p95", 5)]:
                raw = 20 + index * 3 + offset
                row[f"before_{p}_us"] = raw if backend == "raw" else raw + 6 - index
                row[f"after_{p}_us"] = raw if backend == "raw" else raw + 2
                row[f"{p}_wins"] = 0 if backend == "raw" else 2 + index
            rows.append(row)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    data = summarize(read_runs(paths))
    assert len(data) == 10
    result = next(
        row
        for row in data
        if row["backend"] == "tilelang" and row["percentile"] == "p95"
    )
    assert result["pair_wins"] == 5
    assert result["majority_wins_processes"] == 1
    assert result["before_gap_range_us"] == 1
    assert result["after_range_us"] == 3
    assert result["after_gap_range_us"] == 0
    assert result["after_gap_median_us"] == 2

    with pytest.raises(ValueError, match="distinct process"):
        read_runs([paths[0], paths[0]])
    original = paths[1].read_text()
    for field, value, reason in [
        ("calls_per_sample", 16, "timing parameters"),
        ("cpu_affinity", "2 3", "environment"),
        ("input_hashes", "different", "inputs"),
        ("after_p50_us", "nan", "latency"),
    ]:
        rows[-1][field] = value
        with paths[1].open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match=reason):
            summarize(read_runs(paths))
        rows = list(csv.DictReader(original.splitlines()))
