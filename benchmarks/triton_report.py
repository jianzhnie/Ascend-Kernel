"""Export three-, four- or five-backend comparisons from benchmark JSONL files."""

import argparse
import csv
import json
import math
from pathlib import Path

BACKENDS = ("raw", "native", "triton")


def comparison_row(record: dict, *, allow_missing_triton: bool = False) -> dict:
    """Reduce per-output metrics by worst error, keeping every rank separate."""
    row = {
        field: record[field]
        for field in (
            "suite",
            "profile",
            "operator",
            "direction",
            "dtype",
            "world_size",
            "rank",
        )
    }
    row["input_shapes"] = ";".join(
        "x".join(map(str, tensor["shape"])) or "scalar" for tensor in record["inputs"]
    )
    row["native_api"] = record["native_api"]
    backends = BACKENDS
    if allow_missing_triton and "triton" not in record:
        backends = ("raw", "native")
    else:
        candidate = record["triton"]
        if not candidate["launches"]:
            raise ValueError("missing Triton launch evidence")
        row["triton_kernels"] = "+".join(
            launch["kernel"] for launch in candidate["launches"]
        )
        row["triton_tiles"] = "+".join(
            ",".join(
                f"{name}={value}"
                for name, value in launch["constants"].items()
                if name.startswith("BLOCK")
            )
            or "-"
            for launch in candidate["launches"]
        )
        row["triton_path"] = candidate["path"]
    if "tilelang" in record:
        backends = (*backends, "tilelang")
        launches = record["tilelang"]["launches"]
        if not launches:
            raise ValueError("missing TileLang launch evidence")
        row["tilelang_kernels"] = "+".join(launch["kernel"] for launch in launches)
        row["tilelang_tiles"] = "+".join(
            "x".join(map(str, launch["tile"])) for launch in launches
        )
        row["tilelang_dtypes"] = "+".join(launch["dtype"] for launch in launches)
        durations = [launch["jit_ms"] for launch in launches]
        if not all(0 <= duration < math.inf for duration in durations):
            raise ValueError("invalid TileLang JIT time")
        row["tilelang_jit_ms"] = ",".join(f"{value:.4f}" for value in durations)
        for field in ("cann", "tilelang_version", "tilelang_target", "tilelang_build"):
            row[field] = record[field]
    if "ascendc" in record:
        if "tilelang" not in record:
            raise ValueError("missing TileLang baseline")
        backends = (*backends, "ascendc")
        launches = record["ascendc"]["launches"]
        if not launches or not all(
            launch["blocks"] > 0
            and launch["kernel"]
            and launch["tile"]
            and min(launch["tile"]) > 0
            for launch in launches
        ):
            raise ValueError("missing Ascend C launch evidence")
        if not 0 < record["ascendc_compile_ms"] < math.inf:
            raise ValueError("invalid Ascend C compile time")
        for field in ("ascendc_arch", "ascendc_compiler", "ascendc_compile_ms"):
            row[field] = record[field]
        for key in ("kernel", "dtype", "blocks"):
            field = key + "s" if key != "blocks" else key
            row["ascendc_" + field] = "+".join(str(entry[key]) for entry in launches)
        row["ascendc_tiles"] = "+".join(
            "x".join(map(str, launch["tile"])) for launch in launches
        )
    for backend in backends:
        result = record[backend]
        latency = result["latency"]
        times = [latency[f"p{percentile}_microseconds"] for percentile in (50, 95, 99)]
        if not 0 < times[0] <= times[1] <= times[2] < math.inf:
            raise ValueError("invalid latency distribution")
        for index, percentile in enumerate((50, 95, 99)):
            row[f"{backend}_p{percentile}_us"] = round(times[index], 4)
        row[f"{backend}_calls_per_second"] = round(1e6 / times[0], 2)
        row[f"{backend}_peak_bytes"] = result["peak_extra_bytes"]
    comparisons = {
        f"{backend}_vs_cpu": record[backend]["accuracy"] for backend in backends
    }
    comparisons["native_vs_raw"] = record["vs_raw"]
    for index, backend in enumerate(backends[2:], start=2):
        candidate = record[backend]
        prefix = backend + "_" if "tilelang" in record else ""
        for baseline in backends[:index]:
            ratio = (
                record[baseline]["latency"]["p50_microseconds"]
                / candidate["latency"]["p50_microseconds"]
            )
            if not math.isclose(ratio, candidate[f"speedup_vs_{baseline}"]):
                raise ValueError("speedup does not match the recorded medians")
            row[f"{prefix}speedup_vs_{baseline}"] = round(ratio, 6)
            comparisons[f"{backend}_vs_{baseline}"] = candidate[f"vs_{baseline}"]
    outputs = len(record["raw"]["accuracy"])
    for label, metrics in comparisons.items():
        if (
            not metrics
            or len(metrics) != outputs
            or not all(
                item["finite_mask_matches"]
                and 0 <= item["relative_l2"] < math.inf
                and 0 <= item["max_absolute_error"] < math.inf
                for item in metrics
            )
        ):
            raise ValueError(f"missing or invalid output metrics for {label}")
        row[f"{label}_l2"] = format(max(item["relative_l2"] for item in metrics), ".8g")
        row[f"{label}_max_abs"] = format(
            max(item["max_absolute_error"] for item in metrics), ".8g"
        )
    return row


def export(paths: list[Path], output: Path) -> None:
    rows = []
    ranks = {}
    environment = None
    for path in paths:
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                settings = tuple(
                    record[field]
                    for field in (
                        "seed",
                        "torch",
                        "torch_npu",
                        "cann",
                        "device_name",
                        "triton_ascend",
                        "triton_version",
                        "mode",
                        "threads",
                    )
                )
                backends = BACKENDS
                if "tilelang" in record:
                    settings += tuple(
                        record[name]
                        for name in (
                            "tilelang_version",
                            "tilelang_target",
                            "tilelang_build",
                        )
                    )
                    backends = (*BACKENDS, "tilelang")
                if "ascendc" in record:
                    settings += (record["ascendc_compiler"], record["ascendc_arch"])
                    backends = (*backends, "ascendc")
                for backend in backends:
                    latency = record[backend]["latency"]
                    current = (
                        *settings,
                        latency["warmup_iterations"],
                        latency["measured_iterations"],
                    )
                    if environment is None:
                        environment = current
                    if environment != current:
                        raise ValueError("incompatible benchmark settings")
                row = comparison_row(record)
                identity = tuple(
                    row[name]
                    for name in (
                        "suite",
                        "profile",
                        "operator",
                        "direction",
                        "dtype",
                        "world_size",
                    )
                )
                observed = ranks.setdefault(identity, set())
                if row["rank"] in observed:
                    raise ValueError(f"duplicate rank for {identity}")
                observed.add(row["rank"])
                rows.append(row)
    if not rows:
        raise ValueError("no benchmark records")
    for identity, observed in ranks.items():
        if observed != set(range(identity[-1])):
            raise ValueError(f"incomplete rank set for {identity}")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    export(options.paths, options.output)


if __name__ == "__main__":
    main()
