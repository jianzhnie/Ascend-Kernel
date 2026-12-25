"""Check matched five-way runs and summarize two repetitions per revision."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from benchmarks.triton_report import comparison_row

BACKENDS = ("raw", "native", "triton", "tilelang", "ascendc")
ENVIRONMENT = (
    "seed",
    "host",
    "device_name",
    "torch",
    "torch_npu",
    "cann",
    "threads",
    "mode",
    "triton_ascend",
    "triton_version",
    "tilelang_version",
    "tilelang_target",
    "tilelang_build",
    "ascendc_compiler",
    "ascendc_arch",
)


def paired_rows(before: list[Path], after: list[Path]) -> list[dict]:
    """Match by case identity, checking the actual inputs and hardware settings."""
    if len(before) != 2 or len(after) != 2 or len(set(before + after)) != 4:
        raise ValueError("expected two distinct runs per revision")
    runs = []
    settings = None
    for path in before + after:
        cases = {}
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                key = record["operator"], record["profile"], record["dtype"]
                if key in cases:
                    raise ValueError(f"duplicate case {key}")
                if (
                    record["suite"],
                    record["direction"],
                    record["world_size"],
                    record["rank"],
                ) != ("local", "forward", 1, 0):
                    raise ValueError("expected single-device inference")
                if len(record["input_hashes"]) != len(record["inputs"]):
                    raise ValueError("missing input signatures")
                environment = tuple(record[field] for field in ENVIRONMENT) + (
                    record.get("cpu_affinity"),
                )
                unavailable = record.get("triton_unavailable")
                if unavailable is not None and not (
                    path in before
                    and key[:2] == ("rms_norm", "rms_long")
                    and unavailable == "ub overflow"
                    and "triton" not in record
                ):
                    raise ValueError("unexpected missing Triton measurement")
                for name in BACKENDS:
                    if unavailable and name == "triton":
                        continue
                    latency = record[name]["latency"]
                    current = (
                        environment,
                        latency["warmup_iterations"],
                        latency["measured_iterations"],
                    )
                    if settings is None:
                        settings = current
                    if current != settings:
                        raise ValueError("incompatible benchmark settings")
                cases[key] = record
        if not cases or (runs and cases.keys() != runs[0].keys()):
            raise ValueError("unmatched case sets")
        runs.append(cases)

    rows = []
    for key, original in runs[0].items():
        records = [run[key] for run in runs]
        for field in ("native_api", "inputs", "input_hashes"):
            if any(record[field] != original[field] for record in records):
                raise ValueError(f"mismatched {field} for {key}")
        unavailable = original.get("triton_unavailable")
        if records[1].get("triton_unavailable") != unavailable:
            raise ValueError("inconsistent Triton baseline")
        if any(("pack_nk" in entry) != ("pack_nk" in original) for entry in records):
            raise ValueError("inconsistent weight layout measurements")
        summaries = [
            comparison_row(record, allow_missing_triton="triton_unavailable" in record)
            for record in records
        ]
        raw_times = [record["raw"]["latency"] for record in records]
        for name in BACKENDS:
            row = {
                "operator": key[0],
                "profile": key[1],
                "dtype": key[2],
                "input_shapes": summaries[0]["input_shapes"],
                "backend": name,
            }
            missing = name == "triton" and unavailable
            row["baseline_status"] = unavailable if missing else "ok"
            for revision, index in (("before", 0), ("after", 2)):
                if missing and index == 0:
                    continue
                samples = [record[name] for record in records[index : index + 2]]
                times = [sample["latency"] for sample in samples]
                for i, timing in enumerate(times, 1):
                    row[f"{revision}_p50_{i}_us"] = round(timing["p50_microseconds"], 4)
                    row[f"{revision}_p95_{i}_us"] = round(timing["p95_microseconds"], 4)
                for p in (50, 95):
                    field = f"p{p}_microseconds"
                    value = mean(t[field] for t in times)
                    raw = mean(t[field] for t in raw_times[index : index + 2])
                    row[f"{revision}_p{p}_us"] = round(value, 4)
                    prefix = revision if p == 50 else f"{revision}_p95"
                    row[f"{prefix}_gap_vs_raw_us"] = round(value - raw, 4)
                    row[f"{prefix}_ratio_to_raw"] = round(value / raw, 6)
                row[f"{revision}_peak_bytes"] = max(
                    s["peak_extra_bytes"] for s in samples
                )
                for metric in ("relative_l2", "max_absolute_error"):
                    worst = max(m[metric] for s in samples for m in s["accuracy"])
                    row[f"{revision}_cpu_{metric}"] = format(worst, ".9g")
                for field in ("kernels", "tiles"):
                    info = [
                        r.get(f"{name}_{field}", "")
                        for r in summaries[index : index + 2]
                    ]
                    if info[0] != info[1]:
                        raise ValueError(f"inconsistent launch for {key}")
                    row[f"{revision}_{field}"] = info[0]
                row[f"{revision}_nk_pack_us"] = ""
                row[f"{revision}_nk_p50_us"] = ""
                row[f"{revision}_nk_cpu_relative_l2"] = ""
                row[f"{revision}_nk_first_faster_call"] = ""
                row[f"{revision}_nk_p95_us"] = ""
                if name in ("tilelang", "ascendc") and "pack_nk" in original:
                    packed = [sample["prepared_nk"] for sample in samples]
                    for sample in packed:
                        if not sample["accuracy"]["finite_mask_matches"]:
                            raise ValueError("invalid prepared projection")
                        if sample["stride"] != [1, original["inputs"][1]["shape"][0]]:
                            raise ValueError("unexpected prepared weight layout")
                    timings = [r["pack_nk"] for r in records[index : index + 2]]
                    for timing in [*timings, *(v["latency"] for v in packed)]:
                        if not (0 < timing["p50_microseconds"] < math.inf) or any(
                            timing[field] != times[0][field]
                            for field in ("warmup_iterations", "measured_iterations")
                        ):
                            raise ValueError("invalid prepared projection timing")
                        if not 0 < timing["p95_microseconds"] < math.inf:
                            raise ValueError("invalid prepared projection P95")
                    row[f"{revision}_nk_pack_us"] = round(
                        mean(time["p50_microseconds"] for time in timings), 4
                    )
                    row[f"{revision}_nk_p50_us"] = round(
                        mean(entry["latency"]["p50_microseconds"] for entry in packed),
                        4,
                    )
                    row[f"{revision}_nk_p95_us"] = round(
                        mean(entry["latency"]["p95_microseconds"] for entry in packed),
                        4,
                    )
                    # Use CSV units of 0.0001 us to exclude exact ties.
                    plain_ticks = round(row[f"{revision}_p50_us"] * 10_000)
                    packed_ticks = round(row[f"{revision}_nk_p50_us"] * 10_000)
                    if packed_ticks < plain_ticks:
                        preparation_ticks = round(
                            row[f"{revision}_nk_pack_us"] * 10_000
                        )
                        row[f"{revision}_nk_first_faster_call"] = (
                            preparation_ticks // (plain_ticks - packed_ticks) + 1
                        )
                    row[f"{revision}_nk_cpu_relative_l2"] = format(
                        max(entry["accuracy"]["relative_l2"] for entry in packed), ".9g"
                    )
            for quantile, prefix in (("p50", ""), ("p95", "p95_")):
                gap = f"{prefix}gap_vs_raw_us"
                row[f"{prefix}speedup"] = ""
                row[f"{prefix}gap_reduction_us"] = ""
                row[f"{quantile}_faster_both"] = ""
                if missing:
                    continue
                row[f"{prefix}speedup"] = round(
                    row[f"before_{quantile}_us"] / row[f"after_{quantile}_us"], 6
                )
                row[f"{prefix}gap_reduction_us"] = round(
                    row[f"before_{gap}"] - row[f"after_{gap}"], 4
                )
                row[f"{quantile}_faster_both"] = all(
                    row[f"after_{quantile}_{i}_us"] < row[f"before_{quantile}_{i}_us"]
                    for i in (1, 2)
                )
            for metric in ("relative_l2", "max_absolute_error"):
                value = ""
                if name in BACKENDS[2:] and not missing:
                    direct = [record[name]["vs_before"] for record in records[2:]]
                    if not all(
                        m["finite_mask_matches"] and 0 <= m[metric] < math.inf
                        for m in direct
                    ):
                        raise ValueError("invalid comparison with prior outputs")
                    value = format(max(m[metric] for m in direct), ".9g")
                row[f"vs_before_{metric}"] = value
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", nargs=2, type=Path, required=True)
    parser.add_argument("--after", nargs=2, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = paired_rows(args.before, args.after)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
