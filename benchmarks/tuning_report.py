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
                environment = tuple(record[field] for field in ENVIRONMENT)
                for name in BACKENDS:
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
        summaries = [comparison_row(record) for record in records]
        for name in BACKENDS:
            row = {
                "operator": key[0],
                "profile": key[1],
                "dtype": key[2],
                "input_shapes": summaries[0]["input_shapes"],
                "backend": name,
            }
            for revision, index in (("before", 0), ("after", 2)):
                samples = [record[name] for record in records[index : index + 2]]
                times = [sample["latency"] for sample in samples]
                for i, timing in enumerate(times, 1):
                    row[f"{revision}_p50_{i}_us"] = round(timing["p50_microseconds"], 4)
                for p in (50, 95):
                    row[f"{revision}_p{p}_us"] = round(
                        mean(t[f"p{p}_microseconds"] for t in times), 4
                    )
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
            row["speedup"] = round(row["before_p50_us"] / row["after_p50_us"], 6)
            for metric in ("relative_l2", "max_absolute_error"):
                value = ""
                if name in BACKENDS[2:]:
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
