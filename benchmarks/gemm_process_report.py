"""Compare independent processes running paired GEMM benchmarks."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

from benchmarks.tuning_report import BACKENDS

SETTINGS = (
    "host_id",
    "device_name",
    "cpu_affinity",
    "seed",
    "warmup",
    "iterations",
    "pairs",
    "calls_per_sample",
    "require_gemm_host",
)
Key = tuple[str, str, str]
Row = dict[str, str]


def read_runs(paths: list[Path]) -> list[dict[Key, Row]]:
    """Match the five implementations by input, process and measurement settings."""
    runs = []
    processes = set()
    hashes = {}
    settings = None
    for path in paths:
        run = {}
        process = None
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["profile"], row["dtype"], row["backend"]
                if not all(key) or key in run or key[2] not in BACKENDS:
                    raise ValueError(f"duplicate or invalid case {key}")
                if process is None:
                    process = row["pid"]
                if not process or process != row["pid"] or process in processes:
                    raise ValueError("expected one distinct process per report")
                current = tuple(row[field] for field in SETTINGS)
                if settings is None:
                    settings = current
                if not all(current) or current != settings:
                    raise ValueError("inconsistent environment or timing parameters")
                if (
                    hashes.setdefault(key[:2], row["input_hashes"])
                    != row["input_hashes"]
                ):
                    raise ValueError(f"inconsistent inputs for {key[:2]}")
                pairs = int(row["pairs"])
                if pairs < 2 or pairs % 2 or int(row["calls_per_sample"]) < 1:
                    raise ValueError("invalid pairing or group size")
                for revision in ("before", "after"):
                    error = float(row[f"{revision}_cpu_relative_l2"])
                    if not 0 <= error < math.inf:
                        raise ValueError("invalid CPU reference error")
                run[key] = row
        if (
            not run
            or len(run) != len(hashes) * len(BACKENDS)
            or (runs and run.keys() != runs[0].keys())
        ):
            raise ValueError("incomplete five-way GEMM reports")
        processes.add(process)
        runs.append(run)
    if len(runs) < 2:
        raise ValueError("need at least two independent processes")
    return runs


def summarize(runs: list[dict[Key, Row]]) -> list[dict]:
    """Compute dispersion across processes, separately from within-process wins."""
    results = []
    for key in runs[0]:
        profile, dtype, backend = key
        rows = [run[key] for run in runs]
        controls = [run[profile, dtype, "raw"] for run in runs]
        pairs = int(rows[0]["pairs"])
        for percentile in ("p50", "p95"):
            result = dict(
                profile=profile,
                dtype=dtype,
                backend=backend,
                percentile=percentile,
                processes=len(rows),
                pairs=len(rows) * pairs,
            )
            wins = [int(row[f"{percentile}_wins"]) for row in rows]
            if not all(0 <= count <= pairs for count in wins):
                raise ValueError("invalid paired win count")
            result["pair_wins"] = sum(wins)
            result["majority_wins_processes"] = sum(2 * count > pairs for count in wins)
            for revision in ("before", "after"):
                field = f"{revision}_{percentile}_us"
                values = [float(row[field]) for row in rows]
                if not all(0 < value < math.inf for value in values):
                    raise ValueError("invalid latency")
                gaps = [
                    value - float(raw[field])
                    for value, raw in zip(values, controls, strict=True)
                ]
                for name, data in (("", values), ("gap_", gaps)):
                    result[f"{revision}_{name}median_us"] = round(median(data), 4)
                    result[f"{revision}_{name}range_us"] = round(
                        max(data) - min(data), 4
                    )
                result[f"{revision}_max_cpu_relative_l2"] = max(
                    float(x[f"{revision}_cpu_relative_l2"]) for x in rows
                )
            results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    args = parser.parse_args()
    if (
        len({path.resolve() for path in [*args.inputs, args.summary, args.combined]})
        != len(args.inputs) + 2
    ):
        parser.error("use distinct input and output paths")
    runs = read_runs(args.inputs)
    summary = summarize(runs)
    combined = [
        dict(process=i, **row) for i, run in enumerate(runs, 1) for row in run.values()
    ]
    for path, rows in ((args.combined, combined), (args.summary, summary)):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
