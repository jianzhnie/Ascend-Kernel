"""Audit the two process orders and the interleaved GEMM report without an NPU."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean, median

Identity = tuple[str, str, str]
Record = dict[str, str]


def read_report(path: Path) -> dict[Identity, Record]:
    records = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("operator", "gemm") != "gemm":
                continue
            identity = row["profile"], row["dtype"], row["backend"]
            if identity in records or not all(identity):
                raise ValueError(f"{path} has a duplicate or empty key {identity}")
            if row.get("baseline_status", "ok") != "ok":
                raise ValueError(f"{path} has no usable baseline for {identity}")
            records[identity] = row
    if not records:
        raise ValueError(f"{path} has no GEMM records")
    return records


def timings(row: Record, revision: str, percentile: str, count: int) -> list[float]:
    values = [
        float(row[f"{revision}_{percentile}_{index}_us"])
        for index in range(1, count + 1)
    ]
    if not all(0 < value < math.inf for value in values):
        raise ValueError("latencies must be finite and positive")
    return values


def worst_error(revision: str, *reports: Record) -> float:
    values = [float(row[f"{revision}_cpu_relative_l2"]) for row in reports]
    if not all(0 <= value < math.inf for value in values):
        raise ValueError("expected finite nonnegative relative L2 errors")
    return max(values)


def compare(
    primary: Record, reverse: Record, interleaved: Record, percentile: str
) -> dict[str, float | int | str]:
    if int(interleaved.get("calls_per_sample", "1")) != 1:
        raise ValueError("grouped timings cannot be compared with single calls")
    pairs = int(interleaved["pairs"])
    if pairs < 2 or pairs % 2:
        raise ValueError("expected balanced alternating pairs")
    if f"before_{percentile}_{pairs + 1}_us" in interleaved:
        raise ValueError("pair count disagrees with timing columns")
    old = timings(primary, "before", percentile, 2)
    new = timings(primary, "after", percentile, 2)
    old_reverse = timings(reverse, "before", percentile, 2)
    new_reverse = timings(reverse, "after", percentile, 2)
    paired_old = timings(interleaved, "before", percentile, pairs)
    paired_new = timings(interleaved, "after", percentile, pairs)
    differences = [paired_new[i] - paired_old[i] for i in range(pairs)]
    old_processes = old + old_reverse
    new_processes = new + new_reverse
    gap = "gap_reduction_us" if percentile == "p50" else "p95_gap_reduction_us"
    reductions = [float(row[gap]) for row in (primary, reverse)]
    if not all(math.isfinite(x) for x in reductions):
        raise ValueError("expected finite changes in gap to raw")
    return {
        "percentile": percentile,
        "primary_delta_us": round(mean(new) - mean(old), 4),
        "reverse_delta_us": round(mean(new_reverse) - mean(old_reverse), 4),
        "before_range_us": round(max(old_processes) - min(old_processes), 4),
        "after_range_us": round(max(new_processes) - min(new_processes), 4),
        "paired_median_delta_us": round(median(differences), 4),
        "wins": sum(delta < 0 for delta in differences),
        "pairs": pairs,
        "primary_gap_reduction_us": reductions[0],
        "reverse_gap_reduction_us": reductions[1],
        "before_max_cpu_relative_l2": worst_error(
            "before", primary, reverse, interleaved
        ),
        "after_max_cpu_relative_l2": worst_error(
            "after", primary, reverse, interleaved
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("reverse", type=Path)
    parser.add_argument("interleaved", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--dtype")
    parser.add_argument("--backend")
    options = parser.parse_args()
    paths = options.primary, options.reverse, options.interleaved
    if len({path.resolve() for path in paths}) != 3:
        parser.error("supply three distinct reports")
    selected = options.profile, options.dtype, options.backend
    rows = []
    try:
        primary, reverse, interleaved = map(read_report, paths)
        if primary.keys() != reverse.keys() or primary.keys() != interleaved.keys():
            raise ValueError("unmatched GEMM case sets")
        for identity, first in primary.items():
            second = reverse[identity]
            for field in (
                "input_shapes",
                "before_kernels",
                "after_kernels",
                "before_tiles",
                "after_tiles",
            ):
                if first[field] != second[field]:
                    raise ValueError(f"{identity} has inconsistent {field}")
            if any(want and want != identity[i] for i, want in enumerate(selected)):
                continue
            for percentile in ("p50", "p95"):
                rows.append(
                    {
                        "profile": identity[0],
                        "dtype": identity[1],
                        "backend": identity[2],
                        **compare(first, second, interleaved[identity], percentile),
                    }
                )
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as error:
        parser.error(str(error))
    if not rows:
        parser.error("no cases match the filters")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
