"""Evidence report serialization without inventing unexecuted results."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class EvidenceReport:
    task_id: str
    operator: str | None
    status: str
    command: str
    backend_requested: str
    backend_actual: str | None
    passed: int
    failed: int
    skipped: int
    required_skipped: int
    executed: bool
    artifacts: list[str]
    blockers: list[str]


def write_evidence(report: EvidenceReport, output_path: Path) -> None:
    counts = (report.passed, report.failed, report.skipped, report.required_skipped)
    if any(count < 0 for count in counts):
        raise ValueError("test counts must be non-negative")
    if not report.executed and (report.passed or report.failed):
        raise ValueError("unexecuted evidence cannot report passed or failed tests")
    if report.status == "VERIFIED" and (
        not report.executed
        or report.passed <= 0
        or report.failed
        or report.required_skipped
        or report.backend_actual is None
        or report.command == "not executed"
    ):
        raise ValueError(
            "VERIFIED requires executed passing tests and an actual backend"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    payload.update(
        {
            "commit": None,
            "upstream_commit": None,
            "environment": {},
            "execution": {
                "command": report.command,
                "seed": 42,
                "backend_requested": report.backend_requested,
                "backend_actual": report.backend_actual,
            },
            "tests": {
                "passed": report.passed,
                "failed": report.failed,
                "skipped": report.skipped,
                "required_skipped": report.required_skipped,
                "executed": report.executed,
            },
            "correctness": {
                "forward": None,
                "dx": None,
                "dw": None,
                "relative_l2": None,
            },
            "performance": {"baseline_us": None, "candidate_us": None, "speedup": None},
            "review": {"approved": False},
        }
    )
    payload.pop("command")
    payload.pop("backend_requested")
    payload.pop("backend_actual")
    payload.pop("passed")
    payload.pop("failed")
    payload.pop("skipped")
    payload.pop("required_skipped")
    payload.pop("executed")
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operator")
    parser.add_argument(
        "--status",
        choices=("TODO", "READY", "IN_PROGRESS", "VERIFIED", "FAILED", "BLOCKED"),
        default="TODO",
    )
    parser.add_argument("--command", default="not executed")
    parser.add_argument("--backend-requested", default="unknown")
    parser.add_argument("--backend-actual")
    parser.add_argument("--passed", type=int, default=0)
    parser.add_argument("--failed", type=int, default=0)
    parser.add_argument("--skipped", type=int, default=0)
    parser.add_argument("--required-skipped", type=int, default=0)
    parser.add_argument(
        "--executed", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--blocker", action="append", default=[])
    arguments = parser.parse_args()
    blockers = arguments.blocker
    if not arguments.executed and not blockers:
        blockers = ["No validation command has been executed"]
    report = EvidenceReport(
        task_id=arguments.task,
        operator=arguments.operator,
        status=arguments.status,
        command=arguments.command,
        backend_requested=arguments.backend_requested,
        backend_actual=arguments.backend_actual,
        passed=arguments.passed,
        failed=arguments.failed,
        skipped=arguments.skipped,
        required_skipped=arguments.required_skipped,
        executed=arguments.executed,
        artifacts=arguments.artifact,
        blockers=blockers,
    )
    try:
        write_evidence(report, arguments.output)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
