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
    arguments = parser.parse_args()
    report = EvidenceReport(
        task_id=arguments.task,
        operator=None,
        status="TODO",
        command="not executed",
        backend_requested="unknown",
        backend_actual=None,
        passed=0,
        failed=0,
        skipped=0,
        required_skipped=0,
        executed=False,
        artifacts=[],
        blockers=["No validation command has been executed"],
    )
    write_evidence(report, arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
