"""Mechanical release-evidence completeness checks."""

import json
from pathlib import Path


def check_task_evidence(repository_root: Path) -> list[str]:
    issues = []
    for task_id in (
        "T00",
        "T01",
        "T02",
        "T10",
        "T11",
        "T12",
        "T20",
        "T30",
        "T31",
        "T32",
    ):
        evidence_path = repository_root / "reports" / task_id / "evidence.json"
        if not evidence_path.is_file():
            issues.append(f"{task_id}: missing evidence.json")
            continue
        payload: object = json.loads(evidence_path.read_text())
        if not isinstance(payload, dict):
            issues.append(f"{task_id}: evidence is not an object")
            continue
        if payload.get("status") != "VERIFIED":
            issues.append(f"{task_id}: status is not VERIFIED")
        tests = payload.get("tests")
        if not isinstance(tests, dict) or not tests.get("executed"):
            issues.append(f"{task_id}: tests were not executed")
        if tests and tests.get("failed") != 0:
            issues.append(f"{task_id}: failed tests are present")
        if tests and tests.get("required_skipped") != 0:
            issues.append(f"{task_id}: required tests were skipped")
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, list):
            issues.append(f"{task_id}: artifacts are missing")
            continue
        for artifact in artifacts:
            if (
                not isinstance(artifact, str)
                or not (repository_root / artifact).exists()
            ):
                issues.append(f"{task_id}: missing artifact {artifact}")
    return issues
