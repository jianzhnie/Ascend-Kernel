"""Check all task evidence before BF16-scoped release validation."""

from pathlib import Path

from benchmarks.validation.release import check_task_evidence


def main() -> int:
    issues = check_task_evidence(Path.cwd())
    if issues:
        for issue in issues:
            print(issue)
        return 1
    print("All required task evidence and artifacts are present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
