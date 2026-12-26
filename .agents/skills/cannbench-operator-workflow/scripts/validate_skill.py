#!/usr/bin/env python3
"""Validate the CANNBench workflow skill and its submission checker."""

from __future__ import annotations

import argparse
import importlib.util
import re
import stat
import tempfile
import types
import zipfile
from pathlib import Path

LEGACY_SKILL_NAME = "cannbot-cannbench-operator"
SKILL_NAME = "cannbench-operator-workflow"
SKILL_DIRECTORY = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SKILL_DIRECTORY.parents[2]
SKILL_DOCUMENT = SKILL_DIRECTORY / "SKILL.md"
UI_METADATA_DOCUMENT = SKILL_DIRECTORY / "agents" / "openai.yaml"
SUBMISSION_VALIDATOR = SKILL_DIRECTORY / "scripts" / "validate_submission.py"
REQUIRED_HEADINGS = {
    "## Choose the operating mode",
    "## Non-negotiable boundaries",
    "## Workflow",
    "## References",
}


def read_frontmatter(document_text: str) -> dict[str, str]:
    match = re.match(r"\A---\n(?P<body>.*?)\n---\n", document_text, re.DOTALL)
    if match is None:
        raise ValueError("SKILL.md is missing YAML frontmatter")
    fields = dict(
        re.findall(r"^(name|description):\s*(.+)$", match.group("body"), re.MULTILINE)
    )
    if set(fields) != {"name", "description"}:
        raise ValueError("frontmatter must contain name and description")
    return fields


def load_submission_validator() -> types.ModuleType:
    module_spec = importlib.util.spec_from_file_location(
        "cannbench_submission_validator", SUBMISSION_VALIDATOR
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("cannot load validate_submission.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def check_skill_metadata() -> list[str]:
    errors: list[str] = []
    if not SKILL_DOCUMENT.is_file():
        errors.append("SKILL.md is missing")
        return errors
    try:
        frontmatter = read_frontmatter(SKILL_DOCUMENT.read_text())
    except ValueError as error:
        errors.append(str(error))
    else:
        if frontmatter["name"] != SKILL_NAME:
            errors.append(f"frontmatter name is {frontmatter['name']!r}")
        if len(frontmatter["description"].strip()) < 40:
            errors.append("frontmatter description is too short")
    skill_text = SKILL_DOCUMENT.read_text()
    missing_headings = sorted(REQUIRED_HEADINGS - set(skill_text.splitlines()))
    errors.extend(f"missing heading: {heading}" for heading in missing_headings)
    if LEGACY_SKILL_NAME in skill_text:
        errors.append("legacy skill name remains in SKILL.md")
    if "validate_submission.py" not in skill_text:
        errors.append("SKILL.md does not reference the submission validator")
    if not UI_METADATA_DOCUMENT.is_file():
        errors.append("agents/openai.yaml is missing")
    else:
        metadata_text = UI_METADATA_DOCUMENT.read_text()
        if f"${SKILL_NAME}" not in metadata_text:
            errors.append("default_prompt does not invoke the current skill name")
        if LEGACY_SKILL_NAME in metadata_text:
            errors.append("legacy skill name remains in openai.yaml")
    if not SUBMISSION_VALIDATOR.is_file():
        errors.append("submission validator is missing")
    elif not SUBMISSION_VALIDATOR.stat().st_mode & stat.S_IXUSR:
        errors.append("submission validator is not executable")
    return errors


def check_local_links() -> list[str]:
    errors: list[str] = []
    documents = [SKILL_DOCUMENT, *SKILL_DIRECTORY.glob("references/*.md")]
    for document in documents:
        for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", document.read_text()):
            path_part = target.split("#", 1)[0]
            if not path_part or "://" in path_part:
                continue
            destination = (document.parent / path_part).resolve()
            if not destination.is_relative_to(REPOSITORY_ROOT):
                errors.append(f"{document}: link escapes repository: {target}")
            elif not destination.exists():
                errors.append(f"{document}: missing link target: {target}")
    return errors


def write_valid_archive(archive_path: Path, outer_directory: str) -> None:
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{outer_directory}/build.sh", "#!/bin/sh\n")
        archive.writestr(
            f"{outer_directory}/setup.py", "from setuptools import setup\n"
        )
        archive.writestr(f"{outer_directory}/cann_bench/__init__.py", "\n")
        archive.writestr(f"{outer_directory}/dist/cann_bench_kernel.run", "binary")


def write_invalid_archive(archive_path: Path) -> None:
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("submission/build.sh", "#!/bin/sh\n")
        archive.writestr("submission/setup.py", "from setuptools import setup\n")
        archive.writestr("submission/cann_bench/__init__.py", "\n")
        archive.writestr("submission/benchmark-results.csv", "result")
        archive.writestr("../escape.py", "print('unsafe')")
        symbolic_link = zipfile.ZipInfo("submission/link")
        symbolic_link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(symbolic_link, "target")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="also validate this submission ZIP"
    )
    return parser.parse_args()


def check_submission_validator(archive_path: Path | None) -> list[str]:
    errors: list[str] = []
    validator = load_submission_validator()
    with tempfile.TemporaryDirectory(prefix="cannbench-skill-") as temporary_directory:
        temporary_path = Path(temporary_directory)
        valid_archive = temporary_path / "valid.zip"
        invalid_archive = temporary_path / "invalid.zip"
        write_valid_archive(valid_archive, "submission")
        write_invalid_archive(invalid_archive)
        if validator.validate_archive(valid_archive):
            errors.append("validator rejected the valid fixture")
        invalid_errors = validator.validate_archive(invalid_archive)
        if not any(".csv" in error for error in invalid_errors):
            errors.append("validator accepted the invalid result-file fixture")
        if not any("parent component" in error for error in invalid_errors):
            errors.append("validator accepted the path-traversal fixture")
        if not any("symbolic links" in error for error in invalid_errors):
            errors.append("validator accepted the symbolic-link fixture")
    if archive_path is not None:
        archive_errors = validator.validate_archive(archive_path)
        errors.extend(f"submission archive: {error}" for error in archive_errors)
    return errors


def main() -> int:
    arguments = parse_arguments()
    errors = [
        *check_skill_metadata(),
        *check_local_links(),
        *check_submission_validator(arguments.archive),
    ]
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"valid skill: {SKILL_NAME}")
    print("metadata, links, executable bit, and ZIP validator fixtures passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
