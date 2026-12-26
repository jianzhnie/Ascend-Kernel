#!/usr/bin/env python3
"""Validate the portable ZIP shape required before a CANNBench submission."""

from __future__ import annotations

import argparse
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

MAX_ARCHIVE_BYTES = 10 * 1024 * 1024
MAX_MEMBER_COUNT = 5000
MAX_UNCOMPRESSED_BYTES = 500 * 1024 * 1024
MAX_PATH_DEPTH = 16
MAX_FILENAME_BYTES = 255
ALLOWED_SUFFIXES = {
    ".asc",
    ".bash",
    ".c",
    ".cc",
    ".cmake",
    ".cpp",
    ".h",
    ".hpp",
    ".ini",
    ".info",
    ".json",
    ".md",
    ".o",
    ".proto",
    ".py",
    ".run",
    ".sh",
    ".so",
    ".temp",
    ".txt",
    ".whl",
    ".yaml",
    ".yml",
}
RUN_FILE_PATTERN = re.compile(r"^(?:cann_bench|custom_opp_payload).+\.run$")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="submission ZIP to validate")
    return parser.parse_args()


def member_is_symlink(member: zipfile.ZipInfo) -> bool:
    unix_mode = (member.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(unix_mode)


def shared_outer_directory(member_names: list[str]) -> str:
    path_parts = [PurePosixPath(member_name).parts for member_name in member_names]
    if not path_parts or any(len(parts) < 2 for parts in path_parts):
        return ""
    candidate = path_parts[0][0]
    if all(parts[0] == candidate for parts in path_parts):
        return candidate
    return ""


def normalized_member_name(member_name: str, outer_directory: str) -> str:
    if not member_name or "\\" in member_name or member_name.startswith("/"):
        raise ValueError("member path must be a relative POSIX path")
    path = PurePosixPath(member_name)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("member path contains an empty, dot, or parent component")
    if outer_directory and path.parts[0] == outer_directory:
        path = PurePosixPath(*path.parts[1:])
    if not path.parts:
        raise ValueError("member path is empty after outer-directory normalization")
    return path.as_posix()


def check_member(member: zipfile.ZipInfo, normalized_name: str) -> list[str]:
    errors: list[str] = []
    path = PurePosixPath(normalized_name)
    if len(path.parts) > MAX_PATH_DEPTH:
        errors.append(f"{normalized_name}: path depth exceeds {MAX_PATH_DEPTH}")
    if len(path.name.encode("utf-8")) > MAX_FILENAME_BYTES:
        errors.append(
            f"{normalized_name}: file name exceeds {MAX_FILENAME_BYTES} bytes"
        )
    if member_is_symlink(member):
        errors.append(f"{normalized_name}: symbolic links are not allowed")
    if member.is_dir():
        return errors
    suffix = Path(path.name).suffix.lower()
    if suffix and suffix not in ALLOWED_SUFFIXES:
        errors.append(f"{normalized_name}: extension {suffix!r} is not allowed")
    if suffix == ".run" and (
        len(path.parts) < 2
        or path.parts[0] != "dist"
        or not RUN_FILE_PATTERN.fullmatch(path.name)
    ):
        errors.append(f"{normalized_name}: .run files are restricted to dist/")
    return errors


def validate_archive(archive_path: Path) -> list[str]:
    if not archive_path.is_file():
        return [f"archive does not exist: {archive_path}"]
    archive_size = archive_path.stat().st_size
    errors: list[str] = []
    if archive_size > MAX_ARCHIVE_BYTES:
        errors.append(f"compressed size exceeds {MAX_ARCHIVE_BYTES} bytes")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if len(members) > MAX_MEMBER_COUNT:
                errors.append(f"member count exceeds {MAX_MEMBER_COUNT}")
            uncompressed_size = sum(member.file_size for member in members)
            if uncompressed_size > MAX_UNCOMPRESSED_BYTES:
                errors.append(
                    f"uncompressed size exceeds {MAX_UNCOMPRESSED_BYTES} bytes"
                )
            outer_directory = shared_outer_directory(
                [member.filename for member in members if not member.is_dir()]
            )
            normalized_member_pairs: list[tuple[zipfile.ZipInfo, str]] = []
            for member in members:
                if (
                    outer_directory
                    and member.is_dir()
                    and PurePosixPath(member.filename).parts == (outer_directory,)
                ):
                    continue
                try:
                    normalized_name = normalized_member_name(
                        member.filename, outer_directory
                    )
                except ValueError as error:
                    errors.append(f"{member.filename}: {error}")
                    continue
                normalized_member_pairs.append((member, normalized_name))
                errors.extend(check_member(member, normalized_name))
            normalized_names = [name for _, name in normalized_member_pairs]
            if len(normalized_names) != len(set(normalized_names)):
                errors.append("duplicate member paths remain after normalization")
            normalized_files = {
                name for member, name in normalized_member_pairs if not member.is_dir()
            }
            required_files = {"build.sh", "setup.py", "cann_bench/__init__.py"}
            missing_files = sorted(required_files - normalized_files)
            if missing_files:
                errors.append(f"missing required files: {', '.join(missing_files)}")
    except (OSError, zipfile.BadZipFile) as error:
        errors.append(f"cannot read ZIP: {error}")
    return errors


def main() -> int:
    arguments = parse_arguments()
    errors = validate_archive(arguments.archive)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"valid CANNBench archive: {arguments.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
