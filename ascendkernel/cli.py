"""Command-line utilities for Ascend Kernel."""

import argparse
import importlib
import importlib.util
import os
import platform
from collections.abc import Sequence


def module_status(name: str) -> str:
    return "found" if importlib.util.find_spec(name) else "not found"


def doctor() -> int:
    print(f"Python: {platform.python_version()} ({platform.system()})")
    for module in ("torch", "torch_npu", "triton", "tilelang", "catlass"):
        print(f"{module}: {module_status(module)}")

    cann_path = os.environ.get("ASCEND_HOME_PATH")
    print(f"CANN: {cann_path or 'ASCEND_HOME_PATH is not set'}")

    try:
        torch = importlib.import_module("torch")
        importlib.import_module("torch_npu")
    except ImportError:
        print("NPU: unavailable (torch and torch_npu are required)")
        return 0

    if not torch.npu.is_available():
        print("NPU: unavailable (torch_npu is installed, but no device is accessible)")
        return 0
    else:
        pass

    count = torch.npu.device_count()
    print(f"NPU: {count} device(s) available")
    for index in range(count):
        print(f"  npu:{index}: {torch.npu.get_device_name(index)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ascend-kernel")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="check the Ascend development environment")
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return doctor()
    else:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
