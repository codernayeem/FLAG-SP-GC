"""Make-free task runner: `python -m flag.tasks <test|index|report|provided|baseline|lint>`."""

from __future__ import annotations

import subprocess
import sys

TASKS = {
    "test": [sys.executable, "-m", "pytest", "-q"],
    "index": [sys.executable, "-m", "flag.data.index"],
    "report": [sys.executable, "-m", "flag.data.report"],
    "provided": [sys.executable, "-m", "flag.data.provided"],
    "baseline": [sys.executable, "-m", "flag.baseline_fop"],
    "lint": [sys.executable, "-m", "ruff", "check", "src", "tests"],
}


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in TASKS:
        print(f"usage: python -m flag.tasks {{{'|'.join(TASKS)}}}")
        return 2
    return subprocess.call(TASKS[argv[0]])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
