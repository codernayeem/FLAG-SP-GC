"""Make-free task runner: `python -m flag.tasks <target>`, targets in TASKS and SEQUENCES."""

from __future__ import annotations

import os
import subprocess
import sys

TASKS = {
    "test": [sys.executable, "-m", "pytest", "-q"],
    "index": [sys.executable, "-m", "flag.data.index"],
    "report": [sys.executable, "-m", "flag.data.report"],
    "provided": [sys.executable, "-m", "flag.data.provided"],
    "baseline": [sys.executable, "-m", "flag.baseline_fop"],
    "lint": [sys.executable, "-m", "ruff", "check", "src", "tests"],
    "validate": [sys.executable, "-m", "flag.validation"],
    # Eval lists dir and frozen manifest from FLAG_EVAL_DIR / FLAG_PIPELINE.
    "eval-submit": [
        sys.executable,
        "-m",
        "flag.eval_phase",
        "--eval-dir",
        os.environ.get("FLAG_EVAL_DIR", "eval_set"),
        "--pipeline",
        os.environ.get("FLAG_PIPELINE", "frozen_manifest.json"),
    ],
}

# Multi-step tasks run their steps in order and stop at the first failure.
SEQUENCES = {
    "kaggle-smoke": [
        [sys.executable, "-m", "flag.kaggle.sync", "code"],
        [
            sys.executable,
            "-m",
            "flag.kaggle.push",
            "smoke",
            "--module",
            "flag.jobs.smoke",
            "--no-data",
        ],
        [sys.executable, "-m", "flag.kaggle.pull", "flag27-smoke", "--wait"],
    ],
}


def main(argv: list[str]) -> int:
    names = {**TASKS, **SEQUENCES}
    if len(argv) != 1 or argv[0] not in names:
        print(f"usage: python -m flag.tasks {{{'|'.join(names)}}}")
        return 2
    for step in SEQUENCES.get(argv[0], [TASKS.get(argv[0])]):
        rc = subprocess.call(step)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
