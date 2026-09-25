"""Shared helpers for the Kaggle CLI wrappers. Everything created here is PRIVATE."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from flag.config import REPO_ROOT

CODE_DATASET = "flag27-code"
DATA_DATASET = "flag27-data"
FEATURE_PREFIX = "flag27-feat-"
STAGING = REPO_ROOT / "runs" / "kaggle"
GPU_LOG = REPO_ROOT / "docs" / "gpu_budget.csv"
WEEKLY_WARN_HOURS = 25.0

# Kaggle machine shapes; verified by the smoke job's nvidia-smi output (docs/log).
ACCELERATORS = {"t4": "NvidiaTeslaT4", "p100": "NvidiaTeslaP100", "cpu": ""}


def username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    return json.loads(cfg.read_text())["username"]


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    if not 5 <= len(s) <= 50:
        raise ValueError(f"Kaggle slug must be 5-50 chars: {s!r}")
    return s


def kaggle(*args: str, check: bool = True) -> str:
    """Run the kaggle CLI and return stdout."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # Windows console
    proc = subprocess.run(
        ["kaggle", *args], capture_output=True, text=True, encoding="utf-8", env=env
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def dataset_exists(ref: str) -> bool:
    proc = subprocess.run(
        ["kaggle", "datasets", "status", ref], capture_output=True, text=True, encoding="utf-8"
    )
    return proc.returncode == 0 and "ready" in proc.stdout.lower()


def write_dataset_metadata(folder: Path, name: str, title: str) -> str:
    ref = f"{username()}/{slug(name)}"
    meta = {"title": title, "id": ref, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return ref


def publish_folder(folder: Path, name: str, title: str, message: str) -> str:
    """Create the private dataset, or add a new version if it exists."""
    ref = write_dataset_metadata(folder, name, title)
    if dataset_exists(ref):
        kaggle("datasets", "version", "-p", str(folder), "-m", message, "-r", "zip", "-q")
    else:
        kaggle("datasets", "create", "-p", str(folder), "-r", "zip", "-q")  # private by default
    return ref


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
