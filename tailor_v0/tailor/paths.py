"""Filesystem layout for the tailor extraction runs."""

from __future__ import annotations

import os
from pathlib import Path

from flag.config import REPO_ROOT


def data_root() -> Path:
    return Path(os.environ.get("TAILOR_DATA", REPO_ROOT / "tailor_data"))


def raw() -> Path:
    return data_root() / "raw"


def features(source: str) -> Path:
    """Feature root of one source; encoders live below it in the flag cache layout."""
    return data_root() / "features" / source


def reports() -> Path:
    d = data_root() / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def logs() -> Path:
    d = data_root() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d
