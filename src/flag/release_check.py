"""Pre-release scan of the git-tracked files for data, private slugs and credentials.

    python -m flag.release_check [--root .]

Prints one line per finding and exits 1 if there is any. Rules:
- dataset:      any file under dataset/ or Dataset/ (challenge data, links, metadata).
- data-file:    *.npy, *.parquet, *.pt, *.pth, *.h5, *.onnx, *.zip, *.wav, *.mp4, and *.csv with at
                least one row after the header. Allowed: ledger.csv at the root and docs/*.csv.
- gender-meta:  a path containing `meta_file_train_set`, or a data/text file (not source code or
                docs) whose content contains it. Source files may name the file they read.
- kaggle-slug:  a Kaggle username followed by /flag27- (private dataset or kernel reference).
                Placeholder users used in tests (someone, user, example) are ignored.
- kaggle-json:  a file named kaggle.json.
- secret:       API-key-like strings (Kaggle key, Hugging Face, GitHub, AWS, sk- keys,
                `api_key = "..."` style assignments).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DATA_EXT = {".npy", ".parquet", ".pt", ".pth", ".h5", ".onnx", ".zip", ".wav", ".mp4"}
ALLOWED_CSV = {"ledger.csv"}  # plus docs/*.csv, see is_allowed_csv
SOURCE_EXT = {".py", ".md", ".tex", ".sh", ".toml", ".yaml", ".yml", ".cfg", ".txt.in"}
SOURCE_NAMES = {"Makefile", ".gitignore", ".pre-commit-config.yaml"}
GENDER_META = "meta_file_train_set"
MAX_SCAN_BYTES = 5_000_000
# `user/flag27-x`, not preceded by a path separator (runs/kaggle_out/flag27-x is a local folder)
SLUG_RE = re.compile(r"(?<![/\w-])([A-Za-z0-9][A-Za-z0-9_-]{2,})/flag27-[a-z0-9-]+")
PLACEHOLDER_USERS = {"someone", "user", "username", "example", "your-username"}
SECRET_RES = [
    ("kaggle key", re.compile(r"\"key\"\s*:\s*\"[0-9a-f]{32}\"")),
    ("huggingface token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("sk- api key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    (
        "assigned secret",
        re.compile(
            r"(?i)\b(api[_-]?key|secret|token|password|kaggle_key)\b\s*[:=]\s*['\"][A-Za-z0-9_\-/+=]{16,}['\"]"
        ),
    ),
]


@dataclass(frozen=True)
class Finding:
    path: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.rule:12s} {self.path}: {self.detail}"


def tracked_files(root: Path) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return [p for p in out.decode("utf-8").split("\0") if p]


def is_allowed_csv(p: PurePosixPath) -> bool:
    return str(p) in ALLOWED_CSV or (len(p.parts) == 2 and p.parts[0] == "docs")


def is_source(p: PurePosixPath) -> bool:
    return p.name in SOURCE_NAMES or p.suffix.lower() in SOURCE_EXT


def read_text(path: Path) -> str | None:
    """Text content, or None for binary, missing or very large files."""
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def csv_has_rows(text: str | None) -> bool:
    if text is None:
        return True  # unreadable or huge: treat as data
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return len(lines) > 1


def path_findings(p: PurePosixPath) -> list[Finding]:
    out = []
    if p.parts and p.parts[0].lower() == "dataset":
        out.append(Finding(str(p), "dataset", "file under dataset/ (challenge data or links)"))
    if GENDER_META in p.name:
        out.append(Finding(str(p), "gender-meta", "organiser gender metadata file"))
    if p.name.lower() == "kaggle.json":
        out.append(Finding(str(p), "kaggle-json", "Kaggle credentials file"))
    if p.suffix.lower() in DATA_EXT:
        out.append(Finding(str(p), "data-file", f"{p.suffix} file"))
    return out


def content_findings(p: PurePosixPath, text: str | None) -> list[Finding]:
    out = []
    if p.suffix.lower() == ".csv" and not is_allowed_csv(p) and csv_has_rows(text):
        out.append(Finding(str(p), "data-file", "csv with data rows"))
    if text is None:
        return out
    if GENDER_META in text and not is_source(p) and GENDER_META not in p.name:
        out.append(Finding(str(p), "gender-meta", f"content mentions {GENDER_META}"))
    slugs = {m.group(0) for m in SLUG_RE.finditer(text) if m.group(1) not in PLACEHOLDER_USERS}
    for m in sorted(slugs):
        out.append(Finding(str(p), "kaggle-slug", m))
    for name, rx in SECRET_RES:
        if rx.search(text):
            out.append(Finding(str(p), "secret", name))
    return out


def scan(files: Iterable[str], root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for f in files:
        p = PurePosixPath(f.replace("\\", "/"))
        findings += path_findings(p)
        findings += content_findings(p, read_text(root / f))
    return findings


def main(argv: list[str] | None = None) -> int:
    from flag.config import REPO_ROOT

    ap = argparse.ArgumentParser(prog="flag.release_check")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    a = ap.parse_args(argv)
    files = tracked_files(a.root)
    findings = scan(files, a.root)
    for f in findings:
        print(f)
    print(f"{len(files)} tracked files scanned, {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
