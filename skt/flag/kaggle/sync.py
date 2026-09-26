"""Version the private code, data and feature datasets.

python -m flag.kaggle.sync code                # src/, pyproject.toml, requirements-kaggle.txt
python -m flag.kaggle.sync data                # the two challenge zips + gender CSV (once)
python -m flag.kaggle.sync features <encoder>  # features/<encoder>/ -> flag27-feat-<encoder>
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from flag.kaggle.common import (
    CODE_DATASET,
    DATA_DATASET,
    FEATURE_PREFIX,
    REPO_ROOT,
    STAGING,
    fresh_dir,
    publish_folder,
)
from flag.ledger import git_sha

CODE_FILES = ["pyproject.toml", "requirements-kaggle.txt", "README.md"]
CODE_DIRS = ["skt", "configs"]
DATA_DIRS = ["dev_set", "train_set"]
DATA_FILES = ["meta_file_train_set.csv"]


def _link_or_copy(src: Path | str, dst: Path | str) -> None:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_code() -> Path:
    folder = fresh_dir(STAGING / "code")
    for f in CODE_FILES:
        shutil.copy2(REPO_ROOT / f, folder / f)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")
    for d in CODE_DIRS:
        if (REPO_ROOT / d).exists():
            shutil.copytree(REPO_ROOT / d, folder / d, ignore=ignore)
    return folder


def sync_code() -> str:
    folder = stage_code()
    sha = git_sha()
    (folder / "skt" / "flag" / "_build_sha.txt").write_text(sha)
    return publish_folder(folder, CODE_DATASET, "flag27 code", f"code at {sha}")


def sync_data() -> str:
    """Stage the extracted challenge folders (hard links) and upload; the CLI zips each folder."""
    from flag.config import get_paths

    paths = get_paths()
    folder = fresh_dir(STAGING / "data")
    for d in DATA_DIRS:
        shutil.copytree(paths.data_root / d, folder / d, copy_function=_link_or_copy)
    for f in DATA_FILES:
        src = paths.gender_meta if f == "meta_file_train_set.csv" else paths.data_root / f
        _link_or_copy(src, folder / f)
    return publish_folder(folder, DATA_DATASET, "flag27 data (private)", "challenge data")


def sync_features(encoder: str) -> str:
    src = REPO_ROOT / "features" / encoder
    if not (src / "meta.json").exists():
        raise FileNotFoundError(f"{src} has no meta.json; not a feature folder")
    folder = fresh_dir(STAGING / "feat" / encoder)
    for p in src.iterdir():
        _link_or_copy(p, folder / p.name)
    return publish_folder(
        folder, FEATURE_PREFIX + encoder.replace("_", "-"), f"flag27 feat {encoder}", "features"
    )


def sync_resume(kernel_out: str, name: str) -> str:
    """Publish a (failed) job's downloaded features/*/parts as a private dataset for --resume-from."""
    src = Path(kernel_out) / "features"
    folder = fresh_dir(STAGING / "resume" / name)
    shutil.copytree(src, folder / "features", copy_function=_link_or_copy)
    return publish_folder(folder, name, name, "partial outputs for resume")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in {"code", "data", "features", "resume"}:
        print(__doc__)
        return 2
    if argv[0] == "code":
        ref = sync_code()
    elif argv[0] == "data":
        ref = sync_data()
    elif argv[0] == "resume":
        ref = sync_resume(argv[1], argv[2])
    else:
        ref = sync_features(argv[1])
    print(f"dataset: {ref} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
