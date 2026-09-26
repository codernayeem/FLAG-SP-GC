"""Kaggle job (P05 stage A): download MAV-Celeb v1/v3 raw data and train splits, build an index.

Gated by config.ALLOW_EXTERNAL_DATA. Sources are the organisers' Google Drive folders linked from
https://mavceleb.github.io/dataset/fame-2026/competition.html and the mavceleb_baseline README:
    raw data:          https://drive.google.com/drive/folders/1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod
    train/test splits: https://drive.google.com/drive/folders/1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw
The folder layout is not documented beyond "zip files" and ".txt split files"; this job lists what
it finds in reports/mavceleb_layout.json so the parser can be checked before any training use.

    python -m flag.jobs.fetch_mavceleb [--versions v1,v3]
Then run the extractors with --index $FLAG_OUT/data/index_external.parquet.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

from flag.data.external import index_split_files, require_external_allowed

RAW = "https://drive.google.com/drive/folders/1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod"
SPLITS = "https://drive.google.com/drive/folders/1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw"


def gdown_folder(url: str, dst: Path) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    subprocess.run(["gdown", "--folder", url, "-O", str(dst), "--remaining-ok"], check=True)


def main(argv: list[str] | None = None) -> int:
    require_external_allowed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="v1,v3")
    args = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    root = out / "mavceleb"
    gdown_folder(SPLITS, root / "splits")
    gdown_folder(RAW, root / "raw")
    for z in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        z.unlink()

    layout = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_dir())[:500]
    txts = sorted(root.rglob("*.txt"))
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "mavceleb_layout.json").write_text(
        json.dumps({"dirs": layout, "txt": [str(t.relative_to(root)) for t in txts]}, indent=1)
    )
    frames = []
    for v in [x for x in args.versions.split(",") if x]:
        files = [t for t in txts if v in t.as_posix().lower() and "train" in t.name.lower()]
        frames.append(index_split_files(root / "raw", f"mav{v}", files))
    ext = pd.concat(frames, ignore_index=True)
    (out / "data").mkdir(exist_ok=True)
    ext.to_parquet(out / "data" / "index_external.parquet", index=False)
    summary = ext.groupby(["split", "lang"]).agg(
        pairs=("pair_id", "size"), ids=("identity", "nunique")
    )
    print(summary.to_string())
    return 0 if len(ext) else 1


if __name__ == "__main__":
    sys.exit(main())
