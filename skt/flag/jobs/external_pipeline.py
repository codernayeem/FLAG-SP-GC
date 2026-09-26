"""Kaggle GPU job: MAV-Celeb v1/v3 train splits -> index -> features (external identities).

    python -m flag.jobs.external_pipeline [--versions v1,v3] [--max-per-id-lang 60]

Downloads ONLY the train zips and split files from the organisers' Drive folders (test labels are
hidden, so test zips are useless), unpacks them to /tmp (not exported), builds
$FLAG_OUT/data/index_external.parquet and extracts: VGG-Face fc7 + pool5 (torch port, same weights
as the provided features), insightface detection + gender/age (face_attr), WeSpeaker r293 voices.
Gated by config.ALLOW_EXTERNAL_DATA. Declared in docs/declarations.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from flag.data.external import parse_split_line, require_external_allowed
from flag.data.index import INDEX_COLUMNS, sha1_file

RAW = "https://drive.google.com/drive/folders/1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod"
SPLITS = "https://drive.google.com/drive/folders/1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw"
TRAIN_ZIPS = {"v1": "mavceleb_v1_train.zip", "v3": "mavceleb_v3_tran.zip"}
WORK = Path("/tmp/mav")


def fetch(versions: list[str], report: dict) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    if _from_attached_dataset(versions, report):
        return WORK
    # Google Drive blocks gdown from Kaggle IPs ("many accesses"); this path rarely works there.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown

    gdown.download_folder(SPLITS, output=str(WORK / "splits"), quiet=True)
    listing = gdown.download_folder(RAW, skip_download=True, quiet=True)
    report["raw_listing"] = [f.path for f in listing]
    for v in versions:
        want = TRAIN_ZIPS[v]
        item = next((f for f in listing if Path(f.path).name == want), None)
        if item is None:
            raise SystemExit(f"{want} not in the raw folder: {report['raw_listing']}")
        zpath = WORK / want
        gdown.download(id=item.id, output=str(zpath), quiet=True)
        report.setdefault("zip_mb", {})[want] = round(zpath.stat().st_size / 2**20, 1)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(WORK / "raw" / v)
        zpath.unlink()
    return WORK


MAV_DATASET = "flag27-mav-raw"


def _from_attached_dataset(versions: list[str], report: dict) -> bool:
    """Use a private Kaggle dataset uploaded from a browser download: it holds the split .txt
    files and the train zips (Kaggle may have unpacked the zips into folders)."""
    hits = (
        [p for p in Path("/kaggle/input").rglob(MAV_DATASET) if p.is_dir()]
        if Path("/kaggle/input").exists()
        else []
    )
    if not hits:
        return False
    src = sorted(hits, key=lambda p: len(str(p)))[0]
    report["source"] = f"attached dataset {src}"
    splits = WORK / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    for t in src.rglob("*_t*.txt"):  # *_train.txt / *_test.txt
        ver = next((v for v in ("v1", "v2", "v3") if v in t.as_posix().lower()), "")
        (splits / ver).mkdir(exist_ok=True)
        shutil.copy2(t, splits / ver / t.name)
    for v in versions:
        name = TRAIN_ZIPS[v]
        zips = list(src.rglob(name))
        dst = WORK / "raw" / v
        if zips:
            with zipfile.ZipFile(zips[0]) as zf:
                zf.extractall(dst)
        else:  # unpacked by Kaggle into a folder named after the zip
            folders = [p for p in src.rglob(Path(name).stem) if p.is_dir()]
            if not folders:
                raise SystemExit(f"{name} not found in {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(folders[0], target_is_directory=True)
    return True


def _resolver(base: Path):
    """Map a split-file relative path to an existing file under `base` (the zip root may add
    one or two folder levels, e.g. mavceleb_v1_train/...)."""
    cache: dict[str, Path | None] = {}
    roots = [base] + [
        d for d in base.rglob("*") if d.is_dir() and len(d.relative_to(base).parts) <= 3
    ]

    def resolve(rel: str) -> Path | None:
        head = rel.split("/")[0]
        if head not in cache:
            cache[head] = next((r for r in roots if (r / head).exists()), None)
        r = cache[head]
        if r is None:
            return None
        p = r / rel
        return p if p.exists() else None

    return resolve


def build_index(versions: list[str], max_per: int, seed: int, report: dict) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in versions:
        resolve = _resolver(WORK / "raw" / v)
        files = sorted((WORK / "splits").rglob(f"*{v}*/*train*.txt")) or sorted(
            (WORK / "splits" / v).glob("*train*.txt")
        )
        report.setdefault("split_files", []).extend(str(f) for f in files)
        for f in files:
            lang_from_name = f.stem.split("_")[0]
            lines = [
                ln
                for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip()
            ]
            report.setdefault("split_examples", {})[f.name] = lines[:2]
            parsed, missing = [], 0
            for ln in lines:
                r = parse_split_line(ln)
                if r is None or r["identity"] is None:
                    continue
                vp, fp = resolve(r["voice"]), resolve(r["face"])
                if vp is None or fp is None:
                    missing += 1
                    continue
                parsed.append((r, vp, fp))
            report.setdefault("parsed", {})[f.name] = {
                "usable": len(parsed),
                "missing_files": missing,
            }
            by_id: dict[str, list] = {}
            for item in parsed:
                by_id.setdefault(item[0]["identity"], []).append(item)
            for ident, items in by_id.items():
                if len(items) > max_per:
                    items = [items[i] for i in rng.choice(len(items), max_per, replace=False)]
                for k, (r, vp, fp) in enumerate(items):
                    rows.append(
                        {
                            "split": f"ext_mav{v}",
                            "track": "train",
                            "lang": r["lang"] or lang_from_name,
                            "pair_id": f"mav{v}:{r['pair_id']}",
                            "row_in_list": k,
                            "voice_path": vp.as_posix(),
                            "face_path": fp.as_posix(),
                            "identity": f"mav{v}_{ident}",
                            "class_idx": -1,
                            "gender": None,
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no usable external rows; see report split_examples / parsed")
    digest = {p: sha1_file(Path(p)) for p in pd.concat([df.voice_path, df.face_path]).unique()}
    df["voice_sha1"] = df.voice_path.map(digest)
    df["face_sha1"] = df.face_path.map(digest)
    df = df.drop_duplicates(["voice_sha1", "face_sha1", "identity"])
    report["rows"] = len(df)
    report["identities"] = df.groupby(["split", "lang"]).identity.nunique().to_dict()
    report["identities"] = {f"{k[0]}/{k[1]}": int(v) for k, v in report["identities"].items()}
    report["cross_language_ids"] = int((df.groupby("identity").lang.nunique() > 1).sum())
    return df[INDEX_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    require_external_allowed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="v1,v3")
    ap.add_argument("--max-per-id-lang", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-voices", action="store_true")
    a = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    report: dict = {}
    versions = [v for v in a.versions.split(",") if v]
    try:
        fetch(versions, report)
        # per (identity, language) cap is applied per split file = per language
        index = build_index(versions, a.max_per_id_lang, a.seed, report)
        (out / "data").mkdir(parents=True, exist_ok=True)
        ipath = out / "data" / "index_external.parquet"
        index.to_parquet(ipath, index=False)
        (out / "reports").mkdir(exist_ok=True)
        (out / "reports" / "external.json").write_text(json.dumps(report, indent=1, default=str))
        print(json.dumps(report, indent=1, default=str), flush=True)

        from flag.jobs import extract_faces, extract_voices, vggface

        vggface.main(["--index", str(ipath), "--parity", "0"])
        extract_faces.main(["--index", str(ipath), "--encoders", ""])
        if not a.skip_voices:
            extract_voices.main(["--index", str(ipath), "--encoders", "wespeaker_r293"])
    finally:
        shutil.rmtree(WORK / "raw", ignore_errors=True)  # raw media is never exported
        (out / "reports").mkdir(parents=True, exist_ok=True)
        (out / "reports" / "external.json").write_text(json.dumps(report, indent=1, default=str))
    # face_aligned crops of external faces are large and not needed downstream
    shutil.rmtree(out / "features" / "face_aligned", ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
