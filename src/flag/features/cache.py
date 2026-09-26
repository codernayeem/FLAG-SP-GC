"""Feature cache: one folder per encoder.

    features/<encoder>/index.parquet   one row per unique file content: sha1, path, emb_row, extras
    features/<encoder>/emb.npy         float16 (n, d), row i <-> index.emb_row == i
    features/<encoder>/meta.json       checkpoint id, preprocessing, date, code git sha, ...

Lookups go by sha1, so a file shared by several lists (different paths, same bytes) gets one row.
Extraction jobs write resumable parts first (`PartWriter`) and `finalize` them into this layout.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from flag.config import REPO_ROOT


def feature_root() -> Path:
    return Path(os.environ.get("FLAG_FEATURES", REPO_ROOT / "features"))


def encoder_dir(encoder: str, root: Path | None = None) -> Path:
    return (root or feature_root()) / encoder


def write(
    encoder: str,
    index: pd.DataFrame,
    emb: np.ndarray,
    meta: dict,
    root: Path | None = None,
) -> Path:
    if len(index) != len(emb):
        raise ValueError(f"{encoder}: {len(index)} index rows vs {len(emb)} embeddings")
    if index.sha1.duplicated().any():
        raise ValueError(f"{encoder}: duplicate sha1 in index")
    if not np.isfinite(emb).all():
        raise ValueError(f"{encoder}: non-finite embeddings")
    d = encoder_dir(encoder, root)
    d.mkdir(parents=True, exist_ok=True)
    index = index.reset_index(drop=True).assign(emb_row=np.arange(len(index)))
    index.to_parquet(d / "index.parquet", index=False)
    np.save(d / "emb.npy", emb.astype(np.float16))
    meta = {
        **meta,
        "encoder": encoder,
        "dim": int(emb.shape[1]),
        "rows": int(len(emb)),
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return d


def read(encoder: str, root: Path | None = None) -> tuple[pd.DataFrame, np.ndarray, dict]:
    d = encoder_dir(encoder, root)
    index = pd.read_parquet(d / "index.parquet")
    emb = np.load(d / "emb.npy").astype(np.float32)
    meta = json.loads((d / "meta.json").read_text())
    return index, emb, meta


def lookup(encoder: str, sha1s, root: Path | None = None) -> np.ndarray:
    """Embeddings in the order of `sha1s`; raises if any is missing."""
    index, emb, _ = read(encoder, root)
    pos = pd.Series(index.emb_row.to_numpy(), index=index.sha1)
    sha1s = pd.Index(sha1s)
    missing = sha1s[~sha1s.isin(pos.index)]
    if len(missing):
        raise KeyError(f"{encoder}: {len(missing)} files not in cache, e.g. {list(missing[:3])}")
    return emb[pos.loc[sha1s].to_numpy()]


class PartWriter:
    """Resumable chunked output: parts/<k>.npz with sha1s, embeddings and optional extras."""

    def __init__(self, encoder: str, root: Path):
        self.dir = encoder_dir(encoder, root) / "parts"
        self.dir.mkdir(parents=True, exist_ok=True)

    def done(self) -> set[str]:
        out: set[str] = set()
        for p in sorted(self.dir.glob("*.npz")):
            out.update(np.load(p, allow_pickle=False)["sha1"].tolist())
        return out

    def add(self, sha1s: list[str], emb: np.ndarray, extras: pd.DataFrame | None = None) -> None:
        k = len(list(self.dir.glob("*.npz")))
        np.savez(self.dir / f"{k:05d}.npz", sha1=np.array(sha1s), emb=emb.astype(np.float32))
        if extras is not None:
            extras.assign(sha1=sha1s).to_parquet(self.dir / f"{k:05d}.parquet", index=False)

    def collect(self) -> tuple[pd.DataFrame, np.ndarray]:
        sha, emb, extras = [], [], []
        for p in sorted(self.dir.glob("*.npz")):
            z = np.load(p, allow_pickle=False)
            sha.extend(z["sha1"].tolist())
            emb.append(z["emb"])
            q = p.with_suffix(".parquet")
            if q.exists():
                extras.append(pd.read_parquet(q))
        index = pd.DataFrame({"sha1": sha})
        if extras:
            index = index.merge(pd.concat(extras, ignore_index=True), on="sha1", how="left")
        index = index.drop_duplicates("sha1")
        return index, np.concatenate(emb)[index.index.to_numpy()]


def finalize(encoder: str, root: Path, paths: dict[str, str], meta: dict) -> Path:
    """Parts -> index.parquet/emb.npy/meta.json; `paths` maps sha1 -> a representative path."""
    pw = PartWriter(encoder, root)
    index, emb = pw.collect()
    index.insert(1, "path", index.sha1.map(paths))
    out = write(encoder, index.reset_index(drop=True), emb, meta, root)
    for p in pw.dir.iterdir():
        p.unlink()
    pw.dir.rmdir()
    return out
