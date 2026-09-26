"""External identities in training and validation (MAV-Celeb v1/v3; user decision 2026-09-26).

- `load_external_rows`: index rows of the external identities, with gender inferred per identity
  from the insightface face_attr cache (majority of P(male) over the identity's faces; external
  datasets ship no gender metadata).
- `split_external`: 20% of external identities (only those with non-English speech) are held out
  as the REAL unheard validation (their Urdu/German trials fill Std-Un / Gen-Un); the rest are
  extra training identities in every fold.
- `merge_external_features`: append the external job's feature caches to the main caches.

The external index lives at <features>/_external/index_external.parquet so it travels with the
feature datasets to Kaggle.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from flag.data.external import proxy_holdout
from flag.features import cache

EXT_DIR = "_external"
PROXY_FRACTION = 0.2
# the external job's torch VGG-Face fc7 joins the provided fc7 cache once parity is verified
RENAME = {"vggface_fc7t": "vggface_fc7"}


def ext_index_path(root: Path | None = None) -> Path:
    return (root or cache.feature_root()) / EXT_DIR / "index_external.parquet"


def infer_gender(rows: pd.DataFrame) -> pd.Series:
    """identity -> 'm'/'f' by the mean insightface P(male) of the identity's faces."""
    p = cache.lookup("face_attr", rows.face_sha1)[:, 0]
    mean = pd.Series(p, index=rows.index).groupby(rows.identity).mean()
    return mean.map(lambda x: "m" if x > 0.5 else "f")


def load_external_rows(root: Path | None = None) -> pd.DataFrame:
    path = ext_index_path(root)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the external pipeline and merge it first")
    ext = pd.read_parquet(path)
    ext["gender"] = ext.identity.map(infer_gender(ext))
    return ext


def split_external(rows: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(extra training rows, unheard validation rows) from the external rows of `rows`."""
    ext = rows[rows.split.str.startswith("ext_")]
    multilingual = ext.groupby("identity").lang.apply(lambda s: (s != "English").any())
    candidates = ext[ext.identity.isin(multilingual[multilingual].index)]
    held = set(proxy_holdout(candidates, PROXY_FRACTION, seed)) if len(candidates) else set()
    unheard = ext[ext.identity.isin(held) & (ext.lang != "English")]
    extra = ext[~ext.identity.isin(held)]
    return extra, unheard


def merge_external_features(ext_out: Path, root: Path | None = None) -> dict:
    """Append the external job's caches (ext_out/features/<enc>) to the main caches."""
    root = root or cache.feature_root()
    report = {}
    for d in sorted((ext_out / "features").iterdir()):
        if not (d / "meta.json").exists():
            continue
        target = RENAME.get(d.name, d.name)
        e_idx, e_emb, e_meta = cache.read(d.name, ext_out / "features")
        try:
            m_idx, m_emb, m_meta = cache.read(target, root)
        except FileNotFoundError:
            m_idx, m_emb, m_meta = e_idx.iloc[:0], e_emb[:0], e_meta
        if m_emb.shape[1:] != e_emb.shape[1:]:
            raise ValueError(f"{d.name} -> {target}: dim {e_emb.shape[1:]} vs {m_emb.shape[1:]}")
        new = ~e_idx.sha1.isin(m_idx.sha1)
        idx = pd.concat([m_idx.drop(columns="emb_row"), e_idx[new].drop(columns="emb_row")])
        emb = np.concatenate([m_emb, e_emb[new.to_numpy()]])
        meta = {**m_meta, "external_merged": {"source": str(ext_out), "rows": int(new.sum())}}
        cache.write(target, idx.reset_index(drop=True), emb, meta, root)
        report[target] = int(new.sum())
    src = ext_out / "data" / "index_external.parquet"
    dst = ext_index_path(root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    (dst.parent / "meta.json").write_text(
        json.dumps({"encoder": EXT_DIR, "rows": len(pd.read_parquet(dst))})
    )
    return report
