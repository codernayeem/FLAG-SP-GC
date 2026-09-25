"""Organiser-provided features (VGGFace fc7 4096-d, ECAPA 192-d), aligned to the index.

Row contract (from the organisers' extractors): CSV row i corresponds to line i of the list.
We verify the counts and that identical files carry identical embeddings.

    python -m flag.data.provided      # caches data/provided/*.npy and prints the checks
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from flag.config import LIST_KEYS, Paths, get_paths
from flag.data.index import load_index

DIMS = {"faces": 4096, "voices": 192}


def _read_csv(path, dim: int, has_label: bool) -> tuple[np.ndarray, np.ndarray | None]:
    arr = pd.read_csv(path, header=None, dtype=np.float64).to_numpy()
    expected = dim + (1 if has_label else 0)
    if arr.shape[1] != expected:
        raise ValueError(f"{path}: {arr.shape[1]} columns, expected {expected}")
    if has_label:
        return arr[:, :dim].astype(np.float32), arr[:, dim].astype(np.int64)
    return arr.astype(np.float32), None


def _cache_path(paths: Paths, key: str):
    return paths.work / "provided" / f"{key}.npy"


def load_list(paths: Paths, split: str, track: str, lang: str, modality: str) -> np.ndarray:
    """Embeddings in list order; cached as .npy after the first CSV read."""
    key = f"{split}_{track}_{lang}_{modality}"
    cache = _cache_path(paths, key)
    if cache.exists():
        return np.load(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if split == "train":
        emb, labels = _read_csv(paths.train_features(modality), DIMS[modality], True)
        np.save(_cache_path(paths, f"{key}_labels"), labels)
    else:
        emb, _ = _read_csv(paths.dev_features(track, lang, modality), DIMS[modality], False)
    np.save(cache, emb)
    return emb


def train_labels(paths: Paths, modality: str) -> np.ndarray:
    load_list(paths, "train", "train", "English", modality)
    return np.load(_cache_path(paths, f"train_train_English_{modality}_labels"))


def load_all(paths: Paths | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Index rows (sorted as in the index file) and matching face/voice matrices."""
    paths = paths or get_paths()
    index = load_index(paths)
    lists = [("train", "train", "English")] + [("dev", t, lang) for t, lang in LIST_KEYS]
    parts, faces, voices = [], [], []
    for split, track, lang in lists:
        g = index[(index.split == split) & (index.track == track) & (index.lang == lang)]
        g = g.sort_values("row_in_list")
        f = load_list(paths, split, track, lang, "faces")
        v = load_list(paths, split, track, lang, "voices")
        if not (len(g) == len(f) == len(v)):
            raise ValueError(
                f"{split}/{track}/{lang}: {len(g)} rows vs {len(f)} faces, {len(v)} voices"
            )
        parts.append(g)
        faces.append(f)
        voices.append(v)
    rows = pd.concat(parts, ignore_index=True)
    rows["row_id"] = np.arange(len(rows))
    return rows, {"face": np.concatenate(faces), "voice": np.concatenate(voices)}


def duplicate_consistency(rows: pd.DataFrame, emb: np.ndarray, sha_col: str) -> pd.DataFrame:
    """For files that appear more than once: max abs difference and min cosine to the first copy."""
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    out = []
    for sha, idx in rows.groupby(sha_col).indices.items():
        if len(idx) < 2:
            continue
        diff = float(np.abs(emb[idx] - emb[idx[0]]).max())
        min_cos = float((unit[idx] @ unit[idx[0]]).min())
        lists = sorted(
            set(rows.split.iloc[idx] + "/" + rows.track.iloc[idx] + "/" + rows.lang.iloc[idx])
        )
        out.append(
            {
                "sha1": sha,
                "n": len(idx),
                "max_abs_diff": diff,
                "min_cos": min_cos,
                "lists": ",".join(lists),
            }
        )
    return pd.DataFrame(out)


# Identical files whose embeddings differ by jitter (cosine >= this) are accepted: the organisers'
# ECAPA extractor batches padded audio, so the same wav can come out slightly different per list.
# Below this, the row contract is suspect and the check fails.
MIN_DUPLICATE_COSINE = 0.99


def main() -> int:
    paths = get_paths()
    rows, emb = load_all(paths)
    status = 0

    lf, lv = train_labels(paths, "faces"), train_labels(paths, "voices")
    tr = rows[rows.split == "train"]
    print(f"train label columns agree: {bool((lf == lv).all())}")
    print(f"train CSV label == list class_idx: {bool((lf == tr.class_idx.to_numpy()).all())}")
    if not ((lf == lv).all() and (lf == tr.class_idx.to_numpy()).all()):
        status = 1

    for m in ("face", "voice"):
        zero = int((np.abs(emb[m]).sum(1) == 0).sum())
        print(
            f"{m}: shape {emb[m].shape}, all-zero rows {zero}, non-finite {int((~np.isfinite(emb[m])).sum())}"
        )
        dup = duplicate_consistency(rows, emb[m], f"{m}_sha1")
        jitter = dup[dup.max_abs_diff > 1e-4]
        broken = dup[dup.min_cos < MIN_DUPLICATE_COSINE]
        print(
            f"{m}: {len(dup)} repeated files, {len(jitter)} with jitter (>1e-4 abs), "
            f"min cosine {dup.min_cos.min():.4f}, {len(broken)} below {MIN_DUPLICATE_COSINE}"
        )
        if len(broken):
            status = 1
            print(broken.sort_values("min_cos").head(8).to_string(index=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
