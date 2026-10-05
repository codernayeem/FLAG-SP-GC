"""Embedding banks over every tailor_v0 source, keyed by sha1.

A bank is one modality: float16 matrix X (rows, dim) of L2-normalised, concatenated encoder blocks,
plus a row table (source, sha1, identity, english, gender ...). Rows are unique per (source, sha1).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "tailor_data" / "features"
RAW_CHALLENGE = REPO / "tailor_data" / "raw" / "challenge" / "data"
CACHE = REPO / "tailor_v1" / "cache"
GENDER_CSV = REPO / "dataset" / "meta_file_train_set.csv"

VOX2DEV = [f"vox2dev_{k}" for k in range(1, 7)]
EXTERNAL = ["mavv1", "mavv2", "mavv3", "vox1test", "vox2test", *VOX2DEV, "voxblink2"]
FLAG_TRAIN = {"face": ["challenge", "nym_aug_faces"], "voice": ["challenge", "train_shift", "nym_aug_voices"]}
ENGLISH_LID = ("en", "cy")  # VoxLingua labels much accented English as Welsh (same rule as extraction)
TRACKS = ("no_gender", "gender")
LANGS = ("English", "Bangla")


@lru_cache(maxsize=None)
def cache_index(source: str, encoder: str) -> pd.Series:
    """sha1 -> emb_row for one cache."""
    idx = pd.read_parquet(FEAT / source / encoder / "index.parquet", columns=["sha1", "emb_row"])
    return pd.Series(idx.emb_row.to_numpy(), index=idx.sha1.to_numpy())


def cache_emb(source: str, encoder: str) -> np.ndarray:
    return np.load(FEAT / source / encoder / "emb.npy", mmap_mode="r")


def gather(source: str, encoder: str, sha1: np.ndarray) -> np.ndarray:
    """float32 L2-normalised rows of one encoder for the given sha1s."""
    rows = cache_index(source, encoder).reindex(sha1).to_numpy()
    if np.isnan(rows.astype(float)).any():
        raise KeyError(f"{source}/{encoder}: {np.isnan(rows.astype(float)).sum()} sha1 missing")
    rows = rows.astype(np.int64)
    order = np.argsort(rows)
    x = np.empty((len(rows), cache_emb(source, encoder).shape[1]), np.float32)
    x[order] = cache_emb(source, encoder)[rows[order]]
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    return x


def features(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    """Concatenated L2-normalised blocks, each scaled by 1/sqrt(k) so the row norm is 1."""
    k = len(encoders)
    return np.concatenate([gather(source, e, sha1) for e in encoders], axis=1) / np.sqrt(k)


# ---------------------------------------------------------------- identity / row tables


def _flag_gender() -> dict[str, str]:
    g = pd.read_csv(GENDER_CSV, header=None, names=["identity", "gender"])
    return dict(zip(g.identity, g.gender))


def _items(source: str, modality: str) -> pd.DataFrame:
    return pd.read_parquet(FEAT / source / f"items_{modality}.parquet")


def _english(df: pd.DataFrame, source: str) -> np.ndarray:
    if source in ("challenge", "train_shift", "nym_aug_voices", "nym_aug_faces"):
        return np.ones(len(df), bool)
    if "lang_folder" in df and source.startswith("mav"):
        return (df.lang_folder == "English").to_numpy()
    if source == "voxblink2":
        return np.zeros(len(df), bool)
    if "lid" in df:
        return df.lid.fillna("").str[:2].isin(ENGLISH_LID).to_numpy()
    return np.ones(len(df), bool)


@lru_cache(maxsize=None)
def rows_table(modality: str) -> pd.DataFrame:
    """Unique (source, sha1) rows of every TRAINABLE item: FLAG train (+aug/shift) and all externals."""
    out = []
    for source in FLAG_TRAIN[modality] + EXTERNAL:
        df = _items(source, modality)
        if "split" in df:
            df = df[df.split.fillna("train") == "train"]
        df = df.drop_duplicates("sha1")
        ident = df.identity.astype(str)
        if source in FLAG_TRAIN[modality]:
            ident = "flag_" + ident
        t = pd.DataFrame(
            {
                "source": source,
                "sha1": df.sha1.to_numpy(),
                "identity": ident.to_numpy(),
                "english": _english(df, source) if modality == "voice" else True,
                "video": df["video"].astype(str).to_numpy() if "video" in df else "",
                "aug": (source in ("nym_aug_faces", "nym_aug_voices", "train_shift")),
            }
        )
        out.append(t)
    return pd.concat(out, ignore_index=True)


@lru_cache(maxsize=None)
def identity_gender() -> pd.Series:
    """identity -> 'm'/'f'. FLAG from the organiser CSV; externals from the mean predicted p_male
    (MiVOLO on faces, audeering on voices), computed automatically per identity."""
    g = {f"flag_{k}": v for k, v in _flag_gender().items()}
    acc = []
    for modality, enc, col in (("face", "mivolo_v2", 1), ("voice", "audeering_age_gender", 2)):
        rt = rows_table(modality)
        for source in EXTERNAL:
            sub = rt[rt.source == source]
            rows = cache_index(source, enc).reindex(sub.sha1).to_numpy().astype(np.int64)
            p = np.asarray(cache_emb(source, enc)[np.sort(rows)][:, col], np.float32)
            p_sorted = np.empty_like(p)
            p_sorted[np.argsort(rows)] = p
            acc.append(pd.DataFrame({"identity": sub.identity.to_numpy(), "p": p_sorted}))
    pm = pd.concat(acc).groupby("identity").p.mean()
    for ident, p in pm.items():
        g.setdefault(ident, "m" if p >= 0.5 else "f")
    return pd.Series(g)


# ---------------------------------------------------------------- dev lists


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def dev_pairs() -> pd.DataFrame:
    """pair_id, track, lang, row_in_list, face_sha1, voice_sha1 for the 4 dev lists (cached)."""
    out = CACHE / "dev_pairs.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rows = []
    for track in TRACKS:
        for lang in LANGS:
            base = RAW_CHALLENGE / "dev_set" / track
            lines = (base / f"{lang}_test.txt").read_text().split("\n")
            for i, line in enumerate(x for x in lines if x.strip()):
                pid, voice, face = line.split()
                rows.append((pid, track, lang, i, _sha1(base / face), _sha1(base / voice)))
    df = pd.DataFrame(rows, columns=["pair_id", "track", "lang", "row_in_list", "face_sha1", "voice_sha1"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


@dataclass
class Bank:
    x: np.ndarray  # float16 (rows, dim)
    rows: pd.DataFrame


def bank(modality: str, encoders: tuple[str, ...]) -> Bank:
    """Trainable rows of one modality with concatenated features (cached on disk as .npy)."""
    rt = rows_table(modality)
    key = f"{modality}__{'+'.join(encoders)}"
    path = CACHE / f"{key}.npy"
    if path.exists():
        x = np.load(path, mmap_mode="r")
        if len(x) == len(rt):
            return Bank(np.asarray(x), rt)
    parts = []
    for source, sub in rt.groupby("source", sort=False):
        parts.append(features(source, list(encoders), sub.sha1.to_numpy()).astype(np.float16))
    x = np.concatenate(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return Bank(x, rt)


def dev_features(modality: str, encoders: tuple[str, ...], sha1: np.ndarray) -> np.ndarray:
    return features("challenge", list(encoders), sha1).astype(np.float32)
