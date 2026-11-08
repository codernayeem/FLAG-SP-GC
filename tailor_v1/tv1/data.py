"""Embedding banks over every tailor_v0 source, keyed by sha1.

A bank is one modality: float16 matrix X (rows, dim) of L2-normalised, concatenated encoder blocks,
plus a row table (source, sha1, identity, english, gender ...). Rows are unique per (source, sha1).
"""

from __future__ import annotations

import hashlib
import os
import shutil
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
# 2026-11-05: bank files (5-12 GB each, one per encoder combination) filled the Windows drive that holds the WSL disk
# (ext4.vhdx on C:) and WSL died mid-sweep. ext4 free space is not the limit (the vhdx only grows); the host drive is.
HOST_DRIVE = Path(os.environ.get("TV_HOST_DRIVE", "/mnt/c"))
MIN_FREE_GB = float(os.environ.get("TV_MIN_FREE_GB", "30"))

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
    miss = np.isnan(rows.astype(float))
    if miss.any():
        # 2026-10-12: an encoder added later can lack a few training rows whose audio changed or failed since the
        # first pass (VoxBlink2 file-name collision, transient errors). Those rows get a zero block in that encoder
        # only; never for challenge (train/dev) rows, and never more than 1 in 10,000.
        if source not in EXTERNAL or miss.sum() > max(1, len(rows) // 10000):
            raise KeyError(f"{source}/{encoder}: {miss.sum()} sha1 missing")
        print(f"WARNING {source}/{encoder}: {miss.sum()} of {len(rows)} sha1 missing, zero block", flush=True)
    rows = np.where(miss, 0, rows).astype(np.int64)
    order = np.argsort(rows)
    x = np.empty((len(rows), cache_emb(source, encoder).shape[1]), np.float32)
    x[order] = cache_emb(source, encoder)[rows[order]]
    x[miss] = 0.0
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    return x


# Attribute caches are not L2-normalised; each column is mapped to about [-1, 1] by fixed constants.
ATTR = {
    "mivolo_v2": [("age", 0), ("p", 1)],
    "insightface_genderage": [("p", 0), ("age", 1)],
    "audeering_age_gender": [("age", 0), ("p", 1), ("p", 2), ("p", 3)],
    "moorlee_gender": [("p", 0)],
    "aud24_age_gender": [("age", 0), ("p", 1), ("p", 2), ("p", 3)],
}
ATTR_WEIGHT = 0.5


def gather_attr(source: str, encoder: str, sha1: np.ndarray) -> np.ndarray:
    rows = cache_index(source, encoder).reindex(sha1).to_numpy().astype(np.int64)
    order = np.argsort(rows)
    raw = np.empty((len(rows), cache_emb(source, encoder).shape[1]), np.float32)
    raw[order] = cache_emb(source, encoder)[rows[order]]
    cols = [(raw[:, j] - 35.0) / 15.0 if kind == "age" else 2.0 * raw[:, j] - 1.0 for kind, j in ATTR[encoder]]
    return np.nan_to_num(np.stack(cols, axis=1)) * ATTR_WEIGHT


def features(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    """Concatenated L2-normalised embedding blocks, each scaled by 1/sqrt(k) so the block part has norm 1,
    then any attribute blocks (see ATTR)."""
    emb = [e for e in encoders if e not in ATTR]
    k = len(emb)
    parts = [gather(source, e, sha1) / np.sqrt(k) for e in emb]
    parts += [gather_attr(source, e, sha1) for e in encoders if e in ATTR]
    return np.concatenate(parts, axis=1)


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


def ensure_room(nbytes: int, what: str) -> None:
    """Refuse a large cache write that would leave less than MIN_FREE_GB on the repo filesystem or on the host drive
    of the WSL disk. Raises before anything is written, so a sweep stops cleanly instead of WSL going down."""
    for p in (REPO, HOST_DRIVE):
        if not p.exists():
            continue
        free = shutil.disk_usage(p).free
        if free - nbytes < MIN_FREE_GB * 1e9:
            raise RuntimeError(
                f"{what}: needs {nbytes / 1e9:.1f} GB but {p} has {free / 1e9:.1f} GB free (floor {MIN_FREE_GB:.0f} GB, "
                f"TV_MIN_FREE_GB). Free space first: `python -m tv1.cachetool list` shows the bank files and which "
                f"current systems use them.")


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
            return Bank(x, rt)
    # rows_table is grouped by source, so each source fills one contiguous slice; written in chunks
    # straight to disk so wide banks (vggface_fc7, 4096-d) never sit in RAM twice
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    dim = features(rt.source.iloc[0], list(encoders), rt.sha1.to_numpy()[:1]).shape[1]
    ensure_room(2 * len(rt) * dim, f"bank {key}")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(rt), dim))
    for source, sub in rt.groupby("source", sort=False):
        idx = sub.index.to_numpy()
        assert (np.diff(idx) == 1).all(), "rows_table must be contiguous per source"
        for a in range(0, len(idx), 50000):
            x[idx[a] : idx[a] + len(idx[a : a + 50000])] = features(source, list(encoders), sub.sha1.to_numpy()[a : a + 50000])
    x.flush()
    del x
    tmp.rename(path)
    return Bank(np.load(path, mmap_mode="r"), rt)


def dev_features(modality: str, encoders: tuple[str, ...], sha1: np.ndarray) -> np.ndarray:
    return features("challenge", list(encoders), sha1).astype(np.float32)


PMALE = {"face": ("mivolo_v2", 1), "voice": ("audeering_age_gender", 2)}


def p_male(modality: str, sources: np.ndarray, sha1: np.ndarray) -> np.ndarray:
    """Predicted P(male) per row from the attribute caches (MiVOLO for faces, audeering for voices)."""
    enc, col = PMALE[modality]
    out = np.full(len(sha1), 0.5, np.float32)
    for src in np.unique(sources):
        m = sources == src
        rows = cache_index(src, enc).reindex(sha1[m]).to_numpy().astype(np.int64)
        order = np.argsort(rows)
        v = np.empty(len(rows), np.float32)
        v[order] = np.asarray(cache_emb(src, enc)[rows[order]][:, col], np.float32)
        out[m] = v
    return out


def voice_windows(encoders: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-window embeddings aligned to rows_table("voice"): (W float16 (n_win, dim), start, count).
    Each block L2-normalised and scaled 1/sqrt(k), like `features`. All encoders must have windows."""
    rt = rows_table("voice")
    key = f"voicewin__{'+'.join(encoders)}"
    pw, ps = CACHE / f"{key}.npy", CACHE / f"{key}_start_count.npy"
    if pw.exists() and ps.exists():
        sc = np.load(ps)
        if len(sc) == len(rt):
            return np.load(pw, mmap_mode="r"), sc[:, 0], sc[:, 1]
    k = len(encoders)
    parts, starts, counts, off = [], np.zeros(len(rt), np.int64), np.zeros(len(rt), np.int64), 0
    for source, sub in rt.groupby("source", sort=False):
        wmap = pd.read_parquet(FEAT / source / encoders[0] / "windows.parquet")
        first = wmap.drop_duplicates("sha1").reset_index().set_index("sha1")["index"]
        cnt = wmap.groupby("sha1", sort=False).size()
        st, ct = first.reindex(sub.sha1).to_numpy(), cnt.reindex(sub.sha1).to_numpy()
        if np.isnan(st.astype(float)).any():
            raise KeyError(f"{source}: clips without windows")
        sel = np.concatenate([np.arange(a, a + c) for a, c in zip(st, ct)])
        blocks = []
        for e in encoders:
            w = np.load(FEAT / source / e / "windows.npy", mmap_mode="r")
            if len(w) != len(wmap):
                raise ValueError(f"{source}/{e}: window count differs from {encoders[0]}")
            x = np.asarray(w[sel], np.float32)
            blocks.append(x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8) / np.sqrt(k))
        parts.append(np.concatenate(blocks, axis=1).astype(np.float16))
        idx = sub.index.to_numpy()
        starts[idx] = off + np.concatenate([[0], np.cumsum(ct)[:-1]])
        counts[idx] = ct
        off += len(sel)
    W = np.concatenate(parts)
    np.save(pw, W)
    np.save(ps, np.stack([starts, counts], 1))
    return W, starts, counts
