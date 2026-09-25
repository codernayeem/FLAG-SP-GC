"""Pair-list index.

One row per (split, track, lang, pair_id). Paths are stored relative to FLAG_DATA in POSIX form.
Dev lists keep their own copies of shared files, so identity of content is tracked by sha1.

    python -m flag.data.index            # builds data/index.parquet and data/files_*.parquet
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

from flag.config import LIST_KEYS, Paths, get_paths

INDEX_COLUMNS = [
    "split",
    "track",
    "lang",
    "pair_id",
    "row_in_list",
    "voice_path",
    "face_path",
    "identity",
    "class_idx",
    "gender",
    "voice_sha1",
    "face_sha1",
]


def parse_train_line(line: str) -> dict:
    """`<pair_id> <label> <voice> <face> <identity> <class_idx>`."""
    f = line.split()
    if len(f) != 6:
        raise ValueError(f"train line has {len(f)} fields, expected 6: {line!r}")
    pair_id, label, voice, face, identity, class_idx = f
    if label != "1":
        raise ValueError(f"train line with label {label!r}; all train pairs should be positive")
    return {
        "pair_id": pair_id,
        "voice": voice,
        "face": face,
        "identity": identity,
        "class_idx": int(class_idx),
    }


def parse_dev_line(line: str) -> dict:
    """`<pair_id> <voice> <face>`."""
    f = line.split()
    if len(f) != 3:
        raise ValueError(f"dev line has {len(f)} fields, expected 3: {line!r}")
    return {"pair_id": f[0], "voice": f[1], "face": f[2]}


def read_list(path: Path, parser) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [parser(ln) for ln in fh if ln.strip()]


def read_gender_meta(path: Path) -> dict[str, str]:
    meta = pd.read_csv(path, header=None, names=["identity", "gender"], dtype=str)
    meta["gender"] = meta["gender"].str.strip().str.lower()
    bad = set(meta["gender"]) - {"m", "f"}
    if bad:
        raise ValueError(f"unexpected gender codes in {path}: {bad}")
    return dict(zip(meta["identity"].str.strip(), meta["gender"], strict=True))


def sha1_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _rel(p: Path, root: Path) -> str:
    return p.resolve().relative_to(root).as_posix()


def build_index(paths: Paths, with_hashes: bool = True) -> pd.DataFrame:
    root = paths.data_root
    genders = read_gender_meta(paths.gender_meta)
    rows: list[dict] = []

    for i, r in enumerate(read_list(paths.train_list, parse_train_line)):
        rows.append(
            {
                "split": "train",
                "track": "train",
                "lang": "English",
                "pair_id": r["pair_id"],
                "row_in_list": i,
                "voice_path": _rel(paths.train_list_dir / r["voice"], root),
                "face_path": _rel(paths.train_list_dir / r["face"], root),
                "identity": r["identity"],
                "class_idx": r["class_idx"],
                "gender": genders.get(r["identity"]),
            }
        )

    for track, lang in LIST_KEYS:
        list_path = paths.dev_list(track, lang)
        base = list_path.parent
        for i, r in enumerate(read_list(list_path, parse_dev_line)):
            rows.append(
                {
                    "split": "dev",
                    "track": track,
                    "lang": lang,
                    "pair_id": r["pair_id"],
                    "row_in_list": i,
                    "voice_path": _rel(base / r["voice"], root),
                    "face_path": _rel(base / r["face"], root),
                    "identity": None,
                    "class_idx": -1,
                    "gender": None,
                }
            )

    df = pd.DataFrame(rows)
    missing = [
        p for p in pd.concat([df.voice_path, df.face_path]).unique() if not (root / p).exists()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed files missing, e.g. {missing[:3]}")
    if df.duplicated(["split", "track", "lang", "pair_id"]).any():
        raise ValueError("duplicate pair_id within a list")
    if df.loc[df.split == "train", "gender"].isna().any():
        raise ValueError("train identities without gender metadata")

    if with_hashes:
        uniq = pd.concat([df.voice_path, df.face_path]).unique()
        digest = {p: sha1_file(root / p) for p in uniq}
        df["voice_sha1"] = df.voice_path.map(digest)
        df["face_sha1"] = df.face_path.map(digest)
    else:
        df["voice_sha1"] = None
        df["face_sha1"] = None
    return df[INDEX_COLUMNS]


def files_table(index: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Unique files of one modality with the lists they appear in and how often."""
    col, sha = f"{modality}_path", f"{modality}_sha1"
    lists = index.split + "/" + index.track + "/" + index.lang
    tmp = index.assign(list_name=lists)
    return (
        tmp.groupby(col)
        .agg(
            sha1=(sha, "first"),
            n_pairs=("pair_id", "size"),
            lists=("list_name", lambda s: ",".join(sorted(set(s)))),
            identity=("identity", "first"),
        )
        .reset_index()
        .rename(columns={col: "path"})
    )


def load_index(paths: Paths | None = None) -> pd.DataFrame:
    paths = paths or get_paths()
    return pd.read_parquet(paths.work / "index.parquet")


def main() -> int:
    paths = get_paths()
    paths.work.mkdir(parents=True, exist_ok=True)
    index = build_index(paths)
    index.to_parquet(paths.work / "index.parquet", index=False)
    for m in ("face", "voice"):
        files_table(index, m).to_parquet(paths.work / f"files_{m}s.parquet", index=False)
    print(f"index: {len(index)} rows -> {paths.work / 'index.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
