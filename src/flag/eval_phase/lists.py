"""Index a directory of official lists (dev or eval) with the dev parser, and report new files.

A list root holds `{gender,no_gender}/{English,Bangla}_test.txt`; each line is
`<pair_id> <voice> <face>` with paths relative to the list file's folder. Any deviation from that
schema raises `ListSchemaError`: we would rather stop on 11 Nov than score the wrong thing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from flag.config import LIST_KEYS, TRACKS, _find_dir
from flag.data.index import INDEX_COLUMNS, parse_dev_line, sha1_file
from flag.features import cache

MARKER = "no_gender/English_test.txt"
EXPECTED_LISTS = {f"{t}/{lang}_test.txt" for t, lang in LIST_KEYS}


class ListSchemaError(ValueError):
    """The lists do not look like the dev lists (fields, files, ids or list names changed)."""


def list_root(root: str | Path) -> Path:
    """The (possibly nested) folder that holds gender/ and no_gender/."""
    root = Path(root).resolve()
    if not root.exists():
        raise ListSchemaError(f"list root not found: {root}")
    try:
        return _find_dir(root, MARKER)
    except FileNotFoundError as e:
        raise ListSchemaError(f"missing list {MARKER} under {root}") from e


def _check_list_names(base: Path) -> None:
    found = {p.relative_to(base).as_posix() for t in TRACKS for p in (base / t).glob("*_test.txt")}
    missing, extra = EXPECTED_LISTS - found, found - EXPECTED_LISTS
    if missing:
        raise ListSchemaError(f"missing lists: {sorted(missing)}")
    if extra:
        raise ListSchemaError(f"unexpected lists (schema change?): {sorted(extra)}")


def _read_one(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(parse_dev_line(line))
            except ValueError as e:
                raise ListSchemaError(f"{path} line {n}: {e}") from e
    if not rows:
        raise ListSchemaError(f"{path} is empty")
    ids = pd.Series([r["pair_id"] for r in rows])
    if ids.duplicated().any():
        raise ListSchemaError(f"{path}: duplicate pair ids, e.g. {ids[ids.duplicated()].iloc[0]}")
    return rows


def index_lists(
    root: str | Path, split: str = "eval", data_root: str | Path | None = None
) -> pd.DataFrame:
    """Index rows (INDEX_COLUMNS) for the four lists under `root`, with sha1 per file.

    Paths are stored relative to `data_root` (default: the list root), POSIX form, like the dev
    index relative to FLAG_DATA.
    """
    base = list_root(root)
    data_root = Path(data_root).resolve() if data_root else base
    _check_list_names(base)
    rows: list[dict] = []
    for track, lang in LIST_KEYS:
        list_path = base / track / f"{lang}_test.txt"
        folder = list_path.parent
        for i, r in enumerate(_read_one(list_path)):
            voice, face = (folder / r["voice"]).resolve(), (folder / r["face"]).resolve()
            for f in (voice, face):
                if not f.is_file():
                    raise ListSchemaError(f"{list_path}: listed file missing: {f}")
            try:
                vrel = voice.relative_to(data_root).as_posix()
                frel = face.relative_to(data_root).as_posix()
            except ValueError as e:
                raise ListSchemaError(f"{voice} is not under data root {data_root}") from e
            rows.append(
                {
                    "split": split,
                    "track": track,
                    "lang": lang,
                    "pair_id": r["pair_id"],
                    "row_in_list": i,
                    "voice_path": vrel,
                    "face_path": frel,
                    "identity": None,
                    "class_idx": -1,
                    "gender": None,
                }
            )
    df = pd.DataFrame(rows)
    uniq = pd.concat([df.voice_path, df.face_path]).unique()
    digest = {p: sha1_file(data_root / p) for p in uniq}
    df["voice_sha1"] = df.voice_path.map(digest)
    df["face_sha1"] = df.face_path.map(digest)
    return df[INDEX_COLUMNS]


def cached_sha1s(encoder: str, feat_root: Path | None = None) -> set[str]:
    """sha1s present in one encoder's feature cache (empty if the cache does not exist)."""
    if not (cache.encoder_dir(encoder, feat_root) / "index.parquet").exists():
        return set()
    index, _, _ = cache.read(encoder, feat_root)
    return set(index.sha1.astype(str))


def new_files(
    index: pd.DataFrame, modality: str, encoders: list[str], feat_root: Path | None = None
) -> pd.DataFrame:
    """Rows of `index` whose `modality` file is missing from at least one encoder's cache."""
    col = f"{modality}_sha1"
    if not encoders:
        return index.iloc[0:0]
    have = set.intersection(*(cached_sha1s(e, feat_root) for e in encoders))
    return index[~index[col].isin(have)]


def kaggle_commands(
    new: dict[str, pd.DataFrame], encoders: dict[str, list[str]], index_paths: dict[str, Path]
) -> list[str]:
    """The exact push commands for extraction jobs covering only new files."""
    cmds = []
    for modality, module in (
        ("face", "flag.jobs.extract_faces"),
        ("voice", "flag.jobs.extract_voices"),
    ):
        if new[modality].empty or not encoders.get(modality):
            continue
        cmds.append(
            f"python -m flag.kaggle.push eval-{modality}s --module {module} --gpu t4 -- "
            f"--index {index_paths[modality].as_posix()} --encoders {','.join(encoders[modality])}"
        )
    return cmds
