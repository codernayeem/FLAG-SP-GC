"""External identities (P05): MAV-Celeb v1 (English-Urdu), v3 (English-German), VoxCeleb2 test.

Nothing here downloads unless `config.ALLOW_EXTERNAL_DATA` is True (it stays False until the
organisers answer email question 3). Every source used must be listed in docs/declarations.md.

Index schema matches data/index.parquet, with split = "ext_<source>" and identities prefixed by
the source tag so they never collide with v4 ids. Identity is read from the path (idNNNN folder).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from flag import config
from flag.data.index import INDEX_COLUMNS, sha1_file

ID_RE = re.compile(r"(id\d+)")
LANG_RE = re.compile(r"/(English|Urdu|German|Hindi|Bangla)/")


def require_external_allowed() -> None:
    if not config.ALLOW_EXTERNAL_DATA:
        raise PermissionError(
            "ALLOW_EXTERNAL_DATA is False: wait for the organisers' answer (email question 3)"
        )


def parse_split_line(line: str) -> dict | None:
    """Accept any whitespace-separated line holding one .wav and one .jpg path."""
    toks = line.split()
    wav = next((t for t in toks if t.lower().endswith(".wav")), None)
    jpg = next((t for t in toks if t.lower().endswith((".jpg", ".png"))), None)
    if wav is None or jpg is None:
        return None
    m = ID_RE.search(wav) or ID_RE.search(jpg)
    lang = LANG_RE.search("/" + wav)
    return {
        "pair_id": toks[0],
        "voice": wav,
        "face": jpg,
        "identity": m.group(1) if m else None,
        "lang": lang.group(1) if lang else None,
    }


def index_split_files(
    root: Path, source: str, files: list[Path], with_hashes: bool = True
) -> pd.DataFrame:
    """Train-split list files -> index rows. Lines without an identity (test lists) are dropped."""
    rows = []
    for f in files:
        base = f.parent
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines()):
            r = parse_split_line(ln)
            if r is None or r["identity"] is None:
                continue
            vp, fp = base / r["voice"], base / r["face"]
            if not vp.exists():
                vp = root / r["voice"]
                fp = root / r["face"]
            rows.append(
                {
                    "split": f"ext_{source}",
                    "track": "train",
                    "lang": r["lang"] or "unknown",
                    "pair_id": f"{source}:{r['pair_id']}",
                    "row_in_list": i,
                    "voice_path": vp.as_posix(),
                    "face_path": fp.as_posix(),
                    "identity": f"{source}_{r['identity']}",
                    "class_idx": -1,
                    "gender": None,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    exists = df.voice_path.map(lambda p: Path(p).exists()) & df.face_path.map(
        lambda p: Path(p).exists()
    )
    df = df[exists].reset_index(drop=True)
    if with_hashes:
        digest = {p: sha1_file(Path(p)) for p in pd.concat([df.voice_path, df.face_path]).unique()}
        df["voice_sha1"] = df.voice_path.map(digest)
        df["face_sha1"] = df.face_path.map(digest)
    else:
        df["voice_sha1"] = df["face_sha1"] = None
    return df[INDEX_COLUMNS]


def cross_language_positives(
    ext: pd.DataFrame, n_per_identity: int = 20, seed: int = 0
) -> pd.DataFrame:
    """Face from a language-A row with the voice of a language-B row of the same identity."""
    rng = np.random.default_rng(seed)
    out = []
    for ident, g in ext.groupby("identity"):
        langs = g.lang.unique()
        if len(langs) < 2:
            continue
        for _ in range(n_per_identity):
            la, lb = rng.choice(langs, 2, replace=False)
            fa = g[g.lang == la].iloc[rng.integers((g.lang == la).sum())]
            vb = g[g.lang == lb].iloc[rng.integers((g.lang == lb).sum())]
            out.append(
                {
                    "identity": ident,
                    "face_sha1": fa.face_sha1,
                    "voice_sha1": vb.voice_sha1,
                    "face_lang": la,
                    "voice_lang": lb,
                }
            )
    return pd.DataFrame(out)


def proxy_holdout(ext: pd.DataFrame, fraction: float = 0.2, seed: int = 0) -> list[str]:
    """Identities reserved for the P01 unheard proxy; never used for training in validation runs."""
    ids = sorted(ext.identity.unique())
    rng = np.random.default_rng(seed)
    k = max(1, round(fraction * len(ids)))
    return sorted(rng.choice(ids, k, replace=False).tolist())
