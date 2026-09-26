"""Folds over training identities and trial lists that mimic the official dev lists.

List schema (shared by synthetic and official lists, see flag.validation.lists):
    pair_id, voice_row, face_row, voice_sha1, face_sha1, voice_path, face_path
`*_row` index the global feature matrices returned by flag.data.provided.load_all.
Labels and identities are kept in a separate frame and never reach a scorer.

Structure targets were measured on the four dev lists (structure only):
unique voices / pairs 0.805 to 0.831, unique faces / pairs 0.955 to 0.975, ~30 identities per list.
The true positive rate of the dev lists is unknown; 0.5 is our default.
Video ids are not recoverable from file names (train files are numbered per identity only), so
positives are the original same-segment (face, voice) rows, as in the official lists.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

UNIQUE_VOICE_RATIO = 0.82
POSITIVE_RATE = 0.5
MAX_PAIRS = 1000
LIST_COLUMNS = [
    "pair_id",
    "voice_row",
    "face_row",
    "voice_sha1",
    "face_sha1",
    "voice_path",
    "face_path",
]


def make_folds(train: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[list[str]]:
    """Held-out identity sets per fold: identity-grouped, stratified by gender."""
    ids = train.drop_duplicates("identity")[["identity", "gender"]].reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [
        sorted(ids.identity.iloc[test].tolist())
        for _, test in skf.split(ids, ids.gender, groups=ids.identity)
    ]


def save_folds(path: Path, train: pd.DataFrame, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    folds = {str(s): make_folds(train, seed=s) for s in seeds}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(folds, indent=1))
    return folds


@dataclass(frozen=True)
class TrialList:
    name: str  # e.g. "fold0/gender/English"
    pairs: pd.DataFrame  # LIST_COLUMNS, what a scorer sees
    labels: np.ndarray  # 1 = same identity
    groups: np.ndarray  # voice identity, for the identity bootstrap


def build_list(
    held: pd.DataFrame,
    same_gender_negatives: bool,
    seed: int,
    name: str,
    n_pairs: int | None = None,
    positive_rate: float = POSITIVE_RATE,
    unique_voice_ratio: float = UNIQUE_VOICE_RATIO,
) -> TrialList:
    """Trials over held-out rows (global row ids in held.row_id).

    Voices: a pool of distinct voice files sized to the dev unique-voice ratio, the rest reuse it.
    Positive face: a face that was paired with this voice file in the original rows.
    Negative face: a face of another held-out identity (same gender when required), drawn
    without replacement while possible so faces stay mostly unique.
    """
    rng = np.random.default_rng(seed)
    by_voice = held.groupby("voice_sha1")
    voices = held.drop_duplicates("voice_sha1").reset_index(drop=True)
    if n_pairs is None:
        n_pairs = min(MAX_PAIRS, int(len(voices) / unique_voice_ratio * 0.9))
    n_unique = min(len(voices), round(unique_voice_ratio * n_pairs))
    pool = voices.iloc[rng.choice(len(voices), n_unique, replace=False)].reset_index(drop=True)
    picks = np.concatenate([np.arange(n_unique), rng.integers(0, n_unique, n_pairs - n_unique)])
    rng.shuffle(picks)
    is_pos = rng.random(n_pairs) < positive_rate

    faces = held.drop_duplicates("face_sha1").reset_index(drop=True)
    unused = {g: list(rng.permutation(np.flatnonzero(faces.gender == g))) for g in ("m", "f")}
    unused_any = list(rng.permutation(len(faces)))

    used_faces: set[str] = set()
    rows, labels, groups = [], [], []
    for k, (p, pos) in enumerate(zip(picks, is_pos, strict=True)):
        v = pool.iloc[p]
        if pos:
            cand = by_voice.get_group(v.voice_sha1)
            fresh = cand[~cand.face_sha1.isin(used_faces)]
            cand = fresh if len(fresh) else cand
            f = cand.iloc[rng.integers(len(cand))]
        else:
            queue = unused[v.gender] if same_gender_negatives else unused_any
            f = None
            while queue:
                c = faces.iloc[queue.pop()]
                if c.identity != v.identity and c.face_sha1 not in used_faces:
                    f = c
                    break
            if f is None:  # pool exhausted: fall back to drawing with replacement
                ok = faces[
                    (faces.identity != v.identity)
                    & ((faces.gender == v.gender) | (not same_gender_negatives))
                ]
                if ok.empty:  # e.g. the only identity of its gender in a small list
                    continue
                f = ok.iloc[rng.integers(len(ok))]
        used_faces.add(f.face_sha1)
        rows.append(
            {
                "pair_id": f"{name}#{k:05d}",
                "voice_row": int(v.row_id),
                "face_row": int(f.row_id),
                "voice_sha1": v.voice_sha1,
                "face_sha1": f.face_sha1,
                "voice_path": v.voice_path,
                "face_path": f.face_path,
            }
        )
        labels.append(int(pos))
        groups.append(v.identity)
    return TrialList(
        name, pd.DataFrame(rows, columns=LIST_COLUMNS), np.array(labels), np.array(groups)
    )


def list_structure(pairs: pd.DataFrame) -> dict:
    n = len(pairs)
    return {
        "pairs": n,
        "unique_voice_ratio": pairs.voice_sha1.nunique() / n,
        "unique_face_ratio": pairs.face_sha1.nunique() / n,
        "max_voice_reuse": int(pairs.voice_sha1.value_counts().max()),
    }
