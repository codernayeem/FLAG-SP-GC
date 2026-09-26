"""Load and align per-system out-of-fold (local CV) and dev similarities.

Every system must have been scored on IDENTICAL local-CV lists (same folds, same fold seed): the
pair ids, labels and groups must agree, otherwise fusion weights would be fitted on mismatched
trials. Dev lists carry no labels and are only used to apply fitted weights.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from flag.validation.evaluate import OOF_COLUMNS

DEV_COLUMNS = ["track", "lang", "pair_id", "similarity"]
LIST_KEY = ["fold", "condition"]


@dataclass(frozen=True)
class CVList:
    """One local-CV trial list with every system's similarities as columns of `scores`."""

    fold: int
    condition: str
    pair_id: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    scores: np.ndarray  # (n_pairs, n_systems)

    @property
    def name(self) -> str:
        return f"f{self.fold}/{self.condition}"


def subset(lists: list[CVList], idx: list[int]) -> list[CVList]:
    return [replace(tl, scores=tl.scores[:, idx]) for tl in lists]


def _check_columns(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{what}: missing columns {sorted(missing)}")


def align_oof(frames: dict[str, pd.DataFrame]) -> list[CVList]:
    """Join systems on (fold, condition, pair_id); labels and groups must agree."""
    names = list(frames)
    for n, df in frames.items():
        _check_columns(df, OOF_COLUMNS, n)
        if df.duplicated(["fold", "condition", "pair_id"]).any():
            raise ValueError(f"{n}: duplicated (fold, condition, pair_id)")
    base = frames[names[0]][OOF_COLUMNS].rename(columns={"similarity": names[0]})
    for n in names[1:]:
        other = frames[n][OOF_COLUMNS].rename(
            columns={"similarity": n, "label": "_label", "group": "_group"}
        )
        merged = base.merge(other, on=["fold", "condition", "pair_id"], how="inner")
        same = (
            len(merged) == len(base) == len(other)
            and (merged.label == merged._label).all()
            and (merged.group.astype(str) == merged._group.astype(str)).all()
        )
        if not same:
            raise ValueError(
                f"{n} was not scored on the same local-CV lists as {names[0]} "
                "(use the same folds.json and fold seed)"
            )
        base = merged.drop(columns=["_label", "_group"])
    out = []
    for (fold, cond), g in base.groupby(LIST_KEY, sort=True):
        out.append(
            CVList(
                fold=int(fold),
                condition=str(cond),
                pair_id=g.pair_id.to_numpy(),
                labels=g.label.to_numpy().astype(int),
                groups=g.group.astype(str).to_numpy(),
                scores=g[names].to_numpy(dtype=np.float64),
            )
        )
    return out


def align_dev(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per dev pair (order of the first system), one similarity column per system."""
    names = list(frames)
    key = ["track", "lang", "pair_id"]
    for n, df in frames.items():
        _check_columns(df, DEV_COLUMNS, n)
    base = frames[names[0]][DEV_COLUMNS].rename(columns={"similarity": names[0]})
    for n in names[1:]:
        other = frames[n][DEV_COLUMNS].rename(columns={"similarity": n})
        merged = base.merge(other, on=key, how="inner")
        if not len(merged) == len(base) == len(other):
            raise ValueError(f"{n}: dev pairs differ from {names[0]}")
        base = merged
    return base


def load_run_frame(run_dir: Path, filename: str) -> pd.DataFrame:
    path = Path(run_dir) / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)
