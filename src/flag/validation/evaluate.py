"""Local cross-validation that mimics the four official conditions.

A *system* has `fit(train_rows) -> scorer`; a scorer maps one trial list (LIST_COLUMNS, no labels)
to similarities (higher = same). Heard lists come from held-out v4 training identities (English).
Unheard lists need a labelled other-language source (MAV-Celeb v1/v3, P05); until then the
unheard columns are NaN and `overall` is the mean of the heard columns only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from flag.metrics import bootstrap_eer_ci, eer
from flag.validation.pairs import LIST_COLUMNS, TrialList, build_list

Scorer = Callable[[pd.DataFrame], np.ndarray]
CONDITIONS = ["Std-En", "Std-Un", "Gen-En", "Gen-Un"]


class System(Protocol):
    def fit(self, train: pd.DataFrame) -> Scorer: ...


def fold_lists(
    held: pd.DataFrame, fold: int, seed: int, unheard: pd.DataFrame | None = None
) -> dict[str, TrialList]:
    out = {
        "Std-En": build_list(held, False, seed * 100 + fold, f"f{fold}/Std-En"),
        "Gen-En": build_list(held, True, seed * 100 + fold + 50, f"f{fold}/Gen-En"),
    }
    if unheard is not None and len(unheard):
        out["Std-Un"] = build_list(unheard, False, seed * 100 + fold + 7, f"f{fold}/Std-Un")
        out["Gen-Un"] = build_list(unheard, True, seed * 100 + fold + 57, f"f{fold}/Gen-Un")
    return out


def _score_checked(scorer: Scorer, tl: TrialList) -> np.ndarray:
    pairs = tl.pairs[LIST_COLUMNS].copy()  # the scorer sees one list and nothing else
    sims = np.asarray(scorer(pairs), dtype=np.float64).ravel()
    if sims.shape != (len(pairs),) or not np.isfinite(sims).all():
        raise ValueError(f"{tl.name}: scorer returned {sims.shape} / non-finite values")
    return sims


def _run_fold(system, rows, fold, held_ids, seed, unheard_rows):
    train = rows[(rows.split == "train") & ~rows.identity.isin(held_ids)]
    held = rows[(rows.split == "train") & rows.identity.isin(held_ids)]
    if set(train.identity) & set(held_ids):
        raise AssertionError("held-out identity leaked into training rows")
    scorer = system.fit(train.copy())
    lists = fold_lists(held, fold, seed, unheard_rows)
    return {c: (tl, _score_checked(scorer, tl)) for c, tl in lists.items()}


FoldResult = dict[str, tuple[TrialList, np.ndarray]]
OOF_COLUMNS = ["fold", "condition", "pair_id", "label", "group", "similarity"]


def fold_results(
    system: System,
    rows: pd.DataFrame,
    folds: list[list[str]],
    seed: int = 0,
    unheard_rows: pd.DataFrame | None = None,
    n_jobs: int = 1,
) -> list[FoldResult]:
    """Raw out-of-fold results, one {condition: (TrialList, similarities)} per fold.

    Lists depend only on (rows, folds, seed, unheard_rows), so several systems run with the same
    arguments are scored on identical lists; that is what fusion needs.
    """
    return Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(system, rows, i, held, seed, unheard_rows)
        for i, held in enumerate(folds)
    )


def oof_frame(results: list[FoldResult]) -> pd.DataFrame:
    """Long table of out-of-fold similarities with OOF_COLUMNS (labels only for local CV)."""
    parts = [
        pd.DataFrame(
            {
                "fold": i,
                "condition": c,
                "pair_id": tl.pairs.pair_id.to_numpy(),
                "label": tl.labels.astype(int),
                "group": tl.groups.astype(str),
                "similarity": sims,
            }
        )
        for i, res in enumerate(results)
        for c, (tl, sims) in res.items()
    ]
    return pd.concat(parts, ignore_index=True)[OOF_COLUMNS]


def evaluate(
    system: System,
    rows: pd.DataFrame,
    folds: list[list[str]],
    seed: int = 0,
    unheard_rows: pd.DataFrame | None = None,
    n_jobs: int = 1,
    n_boot: int = 500,
) -> pd.DataFrame:
    """Per-fold EERs (percent), then a 'pooled' row with identity-bootstrap 95% CIs."""
    results = fold_results(system, rows, folds, seed, unheard_rows, n_jobs)
    return cv_table(results, seed=seed, n_boot=n_boot)


def cv_table(results: list[FoldResult], seed: int = 0, n_boot: int = 500) -> pd.DataFrame:
    """The table `evaluate` returns, built from `fold_results` output."""
    table = []
    for i, res in enumerate(results):
        rec = {"fold": str(i)}
        for c in CONDITIONS:
            rec[c] = 100 * eer(res[c][0].labels, res[c][1]) if c in res else np.nan
        table.append(rec)
    pooled, lo, hi = {"fold": "pooled"}, {"fold": "ci_low"}, {"fold": "ci_high"}
    for c in CONDITIONS:
        parts = [res[c] for res in results if c in res]
        if not parts:
            pooled[c] = lo[c] = hi[c] = np.nan
            continue
        y = np.concatenate([tl.labels for tl, _ in parts])
        s = np.concatenate([sc for _, sc in parts])
        g = np.concatenate(
            [np.char.add(f"{k}:", tl.groups.astype(str)) for k, (tl, _) in enumerate(parts)]
        )
        e, a, b = bootstrap_eer_ci(y, s, g, n_boot=n_boot, seed=seed)
        pooled[c], lo[c], hi[c] = 100 * e, 100 * a, 100 * b
    df = pd.DataFrame(table + [pooled, lo, hi])
    df["overall"] = df[CONDITIONS].mean(axis=1, skipna=True)
    return df


def summary_line(df: pd.DataFrame) -> str:
    p = df.set_index("fold").loc["pooled"]
    lo = df.set_index("fold").loc["ci_low"]
    hi = df.set_index("fold").loc["ci_high"]
    parts = [f"{c} {p[c]:.2f} [{lo[c]:.1f}, {hi[c]:.1f}]" for c in CONDITIONS if np.isfinite(p[c])]
    return " | ".join(parts) + f" | overall(avail) {p['overall']:.2f}"
