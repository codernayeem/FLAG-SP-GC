"""Local cross-validation, protocol v2 (unseen identities; heard, shifted and seen conditions).

A *system* has `fit(train_rows) -> scorer`; a scorer maps one trial list (LIST_COLUMNS, no labels)
to similarities (higher = same).

Per fold (identity-disjoint, gender-stratified folds over the 70 training identities):
- UNSEEN + HEARD   Std-En, Gen-En: lists over the held-out identities (clean English audio).
- UNSEEN + SHIFT   Std-Shift, Gen-Shift: the SAME trials with every voice replaced by an acoustically
                   degraded copy (codec, telephone band, noise, reverb; key "<sha1>@shift").
                   This is a proxy for the unheard condition: it tests robustness to a recording
                   shift, not to a language change. NaN when a system has no shifted features.
- UNSEEN + UNHEARD Std-Un, Gen-Un: need labelled non-English speech (external data, future work).
- SEEN + HEARD     Std-Seen: held-out speech segments of TRAINING identities (about 10% of each
                   identity's segments, never trained on). Measures memorisation, not generalisation.
`overall` mirrors the official score: mean of Std-En, Gen-En and, for the unheard half, Std-Un /
Gen-Un when present, else Std-Shift / Gen-Shift when present, else the heard columns only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from flag.metrics import bootstrap_eer_ci, eer
from flag.validation.pairs import LIST_COLUMNS, TrialList, build_list

PROTOCOL = "v2"
Scorer = Callable[[pd.DataFrame], np.ndarray]
CONDITIONS = ["Std-En", "Std-Un", "Gen-En", "Gen-Un"]  # official-like
PROXY_CONDITIONS = ["Std-Shift", "Gen-Shift"]
DIAG_CONDITIONS = ["Std-Seen"]
ALL_CONDITIONS = CONDITIONS + PROXY_CONDITIONS + DIAG_CONDITIONS
SHIFT_SUFFIX = "@shift"
SEEN_FRACTION = 0.10


class System(Protocol):
    def fit(self, train: pd.DataFrame) -> Scorer: ...


def seen_holdout(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """About `fraction` of each identity's speech segments (grouped by voice file), at least one,
    only for identities with >= 3 segments."""
    rng = np.random.default_rng(seed)
    picked = []
    for _, g in train.groupby("identity"):
        voices = g.voice_sha1.unique()
        if len(voices) < 3:
            continue
        k = max(1, round(fraction * len(voices)))
        picked.extend(rng.choice(voices, k, replace=False))
    return train[train.voice_sha1.isin(picked)]


def shifted(tl: TrialList, condition: str) -> TrialList:
    pairs = tl.pairs.copy()
    pairs["voice_sha1"] = pairs.voice_sha1 + SHIFT_SUFFIX
    pairs["pair_id"] = pairs.pair_id.str.replace("-En#", "-Shift#", regex=False)
    return TrialList(tl.name.replace("-En", "-Shift"), pairs, tl.labels, tl.groups)


def fold_lists(
    held: pd.DataFrame,
    fold: int,
    seed: int,
    unheard: pd.DataFrame | None = None,
    seen: pd.DataFrame | None = None,
    shift: bool = True,
) -> dict[str, TrialList]:
    out = {
        "Std-En": build_list(held, False, seed * 100 + fold, f"f{fold}/Std-En"),
        "Gen-En": build_list(held, True, seed * 100 + fold + 50, f"f{fold}/Gen-En"),
    }
    if shift:
        out["Std-Shift"] = shifted(out["Std-En"], "Std-Shift")
        out["Gen-Shift"] = shifted(out["Gen-En"], "Gen-Shift")
    if unheard is not None and len(unheard):
        out["Std-Un"] = build_list(unheard, False, seed * 100 + fold + 7, f"f{fold}/Std-Un")
        out["Gen-Un"] = build_list(unheard, True, seed * 100 + fold + 57, f"f{fold}/Gen-Un")
    if seen is not None and seen.identity.nunique() >= 2:
        out["Std-Seen"] = build_list(seen, False, seed * 100 + fold + 90, f"f{fold}/Std-Seen")
    return out


def _score_checked(scorer: Scorer, tl: TrialList) -> np.ndarray:
    pairs = tl.pairs[LIST_COLUMNS].copy()  # the scorer sees one list and nothing else
    sims = np.asarray(scorer(pairs), dtype=np.float64).ravel()
    if sims.shape != (len(pairs),) or not np.isfinite(sims).all():
        raise ValueError(f"{tl.name}: scorer returned {sims.shape} / non-finite values")
    return sims


def _run_fold(
    system, rows, fold, held_ids, seed, unheard_rows, seen_fraction=SEEN_FRACTION, extra_train=None
):
    train_all = rows[(rows.split == "train") & ~rows.identity.isin(held_ids)]
    held = rows[(rows.split == "train") & rows.identity.isin(held_ids)]
    seen = seen_holdout(train_all, seen_fraction, seed * 1000 + fold) if seen_fraction else None
    train = train_all
    if seen is not None and len(seen):
        # drop every row that shares a voice or face file with the seen hold-out
        overlap = train_all.voice_sha1.isin(seen.voice_sha1) | train_all.face_sha1.isin(
            seen.face_sha1
        )
        train = train_all[~overlap]
    if extra_train is not None and len(extra_train):
        # external identities: always training data, never in the v4 held-out folds
        if unheard_rows is not None and set(extra_train.identity) & set(unheard_rows.identity):
            raise AssertionError("external unheard-validation identity leaked into training rows")
        train = pd.concat([train, extra_train], ignore_index=True)
    if set(train.identity) & set(held_ids):
        raise AssertionError("held-out identity leaked into training rows")
    if seen is not None and (
        set(train.voice_sha1) & set(seen.voice_sha1) or set(train.face_sha1) & set(seen.face_sha1)
    ):
        raise AssertionError("seen hold-out file leaked into training rows")
    scorer = system.fit(train.copy())
    lists = fold_lists(held, fold, seed, unheard_rows, seen)
    out = {}
    for c, tl in lists.items():
        try:
            out[c] = (tl, _score_checked(scorer, tl))
        except KeyError:
            if c not in PROXY_CONDITIONS:  # only shifted features may legitimately be missing
                raise
    return out


FoldResult = dict[str, tuple[TrialList, np.ndarray]]
OOF_COLUMNS = ["fold", "condition", "pair_id", "label", "group", "similarity"]


def fold_results(
    system: System,
    rows: pd.DataFrame,
    folds: list[list[str]],
    seed: int = 0,
    unheard_rows: pd.DataFrame | None = None,
    n_jobs: int = 1,
    seen_fraction: float = SEEN_FRACTION,
    extra_train: pd.DataFrame | None = None,
) -> list[FoldResult]:
    """Raw out-of-fold results, one {condition: (TrialList, similarities)} per fold.

    Lists depend only on (rows, folds, seed, unheard_rows, seen_fraction), so several systems run
    with the same arguments are scored on identical lists; that is what fusion needs.
    """
    return Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(system, rows, i, held, seed, unheard_rows, seen_fraction, extra_train)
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
    seen_fraction: float = SEEN_FRACTION,
) -> pd.DataFrame:
    """Per-fold EERs (percent), then a 'pooled' row with identity-bootstrap 95% CIs."""
    results = fold_results(system, rows, folds, seed, unheard_rows, n_jobs, seen_fraction)
    return cv_table(results, seed=seed, n_boot=n_boot)


def overall_score(row: pd.Series) -> float:
    """Official-like mean: heard pair plus the best available stand-in for the unheard pair."""
    heard = [row.get("Std-En"), row.get("Gen-En")]
    for un in (["Std-Un", "Gen-Un"], ["Std-Shift", "Gen-Shift"]):
        vals = [row.get(c) for c in un]
        if all(v is not None and np.isfinite(v) for v in vals):
            return float(np.nanmean(heard + vals))
    return float(np.nanmean(heard))


def cv_table(results: list[FoldResult], seed: int = 0, n_boot: int = 500) -> pd.DataFrame:
    """The table `evaluate` returns, built from `fold_results` output."""
    table = []
    for i, res in enumerate(results):
        rec = {"fold": str(i)}
        for c in ALL_CONDITIONS:
            rec[c] = 100 * eer(res[c][0].labels, res[c][1]) if c in res else np.nan
        table.append(rec)
    pooled, lo, hi = {"fold": "pooled"}, {"fold": "ci_low"}, {"fold": "ci_high"}
    for c in ALL_CONDITIONS:
        parts = [res[c] for res in results if c in res]
        if not parts:
            pooled[c] = lo[c] = hi[c] = np.nan
            continue
        y = np.concatenate([tl.labels for tl, _ in parts])
        s = np.concatenate([sc for _, sc in parts])
        # resample by speaker: with several fold seeds a speaker is in several folds' lists
        g = np.concatenate([tl.groups.astype(str) for tl, _ in parts])
        e, a, b = bootstrap_eer_ci(y, s, g, n_boot=n_boot, seed=seed)
        pooled[c], lo[c], hi[c] = 100 * e, 100 * a, 100 * b
    df = pd.DataFrame(table + [pooled, lo, hi])
    df["overall"] = df.apply(overall_score, axis=1)
    return df


def summary_line(df: pd.DataFrame) -> str:
    p = df.set_index("fold").loc["pooled"]
    lo = df.set_index("fold").loc["ci_low"]
    hi = df.set_index("fold").loc["ci_high"]
    parts = [
        f"{c} {p[c]:.2f} [{lo[c]:.1f}, {hi[c]:.1f}]" for c in ALL_CONDITIONS if np.isfinite(p[c])
    ]
    return " | ".join(parts) + f" | overall {p['overall']:.2f}"
