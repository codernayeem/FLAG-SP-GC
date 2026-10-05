"""Fusion weights fitted ONLY on out-of-fold local-CV lists (labels available), never on dev.

Methods:
- "grid": exhaustive search over the simplex (step 0.1) minimising the overall EER.
- "logistic": logistic regression on normalised scores, C chosen by identity-grouped CV; negative
  coefficients are clipped to 0 so no system is ever used with a flipped direction.

Model selection is nested: for each held-out fold, weights are fitted on the other folds' lists and
the fused held-out lists are scored. The method with the lower held-out overall EER wins; its final
weights are then refitted on all folds.
The overall EER of a set of lists is the mean over conditions of the EER of the condition's lists
pooled across folds (percent), as in `flag.validation.evaluate`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold

from flag.fusion.core import NormStats, fit_norm_stats, normalise
from flag.fusion.data import CVList
from flag.metrics import eer

GRID_STEP = 0.1
MAX_GRID_SYSTEMS = 4
LOGISTIC_CS = np.logspace(-3, 2, 6)
METHODS = ("grid", "logistic")


@dataclass(frozen=True)
class Fit:
    weights: np.ndarray
    stats: NormStats | None


def simplex_grid(k: int, step: float = GRID_STEP) -> np.ndarray:
    """All weight vectors with k non-negative entries, multiples of `step`, summing to 1."""
    n = int(round(1.0 / step))
    rows = []
    for bars in combinations(range(n + k - 1), k - 1):  # stars and bars
        edges = (-1, *bars, n + k - 1)
        rows.append([edges[i + 1] - edges[i] - 1 for i in range(k)])
    return np.asarray(rows, dtype=np.float64) / n


def condition_eers(lists: list[CVList], fused: list[np.ndarray]) -> dict[str, float]:
    """Per-condition EER (percent) of fused scores pooled across folds."""
    out = {}
    for cond in sorted({tl.condition for tl in lists}):
        idx = [i for i, tl in enumerate(lists) if tl.condition == cond]
        y = np.concatenate([lists[i].labels for i in idx])
        s = np.concatenate([fused[i] for i in idx])
        out[cond] = 100.0 * eer(y, s)
    return out


def overall_eer(lists: list[CVList], fused: list[np.ndarray]) -> float:
    return float(np.mean(list(condition_eers(lists, fused).values())))


def _normalised(lists: list[CVList], norm: str) -> tuple[list[np.ndarray], NormStats | None]:
    stats = fit_norm_stats([tl.scores for tl in lists]) if norm == "zscore_fixed" else None
    return [normalise(tl.scores, norm, stats) for tl in lists], stats


def _grid_weights(lists: list[CVList], Z: list[np.ndarray], step: float) -> np.ndarray:
    k = Z[0].shape[1]
    if k > MAX_GRID_SYSTEMS:
        raise ValueError(f"grid search is limited to {MAX_GRID_SYSTEMS} systems, got {k}")
    grid = simplex_grid(k, step)
    fused_all = [z @ grid.T for z in Z]  # (n, n_grid) per list
    scores = [overall_eer(lists, [f[:, j] for f in fused_all]) for j in range(len(grid))]
    return grid[int(np.argmin(scores))]  # first minimum in grid order: deterministic


def _logistic_weights(lists: list[CVList], Z: list[np.ndarray], seed: int) -> np.ndarray:
    X = np.vstack(Z)
    y = np.concatenate([tl.labels for tl in lists])
    groups = np.concatenate([tl.groups for tl in lists])
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("logistic fusion needs at least 2 identity groups")
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    clf = LogisticRegressionCV(
        Cs=LOGISTIC_CS, cv=splits, scoring="roc_auc", max_iter=2000, random_state=seed
    )
    with warnings.catch_warnings():  # sklearn 1.8 deprecation notices on LogisticRegressionCV
        warnings.simplefilter("ignore", FutureWarning)
        clf.fit(X, y)
    w = np.clip(clf.coef_.ravel(), 0.0, None)
    if w.sum() <= 0:
        return np.full(len(w), 1.0 / len(w))
    return w / w.sum()


def fit_weights(
    lists: list[CVList],
    method: str,
    norm: str = "zscore",
    step: float = GRID_STEP,
    seed: int = 0,
) -> Fit:
    """Weights (summing to 1) for the systems in `lists[*].scores`, from these lists only."""
    if not lists:
        raise ValueError("no lists to fit on")
    Z, stats = _normalised(lists, norm)
    if Z[0].shape[1] == 1:
        return Fit(np.ones(1), stats)
    if method == "grid":
        return Fit(_grid_weights(lists, Z, step), stats)
    if method == "logistic":
        return Fit(_logistic_weights(lists, Z, seed), stats)
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def apply_fit(tl: CVList, fit: Fit, norm: str) -> np.ndarray:
    return normalise(tl.scores, norm, fit.stats) @ fit.weights


@dataclass(frozen=True)
class NestedResult:
    method: str
    fused: list[np.ndarray]  # held-out fused scores, aligned with the input lists
    fold_weights: dict[int, list[float]]
    conditions: dict[str, float]

    @property
    def overall(self) -> float:
        return float(np.mean(list(self.conditions.values())))


def nested_cv(
    lists: list[CVList],
    method: str,
    norm: str = "zscore",
    step: float = GRID_STEP,
    seed: int = 0,
) -> NestedResult:
    """Fit on k-1 folds' lists, fuse the held-out fold's lists; labels of that fold are unused."""
    folds = sorted({tl.fold for tl in lists})
    if len(folds) < 2:
        raise ValueError("nested fusion CV needs at least 2 folds")
    fused: list[np.ndarray | None] = [None] * len(lists)
    fold_weights = {}
    for f in folds:
        train = [tl for tl in lists if tl.fold != f]
        fit = fit_weights(train, method, norm, step, seed)
        fold_weights[f] = [round(float(w), 4) for w in fit.weights]
        for i, tl in enumerate(lists):
            if tl.fold == f:
                fused[i] = apply_fit(tl, fit, norm)
    return NestedResult(method, fused, fold_weights, condition_eers(lists, fused))
