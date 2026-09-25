"""EER exactly as the official scorer computes it, on SIMILARITY scores (higher = same).

Official scorer (challenge/eval_submission.py) with a submitted score s:
    fpr, tpr, _ = roc_curve(gt, -s); eer = brentq(lambda x: 1 - x - interp1d(fpr, tpr)(x), 0, 1)
If the submitted score is a negated similarity (s = -sim), that is roc_curve(gt, sim). `eer` below is
that computation. Which sign CodaBench actually expects is settled by the day-1 check, not here.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from flag.config import LIST_KEYS


def _as_arrays(labels, similarity) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels).astype(int).ravel()
    s = np.asarray(similarity, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"labels {y.shape} and scores {s.shape} differ in length")
    if not np.isfinite(s).all():
        raise ValueError("non-finite scores")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("labels must contain both 0 and 1")
    return y, s


def eer(labels, similarity) -> float:
    """Equal error rate as a fraction (0.25 = 25%), official interpolation."""
    y, s = _as_arrays(labels, similarity)
    fpr, tpr, _ = roc_curve(y, s)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def eer_bruteforce(labels, similarity) -> float:
    """Reference: sweep every threshold, return the midpoint of FAR and FRR where they cross."""
    y, s = _as_arrays(labels, similarity)
    pos, neg = s[y == 1], s[y == 0]
    best = (np.inf, 0.0)
    for t in np.concatenate([np.unique(s), [np.inf]]):
        far = float((neg >= t).mean())
        frr = float((pos < t).mean())
        gap = abs(far - frr)
        if gap < best[0]:
            best = (gap, (far + frr) / 2)
    return best[1]


def overall(eers: Mapping[tuple[str, str], float]) -> float:
    """Mean of the four list EERs; all four must be present."""
    missing = [k for k in LIST_KEYS if k not in eers]
    if missing:
        raise KeyError(f"missing lists for overall score: {missing}")
    return float(np.mean([eers[k] for k in LIST_KEYS]))


def bootstrap_eer_ci(
    labels,
    similarity,
    groups,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """EER with a group-level (e.g. identity-level) bootstrap CI: (eer, low, high).

    Groups are resampled with replacement; all trials of a drawn group are kept, repeated per draw.
    Resamples that end up without both classes are skipped.
    """
    y, s = _as_arrays(labels, similarity)
    g = np.asarray(groups).ravel()
    if g.shape != y.shape:
        raise ValueError("groups must align with labels")
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        if y[idx].min() == y[idx].max():
            continue
        stats.append(eer(y[idx], s[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return eer(y, s), float(lo), float(hi)
