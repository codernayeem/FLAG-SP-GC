"""Score normalisation and weighted fusion of several systems' SIMILARITIES (higher = same).

`S` is an (n_pairs, n_systems) matrix for ONE trial list. Norms:
- "zscore": per-list z-score of each system, then a weighted sum (the default of `fuse`).
- "rank": per-list normalised rank of each system's similarities, then a weighted sum.
- "zscore_fixed": z-score with a per-system mean/std estimated on local-CV lists, applied
  identically to every pair. It does not look at the other pairs of the list, so it is allowed
  while `TRANSDUCTIVE_TIER_A` is False. The two per-list norms are Tier A on official lists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

PER_LIST_NORMS = ("zscore", "rank")
NORMS = (*PER_LIST_NORMS, "zscore_fixed")


@dataclass(frozen=True)
class NormStats:
    mean: np.ndarray  # (n_systems,)
    std: np.ndarray  # (n_systems,), strictly positive


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def rank01(x: np.ndarray) -> np.ndarray:
    """Average ranks of the similarities scaled to [0, 1] (ties share a rank)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full_like(x, 0.5)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def fit_norm_stats(mats: list[np.ndarray]) -> NormStats:
    x = np.vstack([np.asarray(m, dtype=np.float64) for m in mats])
    sd = x.std(axis=0)
    return NormStats(mean=x.mean(axis=0), std=np.where(sd > 0, sd, 1.0))


def _matrix(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    if S.ndim != 2 or not np.isfinite(S).all():
        raise ValueError(f"scores must be a finite (n, k) matrix, got shape {S.shape}")
    return S


def normalise(S: np.ndarray, norm: str = "zscore", stats: NormStats | None = None) -> np.ndarray:
    """Column-wise normalisation of one list's (n, k) similarity matrix."""
    S = _matrix(S)
    if norm == "zscore":
        return np.column_stack([zscore(c) for c in S.T])
    if norm == "rank":
        return np.column_stack([rank01(c) for c in S.T])
    if norm == "zscore_fixed":
        if stats is None or len(stats.mean) != S.shape[1]:
            raise ValueError("zscore_fixed needs NormStats fitted on the same systems")
        return (S - stats.mean) / stats.std
    raise ValueError(f"unknown norm {norm!r}; expected one of {NORMS}")


def fuse(
    S: np.ndarray, weights, norm: str = "zscore", stats: NormStats | None = None
) -> np.ndarray:
    """Fused similarity of one list: normalise each system, then the weighted sum."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    Z = normalise(S, norm, stats)
    if w.shape != (Z.shape[1],):
        raise ValueError(f"{len(w)} weights for {Z.shape[1]} systems")
    return Z @ w
