"""Feature bank: cached encoder blocks looked up by file sha1, standardised with train statistics."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from flag.features import cache


@lru_cache(maxsize=32)
def _load(encoder: str) -> tuple[pd.Series, np.ndarray]:
    index, emb, _ = cache.read(encoder)
    return pd.Series(index.emb_row.to_numpy(), index=index.sha1), emb


def block(encoder: str, sha1s) -> np.ndarray:
    pos, emb = _load(encoder)
    sha1s = pd.Index(sha1s)
    missing = ~sha1s.isin(pos.index)
    if missing.any():
        raise KeyError(
            f"{encoder}: {int(missing.sum())} files missing, e.g. {list(sha1s[missing][:2])}"
        )
    return emb[pos.loc[sha1s].to_numpy()]


class Standardiser:
    """Per-block z-scoring with statistics from training files only; blocks concatenated."""

    def __init__(self, encoders: list[str], l2_first: bool = True):
        self.encoders = list(encoders)
        self.l2_first = l2_first
        self.stats: list[tuple[np.ndarray, np.ndarray]] = []
        self.dims: list[int] = []

    def _raw(self, enc: str, sha1s) -> np.ndarray:
        x = block(enc, sha1s).astype(np.float32)
        if self.l2_first and not enc.endswith(("_attr", "_quality")):
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return x

    def fit(self, sha1s) -> Standardiser:
        uniq = pd.unique(np.asarray(sha1s))
        self.stats, self.dims = [], []
        for enc in self.encoders:
            x = self._raw(enc, uniq)
            self.stats.append((x.mean(0), x.std(0) + 1e-6))
            self.dims.append(x.shape[1])
        return self

    def transform(self, sha1s) -> np.ndarray:
        parts = [
            (self._raw(e, sha1s) - m) / s
            for e, (m, s) in zip(self.encoders, self.stats, strict=True)
        ]
        return np.concatenate(parts, axis=1).astype(np.float32)
