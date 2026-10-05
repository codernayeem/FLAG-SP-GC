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


SHIFT_SUFFIX = "@shift"  # validation protocol v2: degraded-audio copy of a voice file


def _lookup(encoder: str, sha1s: pd.Index) -> np.ndarray:
    try:
        pos, emb = _load(encoder)
    except FileNotFoundError as e:
        raise KeyError(f"{encoder}: no feature cache") from e
    missing = ~sha1s.isin(pos.index)
    if missing.any():
        raise KeyError(
            f"{encoder}: {int(missing.sum())} files missing, e.g. {list(sha1s[missing][:2])}"
        )
    return emb[pos.loc[sha1s].to_numpy()]


def block(encoder: str, sha1s) -> np.ndarray:
    """Rows for `sha1s`; keys ending in '@shift' come from the '<encoder>__shift' cache."""
    sha1s = pd.Index(np.asarray(sha1s, dtype=object))
    is_shift = sha1s.str.endswith(SHIFT_SUFFIX)
    if not is_shift.any():
        return _lookup(encoder, sha1s)
    out = None
    for mask, enc, keys in (
        (~is_shift, encoder, sha1s[~is_shift]),
        (is_shift, f"{encoder}__shift", sha1s[is_shift].str.removesuffix(SHIFT_SUFFIX)),
    ):
        if not mask.any():
            continue
        rows = _lookup(enc, pd.Index(keys))
        if out is None:
            out = np.empty((len(sha1s), rows.shape[1]), dtype=rows.dtype)
        out[np.asarray(mask)] = rows
    return out


class Standardiser:
    """Per-block z-scoring with statistics from training files only; blocks concatenated."""

    def __init__(self, encoders: list[str], l2_first: bool = True, passthrough: bool = False):
        self.encoders = list(encoders)
        self.l2_first = l2_first
        self.raw = (
            passthrough  # pass-through (e.g. VGG-Face pool5 for fine-tuning): no L2, no z-scoring
        )
        self.stats: list[tuple[np.ndarray, np.ndarray]] = []
        self.dims: list[int] = []

    def _raw(self, enc: str, sha1s) -> np.ndarray:
        x = block(enc, sha1s).astype(np.float32)
        if self.raw:
            return x
        if self.l2_first and not enc.endswith(("_attr", "_quality")):
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return x

    def fit(self, sha1s) -> Standardiser:
        uniq = pd.unique(np.asarray(sha1s))
        self.stats, self.dims = [], []
        if self.raw:
            self.dims = [self._raw(e, uniq[:1]).shape[1] for e in self.encoders]
            return self
        for enc in self.encoders:
            x = self._raw(enc, uniq)
            self.stats.append((x.mean(0), x.std(0) + 1e-6))
            self.dims.append(x.shape[1])
        return self

    def transform(self, sha1s) -> np.ndarray:
        if self.raw:
            return np.concatenate([self._raw(e, sha1s) for e in self.encoders], axis=1)
        parts = [
            (self._raw(e, sha1s) - m) / s
            for e, (m, s) in zip(self.encoders, self.stats, strict=True)
        ]
        return np.concatenate(parts, axis=1).astype(np.float32)
