"""Pair scoring in the shared space. All scores are SIMILARITY (higher = same).

Options (cfg["score"]):
  asnorm: {k: 200}    adaptive S-norm against the training identity prototypes (classifier weights).
                      Uses no dev/eval inputs, so it is NOT Tier A.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


class Scorer:
    def __init__(self, cfg: dict, model, fbank, vbank, id_index, held):
        self.cfg = cfg or {}
        self.cohort = None
        if "asnorm" in self.cfg:
            with torch.no_grad():
                self.cohort = F.normalize(model.cls.w, dim=-1).cpu().numpy()

    def _stats(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.cfg["asnorm"].get("k", 200)
        s = z @ self.cohort.T
        top = -np.sort(-s, axis=1)[:, :k]
        return top.mean(1), top.std(1) + 1e-6

    def pairs(self, f: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = (f * v).sum(1)
        if self.cohort is not None:
            mf, sf = self._stats(f)
            mv, sv = self._stats(v)
            s = 0.5 * ((s - mf) / sf + (s - mv) / sv)
        return s

    def cv(self, f: np.ndarray, v: np.ndarray, trials) -> np.ndarray:
        return self.pairs(f, v)

    def dev(self, pairs: pd.DataFrame, fidx: pd.Index, fz: np.ndarray, vidx: pd.Index, vz: np.ndarray) -> pd.Series:
        f = fz[fidx.get_indexer(pairs.face_sha1)]
        v = vz[vidx.get_indexer(pairs.voice_sha1)]
        return pd.Series(self.pairs(f, v), index=pairs.index)
