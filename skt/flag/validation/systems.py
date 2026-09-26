"""Systems evaluated by local CV. Each worker loads the cached features itself."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from flag.baseline_fop import FopConfig, embed, train_fop
from flag.data.provided import load_all


@lru_cache(maxsize=1)
def provided_features() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    return load_all()


@dataclass(frozen=True)
class FopSystem:
    """Organiser FOP, fixed number of epochs (selected once in P00), L2 distance as the score."""

    epochs: int = 82
    threads: int = 2

    def fit(self, train: pd.DataFrame):
        torch.set_num_threads(self.threads)
        _, emb = provided_features()
        idx = train.row_id.to_numpy()
        labels = pd.factorize(train.identity, sort=True)[0].astype(np.int64)
        model, _, _ = train_fop(
            emb["face"][idx], emb["voice"][idx], labels, FopConfig(), self.epochs
        )

        def score(pairs: pd.DataFrame) -> np.ndarray:
            # In eval mode the face and voice branches are independent, so mixed rows are fine.
            f, v = embed(
                model,
                emb["face"][pairs.face_row.to_numpy()],
                emb["voice"][pairs.voice_row.to_numpy()],
            )
            dist = np.linalg.norm(f - v, axis=1)
            return np.negative(dist)  # distance -> similarity

        return score
