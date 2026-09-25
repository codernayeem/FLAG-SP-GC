"""Voice gender attribute: P(male) from a logistic regression on one voice encoder's embeddings.

Trained on the training voices (gender from the train metadata). Identity-grouped CV gives
out-of-fold probabilities for training files (and the reported accuracy); every other file is
scored by the model fitted on all training voices. Writes cache `voice_attr`, column p_male.

    python -m flag.features.voice_attr --encoder ecapa_provided
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flag.features import cache

CACHE_NAME = "voice_attr"
N_SPLITS = 5


@dataclass(frozen=True)
class VoiceAttrResult:
    index: pd.DataFrame  # sha1, path
    p_male: np.ndarray  # (n,)
    oof_accuracy: float
    n_train: int


def _model(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_voice_gender(
    encoder: str, train_rows: pd.DataFrame, root: Path | None = None, C: float = 1.0
) -> VoiceAttrResult:
    """P(male) for every file in the `encoder` cache; out-of-fold for training voices."""
    train = train_rows.drop_duplicates("voice_sha1")
    train = train[train.gender.isin(["m", "f"])].reset_index(drop=True)
    y = (train.gender == "m").to_numpy().astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("voice_attr needs training voices of both genders")
    x_train = _l2n(cache.lookup(encoder, train.voice_sha1, root))
    groups = train.identity.to_numpy()
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    oof = np.empty(len(train))
    for tr, te in GroupKFold(n_splits=n_splits).split(x_train, y, groups):
        if len(np.unique(y[tr])) < 2:
            raise ValueError("a CV fold has training voices of only one gender")
        oof[te] = _model(C).fit(x_train[tr], y[tr]).predict_proba(x_train[te])[:, 1]
    acc = float(((oof > 0.5).astype(int) == y).mean())

    index, emb, _ = cache.read(encoder, root)
    p = _model(C).fit(x_train, y).predict_proba(_l2n(emb))[:, 1]
    p = pd.Series(p, index=index.sha1.to_numpy())
    p.loc[train.voice_sha1.to_numpy()] = oof
    out_index = index[["sha1", "path"]].reset_index(drop=True)
    return VoiceAttrResult(out_index, p.to_numpy(), acc, len(train))


def build(encoder: str, train_rows: pd.DataFrame, root: Path | None = None) -> VoiceAttrResult:
    from flag.ledger import git_sha

    res = fit_voice_gender(encoder, train_rows, root)
    cache.write(
        CACHE_NAME,
        res.index,
        res.p_male.astype(np.float32)[:, None],
        {
            "columns": ["p_male"],
            "checkpoint": f"logistic regression on {encoder} (L2, standardised), C=1.0",
            "source_encoder": encoder,
            "oof_accuracy": res.oof_accuracy,
            "n_train_voices": res.n_train,
            "note": "train files: identity-grouped out-of-fold; others: model on all train",
            "git_sha": git_sha(),
        },
        root,
    )
    return res


def main(argv: list[str] | None = None) -> int:
    from flag.data.index import load_index

    ap = argparse.ArgumentParser(prog="flag.features.voice_attr")
    ap.add_argument("--encoder", default="ecapa_provided")
    a = ap.parse_args(argv)
    rows = load_index()
    res = build(a.encoder, rows[rows.split == "train"])
    print(
        f"voice_attr from {a.encoder}: {len(res.index)} files, "
        f"out-of-fold gender accuracy {100 * res.oof_accuracy:.2f}% on {res.n_train} voices"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
