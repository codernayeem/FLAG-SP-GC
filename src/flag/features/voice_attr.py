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
    shift_index: pd.DataFrame | None = None  # degraded copies (validation protocol v2)
    shift_p_male: np.ndarray | None = None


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
    fold_of = np.empty(len(train), dtype=int)
    models = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(x_train, y, groups)):
        if len(np.unique(y[tr])) < 2:
            raise ValueError("a CV fold has training voices of only one gender")
        m = _model(C).fit(x_train[tr], y[tr])
        oof[te] = m.predict_proba(x_train[te])[:, 1]
        fold_of[te] = k
        models.append(m)
    acc = float(((oof > 0.5).astype(int) == y).mean())

    # Degraded copies of training voices get the SAME out-of-fold model as their clean file.
    shift_index = shift_p = None
    try:
        s_index, s_emb, _ = cache.read(f"{encoder}__shift", root)
    except FileNotFoundError:
        s_index = None
    if s_index is not None:
        pos = pd.Series(np.arange(len(train)), index=train.voice_sha1.to_numpy())
        keep = s_index.sha1.isin(pos.index).to_numpy()
        s_index = s_index[keep].reset_index(drop=True)
        xs = _l2n(s_emb[keep])
        folds = fold_of[pos.loc[s_index.sha1].to_numpy()]
        shift_p = np.empty(len(s_index))
        for k, m in enumerate(models):
            sel = folds == k
            if sel.any():
                shift_p[sel] = m.predict_proba(xs[sel])[:, 1]
        shift_index = s_index[["sha1", "path"]]

    index, emb, _ = cache.read(encoder, root)
    p = _model(C).fit(x_train, y).predict_proba(_l2n(emb))[:, 1]
    p = pd.Series(p, index=index.sha1.to_numpy())
    p.loc[train.voice_sha1.to_numpy()] = oof
    out_index = index[["sha1", "path"]].reset_index(drop=True)
    return VoiceAttrResult(out_index, p.to_numpy(), acc, len(train), shift_index, shift_p)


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
    if res.shift_index is not None:
        cache.write(
            f"{CACHE_NAME}__shift",
            res.shift_index,
            res.shift_p_male.astype(np.float32)[:, None],
            {
                "columns": ["p_male"],
                "checkpoint": f"same out-of-fold models as voice_attr, on {encoder}__shift",
                "source_encoder": f"{encoder}__shift",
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
