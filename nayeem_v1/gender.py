"""Per-file gender probabilities from classifiers trained on labelled training identities.

Face: logistic regression on concatenated face embeddings; voice: same on voice embeddings.
Returns P(female) for each dev list row. Used as a fixed-weight additive term in fusion.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

import lib

FACE = ("fnet", "vgg", "age768")
VOICE = ("wes", "ecapa", "wavlm")


def _x(encs, split, mus):
    return np.concatenate([lib.l2n(lib.l2n(lib.load(e, split)) - mus[e]) for e in encs], 1)


def gender_probs(face=FACE, voice=VOICE, C=0.5):
    m = lib.train_meta()
    y = (m.gender.values == "f").astype(int)
    mus = {e: lib.l2n(lib.load(e, "train_real")).mean(0, keepdims=True) for e in face + voice}
    cf = LogisticRegression(C=C, max_iter=3000).fit(_x(face, "train_real", mus), y)
    cv = LogisticRegression(C=C, max_iter=3000).fit(_x(voice, "train_real", mus), y)
    out = {}
    for name, stem, _ in lib.LISTS:
        out[name] = (cf.predict_proba(_x(face, stem, mus))[:, 1], cv.predict_proba(_x(voice, stem, mus))[:, 1])
    return out


def agree_logit(pf, pv, eps=1e-3):
    p = pf * pv + (1 - pf) * (1 - pv)
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
