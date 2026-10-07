"""Explicit low-capacity cues trained on labelled training rows: age match, gender agreement."""
import numpy as np
from sklearn.linear_model import Ridge

import gender
import lib

MID = np.array([1, 6, 15, 25, 35, 45, 55, 65, 75.])
VOICE = ("wes", "ecapa", "wavlm")


def _sm(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def face_age(split):
    return _sm(lib.load("age9", split)) @ MID


def age_match(alpha=10.0):
    V = np.concatenate([lib.l2n(lib.load(e, "train_real")) for e in VOICE], 1)
    r = Ridge(alpha=alpha).fit(V, face_age("train_real"))
    out = {}
    for n, s, _ in lib.LISTS:
        va = r.predict(np.concatenate([lib.l2n(lib.load(e, s)) for e in VOICE], 1))
        out[n] = -np.abs(face_age(s) - va) / 10.0
    return out


def gender_agree():
    return {k: gender.agree_logit(*v) for k, v in gender.gender_probs().items()}
