"""Pair scoring in the shared space. All scores are SIMILARITY (higher = same).

Options (cfg["score"]):
  asnorm: {k: 200}    adaptive S-norm against the training identity prototypes (classifier weights).
                      Uses no dev/eval inputs, so it is NOT Tier A.
  gender_agree: {w: 0.03, tracks: [no_gender]}
                      adds w * P(same gender) from independent face (MiVOLO) and voice (audeering)
                      gender classifiers; per pair, no test statistics.
  age_agree: {w: 0.06, tracks: [no_gender, gender], voice: age}   voice: age (audeering 6-layer) | age24 (24-layer)
                      | ridge (tv1.attrs.fit_voice_age: voice embeddings -> face age, fitted on TRAINING rows)
                      adds w * -|face age - voice age| / 10 (MiVOLO face age, audeering voice age mapped to
                      the face scale by a linear fit on TRAINING identities); per pair, no test statistics.
  degender: [gender]  tracks on which the male-female direction (estimated on TRAINING rows only) is
                      projected out of both embeddings before the cosine. Track is list metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_RIDGE: dict = {}


def _ridge_cached(held: frozenset, n_rows: int, fit):
    """One ridge fit per (training identities, voice rows): every seed and member of a run shares it."""
    key = (held, n_rows)
    if key not in _RIDGE:
        _RIDGE[key] = fit(set(held))
    return _RIDGE[key]


class Scorer:
    def __init__(self, cfg: dict, model, fbank, vbank, id_index, held):
        self.cfg = cfg or {}
        self.fbank, self.vbank = fbank, vbank
        self.cohort = None
        if "asnorm" in self.cfg:
            with torch.no_grad():
                self.cohort = F.normalize(model.cls.w, dim=-1).cpu().numpy()
        self.calib, self.age_model = None, None
        if "age_agree" in self.cfg:
            from tv1.attrs import age_calibration, fit_voice_age

            if self.cfg["age_agree"].get("voice", "age") == "ridge":
                self.calib, self.age_model = (0.0, 1.0), _ridge_cached(frozenset(held), len(vbank.rows), fit_voice_age)
            else:
                self.calib = age_calibration(held, voice_age=self.cfg["age_agree"].get("voice", "age"))
        self.degender = set(self.cfg.get("degender", []))
        if self.degender:
            self.dirs = {m: _gender_dir(m, model, bank, held) for m, bank in (("face", fbank), ("voice", vbank))}

    def _stats(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.cfg["asnorm"].get("k", 200)
        s = z @ self.cohort.T
        top = -np.sort(-s, axis=1)[:, :k]
        return top.mean(1), top.std(1) + 1e-6

    def age(self, s, fsrc, fsha, vsrc, vsha, track) -> np.ndarray:
        aa = self.cfg.get("age_agree")
        if not aa:
            return s
        from tv1.attrs import age_agreement

        m = np.isin(track, aa.get("tracks", ["no_gender", "gender"]))
        agr = age_agreement(fsrc, fsha, vsrc, vsha, self.calib, aa.get("voice", "age"), getattr(self, "age_model", None))
        return s + aa.get("w", 0.06) * agr * m

    def agree(self, s: np.ndarray, pf: np.ndarray, pv: np.ndarray, track: np.ndarray) -> np.ndarray:
        ga = self.cfg.get("gender_agree")
        if not ga:
            return s
        m = np.isin(track, ga.get("tracks", ["no_gender"]))
        same = pf * pv + (1 - pf) * (1 - pv)
        return s + ga.get("w", 0.03) * same * m

    def pairs(self, f: np.ndarray, v: np.ndarray, track: np.ndarray | None = None) -> np.ndarray:
        if self.degender and track is not None:
            m = np.isin(track, list(self.degender))
            f, v = f.copy(), v.copy()
            f[m] = _remove(f[m], self.dirs["face"])
            v[m] = _remove(v[m], self.dirs["voice"])
        s = (f * v).sum(1)
        if self.cohort is not None:
            mf, sf = self._stats(f)
            mv, sv = self._stats(v)
            s = 0.5 * ((s - mf) / sf + (s - mv) / sv)
        return s

    def cv(self, f: np.ndarray, v: np.ndarray, trials) -> np.ndarray:
        from tv1.data import p_male

        track = np.array([c.split("/")[1] for c in trials.cell])
        s = self.pairs(f, v, track)
        if self.cfg.get("gender_agree"):
            fr, vr = self.fbank.rows, self.vbank.rows
            pf = p_male("face", fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face])
            pv = p_male("voice", vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice])
            s = self.agree(s, pf, pv, track)
        fr, vr = self.fbank.rows, self.vbank.rows
        s = self.age(s, fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
                     vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice], track)
        return s

    def dev(self, pairs: pd.DataFrame, fidx: pd.Index, fz: np.ndarray, vidx: pd.Index, vz: np.ndarray,
            source: str = "challenge") -> pd.Series:
        """Score a list (dev, or eval files extracted as feature source `source`); attributes are read from `source`."""
        f = fz[fidx.get_indexer(pairs.face_sha1)]
        v = vz[vidx.get_indexer(pairs.voice_sha1)]
        s = self.pairs(f, v, pairs.track.to_numpy())
        if self.cfg.get("gender_agree"):
            from tv1.data import p_male

            n = len(pairs)
            pf = p_male("face", np.array([source] * n), pairs.face_sha1.to_numpy())
            pv = p_male("voice", np.array([source] * n), pairs.voice_sha1.to_numpy())
            s = self.agree(s, pf, pv, pairs.track.to_numpy())
        ch = np.array([source] * len(pairs))
        s = self.age(s, ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy(), pairs.track.to_numpy())
        return pd.Series(s, index=pairs.index)


def _remove(z: np.ndarray, d: np.ndarray) -> np.ndarray:
    z = z - (z @ d)[:, None] * d[None, :]
    return z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8)


def _gender_dir(modality: str, model, bank, held, n: int = 40000) -> np.ndarray:
    from tv1.data import identity_gender
    from tv1.train import project

    rows = bank.rows
    ok = np.flatnonzero(~rows.identity.isin(held).to_numpy())
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(ok, size=min(n, len(ok)), replace=False))
    sex = identity_gender().reindex(rows.identity.to_numpy()[pick]).to_numpy()
    tower = model.face if modality == "face" else model.voice
    z = project(tower, bank.x[pick])
    d = z[sex == "m"].mean(0) - z[sex == "f"].mean(0)
    return d / np.linalg.norm(d)
