"""Pair scoring in the shared space. All scores are SIMILARITY (higher = same).

Options (cfg["score"]):
  asnorm: {k: 200}    adaptive S-norm against the training identity prototypes (classifier weights).
                      Uses no dev/eval inputs, but the FLAG 2027 FAQ (2026-10) forbids cohort normalisation even
                      with training cohorts: raises unless TV_LEGACY_SCORING=1 (old research configs only).
  asnorm: {k: 200, cohort: protos, ids: file}   (tailor_v5) cross-modal cohort: a face is normalised against the
                      VOICE prototypes of training identities (mean tower embedding of up to 8 clips) and a voice
                      against their FACE prototypes; `ids` restricts the cohort to a listed group (e.g. the target
                      region). Training identities only (held-out CV ids excluded): not Tier A. `scale` (fixed
                      constant) brings the z-scores back to the cosine range so the attribute cue weights keep their effect.
  gender_agree: {w: 0.03, tracks: [no_gender]}
                      adds w * P(same gender) from independent face (MiVOLO) and voice (audeering)
                      gender classifiers; per pair, no test statistics.
  age_agree: {w: 0.06, tracks: [no_gender, gender], voice: age}   voice: age (audeering 6-layer) | age24 (24-layer)
                      | ridge (tv1.attrs.fit_voice_age: voice embeddings -> face age, fitted on TRAINING rows)
                      adds w * -|face age - voice age| / 10 (MiVOLO face age, audeering voice age mapped to
                      the face scale by a linear fit on TRAINING identities); per pair, no test statistics.
                      langs: [English] (2026-10-13, p022) applies the cue only on lists of those languages (list
                      metadata, like the track; the cue hurts the Bangla lists); only Scorer.dev knows the list language.
                      FORBIDDEN since 2026-10-25 (USER DECISION, FAQ "test-specific decision rules"): raises unless
                      TV_LEGACY_SCORING=1 (reproducing p022/p023 only).
                      conf: {s0: 8} (tailor_v10 step 5) multiplies the cue by 1 / (1 + (sv / s0)^2), sv = spread (std)
                      of three voice-age estimates on the face-age scale: audeering 6-layer and 24-layer (each mapped
                      by its linear fit on TRAINING identities) and the ridge regressor (fitted on TRAINING rows).
                      Down-weights the cue where the voice-age models disagree; per pair, no test statistics.
                      w may be a per-TRACK dict ({no_gender: 0.06, gender: 0.075}); never per language.
  asnorm guard:       likewise raises unless TV_LEGACY_SCORING=1.
  degender: [gender]  tracks on which the male-female direction (estimated on TRAINING rows only) is
                      projected out of both embeddings before the cosine. Track is list metadata.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_RIDGE: dict = {}
# FLAG 2027 FAQ (2026-10): Z/T/S-norm, AS-norm and other cohort normalisation are forbidden even when the cohort is
# training identities only. USER DECISION 2026-10-25: no score term may switch on the list language either (age_agree.langs,
# used by p022/p023): it reads test-list information. Both only with TV_LEGACY_SCORING=1, to reproduce old systems;
# never for a system that is submitted.
ALLOW_LEGACY_SCORING = os.environ.get("TV_LEGACY_SCORING") == "1"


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
        if "asnorm" in self.cfg and not ALLOW_LEGACY_SCORING:
            raise ValueError("score.asnorm is forbidden: the FLAG 2027 FAQ (2026-10) bans cohort score normalisation "
                             "even with training-only cohorts; TV_LEGACY_SCORING=1 only to re-run old research configs")
        if "asnorm" in self.cfg:
            if self.cfg["asnorm"].get("cohort", "cls") == "protos":
                self.cohort = _protos(model, fbank, vbank, id_index, held, self.cfg["asnorm"].get("ids"))
            else:
                with torch.no_grad():
                    self.cohort = F.normalize(model.cls.w, dim=-1).cpu().numpy()
        self.calib, self.age_model = None, None
        if (self.cfg.get("age_agree") or {}).get("langs") and not ALLOW_LEGACY_SCORING:
            raise ValueError("score.age_agree.langs is forbidden (USER DECISION 2026-10-25): a cue switched by the list "
                             "language uses test-list information; TV_LEGACY_SCORING=1 only to reproduce p022/p023")
        if "age_agree" in self.cfg:
            from tv1.attrs import age_calibration, fit_voice_age

            if self.cfg["age_agree"].get("voice", "age") == "ridge":
                self.calib, self.age_model = (0.0, 1.0), _ridge_cached(frozenset(held), len(vbank.rows), fit_voice_age)
            else:
                self.calib = age_calibration(held, voice_age=self.cfg["age_agree"].get("voice", "age"))
            if self.cfg["age_agree"].get("conf"):
                if self.cfg["age_agree"].get("voice", "age") != "age":
                    raise ValueError("age_agree.conf needs voice: age (the cue's own calibration is the 6-layer map)")
                self.calib24 = age_calibration(held, voice_age="age24")
                self.conf_model = _ridge_cached(frozenset(held), len(vbank.rows), fit_voice_age)
        self.degender = set(self.cfg.get("degender", []))
        if self.degender:
            self.dirs = {m: _gender_dir(m, model, bank, held) for m, bank in (("face", fbank), ("voice", vbank))}

    def _stats(self, z: np.ndarray, modality: str = "face") -> tuple[np.ndarray, np.ndarray]:
        k = self.cfg["asnorm"].get("k", 200)
        c = self.cohort
        if c.ndim == 3:  # (face protos, voice protos): score each side against the OTHER modality's prototypes
            c = c[1] if modality == "face" else c[0]
        s = z @ c.T
        top = -np.sort(-s, axis=1)[:, :k]
        return top.mean(1), top.std(1) + 1e-6

    def age(self, s, fsrc, fsha, vsrc, vsha, track, lang=None) -> np.ndarray:
        aa = self.cfg.get("age_agree")
        if not aa:
            return s
        from tv1.attrs import age_agreement

        m = np.isin(track, aa.get("tracks", ["no_gender", "gender"]))
        if lang is not None and aa.get("langs"):
            m &= np.isin(lang, aa["langs"])
        agr = age_agreement(fsrc, fsha, vsrc, vsha, self.calib, aa.get("voice", "age"), getattr(self, "age_model", None))
        if aa.get("conf"):
            from tv1.attrs import age_confidence

            agr = agr * age_confidence(vsrc, vsha, self.calib, self.calib24, self.conf_model, aa["conf"]["s0"])
        w = aa.get("w", 0.06)
        if isinstance(w, dict):  # per-track weight (track = list metadata, allowed); a language key is refused
            if set(w) - {"no_gender", "gender"}:
                raise ValueError(f"age_agree.w keys must be tracks, got {sorted(w)}")
            w = np.array([w.get(t, 0.0) for t in track], np.float64)
        return s + w * agr * m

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
            mf, sf = self._stats(f, "face")
            mv, sv = self._stats(v, "voice")
            s = 0.5 * ((s - mf) / sf + (s - mv) / sv) * self.cfg["asnorm"].get("scale", 1.0)  # scale: keep cue weights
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
        s = self.age(s, ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy(), pairs.track.to_numpy(),
                     pairs.lang.to_numpy() if "lang" in pairs else None)
        return pd.Series(s, index=pairs.index)


def _protos(model, fbank, vbank, id_index, held, ids_file: str | None = None, per: int = 8) -> np.ndarray:
    """(2, n, d): L2 mean tower embedding of up to `per` non-augmented clips per training identity, face and voice."""
    from tv1 import data as D
    from tv1.train import project

    ids = pd.Index(id_index).difference(pd.Index(sorted(held)))
    if ids_file:
        ids = ids.intersection(pd.Index((D.REPO / ids_file).read_text().split()))
    out = []
    for tower, bank in ((model.face, fbank), (model.voice, vbank)):
        r = bank.rows.reset_index(drop=True)
        d = pd.DataFrame({"i": r.identity.to_numpy(), "row": np.arange(len(r))})[~r.aug.to_numpy() & r.identity.isin(ids).to_numpy()]
        d = d.sample(frac=1.0, random_state=0).groupby("i").head(per).sort_values("row")
        z = project(tower, bank.x[d.row.to_numpy()])
        m = pd.DataFrame(z).groupby(d.i.to_numpy()).mean().reindex(ids).to_numpy()
        out.append(m / np.linalg.norm(m, axis=1, keepdims=True))
    return np.stack(out).astype(np.float32)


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
