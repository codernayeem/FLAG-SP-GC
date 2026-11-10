"""Held-out identities and local CV trial lists (validation v3).

Cells mimic the dev layout: (domain, condition, track). Positives pair a voice with a random face of the
same identity; negatives pair it with a face of another held-out identity of the same domain (same
gender on the gender track). 50% positives.

  flag_heard   held-out FLAG train ids, English voices          (the dev English cells)
  mav_unheard  held-out MAV-Celeb ids, Urdu / Hindi / German      (proxy for the Bangla cells)
  mav_heard    held-out MAV-Celeb ids, English voices
  vox_unheard  held-out VoxCeleb2 dev / VoxBlink2 ids, non-English voices

cv_overall = mean(flag_heard ng, flag_heard g, mav_unheard ng, mav_unheard g).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tv1 import data as D

HOLDOUT = {"flag": 14, "mavv1": 12, "mavv2": 16, "mavv3": 10, "vox2dev": 300, "voxblink2": 150}
N_POS = 2000


def _domain(source: str) -> str:
    if source in ("challenge", "nym_aug_faces", "nym_aug_voices", "train_shift"):
        return "flag"
    if source.startswith("mav"):
        return "mav"
    if source.startswith("vox2dev") or source == "voxblink2":
        return "vox"
    return "other"


N_FLAG_FOLDS = 5


def holdout_ids(seed: int = 0, fold: int | None = None) -> set[str]:
    """Held-out identities. fold (tailor_v12 step 4, opt-in; None = unchanged): the external held ids stay those of
    `seed`, and the FLAG part is replaced by FLAG fold `fold` of N_FLAG_FOLDS disjoint folds over all FLAG train ids.
    Fold 0 = the seed's own FLAG holdout; folds 1.. split the other FLAG ids, gender-stratified, fixed rng."""
    base = _holdout_ids(seed)
    if fold is None:
        return base
    return (base - set(flag_ids())) | flag_folds(seed)[fold]


def flag_ids() -> list[str]:
    rt = D.rows_table("voice")
    return sorted(rt[rt.source == "challenge"].identity.unique())


def flag_folds(seed: int = 0) -> list[set[str]]:
    g = D.identity_gender()
    ids = flag_ids()
    f0 = set(ids) & _holdout_ids(seed)
    rest = [i for i in ids if i not in f0]
    folds = [set() for _ in range(N_FLAG_FOLDS - 1)]
    rng = np.random.default_rng(12345 + seed)
    k = 0
    for sex in ("m", "f"):
        for i in rng.permutation([i for i in rest if g.get(i) == sex]):
            folds[k % len(folds)].add(str(i))
            k += 1
    return [f0] + folds


def _holdout_ids(seed: int = 0) -> set[str]:
    rng = np.random.default_rng(seed)
    g = D.identity_gender()
    rt = D.rows_table("voice")
    out: set[str] = set()
    for key, n in HOLDOUT.items():
        if key == "flag":
            ids = sorted(rt[rt.source == "challenge"].identity.unique())
        elif key == "vox2dev":
            ids = sorted(rt[rt.source.str.startswith("vox2dev")].identity.unique())
        else:
            ids = sorted(rt[rt.source == key].identity.unique())
        # gender-stratified
        for sex in ("m", "f"):
            pool = [i for i in ids if g.get(i) == sex]
            k = round(n * len(pool) / max(len(ids), 1))
            out.update(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    return out


@dataclass
class Trials:
    cell: np.ndarray  # str "domain/cond/track"
    face: np.ndarray  # row in the face bank
    voice: np.ndarray  # row in the voice bank
    label: np.ndarray


def build_trials(held: set[str], seed: int = 0) -> Trials:
    rng = np.random.default_rng(seed + 1000)
    g = D.identity_gender()
    fr = D.rows_table("face").reset_index(drop=True)
    vr = D.rows_table("voice").reset_index(drop=True)
    fr = fr[fr.identity.isin(held) & ~fr.aug]
    vr = vr[vr.identity.isin(held) & ~vr.aug]
    fr = fr.assign(domain=fr.source.map(_domain))
    vr = vr.assign(domain=vr.source.map(_domain))
    face_by_id = fr.groupby("identity").groups  # identity -> row labels (= bank rows)

    specs = [("flag", True, "heard"), ("mav", False, "unheard"), ("mav", True, "heard"), ("vox", False, "unheard")]
    cells, faces, voices, labels = [], [], [], []
    for domain, english, cond in specs:
        v = vr[(vr.domain == domain) & (vr.english == english) & vr.identity.isin(face_by_id.keys())]
        f_dom = fr[fr.domain == domain]
        if v.empty:
            continue
        ids_dom = np.array(sorted(set(f_dom.identity)))
        sex_of = g.reindex(ids_dom).to_numpy()
        for track in D.TRACKS:
            n = min(N_POS, len(v))
            pos_v = rng.choice(v.index.to_numpy(), size=n, replace=len(v) < n)
            neg_v = rng.choice(v.index.to_numpy(), size=n, replace=len(v) < n)
            vid = vr.identity
            pos_f = [rng.choice(face_by_id[vid[r]]) for r in pos_v]
            neg_f = []
            for r in neg_v:
                me = vid[r]
                ok = ids_dom != me
                if track == "gender":
                    ok &= sex_of == g.get(me)
                other = rng.choice(ids_dom[ok])
                neg_f.append(rng.choice(face_by_id[other]))
            name = f"{domain}_{cond}/{track}"
            cells += [name] * (2 * n)
            faces += pos_f + neg_f
            voices += list(pos_v) + list(neg_v)
            labels += [1] * n + [0] * n
    return Trials(np.array(cells), np.array(faces, np.int64), np.array(voices, np.int64), np.array(labels, np.int8))


CV_CELLS = ("flag_heard/no_gender", "flag_heard/gender", "mav_unheard/no_gender", "mav_unheard/gender")
