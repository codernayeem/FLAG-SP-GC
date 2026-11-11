"""Eval-set pseudo ground truth (tailor_v13, USER 2026-11-11 "Build it, analysis only"). NOT in git, never used to
choose an upload (pre-registered choice in tailor_v13/NOTES.md). Same method family as ground_v0 m3_k50 (dev
estimator): face clusters over all unique faces, voice clusters per language (mean-centred), face-cluster x
voice-cluster affinity z(log co-occurrence lift) + z(gender agreement), best links in both directions, a pair is
positive when either link joins its clusters. Model-free (no tower similarity in the labels).

Cluster count spec: int K = fixed number of clusters; ("thr", t) = agglomerative distance threshold t (adapts to the
unknown identity count); ("rel", r) = K = round(r * n_items / 100).

Bench: mirror list sets with the EVAL list shape (pairs, reuse histograms, shared voices per language) from the
bilingual MAV-Celeb holdout identities, n_ids in {12, 18, 24, 30, 38}; and the dev-shape mirrors of ground_v0.
Accuracy = label error AND |EER(system, pseudo labels) - EER(system, true labels)| for real system proxies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from flag.metrics import eer
from ground_v0 import common as C
from ground_v0 import mirror as M
from ground_v0.pipe import Prep

CELLS = C.CELLS
OUT = C.REPO / "tailor_data" / "work" / "ground_eval"
BASE = {"face_enc": list(C.FACE_ID), "voice_enc": list(C.VOICE_ID), "face_tower_w": 0.0, "voice_tower_w": 0.0}


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def eval_set() -> pd.DataFrame:
    from tv2 import evallists as EL

    p = EL.pairs("eval")
    return pd.DataFrame({"pair_id": p.pair_id, "track": p.track, "lang": p.lang, "row_in_list": p.row_in_list,
                         "face_src": "lists_eval", "face_sha1": p.face_sha1,
                         "voice_src": "lists_eval", "voice_sha1": p.voice_sha1})


def shape_of(ls: pd.DataFrame) -> dict:
    out = {}
    for (t, lang), g in ls.groupby(["track", "lang"]):
        out[(t, lang)] = {"n": len(g), "vh": g.voice_sha1.value_counts().value_counts().sort_index().to_dict(),
                          "fh": g.face_sha1.value_counts().value_counts().sort_index().to_dict()}
    return out


def shared_voices(ls: pd.DataFrame) -> dict:
    out = {}
    for lang in ("English", "Bangla"):
        a = set(ls[(ls.track == "gender") & (ls.lang == lang)].voice_sha1)
        b = set(ls[(ls.track == "no_gender") & (ls.lang == lang)].voice_sha1)
        out[lang] = len(a & b)
    return out


def eval_mirror(seed: int, n_ids: int) -> pd.DataFrame:
    p = OUT / f"emir_n{n_ids}_s{seed}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    ev = eval_set()
    old = M.N_IDS, M.SHARED_VOICES
    M.N_IDS, M.SHARED_VOICES = n_ids, shared_voices(ev)
    try:
        fpool, vpool = M.pools()
        ls = M.build(seed, shape_of(ev), fpool, vpool)
    finally:
        M.N_IDS, M.SHARED_VOICES = old
    ls.to_parquet(p, index=False)
    return ls


def cluster(x: np.ndarray, spec) -> np.ndarray:
    if isinstance(spec, (int, np.integer)):
        return AgglomerativeClustering(n_clusters=int(spec), metric="cosine", linkage="average").fit_predict(x)
    kind, v = spec
    if kind == "thr":
        return AgglomerativeClustering(n_clusters=None, distance_threshold=v, metric="cosine",
                                       linkage="average").fit_predict(x)
    if kind == "rel":
        return cluster(x, max(2, int(round(v * len(x) / 100))))
    raise ValueError(spec)


def absorb(x: np.ndarray, c: np.ndarray, m: int) -> np.ndarray:
    """Merge clusters with fewer than m items into the cluster (of >= m items) whose centroid is nearest per item."""
    if m <= 1:
        return c
    sz = np.bincount(c)
    big = np.flatnonzero(sz >= m)
    if len(big) == 0:
        return c
    cent = l2(np.stack([x[c == b].mean(0) for b in big]))
    small = sz[c] < m
    c = c.copy()
    c[small] = big[(l2(x[small]) @ cent.T).argmax(1)]
    return np.unique(c, return_inverse=True)[1]


def clusters(p: Prep, fspec, vspec, absorb_f: int = 0, absorb_v: int = 0) -> tuple[np.ndarray, np.ndarray]:
    fc = absorb(p.fx, cluster(p.fx, fspec), absorb_f)
    vc = np.full(len(p.vu), -1)
    off = 0
    for lang in ("English", "Bangla"):
        m = p.vlang == lang
        xv = l2(p.vx[m] - p.vx[m].mean(0))
        c = absorb(xv, cluster(xv, vspec), absorb_v)
        vc[m] = c + off
        off += c.max() + 1
    return fc, vc


def link(p: Prep, fc: np.ndarray, vc: np.ndarray, w_gender: float = 1.0) -> np.ndarray:
    """Per pair: 0, 0.5 or 1 = number of best links (face->voice, voice->face) joining its two clusters / 2."""
    ls = p.ls
    kf = fc.max() + 1
    fpm = np.array([p.fpm[fc == a].mean() for a in range(kf)])
    tf, tv = fc[p.fi], vc[p.vi]
    base = np.zeros(len(ls))
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)  # noqa: E731
    for lang in ("English", "Bangla"):
        vids = np.unique(vc[p.vlang == lang])
        vpm = np.array([p.vpm[vc == b].mean() for b in vids])
        rows = (ls.lang == lang).to_numpy()
        j = np.searchsorted(vids, tv[rows])
        cnt = np.zeros((kf, len(vids)))
        np.add.at(cnt, (tf[rows], j), 1)
        exp = cnt.sum(1, keepdims=True) * cnt.sum(0, keepdims=True) / cnt.sum()
        lift = np.log((cnt + 0.5) / (exp + 0.5))
        aff = z(lift) + w_gender * z(-np.abs(fpm[:, None] - vpm[None, :]))
        fbest, vbest = aff.argmax(1), aff.argmax(0)
        fcl = tf[rows]
        base[rows] = 0.5 * ((fbest[fcl] == j).astype(float) + (vbest[j] == fcl).astype(float))
    return base


def labels(p: Prep, fspec, vspec, absorb_f: int = 0, absorb_v: int = 0, **kw) -> tuple[np.ndarray, dict]:
    fc, vc = clusters(p, fspec, vspec, absorb_f, absorb_v)
    b = link(p, fc, vc, **kw)
    info = {"k_face": int(fc.max() + 1), "k_voice_en": int(len(np.unique(vc[p.vlang == "English"]))),
            "k_voice_bn": int(len(np.unique(vc[p.vlang == "Bangla"])))}
    return b, info


def cell_eers(ls: pd.DataFrame, y: np.ndarray, s: np.ndarray) -> dict:
    out = {}
    for t, lang in CELLS:
        m = ((ls.track == t) & (ls.lang == lang)).to_numpy()
        out[f"{t}/{lang}"] = 100 * eer(y[m].astype(int), s[m])
    out["overall"] = float(np.mean(list(out.values())))
    return out


def prep(ls: pd.DataFrame, name: str) -> Prep:
    return Prep(ls, name, BASE)
