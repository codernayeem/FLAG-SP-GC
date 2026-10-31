"""ground-v0 pipeline: within-modality clustering, cross-modal cluster mapping, pair scores. Same code for mirror and dev.

Signals (all per list set): face clusters over every unique face of the 4 lists; voice clusters per list language;
for each language a face-cluster x voice-cluster affinity from (a) trial co-occurrence lift, (b) mean shared-space
(tower) cosine, (c) gender agreement; Hungarian assignment; pair score = mapped affinity + a small tower-cosine
tie-break (continuous ranking for EER).

python -m ground_v0.pipe --set mirror           # all mirror seeds, prints EERs + cluster purity
python -m ground_v0.pipe --set dev --name b0    # dev zip subs_ground/gv0_b0.zip + old-estimator agreement
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from ground_v0 import common as C
from ground_v0 import mirror as M

DEFAULT = {
    "face_enc": list(C.FACE_ID), "voice_enc": list(C.VOICE_ID),
    "face_tower_w": 0.0, "voice_tower_w": 0.0,     # mix shared-space embeddings into the clustering features
    "k_face": 30, "k_voice": 30, "linkage": "average",
    "voice_center": True,                          # remove the mean voice of each language block before clustering
    "w_lift": 1.0, "w_sim": 1.0, "w_gender": 1.0,
    "tie": 0.05,                                   # weight of the raw tower cosine in the pair score
    "soft": False,                                 # score = affinity of (face cluster, voice cluster) instead of 0/1
    "assign": "hungarian",                         # hungarian (1:1) | argmax (face cluster -> best voice) | both | cc
    "refine": 0,                                   # cc: nearest-centroid reassignment rounds after the components
    "tau": 4.0, "cmin": 2, "fallback": True,       # edge / edge_cc: significant co-occurrence cells
    "k_id": 30, "w_face_feat": 1.0, "w_profile": 1.0,  # group: identity groups of face clusters
    "both_tau": 0.0,                               # both: keep a best link only if count/expected >= both_tau
}


class Prep:
    """Unit tables and feature blocks of one list set (cached per set name)."""

    def __init__(self, ls: pd.DataFrame, name: str, cfg: dict):
        self.ls = ls
        self.fu, self.vu = C.units(ls, "face"), C.units(ls, "voice")
        fe, ve = "+".join(cfg["face_enc"]), "+".join(cfg["voice_enc"])
        self.fx = C.cached(f"{name}_face_{_h(fe)}", lambda: C.features(self.fu, tuple(cfg["face_enc"])))
        self.vx = C.cached(f"{name}_voice_{_h(ve)}", lambda: C.features(self.vu, tuple(cfg["voice_enc"])))
        self.ft = C.cached(f"{name}_face_tower", lambda: C.towers(self.fu, "face"))
        self.vt = C.cached(f"{name}_voice_tower", lambda: C.towers(self.vu, "voice"))
        self.fpm = C.cached(f"{name}_face_pm", lambda: C.p_male(self.fu, "face"))
        self.vpm = C.cached(f"{name}_voice_pm", lambda: C.p_male(self.vu, "voice"))
        key = lambda u: pd.Index(list(zip(u.src, u.sha1)))  # noqa: E731
        self.fi = key(self.fu).get_indexer(list(zip(ls.face_src, ls.face_sha1)))
        self.vi = key(self.vu).get_indexer(list(zip(ls.voice_src, ls.voice_sha1)))
        # a voice belongs to one language block (dev: no voice file is shared between English and Bangla lists)
        self.vlang = self.vu.lang.str.split("+").str[0].to_numpy()


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def cluster(x: np.ndarray, k: int, linkage: str) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage=linkage).fit_predict(x)


def run(p: Prep, cfg: dict) -> dict:
    ls = p.ls
    fx = np.concatenate([p.fx, cfg["face_tower_w"] * p.ft], 1) if cfg["face_tower_w"] else p.fx
    fc = cluster(fx, cfg["k_face"], cfg["linkage"])
    vc = np.full(len(p.vu), -1)
    off = 0
    for lang in ("English", "Bangla"):
        m = p.vlang == lang
        vx = p.vx[m]
        if cfg["voice_center"]:
            vx = _l2(vx - vx.mean(0))
        if cfg["voice_tower_w"]:
            vx = np.concatenate([vx, cfg["voice_tower_w"] * p.vt[m]], 1)
        vc[m] = cluster(vx, cfg["k_voice"], cfg["linkage"]) + off
        off += cfg["k_voice"]
    kf = fc.max() + 1
    fcent = _l2(np.stack([p.ft[fc == a].mean(0) for a in range(kf)]))
    fpm = np.array([p.fpm[fc == a].mean() for a in range(kf)])
    tf, tv = fc[p.fi], vc[p.vi]
    score = np.zeros(len(ls))
    mapping = {}
    edges = []  # (face cluster, voice cluster) best-affinity links, both directions (assign: cc)
    for lang in ("English", "Bangla"):
        vids = np.unique(vc[p.vlang == lang])
        vcent = _l2(np.stack([p.vt[vc == b].mean(0) for b in vids]))
        vpm = np.array([p.vpm[vc == b].mean() for b in vids])
        rows = (ls.lang == lang).to_numpy()
        cnt = np.zeros((kf, len(vids)))
        np.add.at(cnt, (tf[rows], np.searchsorted(vids, tv[rows])), 1)
        exp = cnt.sum(1, keepdims=True) * cnt.sum(0, keepdims=True) / cnt.sum()
        lift = np.log((cnt + 0.5) / (exp + 0.5))
        sim = fcent @ vcent.T
        gen = -np.abs(fpm[:, None] - vpm[None, :])
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)  # noqa: E731
        aff = cfg["w_lift"] * z(lift) + cfg["w_sim"] * z(sim) + cfg["w_gender"] * z(gen)
        mp = np.full(kf, -1)
        if cfg["assign"] == "hungarian":
            r, c = linear_sum_assignment(-aff)
            mp[r] = vids[c]
        else:  # many-to-one: each face cluster to its best voice cluster (over-segmented clusters of one identity)
            mp[:] = vids[aff.argmax(1)]
        mapping[lang] = mp
        fcl, vcl = tf[rows], tv[rows]
        if cfg["assign"] == "cc":
            edges += [(a, int(mp[a])) for a in range(kf)] + [(int(aff[:, j].argmax()), int(b)) for j, b in enumerate(vids)]
            continue
        if cfg["assign"] in ("edge", "edge_cc"):
            # a (face cluster, voice cluster) cell is "same identity" when its trial count is far above the count
            # expected without association: count >= cmin and count / expected >= tau (+ best-link fallback so every
            # cluster has at least one partner)
            ok = (cnt >= cfg["cmin"]) & (cnt / np.maximum(exp, 1e-9) >= cfg["tau"])
            ok[np.arange(kf), aff.argmax(1)] |= cfg["fallback"]
            ok[aff.argmax(0), np.arange(len(vids))] |= cfg["fallback"]
            edges += [(int(a), int(vids[j])) for a, j in zip(*np.nonzero(ok))]
            if cfg["assign"] == "edge":
                base = ok[fcl, np.searchsorted(vids, vcl)].astype(float)
                cos = (p.ft[p.fi[rows]] * p.vt[p.vi[rows]]).sum(1)
                score[rows] = base + cfg["tie"] * cos
            continue
        if cfg["assign"] == "both":
            # and each voice cluster to its best face cluster; a pair is positive if either direction links them
            vbest = aff.argmax(0)
            vb = vbest[np.searchsorted(vids, vcl)]
            base = 0.5 * ((mp[fcl] == vcl).astype(float) + (vb == fcl).astype(float))
            if cfg["both_tau"]:  # drop best links whose cell is not significant (weak clusters, few trials)
                j = np.searchsorted(vids, vcl)
                sig = (cnt[fcl, j] >= cfg["cmin"]) & (cnt[fcl, j] / np.maximum(exp[fcl, j], 1e-9) >= cfg["both_tau"])
                base = base * sig
        elif cfg["soft"]:
            # row-softmax of the affinity: P(voice cluster | face cluster)
            e = np.exp(aff - aff.max(1, keepdims=True))
            pr = e / e.sum(1, keepdims=True)
            base = pr[fcl, np.searchsorted(vids, vcl)]
        else:
            base = (mp[fcl] == vcl).astype(float)
        cos = (p.ft[p.fi[rows]] * p.vt[p.vi[rows]]).sum(1)
        score[rows] = base + cfg["tie"] * cos
    if cfg["assign"] == "group":
        return group_identities(p, fc, vc, kf, tf, tv, cfg, mapping)
    if cfg["assign"] == "edge_cc":
        # identities = connected components of the significant cells (transitive: split clusters of one identity
        # join through their shared partners)
        kf_, parent = kf, list(range(kf + vc.max() + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in edges:
            parent[find(a)] = find(kf_ + b)
        fid = np.array([find(a) for a in fc])
        vid = np.array([find(kf_ + b) for b in vc])
        cos = (p.ft[p.fi] * p.vt[p.vi]).sum(1)
        score = (fid[p.fi] == vid[p.vi]).astype(float) + cfg["tie"] * cos
        return {"score": score, "fc": fc, "vc": vc, "mapping": mapping, "fid": fid, "vid": vid}
    if cfg["assign"] == "cc":
        fid, vid = identities(p, fc, vc, edges, cfg)
        cos = (p.ft[p.fi] * p.vt[p.vi]).sum(1)
        score = (fid[p.fi] == vid[p.vi]).astype(float) + cfg["tie"] * cos
        return {"score": score, "fc": fc, "vc": vc, "mapping": mapping, "fid": fid, "vid": vid}
    return {"score": score, "fc": fc, "vc": vc, "mapping": mapping}


def group_identities(p: Prep, fc, vc, kf, tf, tv, cfg, mapping) -> dict:
    """Face clusters -> k_id identity groups (agglomerative on [face centroid | co-occurrence profile]); each voice
    cluster -> the identity whose face clusters it co-occurs with most above chance (many-to-one)."""
    ls = p.ls
    prof, cnts = [], {}
    for lang in ("English", "Bangla"):
        vids = np.unique(vc[p.vlang == lang])
        rows = (ls.lang == lang).to_numpy()
        cnt = np.zeros((kf, len(vids)))
        np.add.at(cnt, (tf[rows], np.searchsorted(vids, tv[rows])), 1)
        cnts[lang] = (vids, cnt)
        exp = cnt.sum(1, keepdims=True) * cnt.sum(0, keepdims=True) / cnt.sum()
        prof.append(np.maximum(np.log((cnt + 0.5) / (exp + 0.5)), 0))
    prof = _l2(np.concatenate(prof, 1))
    fcent = _l2(np.stack([p.fx[fc == a].mean(0) for a in range(kf)]))
    x = np.concatenate([cfg["w_face_feat"] * fcent, cfg["w_profile"] * prof], 1)
    grp = AgglomerativeClustering(n_clusters=min(cfg["k_id"], kf), metric="cosine", linkage="average").fit_predict(x)
    fid = grp[fc]
    vid = np.full(len(vc), -1)
    for lang, (vids, cnt) in cnts.items():
        g = np.zeros((grp.max() + 1, len(vids)))
        np.add.at(g, grp, cnt)
        exp = g.sum(1, keepdims=True) * g.sum(0, keepdims=True) / g.sum()
        best = ((g + 0.5) / (exp + 0.5)).argmax(0)
        lut = dict(zip(vids, best))
        m = p.vlang == lang
        vid[m] = [lut[b] for b in vc[m]]
    cos = (p.ft[p.fi] * p.vt[p.vi]).sum(1)
    score = (fid[p.fi] == vid[p.vi]).astype(float) + cfg["tie"] * cos
    return {"score": score, "fc": fc, "vc": vc, "mapping": mapping, "fid": fid, "vid": vid}


def identities(p: Prep, fc: np.ndarray, vc: np.ndarray, edges: list, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Identities = connected components of face and voice clusters over the best-affinity links; then `refine`
    rounds that move every face / voice to the identity with the nearest centroid (encoder space; voices within
    their language block, mean-centred)."""
    kf = fc.max() + 1
    parent = list(range(kf + vc.max() + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # mutual best links merge; a one-way link only attaches a cluster that is still alone (never joins two groups)
    es = {(a, kf + b) for a, b in edges}
    mutual = [(a, b) for a, b in es if edges.count((a, b - kf)) >= 2]  # listed from both sides
    for a, b in mutual:
        parent[find(a)] = find(b)
    size = np.bincount([find(i) for i in range(len(parent))], minlength=len(parent))
    for a, b in es:
        for x, y in ((a, b), (b, a)):
            if size[find(x)] == 1 and find(x) != find(y):
                r = find(y)
                parent[find(x)] = r
                size[r] += 1
    fid = np.array([find(a) for a in fc])
    vid = np.array([find(kf + b) for b in vc])
    vxs = {}
    for lang in ("English", "Bangla"):
        m = p.vlang == lang
        vxs[lang] = (m, _l2(p.vx[m] - p.vx[m].mean(0)) if cfg["voice_center"] else p.vx[m])
    for _ in range(cfg["refine"]):
        ids = np.unique(fid)
        cent = _l2(np.stack([p.fx[fid == i].mean(0) for i in ids]))
        fid = ids[(p.fx @ cent.T).argmax(1)]
        for lang, (m, vx) in vxs.items():
            vids = np.unique(vid[m])
            vc_ = _l2(np.stack([vx[vid[m] == i].mean(0) for i in vids]))
            vid[m] = vids[(vx @ vc_.T).argmax(1)]
    return fid, vid


def diagnostics(p: Prep, res: dict) -> dict:
    ls = p.ls
    fid = ls.groupby(["face_src", "face_sha1"]).face_id.first()
    vid = ls.groupby(["voice_src", "voice_sha1"]).voice_id.first()
    f_true = fid.reindex(pd.MultiIndex.from_frame(p.fu[["src", "sha1"]])).to_numpy()
    v_true = vid.reindex(pd.MultiIndex.from_frame(p.vu[["src", "sha1"]])).to_numpy()
    out = {"ari_face": adjusted_rand_score(f_true, res["fc"])}
    for lang in ("English", "Bangla"):
        m = p.vlang == lang
        out[f"ari_voice_{lang}"] = adjusted_rand_score(v_true[m], res["vc"][m])
    # mapping accuracy: majority true id of each face cluster vs that of its mapped voice cluster
    fmaj = pd.Series(f_true).groupby(res["fc"]).agg(lambda s: s.value_counts().index[0])
    vmaj = pd.Series(v_true).groupby(res["vc"]).agg(lambda s: s.value_counts().index[0])
    for lang, mp in res["mapping"].items():
        ok = [fmaj[a] == vmaj[b] for a, b in enumerate(mp) if b >= 0]
        out[f"map_acc_{lang}"] = float(np.mean(ok))
    return out


def log(row: dict) -> None:
    p = C.OUT / "results.csv"
    df = pd.DataFrame([row])
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["mirror", "dev"], default="mirror")
    ap.add_argument("--name", default="b0")
    ap.add_argument("--cfg", default="{}", help="JSON overrides of DEFAULT")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    cfg = {**DEFAULT, **json.loads(a.cfg)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if a.set == "mirror":
        acc = []
        for s in map(int, a.seeds.split(",")):
            p = Prep(M.load(s), f"mirror_s{s}", cfg)
            res = run(p, cfg)
            e = C.mirror_eers(p.ls, res["score"])
            tower = C.mirror_eers(p.ls, (p.ft[p.fi] * p.vt[p.vi]).sum(1))
            d = diagnostics(p, res)
            d["label_err"] = 100 * float(((res["score"] >= 0.5).astype(int) != p.ls.label.to_numpy()).mean())
            if "fid" in res:
                d["n_ids"] = len(np.unique(res["fid"]))
            acc.append({**e, **d, "tower_overall": tower["overall"]})
            print(f"seed {s}: overall {e['overall']:.2f} ({' '.join(f'{v:.2f}' for k, v in e.items() if k != 'overall')})"
                  f" | tower only {tower['overall']:.2f} | " + " ".join(f"{k} {v:.3f}" for k, v in d.items()), flush=True)
        mean = pd.DataFrame(acc).mean()
        print("MEAN " + " ".join(f"{k} {v:.3f}" for k, v in mean.items()))
        log({"time": stamp, "set": "mirror", "name": a.name, "cfg": json.dumps(cfg, sort_keys=True), **mean.round(4).to_dict()})
    else:
        p = Prep(C.dev_set(), "dev", cfg)
        res = run(p, cfg)
        z = C.write_dev_zip(p.ls, res["score"], a.name)
        lab = p.ls[["pair_id", "track", "lang"]].assign(score=res["score"], label=(res["score"] >= 0.5).astype(int))
        lab.to_parquet(C.OUT / f"dev_{a.name}_labels.parquet", index=False)
        print(f"pseudo positives per cell: {lab.groupby(['track', 'lang']).label.mean().round(3).to_dict()}")
        est = C.estimator(z)
        print(f"dev {a.name}: zip {z.relative_to(C.REPO)}; agreement with the old pseudo ground truth (estimator EER): "
              + " ".join(f"{k} {v}" for k, v in est.items()))
        log({"time": stamp, "set": "dev", "name": a.name, "cfg": json.dumps(cfg, sort_keys=True),
             **{f"est_{k}": v for k, v in est.items() if k != "raw"}})


if __name__ == "__main__":
    main()
