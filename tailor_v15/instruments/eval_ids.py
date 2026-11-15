"""tailor_v15 INSTRUMENT (insight only, never part of a system): eval identity id per pair, for the jackknife of
read.py and the error anatomy. Reproduces the primary eval estimator rule (face threshold 0.60, voice 0.65) of
tailor_v13/ground_eval and keeps the cluster ids: fc = face cluster, vc = voice cluster (per language), vf = the face
cluster the voice cluster links to (best voice->face link). Cluster ids only, no identity lookup.

PYTHONPATH=tailor_v13/ground_eval:tailor_v1:tailor_v2:tailor_v0:src:. CUDA_VISIBLE_DEVICES= .venv/bin/python \
    tailor_v15/instruments/eval_ids.py     -> tailor_data/work/v15/eval_ids.parquet
"""
import numpy as np
import pandas as pd

import est as E

OUT = E.C.REPO / "tailor_data" / "work" / "v15"
p = E.prep(E.eval_set(), "eval")
fc, vc = E.clusters(p, ("thr", 0.60), ("thr", 0.65))
b = E.link(p, fc, vc)
ls = p.ls
kf = fc.max() + 1
fpm = np.array([p.fpm[fc == a].mean() for a in range(kf)])
tf, tv = fc[p.fi], vc[p.vi]
vf = np.full(len(ls), -1)
z = lambda a: (a - a.mean()) / (a.std() + 1e-9)  # noqa: E731
for lang in ("English", "Bangla"):
    vids = np.unique(vc[p.vlang == lang])
    vpm = np.array([p.vpm[vc == q].mean() for q in vids])
    rows = (ls.lang == lang).to_numpy()
    j = np.searchsorted(vids, tv[rows])
    cnt = np.zeros((kf, len(vids)))
    np.add.at(cnt, (tf[rows], j), 1)
    exp = cnt.sum(1, keepdims=True) * cnt.sum(0, keepdims=True) / cnt.sum()
    aff = z(np.log((cnt + 0.5) / (exp + 0.5))) + z(-np.abs(fpm[:, None] - vpm[None, :]))
    vbest = aff.argmax(0)
    vf[rows] = vbest[j]
lab = pd.read_csv(E.C.REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
out = ls[["pair_id", "track", "lang"]].assign(fc=tf, vc=tv, vf=vf, link=b, fpm=fpm[tf], vpm=p.vpm[p.vi])
chk = out.merge(lab, on=["pair_id", "track", "lang"])
assert len(chk) == len(out) and ((chk.link_x >= 0.5) == (chk.label == 1)).all(), "labels not reproduced"
OUT.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUT / "eval_ids.parquet")
print(out.groupby("fc").size().to_dict(), "positives match labels.csv")
print(pd.crosstab(out.fc, out.vf))
