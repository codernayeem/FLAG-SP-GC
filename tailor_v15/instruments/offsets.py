"""INSTRUMENT: how much of each cell's error is per-face / per-voice score offset (oracle removal with eval statistics,
insight only: such normalisation is forbidden in a system). Two-way additive decomposition of the similarity per cell
by unique face and unique voice (least squares over the trials, positives excluded from the fit by using all pairs:
both versions shown)."""
import sys

import numpy as np
import pandas as pd

import read as R
from anatomy import zip_sim


def two_way(g: pd.DataFrame, s: np.ndarray, it: int = 20):
    a = pd.Series(0.0, index=g.face_sha1.unique())
    b = pd.Series(0.0, index=g.voice_sha1.unique())
    mu = s.mean()
    for _ in range(it):
        r = s - mu - b.reindex(g.voice_sha1).to_numpy()
        a = pd.Series(r, index=g.face_sha1.to_numpy()).groupby(level=0).mean()
        r = s - mu - a.reindex(g.face_sha1).to_numpy()
        b = pd.Series(r, index=g.voice_sha1.to_numpy()).groupby(level=0).mean()
    return a.reindex(g.face_sha1).to_numpy(), b.reindex(g.voice_sha1).to_numpy()


def main(sim):
    e = R.ev().assign(s=sim)
    rows = []
    for (t, lang), cn in zip(R.CELLS, R.CN):
        g = e[(e.track == t) & (e.lang == lang)]
        s, y = g.s.to_numpy(), g.y.to_numpy()
        a, b = two_way(g, s)
        # identity-level: mean score per face-cluster identity among NEGATIVES (pure offset of an identity's faces)
        r = {"cell": cn, "eer": R.eer(y, s), "minus_face_off": R.eer(y, s - a), "minus_voice_off": R.eer(y, s - b),
             "minus_both": R.eer(y, s - a - b), "var_face_off": a.var() / s.var(), "var_voice_off": b.var() / s.var()}
        neg = g[y == 0]
        fo = neg.groupby("fc").s.mean().reindex(range(11)).fillna(neg.s.mean())
        vo = neg.groupby("vf").s.mean().reindex(range(11)).fillna(neg.s.mean())
        r["id_face_off"] = R.eer(y, s - fo.reindex(g.fc).to_numpy())
        r["id_voice_off"] = R.eer(y, s - vo.reindex(g.vf).to_numpy())
        r["id_both"] = R.eer(y, s - fo.reindex(g.fc).to_numpy() - vo.reindex(g.vf).to_numpy() + neg.s.mean())
        rows.append(r)
    df = pd.DataFrame(rows).round(2)
    print(df.to_string(index=False))
    print("mean", df.drop(columns="cell").mean().round(2).to_dict())


if __name__ == "__main__":
    main(zip_sim(sys.argv[1]) if sys.argv[1].endswith(".zip") else R.fam(sys.argv[1]))
