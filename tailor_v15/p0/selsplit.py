"""P0e selection robustness (2026-11-15 14:35, written before reading any split result). Eval estimator, not CodaBench.
Question: how much of a head-selection gain is spread over many pairs (real head quality) vs carried by a few pairs
(where estimator label errors would sit)? Pair split: each cell's pairs are split at random into halves A / B;
heads are selected on A only, the selected bag is read on B. 10 repeats. Reported per k: gain vs the plain all10@2500
bag on A (in-sample) and on B (out-of-sample). Gain_B close to Gain_A = robust; Gain_B ~ 0 = pair-level luck.
Selection variants: greedy (both tracks), greedy per track (gender / no_gender bags chosen separately), top-k single
heads. Pools: all steps | 2000-3000. Duplicate heads (late55 runs before step 2200 = their base) are dropped.
Fast EER (sorted ROC, linear interpolation); final readings of a chosen bag use read.reading."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import read_heads as RH  # noqa: E402


def eer_fast(s: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-s, kind="stable")
    y = y[o]
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.concatenate([[0], np.cumsum(y) / P])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / N])
    fnr = 1 - tpr
    i = np.flatnonzero(fnr <= fpr)[0]
    if i == 0:
        return 0.0
    a0, a1 = fnr[i - 1] - fpr[i - 1], fnr[i] - fpr[i]
    w = a0 / (a0 - a1)
    return 100 * float(fpr[i - 1] + w * (fpr[i] - fpr[i - 1]))


class Ev:
    def __init__(self, masks, y, y2):
        self.masks, self.y, self.y2 = masks, y, y2

    def cells(self, sim):  # (4,) mean over both label sets
        return np.array([0.5 * (eer_fast(sim[m], self.y[m]) + eer_fast(sim[m], self.y2[m])) for m in self.masks])


def greedy(ev: Ev, X, pool, ci, k_max=24):
    sc = np.array([ev.cells(X[i])[ci].mean() for i in pool])
    chosen = [pool[int(sc.argmin())]]
    s = X[chosen[0]].copy()
    path = [list(chosen)]
    for k in range(2, k_max + 1):
        vals = [(ev.cells((s * (k - 1) + X[i]) / k)[ci].mean(), i) for i in pool if i not in chosen]
        v, bi = min(vals)
        chosen.append(bi)
        s = (s * (k - 1) + X[bi]) / k
        path.append(list(chosen))
    return path


def main():
    meta, X = RH.load()
    keep = ~(meta.rec.str.startswith("late55") & (meta.step <= 2000))
    meta, X = meta[keep].reset_index(drop=True), X[keep.to_numpy()]
    e = R.ev()
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
    ref = X[((meta.step == 2500) & ~meta.rec.str.startswith("late55")).to_numpy()].mean(0)
    pools = {"all": meta.index.to_numpy(), "mid": meta[(meta.step >= 2000) & (meta.step <= 3000)].index.to_numpy()}
    rng = np.random.default_rng(15)
    ks = [1, 2, 3, 4, 6, 8, 12, 16, 24]
    rows = []
    for rep in range(10):
        A = np.zeros(len(e), bool)
        for m in masks:
            idx = np.flatnonzero(m)
            A[rng.choice(idx, len(idx) // 2, replace=False)] = True
        evA = Ev([m & A for m in masks], y, y2)
        evB = Ev([m & ~A for m in masks], y, y2)
        rA, rB = evA.cells(ref), evB.cells(ref)
        for pn, pool in pools.items():
            # greedy both tracks
            path = greedy(evA, X, pool, [0, 1, 2, 3])
            # per track
            png, pg = greedy(evA, X, pool, [0, 1]), greedy(evA, X, pool, [2, 3])
            # top-k single heads on A
            single = np.array([evA.cells(X[i]).mean() for i in pool])
            top = pool[np.argsort(single)]
            for k in ks:
                for var, cA, cB in (
                    ("greedy", evA.cells(X[path[k - 1]].mean(0)), evB.cells(X[path[k - 1]].mean(0))),
                    ("track", np.r_[evA.cells(X[png[k - 1]].mean(0))[:2], evA.cells(X[pg[k - 1]].mean(0))[2:]],
                     np.r_[evB.cells(X[png[k - 1]].mean(0))[:2], evB.cells(X[pg[k - 1]].mean(0))[2:]]),
                    ("topk", evA.cells(X[top[:k]].mean(0)), evB.cells(X[top[:k]].mean(0)))):
                    rows.append({"rep": rep, "pool": pn, "var": var, "k": k, "gain_A": cA.mean() - rA.mean(),
                                 "gain_B": cB.mean() - rB.mean(), "gain_B_ng": cB[:2].mean() - rB[:2].mean(),
                                 "gain_B_g": cB[2:].mean() - rB[2:].mean()})
        print(f"rep {rep} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "select_split.csv", index=False)
    s = df.groupby(["pool", "var", "k"])[["gain_A", "gain_B", "gain_B_ng", "gain_B_g"]].agg(["mean"]).round(2)
    s.columns = [c[0] for c in s.columns]
    s["sd_B"] = df.groupby(["pool", "var", "k"]).gain_B.std().round(2)
    pd.set_option("display.width", 250)
    print(s.to_string())


if __name__ == "__main__":
    main()
