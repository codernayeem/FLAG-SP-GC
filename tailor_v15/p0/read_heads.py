"""P0e reader (PLAN_B addendum, written 2026-11-15 14:18 before any per-head number was looked at).
Eval estimator, not CodaBench. Heads = (run, seed, step) from p0/heads.py.
1. heads.csv: every head, 4 cells, est (primary labels), est_t65, obj = mean(est, est_t65).
2. spread.csv: per recipe x step: single-head mean / sd / min / max, and the 6-head bag.
3. greedy.csv: forward selection of a plain-mean bag on obj, without replacement, pool = all heads, start = best head.
   Variants: all steps | steps 2000-3000 only | per track (members chosen on that track's two cells, then the two
   track bags are combined: gender/no_gender switch is allowed). Reported next to the plain all10 @2500 bag (16.19).
   Guard read-outs: est and est_t65 separately, identity jackknife of the selected bag vs all10 @2500.
4. random.csv: bag-size curve of RANDOM bags (no selection) from the 2000-3000 heads, 20 draws per size."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import read as R  # noqa: E402

HEADS = R.REPO / "tailor_data" / "work" / "v15" / "heads"
B = "p2r1_sg_al618_mav2_snap"


def load(runs: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    meta, X = [], []
    import heads as HD
    for d in sorted(HEADS / r for r in (runs or HD.default_runs())):  # P0 pool only (P1+ runs write here too)
        rec = d.name[len(B):].removesuffix("_full").lstrip("_") or "base"
        for f in sorted(d.glob("*.npy")):
            s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
            if rec.endswith("_t2750") or rec == "t2750":
                if t != 2750:
                    continue
                rec = rec.removesuffix("_t2750").removesuffix("t2750") or "base"
                rec = rec.rstrip("_") or "base"
            meta.append({"rec": rec, "seed": s, "step": t})
            X.append(np.load(f).astype(np.float64))
            rec = d.name[len(B):].removesuffix("_full").lstrip("_") or "base"
    m = pd.DataFrame(meta)
    m["rec"] = m.rec.replace({"s6": "base"})  # seeds 6-11 of the same recipe
    return m, np.stack(X)


class Fast:
    """EER per cell, both label sets, with masks precomputed."""
    def __init__(self):
        e = R.ev()
        self.e = e
        self.masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
        self.y = e.y.to_numpy().astype(int)
        self.y2 = e.y2.to_numpy().astype(int)

    def cells(self, sim, y):
        return np.array([R.eer(y[m], sim[m]) for m in self.masks])

    def both(self, sim):
        return self.cells(sim, self.y), self.cells(sim, self.y2)


def greedy(Fx: Fast, X: np.ndarray, pool: np.ndarray, cells_idx: list[int], k_max: int = 40):
    """Forward selection on obj = mean over the given cells of (primary + t65)/2."""
    def obj(sim):
        a, b = Fx.both(sim)
        return 0.5 * (a[cells_idx].mean() + b[cells_idx].mean())
    sc = np.array([obj(X[i]) for i in pool])
    chosen = [pool[int(sc.argmin())]]
    s = X[chosen[0]].copy()
    path = [(1, float(sc.min()), chosen[0])]
    for k in range(2, k_max + 1):
        best, bi = 1e9, None
        for i in pool:
            if i in chosen:
                continue
            v = obj((s * (k - 1) + X[i]) / k)
            if v < best:
                best, bi = v, i
        chosen.append(bi)
        s = (s * (k - 1) + X[bi]) / k
        path.append((k, best, bi))
    return path


def main():
    meta, X = load()
    Fx = Fast()
    rows = []
    for i in range(len(X)):
        a, b = Fx.both(X[i])
        rows.append({**meta.iloc[i].to_dict(), **dict(zip(R.CN, a.round(2))), "est": a.mean(), "est_t65": b.mean()})
    H = pd.DataFrame(rows)
    H["obj"] = 0.5 * (H.est + H.est_t65)
    H.to_csv(HERE / "heads.csv", index=False)
    pd.set_option("display.width", 250)
    # 2. spread
    sp = []
    for (r, t), g in H.groupby(["rec", "step"]):
        idx = g.index.to_numpy()
        a, b = Fx.both(X[idx].mean(0))
        sp.append({"rec": r, "step": t, "n": len(g), "head_mean": g.est.mean(), "head_sd": g.est.std(),
                   "head_min": g.est.min(), "head_max": g.est.max(), "bag": a.mean(), "bag_t65": b.mean()})
    SP = pd.DataFrame(sp)
    SP.to_csv(HERE / "spread.csv", index=False)
    print(SP.pivot(index="rec", columns="step", values="head_min").round(2).to_string())
    print("\nsingle-head est per step over all recipes:\n",
          H.groupby("step").est.describe()[["count", "mean", "std", "min", "max"]].round(2).to_string())
    print("\nbest 15 heads:\n", H.nsmallest(15, "obj").round(2).to_string(index=False))
    # reference bag: all10 @2500
    ref_idx = H[(H.step == 2500) & ~H.rec.str.startswith("late55")].index.to_numpy()
    ref = X[ref_idx].mean(0)
    print("\nref all10@2500:", R.reading(ref))
    # 3. greedy
    out = []
    pools = {"all": H.index.to_numpy(), "mid": H[(H.step >= 2000) & (H.step <= 3000)].index.to_numpy()}
    for pn, pool in pools.items():
        for k, v, i in greedy(Fx, X, pool, [0, 1, 2, 3]):
            out.append({"pool": pn, "track": "both", "k": k, "obj": v, "add": f"{H.rec[i]}/s{H.seed[i]}/{H.step[i]}"})
        for tn, ci in (("ng", [0, 1]), ("g", [2, 3])):
            for k, v, i in greedy(Fx, X, pool, ci):
                out.append({"pool": pn, "track": tn, "k": k, "obj": v, "add": f"{H.rec[i]}/s{H.seed[i]}/{H.step[i]}"})
    G = pd.DataFrame(out)
    G.to_csv(HERE / "greedy.csv", index=False)
    print("\ngreedy obj by k:\n", G.pivot_table(index="k", columns=["pool", "track"], values="obj").round(2)
          .iloc[[0, 1, 2, 4, 7, 9, 14, 19, 29, 39]].to_string())
    # 4. random bags
    rng = np.random.default_rng(0)
    mid = pools["mid"]
    rr = []
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        v = [Fx.cells(X[rng.choice(mid, k, replace=False)].mean(0), Fx.y).mean() for _ in range(20)]
        rr.append({"k": k, "mean": np.mean(v), "sd": np.std(v), "min": np.min(v)})
    RB = pd.DataFrame(rr)
    RB.to_csv(HERE / "random.csv", index=False)
    print("\nrandom bags (2000-3000 heads):\n", RB.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
