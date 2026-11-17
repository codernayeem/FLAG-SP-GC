"""11-17 probes on the cached heads (eval estimator, not CodaBench). Per track (tracks are scored separately, so each
track's choice is independent): pool variants x k, full-data reading + 10-split out-of-sample gain vs the frozen
cand_c15c_sel8 rule (pool H = harvest pools, k=8)."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H

def load_all(lo, hi, skip=("sel_", "_t2750", "late55", "_q", "smoke")):
    meta, X = [], []
    for d in sorted(H.HEADS.iterdir()):
        r = d.name
        if any(s in r for s in skip) or re.search(r"_g\d+_full$", r):  # _g = greedy one-seed retrains (11-17)
            continue
        for f in sorted(d.glob("*.npy")):
            s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
            if lo <= t <= hi:
                meta.append({"run": r, "seed": s, "step": t}); X.append(np.load(f).astype(np.float64))
    return pd.DataFrame(meta), np.stack(X)

def main():
    e = R.ev()
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
    G = {"H": H.pool(H.G_RUNS, 500, 2000), "Hwide": H.pool(H.G_RUNS, 250, 4000), "all": load_all(250, 4000)}
    N = {"H": H.pool(H.N_RUNS, 3000, 4000), "Hwide": H.pool(H.N_RUNS, 1500, 4000), "all": load_all(250, 4000)}
    ks = (4, 6, 8, 10, 12, 16)
    ev = SL.Ev(masks, y, y2)
    rows = []
    for tr, pools, ci in (("gender", G, [2, 3]), ("no_gender", N, [0, 1])):
        for pn, (m, X) in pools.items():
            for k in ks:
                i, _ = H.pick(ev, m, X, ci, k)
                rows.append({"track": tr, "pool": pn, "n": len(m), "k": k, "full": ev.cells(X[i].mean(0))[ci].mean()})
    full = pd.DataFrame(rows)
    rng = np.random.default_rng(1117); oos = []
    for rep in range(10):
        A = np.zeros(len(e), bool)
        for mm in masks:
            idx = np.flatnonzero(mm); A[rng.choice(idx, len(idx) // 2, replace=False)] = True
        evA, evB = SL.Ev([mm & A for mm in masks], y, y2), SL.Ev([mm & ~A for mm in masks], y, y2)
        for tr, pools, ci in (("gender", G, [2, 3]), ("no_gender", N, [0, 1])):
            mH, XH = pools["H"]; i0, _ = H.pick(evA, mH, XH, ci, 8); b0 = evB.cells(XH[i0].mean(0))[ci].mean()
            for pn, (m, X) in pools.items():
                for k in ks:
                    i, _ = H.pick(evA, m, X, ci, k)
                    oos.append({"track": tr, "pool": pn, "k": k, "oos_vs_sel8": evB.cells(X[i].mean(0))[ci].mean() - b0})
    o = pd.DataFrame(oos).groupby(["track", "pool", "k"]).oos_vs_sel8.agg(["mean", "std"]).reset_index()
    out = full.merge(o, on=["track", "pool", "k"])
    pd.set_option("display.width", 200); print(out.round(2).to_string(index=False))
    out.to_csv(HERE / "probe17.csv", index=False)

if __name__ == "__main__":
    main()
