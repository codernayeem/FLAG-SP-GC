"""P0a per-track composition + label-set sensitivity of selection (2026-11-15 14:55). Eval estimator, not CodaBench.
A. Plain per-track bags (no seed selection; the gender/no_gender switch is allowed): no_gender lists scored by bag N,
   gender lists by bag G. N = all10 @2500 (60 heads). G candidates: Hindi-0.35 runs (sh35, sh35lr03, sh35d128lr05,
   sh35d128lr03; 24 heads) at step 1000 | 1500 | 1000+1500 | 1000-2000; all10 at 1000 | 1000+1500.
B. Label sensitivity: greedy selection on PRIMARY labels only, read on t65 labels (and the reverse), k = 1..16."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import read_heads as RH  # noqa: E402
import selsplit as SL  # noqa: E402


def main():
    meta, X = RH.load()
    keep = ~(meta.rec.str.startswith("late55") & (meta.step <= 2000))
    meta, X = meta[keep].reset_index(drop=True), X[keep.to_numpy()]
    e = R.ev()
    ng = (e.track == "no_gender").to_numpy()
    not55 = ~meta.rec.str.startswith("late55")
    sh = meta.rec.isin(["sh35", "sh35lr03", "sh35d128lr05", "sh35d128lr03"])
    bag = lambda m: X[m.to_numpy()].mean(0)
    N = bag(not55 & (meta.step == 2500))
    G = {"N (same)": N,
         "sh35x4 @1000": bag(sh & (meta.step == 1000)), "sh35x4 @1500": bag(sh & (meta.step == 1500)),
         "sh35x4 @1000+1500": bag(sh & meta.step.isin([1000, 1500])),
         "sh35x4 @1000-2000": bag(sh & meta.step.isin([1000, 1500, 2000])),
         "all10 @1000": bag(not55 & (meta.step == 1000)), "all10 @1000+1500": bag(not55 & meta.step.isin([1000, 1500])),
         "sh35x4 @2500": bag(sh & (meta.step == 2500))}
    rows = []
    for k, g in G.items():
        sim = np.where(ng, N, g)
        rows.append({"gender bag": k, **R.reading(sim, N)})
    pd.set_option("display.width", 250)
    A = pd.DataFrame(rows)
    A.to_csv(HERE / "pertrack.csv", index=False)
    print(A.round(2).to_string(index=False))
    # B
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
    pools = {"all": meta.index.to_numpy(), "mid": meta[(meta.step >= 2000) & (meta.step <= 3000)].index.to_numpy()}
    out = []
    for pn, pool in pools.items():
        for sel, oth, nm in ((y, y2, "sel primary -> t65"), (y2, y, "sel t65 -> primary")):
            ev_s, ev_o = SL.Ev(masks, sel, sel), SL.Ev(masks, oth, oth)
            path = SL.greedy(ev_s, X, pool, [0, 1, 2, 3], k_max=16)
            r_s, r_o = ev_s.cells(N).mean(), ev_o.cells(N).mean()
            for k in (1, 2, 4, 8, 16):
                b = X[path[k - 1]].mean(0)
                out.append({"pool": pn, "dir": nm, "k": k, "gain_sel": ev_s.cells(b).mean() - r_s,
                            "gain_other": ev_o.cells(b).mean() - r_o})
    B = pd.DataFrame(out)
    B.to_csv(HERE / "labelsens.csv", index=False)
    print("\n", B.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
