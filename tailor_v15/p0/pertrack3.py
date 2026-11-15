"""P2+P3 -> per-track plain bags (2026-11-15 19:58, combos listed before reading). Eval estimator, not CodaBench.
Plain head means, no seed selection; each arm enters at the 3 steps around its per-track smoothed best (p2.csv, p3.csv).
Reference = cand_c15a_pt composition (ng all10 @2500, g sh35x4 @1000) = 15.92."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import read_arms as RA  # noqa: E402
import read_heads as RH  # noqa: E402


def main():
    meta, X = RH.load()
    not55 = ~meta.rec.str.startswith("late55")
    sh = meta.rec.isin(["sh35", "sh35lr03", "sh35d128lr05", "sh35d128lr03"])
    A = {s: RA.arm(s) for s in ("p2b256", "p2wg0", "p2d96", "p3vb15", "p2tau07")}
    H = lambda s, *t: np.concatenate([A[s][x] for x in t], 0)
    cat = lambda *a: np.concatenate(a, 0)
    all10 = X[(not55 & (meta.step == 2500)).to_numpy()]
    sh35 = X[(sh & (meta.step == 1000)).to_numpy()]
    b_ng, wg0, d96, vb = H("p2b256", 3500, 3750, 4000), H("p2wg0", 3250, 3500, 3750), H("p2d96", 2250, 2500, 2750), \
        H("p3vb15", 2500, 2750, 3000)
    b_g, t07 = H("p2b256", 3750, 4000), H("p2tau07", 2500, 2750, 3000)
    NG = {"all10@2500": all10, "b256@3500-4000": b_ng, "wg0@3250-3750": wg0, "d96@2250-2750": d96,
          "vb15@2500-3000": vb, "b256+wg0+d96+vb15": cat(b_ng, wg0, d96, vb),
          "all10+b256+wg0+d96+vb15": cat(all10, b_ng, wg0, d96, vb)}
    G = {"sh35x4@1000": sh35, "b256@3750-4000": b_g, "sh35x4+b256": cat(sh35, b_g),
         "tau07@2500-3000": t07, "sh35x4+b256+tau07": cat(sh35, b_g, t07)}
    e = R.ev()
    ng = (e.track == "no_gender").to_numpy()
    ref = np.where(ng, all10.mean(0), sh35.mean(0))
    rows = []
    for kn, n in NG.items():
        for kg, g in G.items():
            rows.append({"ng": kn, "g": kg, "n_ng": len(n), "n_g": len(g),
                         **R.reading(np.where(ng, n.mean(0), g.mean(0)), ref)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    df.to_csv(HERE / "pertrack3.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
