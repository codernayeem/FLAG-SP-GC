"""P3 -> per-track plain bags (2026-11-15 17:25, combos listed here before reading). Eval estimator, not CodaBench.
Adds the accepted P3 arms (Hindi 0.5 / 0.7 early, VoxBlink2 0.15) to the P0a per-track composition. Plain head means,
no seed selection; reference = cand_c15a_pt composition (ng all10 @2500, g sh35x4 @1000 = 15.92)."""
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
    P = {s: RA.arm(s) for s in ("p3sh50", "p3sh70", "p3vb15")}
    cat = lambda *a: np.concatenate(a, 0)
    all10 = X[(not55 & (meta.step == 2500)).to_numpy()]
    sh35 = X[(sh & (meta.step == 1000)).to_numpy()]
    vb = lambda *t: cat(*[P["p3vb15"][x] for x in t])
    s50 = lambda *t: cat(*[P["p3sh50"][x] for x in t])
    s70 = lambda *t: cat(*[P["p3sh70"][x] for x in t])
    NG = {"all10@2500": all10, "vb15@2750": vb(2750), "vb15@2500-3000": vb(2500, 2750, 3000),
          "all10@2500+vb15@2750": cat(all10, vb(2750)), "all10@2500+vb15@2500-3000": cat(all10, vb(2500, 2750, 3000))}
    G = {"sh35x4@1000": sh35, "sh50@1250": s50(1250), "sh50@1000-1500": s50(1000, 1250, 1500),
         "sh35x4@1000+sh50@1250": cat(sh35, s50(1250)), "sh35x4@1000+sh50@1000-1500": cat(sh35, s50(1000, 1250, 1500)),
         "sh35x4@1000+sh50,sh70@1250": cat(sh35, s50(1250), s70(1250)),
         "sh35x4@1000+vb15@2750": cat(sh35, vb(2750))}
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
    df.to_csv(HERE / "pertrack2.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
