"""Per recipe (run): number of seeds cached, and how many of its heads rank in the per-track top 24 of the all pool
(eval estimator, not CodaBench). Used to choose which recipes get more seeds on the second PC."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H, probe17 as P
e = R.ev(); masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
ev = SL.Ev(masks, e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int))
m, X = P.load_all(250, 4000)
out = m.groupby("run").seed.nunique().rename("seeds").to_frame()
for tr, ci in (("g", [2, 3]), ("ng", [0, 1])):
    _, t = H.pick(ev, m, X, ci, 24)
    out[f"top24_{tr}"] = t.run.value_counts()
    sc = np.array([ev.cells(x)[ci].mean() for x in X])
    best = m.assign(sc=sc).groupby(["run", "seed"]).sc.min().groupby("run").mean()
    out[f"meanbest_{tr}"] = best
out = out.fillna(0).sort_values(["top24_g", "top24_ng"], ascending=False)
out.index = out.index.str.replace("p2r1_sg_al618_mav2_snap_", "")
pd.set_option("display.width", 200); print(out.round(2).to_string())
