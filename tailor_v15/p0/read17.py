"""Composite reading of the sel17 picks vs cand_c15c_sel8 (eval estimator, not CodaBench)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, harvest_sel as H
e = R.ev(); ng = (e.track == "no_gender").to_numpy()
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
old = pd.read_csv(HERE / "harvest_pick.csv"); old = old[old.k == 8]
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
ref = np.where(ng, bag(old, "no_gender"), bag(old, "gender"))
pk = pd.read_csv(HERE / "sel17_pick.csv")
rows = [{"cand": "cand_c15c_sel8", **R.reading(ref, ref)}]
for k in (6, 8, 10, 12):
    d = pk[pk["rank"] <= k]
    rows.append({"cand": f"sel17 k{k}", **R.reading(np.where(ng, bag(d, "no_gender"), bag(d, "gender")), ref)})
    rows.append({"cand": f"  g only k{k}", **R.reading(np.where(ng, ref, bag(d, "gender")), ref)})
    rows.append({"cand": f"  ng only k{k}", **R.reading(np.where(ng, bag(d, "no_gender"), ref), ref)})
pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(2).to_string(index=False))
