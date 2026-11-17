"""Eval estimator (not CodaBench) of the no_gender gender-cue weight on the sel17 / c15c bags (cache heads have 0.09)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, harvest_sel as H
from tv1 import data as D
from tv2 import evallists as EL
e = R.ev(); ng = (e.track == "no_gender").to_numpy()
p = EL.pairs("eval"); n = len(p); src = np.array(["lists_eval"] * n)
pf, pv = D.p_male("face", src, p.face_sha1.to_numpy()), D.p_male("voice", src, p.voice_sha1.to_numpy())
same = pf * pv + (1 - pf) * (1 - pv)
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
old = pd.read_csv(HERE / "harvest_pick.csv"); old = old[old.k == 8]
ref = np.where(ng, bag(old, "no_gender"), bag(old, "gender"))
pk = pd.read_csv(HERE / "sel17_pick.csv")
rows = []
for name, s in [("c15c", ref)] + [(f"sel17 k{k}", np.where(ng, bag(pk[pk['rank'] <= k], "no_gender"), bag(pk[pk['rank'] <= k], "gender"))) for k in (8, 12)]:
    for wg in (0.09, 0.12, 0.18, 0.24, 0.3, 0.4):
        rows.append({"cand": name, "wg": wg, **R.reading(s + (wg - 0.09) * same * ng, ref)})
pd.set_option("display.width", 250); print(pd.DataFrame(rows)[["cand", "wg", "ng_en", "ng_bn", "est", "est_t65", "d_ng"]].round(2).to_string(index=False))
