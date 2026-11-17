"""11-17: all cue weights at the CURRENT recipe's training-CV optimum (agecv17 / ngcv17): age gender 0.02, age
no_gender 0.06 (unchanged), gender_agree no_gender 0.30 (cache heads: age g 0, gender 0.09). Same picks vs re-pick with
the cues applied to every head (sel17 rule). Eval estimator, not CodaBench."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H, probe17 as P
from tv1 import data as D, split as SP, attrs as A
from tv2 import evallists as EL
e = R.ev(); ng = (e.track == "no_gender").to_numpy()
p = EL.pairs("eval"); n = len(p); src = np.array(["lists_eval"] * n)
pf, pv = D.p_male("face", src, p.face_sha1.to_numpy()), D.p_male("voice", src, p.voice_sha1.to_numpy())
same = pf * pv + (1 - pf) * (1 - pv)
agr = A.age_agreement(src, p.face_sha1.to_numpy(), src, p.voice_sha1.to_numpy(), A.age_calibration(SP.holdout_ids(0, None)))
add = np.where(ng, (0.30 - 0.09) * same, 0.02 * agr)
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
old = pd.read_csv(HERE / "harvest_pick.csv"); old = old[old.k == 8]
ref = np.where(ng, bag(old, "no_gender"), bag(old, "gender"))
pk = pd.read_csv(HERE / "sel17_pick.csv")
masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
ev = SL.Ev(masks, e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int))
m, X = P.load_all(250, 4000); Xa = X + add[None]
rows = [{"cand": "c15c (current cues)", **R.reading(ref, ref)}, {"cand": "c15c + CV cues", **R.reading(ref + add, ref)}]
for k in (8, 12):
    d = pk[pk["rank"] <= k]; s = np.where(ng, bag(d, "no_gender"), bag(d, "gender"))
    rows += [{"cand": f"sel17 k{k} (current cues)", **R.reading(s, ref)}, {"cand": f"sel17 k{k} + CV cues", **R.reading(s + add, ref)}]
    gi, gt = H.pick(ev, m, Xa, [2, 3], k); ni, nt = H.pick(ev, m, Xa, [0, 1], k)
    rows.append({"cand": f"re-pick k{k} with CV cues", **R.reading(np.where(ng, Xa[ni].mean(0), Xa[gi].mean(0)), ref)})
    pd.concat([gt.assign(track="gender", rank=range(1, k + 1)), nt.assign(track="no_gender", rank=range(1, k + 1))]).to_csv(HERE / f"cvcue17_pick_k{k}.csv", index=False)
pd.set_option("display.width", 250); df = pd.DataFrame(rows); print(df.round(2).to_string(index=False)); df.to_csv(HERE / "cvcue17.csv", index=False)
