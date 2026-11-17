"""11-17 (USER: Rule 12 fix, try the age cue CV optimum 0.06 on BOTH tracks). Eval estimator, not CodaBench.
The cue is additive and model-independent (tv1.score.Scorer.age: s + w * agr), so a head with the cue on gender lists =
cached head + 0.06 * agr on gender pairs. Reads: same picks (c15c, sel17 k8/k12) with the cue, and a re-pick (sel17 rule)
with the cue added to every head before selection."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H, probe17 as P
from tv1 import split as SP, attrs as A
from tv2 import evallists as EL

e = R.ev(); ng = (e.track == "no_gender").to_numpy(); g = ~ng
ev_p = EL.pairs("eval")
assert (ev_p.pair_id.to_numpy() == e.pair_id.to_numpy()).all() and (ev_p.track.to_numpy() == e.track.to_numpy()).all()
calib = A.age_calibration(SP.holdout_ids(0, None))
n = len(ev_p); src = np.array(["lists_eval"] * n)
agr = A.age_agreement(src, ev_p.face_sha1.to_numpy(), src, ev_p.voice_sha1.to_numpy(), calib)
WG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.06
add = np.where(g, WG * agr, 0.0)
print(f"calib {calib}, agr mean {agr.mean():.3f} nan {np.isnan(agr).sum()}")
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
old = pd.read_csv(HERE / "harvest_pick.csv"); old = old[old.k == 8]
ref = np.where(ng, bag(old, "no_gender"), bag(old, "gender"))
pk = pd.read_csv(HERE / "sel17_pick.csv")
rows = [{"cand": "c15c_sel8 (age g 0)", **R.reading(ref, ref)}, {"cand": "c15c_sel8 + age g 0.06", **R.reading(ref + add, ref)}]
for k in (8, 12):
    d = pk[pk["rank"] <= k]; s = np.where(ng, bag(d, "no_gender"), bag(d, "gender"))
    rows += [{"cand": f"sel17 k{k} (age g 0)", **R.reading(s, ref)}, {"cand": f"sel17 k{k} + age g 0.06", **R.reading(s + add, ref)}]
masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
ev = SL.Ev(masks, e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int))
m, X = P.load_all(250, 4000)
Xa = X + add[None]
for k in (8, 12):
    i, t = H.pick(ev, m, Xa, [2, 3], k)
    d = pk[pk["rank"] <= k]
    s = np.where(ng, bag(d, "no_gender"), Xa[i].mean(0))
    rows.append({"cand": f"re-pick gender with cue k{k}", **R.reading(s, ref)})
    t.assign(k=k).to_csv(HERE / f"age17_w{WG}_gpick_k{k}.csv", index=False)
    print(f"k{k} gender re-pick overlap with sel17: {len(set(zip(t.run, t.seed, t.step)) & set(zip(d[d.track=='gender'].run, d[d.track=='gender'].seed, d[d.track=='gender'].step)))}/{k}")
pd.set_option("display.width", 250); df = pd.DataFrame(rows); print(df.round(2).to_string(index=False)); df.to_csv(HERE / f"age17_w{WG}.csv", index=False)
