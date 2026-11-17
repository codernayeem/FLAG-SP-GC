"""11-17 greedy forward bag selection on the merged pool vs top-k (c17g cues: gender_agree .06, age ng .01) selection on the merged pool (both PCs; eval estimator, not CodaBench). Every cached head gets the c17e cue
weights (age ng .02, age g 0, gender_agree .045; cache heads have .06 / 0 / .09, cues additive). sel17 rule: best step
per (run, seed), top k per track. Compared with cand_c17e_all8_cue. Writes pool17g_pick_k{k}.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H, probe17 as P
from tv1 import data as D, split as SP, attrs as A
from tv2 import evallists as EL
from tv2.system import snapshot


def _calib():  # as the frozen systems: training rows of the members' snapshot (11-17 fix)
    with snapshot({"voxblink2": {"voice": 32326, "face": 32569}}):
        return A.age_calibration(SP.holdout_ids(0, None))


e = R.ev(); ng = (e.track == "no_gender").to_numpy()
p = EL.pairs("eval"); n = len(p); src = np.array(["lists_eval"] * n)
pf, pv = D.p_male("face", src, p.face_sha1.to_numpy()), D.p_male("voice", src, p.voice_sha1.to_numpy())
same = pf * pv + (1 - pf) * (1 - pv)
agr = A.age_agreement(src, p.face_sha1.to_numpy(), src, p.voice_sha1.to_numpy(), _calib())
add = np.where(ng, (0.06 - 0.09) * same + (0.01 - 0.06) * agr, 0.0)
masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
ev = SL.Ev(masks, y, y2)
pk = pd.read_csv(HERE / "sel17_pick.csv")
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
d8 = pk[pk["rank"] <= 8]
ref = np.where(ng, bag(d8, "no_gender"), bag(d8, "gender")) + add
m, X = P.load_all(250, 4000); X += add[None]
print(f"pool: {len(m)} heads, {m.groupby(['run', 'seed']).ngroups} seeds, {m.run.nunique()} runs")

def run(ev, ci, kmax=16):
    return SL.greedy(ev, X, list(range(len(X))), ci, kmax)
gp, npth = run(ev, [2, 3]), run(ev, [0, 1])
rows = [{"cand": "cand_c17g_all8_cue2", **R.reading(ref, ref)}]
for k in (4, 6, 8, 10, 12, 16):
    rows.append({"cand": f"greedy k{k}", **R.reading(np.where(ng, X[npth[k-1]].mean(0), X[gp[k-1]].mean(0)), ref)})
pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(2).to_string(index=False), flush=True)
for k in (8, 12):
    m.iloc[gp[k-1]].assign(track="gender").pipe(lambda a: pd.concat([a, m.iloc[npth[k-1]].assign(track="no_gender")])).to_csv(HERE / f"greedy17_pick_k{k}.csv", index=False)
rng = np.random.default_rng(1171); out = []
for rep in range(5):
    Am = np.zeros(n, bool)
    for mm in masks:
        idx = np.flatnonzero(mm); Am[rng.choice(idx, len(idx) // 2, replace=False)] = True
    eA, eB = SL.Ev([mm & Am for mm in masks], y, y2), SL.Ev([mm & ~Am for mm in masks], y, y2)
    rB = eB.cells(ref).mean()
    g, nn = run(eA, [2, 3], 12), run(eA, [0, 1], 12)
    r = {"rep": rep}
    for k in (6, 8, 12):
        r[f"greedy{k}"] = eB.cells(np.where(ng, X[nn[k-1]].mean(0), X[g[k-1]].mean(0))).mean() - rB
        gi, _ = H.pick(eA, m, X, [2, 3], k); ni, _ = H.pick(eA, m, X, [0, 1], k)
        r[f"top{k}"] = eB.cells(np.where(ng, X[ni].mean(0), X[gi].mean(0))).mean() - rB
    out.append(r); print(r, flush=True)
print("half-split (select on A, read B; vs c17g, which was selected on all pairs, so biased against the new picks):")
print(pd.DataFrame(out).drop(columns="rep").agg(["mean", "std"]).round(2).to_string())
