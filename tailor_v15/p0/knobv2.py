"""11-18 PRE-REGISTERED (written 04:35, before chain_m18 finished): validation choice on the IMPORTANT knobs only
(knobs18.py: batch, dim, VoxBlink2 share). lr = 1e-3 and MAV v2 = .15 (base values; no effect on eval) are fixed ->
12 models (2 batch x 2 dim x 3 VoxBlink2), seed 0, step 1000. V2 = v2k10 track score of the fold reruns.
  R1  per track, each important knob set to its V2-best level (main effect over the 12) -> one model per track
  R2  per track, greedy over the 12 on V2, k at the V2 minimum
Members = full-data seed-0 models at step 1000; eval estimator read AFTERWARDS (reporting only, not CodaBench)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0]); HERE = Path(__file__).resolve().parent
import valfold as VF
PRE = "p2r1_sg_al618_mav2_snap_"; T = 1000
same2, agr2, track2, vscore = VF.setup("v2k10")
vcue = {"no_gender": (0.06 - 0.09) * same2 + (0.01 - 0.06) * agr2, "gender": 0.0 * same2}
m = pd.read_csv(HERE / "mix18.csv").fillna(""); rc = pd.read_csv(HERE / "recipes17.csv")
m = m[(m.lr == 0.001) & (m.mav == 0.15)].reset_index(drop=True)
def full(rec):
    for run in sorted(rc[rc.recipe == rec].run):
        f = H.HEADS / run / f"seed0_step{T}.npy"
        if f.exists(): return np.load(f).astype(np.float64) + add
V = {r.name: np.load(VF.VAL / f"{PRE}{r.fold}_full" / f"v2k10_seed0_step{T}.npy").astype(np.float64) for r in m.itertuples()}
X = {r.name: full(r.exists or r.name) for r in m.itertuples()}
print(len(m), "models (lr 1e-3, MAV v2 .15)")
S, rep = {}, []
for tk, ci in (("no_gender", [0, 1]), ("gender", [2, 3])):
    m[f"v2_{tk}"] = [vscore(V[n] + vcue[tk], tk) for n in m.name]; m[f"eval_{tk}"] = [ev.cells(X[n])[ci].mean() for n in m.name]
    lv = {k: m.groupby(k)[f"v2_{tk}"].mean().idxmin() for k in ("batch", "dim", "vb")}
    r1 = m[(m.batch == lv["batch"]) & (m.dim == lv["dim"]) & (m.vb == lv["vb"])].name.iloc[0]
    ch, path = [], []
    for k in range(1, len(m) + 1):
        b = min((n for n in m.name if n not in ch), key=lambda n: vscore(np.mean([V[x] for x in ch + [n]], 0) + vcue[tk], tk)); ch.append(b)
        path.append((vscore(np.mean([V[x] for x in ch], 0) + vcue[tk], tk), list(ch)))
    r2 = min(path, key=lambda p: p[0])[1]
    S[tk] = {"R1": [r1], "R2": r2}
    rep.append((tk, lv, r1, ev.cells(X[r1])[ci].mean(), r2, ev.cells(np.mean([X[x] for x in r2], 0))[ci].mean()))
pd.set_option("display.width", 250)
print(m[["name", "batch", "dim", "vb", "v2_no_gender", "eval_no_gender", "v2_gender", "eval_gender"]].round(2).to_string(index=False))
for tk, lv, r1, e1, r2, e2 in rep:
    print(f"{tk}: V2 levels {lv} -> R1 {r1} eval {e1:.2f} | R2 {len(r2)} models {r2} eval {e2:.2f}")
for rule in ("R1", "R2"):
    out = np.where(ng, np.mean([X[x] for x in S["no_gender"][rule]], 0), np.mean([X[x] for x in S["gender"][rule]], 0))
    print(rule, "system:", {k: round(float(v), 2) for k, v in R.reading(out, out).items() if k in ("ng_en", "ng_bn", "g_en", "g_bn", "est", "est_t65")})
