"""11-18 PRE-REGISTERED (written before the remaining fold reruns finished): choose the DATA MIX on the validation
set. 48 distinct family models (mix18.csv), fold reruns seed 0, V2 v2k10 track score at step 1000, current cues.
Per data mix (VoxBlink2 share x MAV v2 share, 6 mixes) the mean V2 score over its 8 models (batch x dim x lr), per
track and overall (mean of the two tracks); main effects of each data knob. Systems (full-data seed-0 models, step
1000, eval estimator read AFTERWARDS for reporting only, not CodaBench):
  S1  all 8 models of the V2-best mix (overall), both tracks
  S2  per track, all 8 models of that track's V2-best mix
Writes mixv2.csv."""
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
m = pd.read_csv(HERE / "mix18.csv").fillna("")
rc = pd.read_csv(HERE / "recipes17.csv")
def full(rec):
    for run in sorted(rc[rc.recipe == rec].run):
        f = H.HEADS / run / f"seed0_step{T}.npy"
        if f.exists():
            return np.load(f).astype(np.float64) + add
rows = []
for r in m.itertuples():
    f = VF.VAL / f"{PRE}{r.fold}_full" / f"v2k10_seed0_step{T}.npy"
    if not f.exists():
        continue
    v = np.load(f).astype(np.float64)
    X = full(r.exists or r.name); c = ev.cells(X)
    rows.append({"name": r.name, "batch": r.batch, "dim": r.dim, "vb": r.vb, "mav": r.mav, "lr": r.lr,
                 "v2_ng": vscore(v + vcue["no_gender"], "no_gender"), "v2_g": vscore(v + vcue["gender"], "gender"),
                 "eval_ng": c[:2].mean(), "eval_g": c[2:].mean()})
d = pd.DataFrame(rows); d["v2"] = (d.v2_ng + d.v2_g) / 2; d["eval"] = (d.eval_ng + d.eval_g) / 2
d.to_csv(HERE / "mixv2.csv", index=False)
print(len(d), "of 48 models have V2 at step", T)
pd.set_option("display.width", 250)
mx = d.groupby(["vb", "mav"])[["v2_ng", "v2_g", "v2", "eval_ng", "eval_g", "eval"]].mean()
mx["n"] = d.groupby(["vb", "mav"]).size()
print("\nper data mix, mean of single models (V2 = validation, eval = eval estimator, reporting only):"); print(mx.round(2).to_string())
for k in ("vb", "mav"):
    print(f"\nmain effect {k}:"); print(d.groupby(k)[["v2_ng", "v2_g", "v2", "eval"]].mean().round(2).to_string())
print("\nmix ranking Spearman V2 vs eval (overall):", round(mx[["v2", "eval"]].corr("spearman").iloc[0, 1], 2))
def ens(sel, tk):
    X = np.mean([full(n) for n in sel], 0); c = ev.cells(X); return c[:2].mean() if tk == "no_gender" else c[2:].mean()
def recname(n):
    r = m[m.name == n].iloc[0]; return r.exists or r.name
best = mx.v2.idxmin(); sel = [recname(n) for n in d[(d.vb == best[0]) & (d.mav == best[1])].name]
s1 = {tk: ens(sel, tk) for tk in ("no_gender", "gender")}
print(f"\nS1 V2-best mix {best} (all {len(sel)} models, both tracks): ng {s1['no_gender']:.2f} g {s1['gender']:.2f} overall {np.mean(list(s1.values())):.2f}")
s2 = {}
for tk, col in (("no_gender", "v2_ng"), ("gender", "v2_g")):
    b = mx[col].idxmin(); s2[tk] = (b, ens([recname(n) for n in d[(d.vb == b[0]) & (d.mav == b[1])].name], tk))
print(f"S2 per-track V2-best mix: ng {s2['no_gender'][0]} {s2['no_gender'][1]:.2f}, g {s2['gender'][0]} {s2['gender'][1]:.2f}, overall {(s2['no_gender'][1] + s2['gender'][1]) / 2:.2f}")
print("\nreference, every mix as an all-8 ensemble (eval est):")
for (vb, mav), _ in mx.iterrows():
    s = [recname(n) for n in d[(d.vb == vb) & (d.mav == mav)].name]
    print(f"  vb {vb} mav {mav}: ng {ens(s, 'no_gender'):.2f} g {ens(s, 'gender'):.2f} overall {(ens(s, 'no_gender') + ens(s, 'gender')) / 2:.2f}")
