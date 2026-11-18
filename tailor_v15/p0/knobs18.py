"""11-18 (USER: which recipe variable matters most?): main effects of the 5 family knobs (batch, dim, VoxBlink2 share,
MAV v2 share, lr; late phase is inert before step 3400) on single seed-0 models at step 1000: eval estimator (not
CodaBench) for all 48 distinct models; V2 (v2k10, fold reruns) where available. Effect = mean(level) - mean(other
level(s)); SE from the per-level spread. Writes knobs18.csv."""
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
def full(rec):
    for run in sorted(rc[rc.recipe == rec].run):
        f = H.HEADS / run / f"seed0_step{T}.npy"
        if f.exists(): return np.load(f).astype(np.float64) + add
rows = []
for r in m.itertuples():
    c = ev.cells(full(r.exists or r.name)); row = {"name": r.name, "batch": r.batch, "dim": r.dim, "vb": r.vb, "mav": r.mav, "lr": r.lr,
                                                 "eval_ng": c[:2].mean(), "eval_g": c[2:].mean()}
    f = VF.VAL / f"{PRE}{r.fold}_full" / f"v2k10_seed0_step{T}.npy"
    if f.exists():
        v = np.load(f).astype(np.float64); row["v2_ng"] = vscore(v + vcue["no_gender"], "no_gender"); row["v2_g"] = vscore(v + vcue["gender"], "gender")
    rows.append(row)
d = pd.DataFrame(rows); d["eval"] = (d.eval_ng + d.eval_g) / 2; d.to_csv(HERE / "knobs18.csv", index=False)
print(len(d), "models;", d.v2_ng.notna().sum(), "with V2")
out = []
for k in ("batch", "dim", "vb", "mav", "lr"):
    for col in ("eval_ng", "eval_g", "eval", "v2_ng", "v2_g"):
        x = d.dropna(subset=[col]); lv = x.groupby(k)[col].agg(["mean", "std", "size"])
        rng_ = lv["mean"].max() - lv["mean"].min(); se = np.sqrt((lv["std"] ** 2 / lv["size"]).mean() * 2)
        out.append({"knob": k, "metric": col, "levels": " / ".join(f"{i}:{v:.2f}" for i, v in lv["mean"].items()), "range": rng_, "se": se, "z": rng_ / se})
o = pd.DataFrame(out)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
for col in ("eval_ng", "eval_g", "eval", "v2_ng", "v2_g"):
    print(f"\n== {col}"); print(o[o.metric == col].sort_values("range", ascending=False).round(2).to_string(index=False))
# two-way: vb x mav on eval
print("\neval (overall) by vb x mav:"); print(d.pivot_table(index="vb", columns="mav", values="eval").round(2).to_string())
print("\neval_g by dim x batch:"); print(d.pivot_table(index="dim", columns="batch", values="eval_g").round(2).to_string())
