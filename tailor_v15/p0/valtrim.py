"""11-18 PRE-REGISTERED train-only recipe selection (written before any trimmed fold run finished): per track, the
trimmed candidates (trim18.csv; fold reruns vf<name>, seed 0) are scored on V2 v2k10 (track score) at the validation
step (ng 1000, g 1500), current cues. Rule A: greedy forward over candidates on V2, k = argmin of the V2 path.
Rule B: all candidates (no selection). Members = the FULL-data seed-0 model of each chosen recipe; eval estimator and
dev estimator are read afterwards for reporting only (not CodaBench). Writes valtrim.csv, valtrim_pick.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0]); HERE = Path(__file__).resolve().parent
import valfold as VF
VAL = VF.VAL; PRE = "p2r1_sg_al618_mav2_snap_"
STEP = {"no_gender": 1000, "gender": 1500}
same2, agr2, track2, vscore = VF.setup("v2k10")
vcue = {"no_gender": (0.06 - 0.09) * same2 + (0.01 - 0.06) * agr2, "gender": 0.0 * same2}
t = pd.read_csv(HERE / "trim18.csv").fillna("")
full_run = lambda r: PRE + (r.exists or r.name) + "_full"
rows, picks, S = [], [], np.zeros(len(e))
for tk, ci, msk in (("no_gender", [0, 1], ng), ("gender", [2, 3], ~ng)):
    c = [r for r in t[t.track == tk].itertuples() if (VAL / f"{PRE}{r.fold}_full" / f"v2k10_seed0_step{STEP[tk]}.npy").exists()]
    if not c:
        print(tk, "no candidates yet"); continue
    V = {r.name: np.load(VAL / f"{PRE}{r.fold}_full" / f"v2k10_seed0_step{STEP[tk]}.npy").astype(np.float64) + vcue[tk] for r in c}
    X = {r.name: np.load(H.HEADS / full_run(r) / f"seed0_step{STEP[tk]}.npy").astype(np.float64) + add for r in c}
    for r in c:
        rows.append({"track": tk, "rule": "single", "k": 1, "recipes": r.name, "v2": vscore(V[r.name], tk), "eval": ev.cells(X[r.name])[ci].mean()})
    ch, path = [], []
    for k in range(1, len(c) + 1):
        b = min((r.name for r in c if r.name not in ch), key=lambda n: vscore(np.mean([V[x] for x in ch + [n]], 0), tk)); ch.append(b)
        v = vscore(np.mean([V[x] for x in ch], 0), tk); path.append((v, list(ch)))
        rows.append({"track": tk, "rule": "A_greedy", "k": k, "recipes": ",".join(ch), "v2": v, "eval": ev.cells(np.mean([X[x] for x in ch], 0))[ci].mean()})
    rows.append({"track": tk, "rule": "B_all", "k": len(c), "recipes": "all", "v2": vscore(np.mean(list(V.values()), 0), tk), "eval": ev.cells(np.mean(list(X.values()), 0))[ci].mean()})
    best = min(path, key=lambda p: p[0])[1]
    S[msk] = np.mean([X[x] for x in best], 0)[msk]
    for i, n in enumerate(best):
        r = next(x for x in c if x.name == n)
        picks.append({"run": full_run(r), "seed": 0, "step": STEP[tk], "track": tk, "rank": i + 1, "recipe": n,
                      "sel_run": full_run(r).removesuffix("_full") + "_g0_full"})
    print(tk, len(c), "candidates; rule A picks", best, flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / "valtrim.csv", index=False); pd.DataFrame(picks).to_csv(HERE / "valtrim_pick.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(df[df.rule != "single"].round(2).to_string(index=False))
s = df[df.rule == "single"]; print("single-recipe Spearman v2 vs eval:", s.groupby("track").apply(lambda d: d[["v2", "eval"]].corr("spearman").iloc[0, 1]).round(2).to_dict())
print("rule A system (eval estimator, not CodaBench):", {k: round(float(v), 2) for k, v in R.reading(S, S).items() if k in ("ng_en", "ng_bn", "g_en", "g_bn", "est", "est_t65")})
