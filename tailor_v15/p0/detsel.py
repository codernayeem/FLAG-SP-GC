"""11-18 (USER: seed and recipe choice must not look random; keep the eval score; dev nice to have): deterministic
seed rules at the validation steps (no_gender 1000, gender 1500), current cues; recipes (recipes17.csv) merged
over seed ranges. A member = one recipe with a FIXED seed set (S6: seeds 0-5, S1: seed 0, S12: seeds 0-11).
Recipe choice: all recipes, or greedy over recipe bags on the eval estimator (not CodaBench). -> detsel.csv"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0])
import os
FAM = os.environ.get("FAMILY") == "1"  # 11-18: only the factorial family (grid18.csv)
rc = pd.read_csv(HERE / "recipes17.csv").dropna(subset=["recipe"]).set_index("run").recipe
if FAM:
    g18 = pd.read_csv(HERE / "grid18.csv").fillna("")
    fam = set(g18.exists[g18.exists != ""]) | set(g18.name)
    rc = rc[rc.isin(fam)]
SUF = "_fam" if FAM else ""
skip = ("sel_", "_t2750", "late55", "smoke")
STEP = {"no_gender": 1000, "gender": 1500}
heads = {}  # (recipe, track) -> {seed: array}
for d in sorted(H.HEADS.iterdir()):
    if any(s in d.name for s in skip) or d.name not in rc.index:
        continue
    for tk, t in STEP.items():
        for f in d.glob(f"seed*_step{t}.npy"):
            s = int(re.match(r"seed(\d+)", f.stem).group(1))
            heads.setdefault((rc[d.name], tk), {}).setdefault(s, f)
RULES = {"S1": range(1)} if FAM else {"S1": range(1), "S6": range(6), "S12": range(12)}
rows, picks = [], {}
for rn, seeds in RULES.items():
    for tk, ci in (("no_gender", [0, 1]), ("gender", [2, 3])):
        recs = sorted(r for (r, t), v in heads.items() if t == tk and all(s in v for s in seeds))
        B = np.stack([np.mean([np.load(heads[r, tk][s]).astype(np.float64) for s in seeds], 0) + add for r in recs])
        rows.append({"rule": rn, "sel": "all", "track": tk, "k": len(recs), "eer": ev.cells(B.mean(0))[ci].mean()})
        path = SL.greedy(ev, B, list(range(len(B))), ci, min(12, len(B)))
        for k in range(1, len(path) + 1):
            rows.append({"rule": rn, "sel": "greedy", "track": tk, "k": k, "eer": ev.cells(B[path[k - 1]].mean(0))[ci].mean()})
            picks[rn, tk, k] = [recs[i] for i in path[k - 1]]
        print(rn, tk, len(recs), "recipes", flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / f"detsel{SUF}.csv", index=False)
pd.to_pickle(picks, HERE / f"detsel_picks{SUF}.pkl")
pd.set_option("display.width", 250)
print(df.pivot_table(index=["sel", "k"], columns=["rule", "track"], values="eer").round(2).to_string())
