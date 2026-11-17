"""11-17 (USER: steps & cues from validation, members free): greedy forward bag on the eval estimator (not CodaBench)
with the pool RESTRICTED to heads at one validation-chosen step per track (all runs/seeds of the merged pool; cues =
the V2 pooled cues = current cues .06/.01/0). Rows: per fixed step T, greedy per track, k = 6..16.
usage: stepfix.py -> stepfix.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0])  # e, ng, add, masks, y, ev (same cue setup)
m, X = P.load_all(250, 4000); X += add[None]; (HERE / "stepfix_picks").mkdir(exist_ok=True)
fin = m.groupby(["run", "seed"]).step.transform("max")
rules = {f"T{t}": (m.step == t).to_numpy() for t in range(500, 4001, 250)}
rules["final"] = (m.step == fin).to_numpy()
rules["any"] = np.ones(len(m), bool)
rows = []
for nm, sel in rules.items():
    pool = list(np.flatnonzero(sel))
    for tr, ci in (("no_gender", [0, 1]), ("gender", [2, 3])):
        path = SL.greedy(ev, X, pool, ci, 16)
        for k in (4, 6, 8, 10, 12, 16):
            rows.append({"rule": nm, "track": tr, "k": k, "n": len(pool), "eer": ev.cells(X[path[k - 1]].mean(0))[ci].mean()})
            if k in (8, 10, 12):
                m.iloc[path[k - 1]].assign(track=tr, rule=nm, k=k).to_csv(HERE / "stepfix_picks" / f"{nm}_{tr}_k{k}.csv", index=False)
    print(nm, len(pool), flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / "stepfix.csv", index=False)
w = df.pivot_table(index=["rule", "k"], columns="track", values="eer").reset_index()
w["est"] = (w.no_gender + w.gender) / 2
pd.set_option("display.width", 250); print(w.round(2).to_string(index=False))
