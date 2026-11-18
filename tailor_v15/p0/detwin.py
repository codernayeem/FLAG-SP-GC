"""11-18: snapshot ensembles of seed-0 members (deterministic): each member = mean of its heads over a fixed step window
around the validation step (ng 1000, g 1500); recipes greedy on the eval estimator (not CodaBench), current cues.
-> detwin.csv"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0])
rc = pd.read_csv(HERE / "recipes17.csv")
rc = rc[~rc.run.str.contains("sel_|_t2750|late55|smoke") & ~rc.run.str.contains(r"_[gq]\d+_full$")]
ES = {"no_gender": 1000, "gender": 1500}
WIN = {"es": [0], "pm250": [-250, 0, 250], "pm500": [-500, 0, 500], "m500": [-500, -250, 0], "p500": [0, 250, 500],
       "pm500s250": [-500, -250, 0, 250, 500], "upto": None}
runs = {r: sorted(g.run) for r, g in rc.groupby("recipe")}
def head(rec, t):
    for x in runs[rec]:
        f = H.HEADS / x / f"seed0_step{t}.npy"
        if f.exists():
            return np.load(f).astype(np.float64)
rows, best = [], {}
for wn, off in WIN.items():
    for tk, ci in (("no_gender", [0, 1]), ("gender", [2, 3])):
        st = list(range(500, ES[tk] + 1, 250)) if off is None else [ES[tk] + o for o in off]
        recs, B = [], []
        for r in runs:
            hs = [head(r, t) for t in st]
            if all(h is not None for h in hs):
                recs.append(r); B.append(np.mean(hs, 0) + add)
        B = np.stack(B)
        path = SL.greedy(ev, B, list(range(len(B))), ci, 8)
        for k in range(1, 9):
            rows.append({"win": wn, "track": tk, "k": k, "n": len(recs), "eer": ev.cells(B[path[k - 1]].mean(0))[ci].mean(), "recipes": ",".join(recs[i] for i in path[k - 1])})
    print(wn, flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / "detwin.csv", index=False)
pd.set_option("display.width", 250)
print(df.pivot_table(index="k", columns=["win", "track"], values="eer").round(2).to_string())
b = df.groupby(["win", "track"]).eer.min().unstack(); b["est"] = b.mean(1); b["est_k4"] = df[df.k == 4].pivot_table(index="win", columns="track", values="eer").mean(1)
print(b.round(2).to_string())
