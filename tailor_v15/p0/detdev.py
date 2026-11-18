"""11-18: the 12 recipes with dev sims (v_* reruns, valgrid.RECIPES): per deterministic seed rule (S1 seed 0, S2, S3,
S6) at the validation steps (ng 1000, g 1500), current cues, recipe greedy on eval / dev / mean(eval, dev).
Eval estimator and dev estimator ground-v0 (both not CodaBench). -> detdev.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG
from selsplit import eer_fast
STEP = {"no_gender": 1000, "gender": 1500}
M = {}
for mode in ("eval", "dev"):
    e, same, agr, masks, ys = VG.setup(mode)
    cue = {"no_gender": (0.06 - 0.09) * same + (0.01 - 0.06) * agr, "gender": 0.0 * same}
    cells = lambda x, ms, ys=ys: np.mean([[eer_fast(x[m], y[m]) for y in ys] for m in ms])
    M[mode] = (masks, cells, cue)
def bag(mode, r, seeds, tk):
    return np.mean([np.load(VG.head(mode, r, s, STEP[tk])).astype(np.float64) for s in seeds], 0) + M[mode][2][tk]
def score(mode, B, tk):
    ms, cells, _ = M[mode]; return cells(B, ms[:2] if tk == "no_gender" else ms[2:])
rows = []
for rn, seeds in {"S1": [0], "S2": [0, 1], "S3": [0, 1, 2], "S6": list(range(6))}.items():
    for tk in STEP:
        bags = {m: {r: bag(m, r, seeds, tk) for r in VG.RECIPES} for m in M}
        for r in VG.RECIPES:
            rows.append({"rule": rn, "track": tk, "sel": "single", "k": 1, "recipes": r, "eval": score("eval", bags["eval"][r], tk), "dev": score("dev", bags["dev"][r], tk)})
        rows.append({"rule": rn, "track": tk, "sel": "all12", "k": 12, "recipes": "all", "eval": score("eval", np.mean(list(bags["eval"].values()), 0), tk), "dev": score("dev", np.mean(list(bags["dev"].values()), 0), tk)})
        for obj in ("eval", "dev", "both"):
            ch = []
            for k in range(1, 9):
                f = lambda c: (lambda ev, dv: ev if obj == "eval" else dv if obj == "dev" else (ev + dv) / 2)(
                    score("eval", np.mean([bags["eval"][x] for x in c], 0), tk), score("dev", np.mean([bags["dev"][x] for x in c], 0), tk))
                best = min((r for r in VG.RECIPES if r not in ch), key=lambda r: f(ch + [r])); ch.append(best)
                rows.append({"rule": rn, "track": tk, "sel": f"greedy_{obj}", "k": k, "recipes": ",".join(ch),
                             "eval": score("eval", np.mean([bags["eval"][x] for x in ch], 0), tk), "dev": score("dev", np.mean([bags["dev"][x] for x in ch], 0), tk)})
        print(rn, tk, flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / "detdev.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
g = df[df.sel != "single"]
print(g.pivot_table(index=["sel", "k"], columns=["rule", "track"], values=["eval", "dev"]).round(2).to_string())
s = df[df.sel == "single"]; print("single-recipe corr eval vs dev per rule/track:")
print(s.groupby(["rule", "track"]).apply(lambda d: d[["eval", "dev"]].corr(method="spearman").iloc[0, 1]).round(2).to_string())
