"""PLAN_V (11-17): step-window bags instead of one chosen step. Per recipe (12 cached, seeds 0-5), bag = mean over
seeds AND every cached step in [lo, hi]; current cues. Regret vs the recipe's eval-best single step (current cues)
on the eval estimator (not CodaBench), per track. Also fixed single steps for reference."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG
from selsplit import eer_fast
e, same, agr, masks, ys = VG.setup("eval")
cue = lambda S, tk: S + (0.06 - 0.09) * same + (0.01 - 0.06) * agr if tk == "no_gender" else S
cell = lambda x, m: np.mean([eer_fast(x[m], y[m]) for y in ys])
sc = lambda S, tk: np.mean([cell(cue(S, tk), m) for m in (masks[:2] if tk == "no_gender" else masks[2:])])
WIN = [(t, t) for t in (1000, 1500, 2000, 2500)] + [(1000, 2000), (1000, 3000), (750, 2500), (1500, 3000), (1000, 4000), (500, 4000), (2000, 4000)]
rows = []
for r in VG.RECIPES:
    st = [t for t in VG.steps_of("eval", r) if all(VG.head("eval", r, s, t).exists() for s in VG.SEEDS)]
    B = {t: np.mean([np.load(VG.head("eval", r, s, t)).astype(np.float64) for s in VG.SEEDS], 0) for t in st}
    for tk in ("no_gender", "gender"):
        best = min(sc(B[t], tk) for t in st)
        for lo, hi in WIN:
            ts = [t for t in st if lo <= t <= hi] or [min(st, key=lambda t: abs(t - lo))]
            rows.append((r, tk, f"{lo}-{hi}" if lo != hi else f"step {lo}", sc(np.mean([B[t] for t in ts], 0), tk) - best))
    print(r, flush=True)
d = pd.DataFrame(rows, columns=["recipe", "track", "rule", "regret"])
p = d.pivot_table(index="rule", columns="track", values="regret").assign(overall=lambda x: x.mean(axis=1))
w = d.groupby("rule").regret.max().rename("worst")
print(p.join(w).sort_values("overall").round(3).to_string())
d.to_csv(HERE / "valwin.csv", index=False)
