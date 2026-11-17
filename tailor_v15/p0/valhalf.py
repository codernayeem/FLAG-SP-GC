"""PLAN_V ceiling check (11-17): can ANY validation set pick the step? Split the eval identities (face clusters, eval
estimator pseudo-identities; not CodaBench) into two random halves; pick step (current cues) and cues (at the half's
best step) on half A, read the regret on half B (truth = B's own grid). Recipe bags = valgrid.py (12 cached recipes).
3 splits x both directions. Writes p0/valhalf.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG  # noqa: E402
from selsplit import eer_fast  # noqa: E402

e, same, agr, masks, ys = VG.setup("eval")
CUE0 = {"no_gender": (0.06, 0.01), "gender": (np.nan, 0.0)}
bags = {}
for r in VG.RECIPES:
    for t in VG.steps_of("eval", r):
        fs = [VG.head("eval", r, s, t) for s in VG.SEEDS]
        if all(f.exists() for f in fs):
            bags[r, t] = np.mean([np.load(f).astype(np.float64) for f in fs], 0)


def table(hm):
    cell = lambda x, m: np.mean([eer_fast(x[m], y[m]) for y in ys])
    rows = []
    for (r, t), S in bags.items():
        for wg in VG.WG:
            for wa in VG.WAN:
                x = S + (wg - 0.09) * same + (wa - 0.06) * agr
                rows.append((r, "no_gender", t, wg, wa, np.mean([cell(x, m & hm) for m in masks[:2]])))
        for wa in VG.WAG:
            rows.append((r, "gender", t, np.nan, wa, np.mean([cell(S + wa * agr, m & hm) for m in masks[2:]])))
    return pd.DataFrame(rows, columns=["recipe", "track", "step", "wg", "wa", "eer"]).fillna({"wg": -1})


def regret(A, B):
    out = []
    for (r, tr), b in B.groupby(["recipe", "track"]):
        a = A[(A.recipe == r) & (A.track == tr)]
        c0 = (-1 if tr == "gender" else 0.06, 0.0 if tr == "gender" else 0.01)
        cur = lambda d: d[(d.wg == c0[0]) & np.isclose(d.wa, c0[1])]
        st = int(cur(a).sort_values("eer").step.iloc[0])
        b_best = b.eer.min()
        step_reg = cur(b)[cur(b).step == st].eer.iloc[0] - b_best
        bst = int(b.sort_values("eer").step.iloc[0])
        ab = a[a.step == bst].sort_values("eer").iloc[0]
        cue_reg = b[(b.step == bst) & (b.wg == ab.wg) & np.isclose(b.wa, ab.wa)].eer.iloc[0] - b_best
        cur_reg = cur(b)[cur(b).step == bst].eer.iloc[0] - b_best
        out.append((r, tr, step_reg, cue_reg, cur_reg))
    return pd.DataFrame(out, columns=["recipe", "track", "step_regret", "cue_regret", "current_cue_regret"])


fc = e.fc.to_numpy()
ids = np.unique(fc)
res = []
for k in range(3):
    rng = np.random.default_rng(100 + k)
    a_ids = set(rng.choice(ids, len(ids) // 2, replace=False))
    hA = np.isin(fc, list(a_ids))
    TA, TB = table(hA), table(~hA)
    for nm, (X, Y) in (("A->B", (TA, TB)), ("B->A", (TB, TA))):
        g = regret(X, Y).assign(split=k, dir=nm)
        res.append(g)
        print(k, nm, g[["step_regret", "cue_regret", "current_cue_regret"]].mean().round(3).to_dict(), flush=True)
df = pd.concat(res)
df.to_csv(HERE / "valhalf.csv", index=False)
print(df.groupby("track")[["step_regret", "cue_regret", "current_cue_regret"]].mean().round(3))
print("overall", df[["step_regret", "cue_regret", "current_cue_regret"]].mean().round(3).to_dict())
