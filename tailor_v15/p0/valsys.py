"""PLAN_V (11-17): what a system scores on the eval estimator (not CodaBench) when its steps and cues come from the
TRAINING-DATA validation set (fold reruns, held-out ids) and are applied to the FULL-data models of the same recipes.
Members = every recipe with a finished fold rerun (full-data models, seeds 0-5, cached eval heads), equal-weight bag
per track. Rules:
  defaults        final step, current cues (gender_agree .06, age ng .01, age g 0)
  v2k10/recipe    per recipe and track the V2 (10 ids per list) argmin step; one pooled V2 cue setting
  v2k10/pooled    one step per track = argmin of the recipe-mean V2 curve; pooled V2 cues
  flag/pooled     one step per track = argmin of the recipe-mean V2 FLAG-group curve; pooled V2 cues
  window          mean of steps 1000-3000 (no step choice); pooled V2 cues
  oracle          per recipe and track the eval-best step and cues (in-sample reference, eval-picked)"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import valfold as VF  # noqa: E402
import valgrid as VG  # noqa: E402
from selsplit import eer_fast  # noqa: E402

e, same, agr, masks, ys = VG.setup("eval")
ng = (e.track == "no_gender").to_numpy()
Vg = pd.read_csv(HERE / "valgrid_v2k10.csv")
Tf = pd.read_csv(HERE / "valgrid_feval.csv")
RECS = sorted(set(Vg.recipe) & set(Tf.recipe))
TE = pd.read_csv(HERE / "valgrid_eval.csv")
CUR = {"no_gender": (0.06, 0.01), "gender": (np.nan, 0.0)}


def cur(d, tk):
    d = d[d.track == tk]
    return d[np.isclose(d.wa, CUR[tk][1]) & ((d.wg == CUR[tk][0]) if tk == "no_gender" else True)]


def bag(r, t):
    t = min(VG.steps_of("eval", r), key=lambda s: abs(s - t))  # nearest cached full-model step
    return np.mean([np.load(VG.head("eval", r, s, t)).astype(np.float64) for s in VG.SEEDS], 0)


def system(steps, cues):  # steps: {(recipe, track): step or list of steps}; cues: {track: (wg, wa)}
    out = np.zeros(len(e))
    for tk, m in (("no_gender", ng), ("gender", ~ng)):
        S = np.mean([np.mean([bag(r, t) for t in np.atleast_1d(steps[r, tk])], 0) for r in RECS], 0)
        wg, wa = cues[tk]
        S = S + ((wg - 0.09) * same + (wa - 0.06) * agr if tk == "no_gender" else wa * agr)
        out[m] = S[m]
    return out


def reading(sim):
    c = [eer_fast(sim[m], ys[0][m]) for m in masks]
    c2 = [eer_fast(sim[m], ys[1][m]) for m in masks]
    return {"ng_en": c[0], "ng_bn": c[1], "g_en": c[2], "g_bn": c[3], "est": np.mean(c), "est_t65": np.mean(c2)}


def pooled_cues(V, steps):
    out = {}
    for tk in ("no_gender", "gender"):
        d = pd.concat([V[(V.recipe == r) & (V.track == tk) & (V.step == steps[r, tk])] for r in RECS])
        b = d.groupby(["wg", "wa"], dropna=False).eer.mean().idxmin()
        out[tk] = b
    return out


fin = {r: max(VG.steps_of("eval", r)) for r in RECS}
rules = {}
rules["defaults"] = ({(r, tk): fin[r] for r in RECS for tk in ("no_gender", "gender")}, CUR)
st = {(r, tk): int(cur(Vg[Vg.recipe == r], tk).sort_values("eer").step.iloc[0]) for r in RECS for tk in ("no_gender", "gender")}
rules["v2k10/recipe"] = (st, pooled_cues(Vg, st))
pst = {tk: int(cur(Vg[Vg.recipe.isin(RECS) & Vg.step.le(4000)], tk).groupby("step").eer.mean().idxmin()) for tk in ("no_gender", "gender")}
st = {(r, tk): pst[tk] for r in RECS for tk in ("no_gender", "gender")}
rules[f"v2k10/pooled {pst}"] = (st, pooled_cues(Vg, st))
# FLAG group of V2 (training data): recipe-mean curve per track
same2, agr2, track2, _ = VF.setup("v2k10")
t2 = pd.read_parquet(VF.VAL / "trials" / "v2k10.parquet")
isf = t2.cell.str.contains("_flag_heard_").to_numpy()
y2 = t2.label.to_numpy().astype(int)
cue2 = np.where(track2 == "no_gender", (0.06 - 0.09) * same2 + (0.01 - 0.06) * agr2, 0.0)
fl = {tk: [np.flatnonzero(t2.cell.to_numpy() == c) for c in np.unique(t2.cell[isf & (track2 == tk)])] for tk in ("no_gender", "gender")}
curve = {tk: {} for tk in fl}
for r in RECS:
    d = VF.VAL / VF.vdir(r)
    for s in sorted({int(f.stem.split("step")[1]) for f in d.glob("v2k10_seed0_step*.npy")}):
        if s > 4000 or not all((d / f"v2k10_seed{k}_step{s}.npy").exists() for k in VG.SEEDS):
            continue
        S = np.mean([np.load(d / f"v2k10_seed{k}_step{s}.npy").astype(np.float64) for k in VG.SEEDS], 0) + cue2
        for tk in fl:
            curve[tk].setdefault(s, []).append(np.mean([eer_fast(S[i], y2[i]) for i in fl[tk]]))
fst = {tk: int(min(curve[tk], key=lambda s: np.mean(curve[tk][s]))) for tk in fl}
st = {(r, tk): fst[tk] for r in RECS for tk in ("no_gender", "gender")}
rules[f"flag/pooled {fst}"] = (st, pooled_cues(Vg, {(r, tk): min(Vg[Vg.recipe == r].step.unique(), key=lambda s: abs(s - fst[tk])) for r in RECS for tk in fl}))
win = {(r, tk): [s for s in VG.steps_of("eval", r) if 1000 <= s <= 3000] for r in RECS for tk in ("no_gender", "gender")}
rules["window 1000-3000"] = (win, pooled_cues(Vg, {(r, tk): 2000 for r in RECS for tk in ("no_gender", "gender")}))
ost, ocue = {}, {}
for r in RECS:
    for tk in ("no_gender", "gender"):
        b = TE[(TE.recipe == r) & (TE.track == tk)].sort_values("eer").iloc[0]
        ost[r, tk] = int(b.step)
rules["oracle (eval-picked steps, current cues)"] = (ost, CUR)
rows = []
for name, (s, c) in rules.items():
    rows.append({"rule": name, "cues": {k: tuple(np.round(v, 3)) for k, v in c.items()}, **reading(system(s, c))})
print(f"members: {len(RECS)} recipes x 6 seeds (full-data models): {RECS}")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(pd.DataFrame(rows).round(2).to_string(index=False))
