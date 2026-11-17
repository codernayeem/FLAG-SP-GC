"""PLAN_V (11-17): regret on the eval estimator (not CodaBench) of step / cue choices.
Truth = p0/valgrid_eval.csv. A choice rule maps (recipe, track) -> (step, wg, wa); regret = eval EER at the choice
minus the eval-best EER of that recipe and track (joint over step and cues). Overall = mean of the two tracks.
Rules: fixed defaults, and argmin on any validation table with the same schema (valgrid_<V>.csv), for the step
alone, the cues alone, or both. usage: valregret.py [V ...]   (e.g. dev)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import os
T = pd.read_csv(HERE / f"valgrid_{os.environ.get('TRUTH', 'eval')}.csv")
for _v in sys.argv[1:]:  # compare on the recipes every validation table has
    T = T[T.recipe.isin(pd.read_csv(HERE / f"valgrid_{_v}.csv").recipe.unique())]
T["wg"] = T.wg.fillna(-1)
KEY = ["recipe", "track", "step", "wg", "wa"]
best = T.groupby(["recipe", "track"]).eer.min().rename("best")
CUE0 = {"no_gender": (0.06, 0.01), "gender": (-1, 0.0)}  # current systems (c17g weights)
final = T.groupby("recipe").step.max()


def look(ch):  # ch: DataFrame recipe, track, step, wg, wa -> regret per row
    m = ch.merge(T, on=KEY, how="left").join(best, on=["recipe", "track"])
    assert m.eer.notna().all(), m[m.eer.isna()].head()
    return m.assign(regret=m.eer - m.best)


def fixed(step_fn, cue_fn):
    rows = []
    for (r, tr), _ in best.items():
        st = step_fn(r, tr)
        wg, wa = cue_fn(r, tr, st)
        rows.append((r, tr, st, wg, wa))
    return pd.DataFrame(rows, columns=KEY)


def argmin_on(V, r, tr, st=None, cues=None):
    v = V[(V.recipe == r) & (V.track == tr)]
    if st is not None:
        v = v[v.step == st]
    if cues is not None:
        v = v[(v.wg == cues[0]) & (np.isclose(v.wa, cues[1]))]
    b = v.loc[v.eer.idxmin()]
    return int(b.step), b.wg, b.wa


def report(name, ch):
    m = look(ch)
    per = m.pivot_table(index="recipe", columns="track", values="regret")
    out = {"rule": name, "regret_ng": per.no_gender.mean(), "regret_g": per.gender.mean(),
           "regret": per.mean(axis=1).mean(), "worst": m.regret.max()}
    return out


rows = []
nearest = lambda r, s: int(T[T.recipe == r].step.unique()[np.abs(T[T.recipe == r].step.unique() - s).argmin()])
rows.append(report("final step, current cues", fixed(lambda r, tr: int(final[r]), lambda r, tr, st: CUE0[tr])))
for s in (1000, 1500, 2000, 2500):
    rows.append(report(f"step {s} both tracks, current cues", fixed(lambda r, tr: nearest(r, s), lambda r, tr, st: CUE0[tr])))
rows.append(report("eval-best step, current cues (cue regret 0 floor)",
                   fixed(lambda r, tr: argmin_on(T, r, tr, cues=CUE0[tr])[0], lambda r, tr, st: CUE0[tr])))
rows.append(report("final step, eval-best cues", fixed(lambda r, tr: int(final[r]), lambda r, tr, st: argmin_on(T, r, tr, st=st)[1:])))
for vname in sys.argv[1:]:
    V = pd.read_csv(HERE / f"valgrid_{vname}.csv"); V["wg"] = V.wg.fillna(-1)
    V = V.merge(T[["recipe", "step"]].drop_duplicates(), on=["recipe", "step"])  # steps with eval truth only
    rows.append(report(f"{vname}: step, current cues", fixed(lambda r, tr: argmin_on(V, r, tr, cues=CUE0[tr])[0], lambda r, tr, st: CUE0[tr])))
    rows.append(report(f"{vname}: cues at eval-best step", fixed(lambda r, tr: argmin_on(T, r, tr)[0], lambda r, tr, st: argmin_on(V, r, tr, st=st)[1:])))
    rows.append(report(f"{vname}: step + cues jointly", fixed(lambda r, tr: argmin_on(V, r, tr)[0], lambda r, tr, st: argmin_on(V, r, tr)[1:])))
    # one cue setting for all recipes (the final system has one rule): pooled argmin of the mean over recipes
    pool = V.groupby(["track", "wg", "wa"]).eer.mean().reset_index()
    pc = {tr: tuple(pool[pool.track == tr].sort_values("eer").iloc[0][["wg", "wa"]]) for tr in ("no_gender", "gender")}
    rows.append(report(f"{vname}: step + one pooled cue setting {pc}", fixed(lambda r, tr: argmin_on(V, r, tr, cues=pc[tr])[0], lambda r, tr, st: pc[tr])))
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
print(pd.DataFrame(rows).round(3).to_string(index=False))
