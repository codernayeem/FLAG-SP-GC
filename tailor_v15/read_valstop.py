"""Indicator-based early stopping reader (11-15 05:45; USER: "Why not early stopping based on some indicator?", "Go").
Input: held-out-identity CV (TRAINING data only) every 250 steps of the fold runs k1-k4 x 3 seeds (chain_valstop.sh,
train.snap_save=false). The stopping step is picked from that curve alone. Rules, PRE-REGISTERED before any curve:
  R1  argmin of the mean CV curve (12 fold-seed runs) per recipe            (primary)
  R2  argmin of the 3-point moving average of that curve (less noise)
  R3  patience 2: the first check t whose CV is not beaten by more than 0.05 in the next 2 checks (500 steps)
  POOL one step for all recipes: argmin of the mean over recipes of the mean CV curves
The eval estimator is read afterwards, only at the picked step (full runs, read by read_combo / read_snap).
usage: read_valstop.py [recipe ...]   (default: the four vs_* recipes)"""
import json
import sys

import numpy as np
import pandas as pd

import read as R

SNAP = R.REPO / "tailor_data" / "work" / "v15" / "snaps"
B = "p2r1_sg_al618"
RECIPES = ["vs_base", "vs_sh35d128lr05", "vs_lr03", "vs_d128lr05"]


def curve(rec: str) -> pd.DataFrame:
    rows = []
    for k in (1, 2, 3, 4):
        for j in sorted((SNAP / f"{B}_{rec}_k{k}").glob("cv_seed*.json")):
            for t, v in json.loads(j.read_text()).items():
                rows.append({"k": k, "seed": j.stem, "step": int(t), "cv": v["cv_overall"]})
    return pd.DataFrame(rows)


def rules(m: pd.Series) -> dict:
    sm = m.rolling(3, center=True, min_periods=2).mean()
    r3 = None
    v = m.values
    for i in range(len(v)):
        nxt = v[i + 1:i + 3]
        if len(nxt) == 2 and (v[i] - nxt.min()) <= 0.05:
            r3 = int(m.index[i])
            break
    return {"R1": int(m.idxmin()), "R2": int(sm.idxmin()), "R3": r3}


def main():
    recs = sys.argv[1:] or RECIPES
    means, out = {}, []
    for r in recs:
        c = curve(r)
        if c.empty:
            print(f"{r}: no CV yet")
            continue
        n = c.groupby("step").size()
        full = n[n == n.max()].index
        g = c[c.step.isin(full)].groupby("step").cv
        m, se = g.mean(), g.std() / np.sqrt(g.size())
        means[r] = m
        # paired: each fold-seed run vs its own final weights (fold difficulty cancels)
        cc = c[c.step.isin(full)].pivot_table(index=["k", "seed"], columns="step", values="cv")
        dd = cc.sub(cc[cc.columns.max()], axis=0)
        print(f"\n{r}: {int(n.max())} fold-seed runs\n" + pd.DataFrame(
            {"cv": m, "se": se, "d_vs_final": dd.mean(), "se_paired": dd.std() / np.sqrt(len(dd))}).round(2).T.to_string())
        out.append({"recipe": r, "runs": int(n.max()), **rules(m), "cv_min": round(m.min(), 2),
                    "cv_2500": round(m.get(2500, np.nan), 2), "cv_4000": round(m.get(4000, np.nan), 2)})
    if means:
        pooled = pd.concat(means, axis=1).dropna().mean(1)
        print("\npooled mean CV per step:", pooled.round(2).to_dict(), "-> POOL step", int(pooled.idxmin()))
        df = pd.DataFrame(out)
        print("\n" + df.to_string(index=False))
        df.to_csv(R.HERE / "valstop.csv", index=False)


if __name__ == "__main__":
    main()
