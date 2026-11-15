"""PLAN_B arm reader (P1-P4; written 2026-11-15 15:00 before any P1 arm was read). Eval estimator, not CodaBench.
An arm = a 6-seed full run with train.snap_eval (heads every 250 steps). Per step: the 6-head bag reading; then the
3-point moving average over steps (the readout; never a point minimum). Each arm vs the reference arm (default p1ref)
at the same step and at the reference's best smoothed step. Also the mean single-head est (seed distribution).
usage: read_arms.py ARM_SUFFIX... [--ref p1ref] [--out name]   (ARM_SUFFIX: run = p2r1_sg_al618_mav2_snap_<suf>_full)"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import selsplit as SL  # noqa: E402

HEADS = R.REPO / "tailor_data" / "work" / "v15" / "heads"
B = "p2r1_sg_al618_mav2_snap"


def arm(suf: str) -> dict[int, np.ndarray]:
    d = HEADS / f"{B}_{suf}_full"
    by: dict[int, list] = {}
    for f in d.glob("*.npy"):
        s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
        by.setdefault(t, []).append(np.load(f).astype(np.float64))
    return {t: np.stack(v) for t, v in sorted(by.items()) if len(v) >= 6}


def curve(H: dict[int, np.ndarray], ev) -> pd.DataFrame:
    rows = []
    for t, h in H.items():
        c = ev.cells(h.mean(0))
        single = np.mean([ev.cells(x).mean() for x in h])
        rows.append({"step": t, "est": c.mean(), "ng": c[:2].mean(), "g": c[2:].mean(), "head_mean": single})
    df = pd.DataFrame(rows).set_index("step")
    for c in ("est", "ng", "g", "head_mean"):
        df[c + "_sm"] = df[c].rolling(3, center=True, min_periods=2).mean()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--ref", default="p1ref")
    ap.add_argument("--out", default="arms")
    a = ap.parse_args()
    e = R.ev()
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    ev = SL.Ev(masks, e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int))  # mean of both label sets
    ref = curve(arm(a.ref), ev)
    t_ref = int(ref.est_sm.idxmin())
    rows, curves = [], {}
    for s in [a.ref] + [x for x in a.arms if x != a.ref]:
        H = arm(s)
        if not H:
            print(f"{s}: no heads yet")
            continue
        c = curve(H, ev)
        curves[s] = c
        tb = int(c.est_sm.idxmin())
        common = c.index.intersection(ref.index)
        dd = (c.est_sm - ref.est_sm).loc[common]
        rows.append({"arm": s, "steps": f"{c.index.min()}-{c.index.max()}", "best_sm_step": tb,
                     "best_sm": c.est_sm.min(), "d_best_vs_ref_best": c.est_sm.min() - ref.est_sm.min(),
                     "ng_best_sm": c.ng_sm.min(), "ng_step": int(c.ng_sm.idxmin()), "g_best_sm": c.g_sm.min(),
                     "g_step": int(c.g_sm.idxmin()), "at_ref_step": c.est_sm.get(t_ref, np.nan),
                     "final": c.est.iloc[-1], "mean_d_over_steps": dd.mean(), "head_mean_best": c.head_mean_sm.min()})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"(both label sets averaged; ref {a.ref}, best smoothed step {t_ref})")
    print(df.round(2).to_string(index=False))
    wide = pd.DataFrame({s: c.est_sm for s, c in curves.items()})
    print("\nsmoothed bag est per step:\n", wide.round(2).to_string())
    df.to_csv(HERE / f"{a.out}.csv", index=False)
    wide.to_csv(HERE / f"{a.out}_curves.csv")


if __name__ == "__main__":
    main()
