"""Reproduction check for the retrained harvest picks (2026-11-16 00:20): each retrained head (heads/<sel run>/
seed<s>_step<T>.npy, written by snap_eval during the retrain) must equal the cached harvest head it was picked from.
Also checks the weight file exists. Prints max |diff| per pick; exit 1 if any > 1e-5 or missing. usage: check_sel.py [k]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
HEADS, SNAPS = REPO / "tailor_data/work/v15/heads", REPO / "tailor_data/work/v15/snaps"
B = "p2r1_sg_al618_mav2_snap"
k = int(sys.argv[1]) if len(sys.argv) > 1 else 12
pk = pd.read_csv(HERE / "harvest_pick.csv")
bad = 0
for r in pk[pk.k == k].itertuples():
    rec = r.recipe.removeprefix("p4").removeprefix("h") if r.recipe in ("p4b256d96", "hb256d96") else r.recipe
    sel = f"{B}_sel_{rec}_s{r.seed}_full"
    a, b = HEADS / r.run / f"seed{r.seed}_step{r.step}.npy", HEADS / sel / f"seed{r.seed}_step{r.step}.npy"
    w = SNAPS / sel / f"seed{r.seed}_step{r.step}.pt"
    if not b.exists() or not w.exists():
        print(f"MISSING {sel} step {r.step} (head {b.exists()}, weights {w.exists()})")
        bad += 1
        continue
    d = float(np.abs(np.load(a).astype(np.float64) - np.load(b).astype(np.float64)).max())
    bad += d > 1e-5
    print(f"{r.track:9s} {sel} step {r.step}: max|diff| {d:.2e}")
print("ALL REPRODUCED" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
