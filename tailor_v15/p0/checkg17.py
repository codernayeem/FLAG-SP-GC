"""Reproduction check for the greedy (gsel17) retrains: retrained head == cached head, weight file present. exit 1 on failure."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parent.parent
HEADS, SNAPS = REPO / "tailor_data/work/v15/heads", REPO / "tailor_data/work/v15/snaps"
bad = 0
for r in pd.read_csv(HERE / (sys.argv[1] if len(sys.argv) > 1 else "gsel17_pick.csv")).itertuples():
    a, b = HEADS / r.run / f"seed{r.seed}_step{r.step}.npy", HEADS / r.sel_run / f"seed{r.seed}_step{r.step}.npy"
    w = SNAPS / r.sel_run / f"seed{r.seed}_step{r.step}.pt"
    if not b.exists() or not w.exists():
        print(f"MISSING {r.sel_run} {r.step} head={b.exists()} w={w.exists()}"); bad += 1; continue
    d = float(np.abs(np.load(a).astype(np.float64) - np.load(b).astype(np.float64)).max()); bad += d > 1e-5
    print(f"{r.track:9s} {r.rank:2d} {r.sel_run} step {r.step}: max|diff| {d:.2e}")
print("ALL REPRODUCED" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
