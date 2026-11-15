"""12-seed check of batch 256 (2026-11-15 20:35). Eval estimator, not CodaBench. Base 12 seeds = p1ref (seeds 0-5) + s6
(seeds 6-11, same recipe, late phase on: identical to nolate up to step 3250); b256 12 seeds = p2b256 + p4b256s6.
Per step on the 500 grid: 12-head bag, single-head mean, and each 6-seed half."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import read_arms as RA  # noqa: E402
import selsplit as SL  # noqa: E402

e = R.ev()
ev = SL.Ev([((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS], e.y.to_numpy().astype(int),
           e.y2.to_numpy().astype(int))
A = {s: RA.arm(s) for s in ("p1ref", "s6", "p1nolate", "p2b256", "p4b256s6")}
rows = []
for t in range(500, 4001, 500):
    r = {"step": t}
    for name, (a, b) in {"base": ("p1ref", "s6"), "b256": ("p2b256", "p4b256s6")}.items():
        h = np.concatenate([A[a][t], A[b][t]])
        r[f"{name}_bag12"] = ev.cells(h.mean(0)).mean()
        r[f"{name}_s0-5"] = ev.cells(A[a][t].mean(0)).mean()
        r[f"{name}_s6-11"] = ev.cells(A[b][t].mean(0)).mean()
        r[f"{name}_head"] = np.mean([ev.cells(x).mean() for x in h])
    rows.append(r)
df = pd.DataFrame(rows).set_index("step")
df["d_bag12"] = df.b256_bag12 - df.base_bag12
df["d_head"] = df.b256_head - df.base_head
pd.set_option("display.width", 250)
print(df.round(2).to_string())
df.to_csv(HERE / "seed12.csv")
