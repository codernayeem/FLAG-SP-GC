"""Eval check of the indicator-picked step (11-15 07:25). R1 on held-out TRAINING-identity CV picked step 2750
(read_valstop.py). The all10 runs were retrained keeping only step-2750 weights (chain_t2750.sh). This reads the
eval estimator (not CodaBench) at 2750, next to the eval-picked 2500 and the final weights, and checks determinism
(retrained final weights must reproduce the old final sims). The 2750 reading is a check, not a re-pick."""
import numpy as np
import pandas as pd

import read as R
import read_combo as C

ALL10 = [s for s in C.RUNS if "late55" not in s]
ref = R.run_sim(C.REF)
old, new = {}, {}
for s in ALL10:
    try:
        new[s] = C.sims(s + "_t2750")
        old[s] = C.sims(s)
    except Exception as e:  # not trained yet
        print(f"missing {s or '_base'}_t2750 ({type(e).__name__})")
rows = []
for s in new:
    det = float(np.abs(new[s][4000] - old[s][4000]).max())
    rows.append({"run": s or "_base", "max|final_new-final_old|": round(det, 6),
                 **{f"est{t}": R.reading(old[s][t], ref)["est"] for t in (2500, 4000)},
                 "est2750": R.reading(new[s][2750], ref)["est"]})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
rows = []
for name, src, t in [("all10 @2500 (eval-picked)", old, 2500), ("all10 @2750 (CV rule)", new, 2750),
                     ("all10 @4000 (final)", old, 4000)]:
    rows.append({"comp": name, "n": len(new), **R.reading(np.mean([src[s][t] for s in new], 0), ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "t2750.csv", index=False)
print("\n" + df.round(2).to_string(index=False))
