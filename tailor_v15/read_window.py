"""Checkpoint-window averaging (11-15 05:55): instead of picking one stopping step, average the similarity of several
checkpoints of the same runs (a snapshot ensemble). Windows PRE-REGISTERED before reading: W_mid {2000,2500,3000},
W_late {2500,3000,3500,4000}, W_all {1500..4000}. Members: all10 = the 12 combo runs minus the two late55 runs.
Eval estimator, not CodaBench; vs the S:mavv2_15 full run (17.23)."""
import numpy as np
import pandas as pd

import read as R
import read_combo as C

W = {"single2500": [2500], "final4000": [4000], "W_mid": [2000, 2500, 3000], "W_late": [2500, 3000, 3500, 4000],
     "W_all": [1500, 2000, 2500, 3000, 3500, 4000]}
ref = R.run_sim(C.REF)
have = {s or "_base": C.sims(s) for s in C.RUNS if "late55" not in s}
sets = {"all10": list(have), "base(s0+s6)": ["_base", "_s6"], "sh35d128lr05": ["_sh35d128lr05"]}
rows = []
for sn, mem in sets.items():
    for wn, ts in W.items():
        rows.append({"members": sn, "window": wn, **R.reading(np.mean([have[m][t] for m in mem for t in ts], 0), ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "window.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
