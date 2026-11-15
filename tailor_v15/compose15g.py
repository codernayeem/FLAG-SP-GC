"""Round-6 mix check (11:05, 11-14): MLP members added to the c8b proxy SH15+SH15b1+SHL (plain mean). Nothing fitted."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SH15b1": "S:mavv2_15_b1", "SHL": "S:late_mav2",
                              "ML2": "M:late_mav2", "ML2h": "M:lm2_h512", "ML2r": "M:lm2_reg3", "ML2p": "M:lm2_ph07"}.items()}
P = ["SH15", "SH15b1", "SHL"]
COMPS = {"proxy c8b": P, "+ML2": P + ["ML2"], "+ML2h": P + ["ML2h"], "+ML2r": P + ["ML2r"], "+ML2p": P + ["ML2p"],
         "+ML2h+ML2r": P + ["ML2h", "ML2r"]}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "proxy c8b" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15g.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
