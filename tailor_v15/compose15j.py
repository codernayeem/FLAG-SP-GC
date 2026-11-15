"""Round 8/10 mix check (15:30, 11-14): F5 random-subspace bag (rs0+rs2+rs4) and the S:mav2_less3 stack, alone and in
the c8b proxy (SH15+SH15b1+SHL). Plain means, nothing fitted."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SH15b1": "S:mavv2_15_b1", "SHL": "S:late_mav2",
     "rs0": "S:mav2_rs0", "rs2": "S:mav2_rs2", "rs4": "S:mav2_rs4", "L3": "S:mav2_less3"}.items()}
P = ["SH15", "SH15b1", "SHL"]
RS = ["rs0", "rs2", "rs4"]
C = {"proxy c8b": P, "rs bag": RS, "SH15+rs bag": ["SH15"] + RS, "proxy+rs bag": P + RS, "L3 alone": ["L3"],
     "swap SH15->L3": ["L3", "SH15b1", "SHL"], "+L3": P + ["L3"], "L3+SHL": ["L3", "SHL"]}
ref, rows = None, []
for k, a in C.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "proxy c8b" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15j.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
