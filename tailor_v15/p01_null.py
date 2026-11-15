"""P0.1: null spread of a 4-fold family reading = split seed 0 vs split seed 1 trainings of the same config."""
import numpy as np
import pandas as pd
import read as R

rows = []
for b in ("S", "M"):
    a, c = R.fam(f"{b}:"), R.fam(f"{b}:b1")
    rows.append({"pair": f"{b} s0 vs s1", **R.reading(c, a, R.fam_dev(f"{b}:b1"))})
    rows.append({"pair": f"{b} s0", **R.reading(a, None, R.fam_dev(f"{b}:"))})
    # composition-level null: sg+mlp mean with one slot swapped to its split-1 twin
sg, ml, sg1, ml1 = (R.fam(x) for x in ("S:", "M:", "S:b1", "M:b1"))
ref = (sg + ml) / 2
for nm, s in {"comp sg1+mlp": (sg1 + ml) / 2, "comp sg+mlp1": (sg + ml1) / 2, "comp sg1+mlp1": (sg1 + ml1) / 2}.items():
    rows.append({"pair": nm, **R.reading(s, ref)})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
df.to_csv(R.HERE / "null.csv", index=False)
