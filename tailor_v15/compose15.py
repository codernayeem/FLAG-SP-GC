"""Predefined plain-mean compositions from fold families (proxies for the k1-k4 + full bags). Per-track member sets
allowed (no language switch). The list is written before reading; nothing is fitted."""
import numpy as np
import pandas as pd

import read as R

e = R.ev()
ng = (e.track == "no_gender").to_numpy()
fam = {"S": R.fam("S:"), "M": R.fam("M:"),
       "L2": (R.fam("M:late_mav2") + R.fam("M:late_mav2_b1")) / 2}
COMPS = {  # name: (no_gender members, gender members)
    "ref sg+mlp": (["S", "M"], ["S", "M"]),
    "sg+L2": (["S", "L2"], ["S", "L2"]),
    "ng sg+mlp | g sg+L2": (["S", "M"], ["S", "L2"]),
    "ng sg+mlp+L2 | g sg+L2": (["S", "M", "L2"], ["S", "L2"]),
    "sg+mlp+L2": (["S", "M", "L2"], ["S", "M", "L2"]),
    "ng sg+mlp | g sg+mlp+L2": (["S", "M"], ["S", "M", "L2"]),
}
ref = None
rows = []
for k, (a, b) in COMPS.items():
    s = np.where(ng, np.mean([fam[m] for m in a], 0), np.mean([fam[m] for m in b], 0))
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k.startswith("ref") else ref)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
