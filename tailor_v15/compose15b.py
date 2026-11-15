"""Round-2 predefined plain-mean compositions (written 15:09 before reading, after the screen showed S:mavv2_15 and
S:late_mav2 at -1.3 slot / -3.3 alone). Fold-family proxies; nothing fitted."""
import numpy as np
import pandas as pd

import read as R

e = R.ev()
ng = (e.track == "no_gender").to_numpy()
f = {k: R.fam(v) for k, v in {"S": "S:", "M": "M:", "SH15": "S:mavv2_15", "SHL": "S:late_mav2",
                              "L": "M:late_mav2", "Lb1": "M:late_mav2_b1", "MO": "M:mav2only",
                              "M10": "M:mavv2_10"}.items()}
f["SH"] = (f["SH15"] + f["SHL"]) / 2
f["L2"] = (f["L"] + f["Lb1"]) / 2
f["MH"] = (f["L"] + f["Lb1"] + f["MO"]) / 3
COMPS = {
    "ref sg+mlp": ["S", "M"],
    "c7 proxy sg+L2": ["S", "L2"],
    "SH15 alone": ["SH15"],
    "SH alone": ["SH"],
    "SH15+L": ["SH15", "L"],
    "SH+L2": ["SH", "L2"],
    "SH+MH": ["SH", "MH"],
    "SH+M": ["SH", "M"],
    "S+SH+L2": ["S", "SH", "L2"],
    "SH+L2+M10": ["SH", "L2", "M10"],
}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k.startswith("ref") else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15b.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
