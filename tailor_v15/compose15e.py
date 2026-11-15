"""Round-3 S:mav2_p032face (p032 face encoder set on the S+Hindi base) in compositions with the Hindi linear family
(written 19:25 after reading p032face alone: tie overall, very different per cell). Fold-family proxies; nothing
fitted. Ref = SH15 alone."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SHL": "S:late_mav2", "P": "S:mav2_p032face",
                              "V3": "S:mav2v3", "U": "S:mav12"}.items()}
f["SH"] = (f["SH15"] + f["SHL"]) / 2
COMPS = {"SH15 alone": ["SH15"], "SH alone": ["SH"], "P alone": ["P"], "SH15+P": ["SH15", "P"],
         "SH+P": ["SH", "P"], "2SH+P": ["SH", "SH", "P"], "SH15+SHL+P": ["SH15", "SHL", "P"],
         "SH15+P+V3": ["SH15", "P", "V3"], "SH15+P+V3+U": ["SH15", "P", "V3", "U"]}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "SH15 alone" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15e.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
