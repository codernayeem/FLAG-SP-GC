"""Split-seed-1 confirmation of the p032-face-set compositions (written 19:25, before S:mav2_p032face_b1 exists).
Same compositions on the b1 retrains: ref SH15b1 = S:mavv2_15_b1 alone. Fold-family proxies; nothing fitted."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15b1": "S:mavv2_15_b1", "SHL": "S:late_mav2", "Pb1": "S:mav2_p032face_b1",
                              "V3": "S:mav2v3"}.items()}
COMPS = {"SH15b1 alone": ["SH15b1"], "Pb1 alone": ["Pb1"], "SH15b1+Pb1": ["SH15b1", "Pb1"],
         "SH15b1+SHL+Pb1": ["SH15b1", "SHL", "Pb1"], "SH15b1+Pb1+V3": ["SH15b1", "Pb1", "V3"]}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "SH15b1 alone" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15f.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
