"""Round-2 MLP-face/linear-voice with MAV v2 Hindi (M:half_f_mav2) in compositions with the Hindi linear family
(written 17:22 before reading). Fold-family proxies; nothing fitted. Ref = SH15 alone."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SHL": "S:late_mav2", "HF": "M:half_f_mav2",
                              "L": "M:late_mav2", "Lb1": "M:late_mav2_b1"}.items()}
f["SH"] = (f["SH15"] + f["SHL"]) / 2
f["L2"] = (f["L"] + f["Lb1"]) / 2
COMPS = {"SH15 alone": ["SH15"], "SH alone": ["SH"], "HF alone": ["HF"], "SH15+HF": ["SH15", "HF"],
         "SH+HF": ["SH", "HF"], "SH+HF+L2": ["SH", "HF", "L2"], "2SH+HF": ["SH", "SH", "HF"]}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "SH15 alone" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15d.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
