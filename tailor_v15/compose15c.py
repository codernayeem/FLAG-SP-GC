"""Round-2b predefined bags of S+Hindi families (written 16:25 after the share sweep 0.08/0.25 tied 0.15). Fold
proxies, plain mean, nothing fitted; ref = SH15 alone."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(f"S:{k}") for k in ["mavv2_15", "mavv2_15_b1", "late_mav2", "mavv2_08", "mavv2_25"]}
COMPS = {
    "ref SH15": ["mavv2_15"],
    "c8 proxy SH15+SHL": ["mavv2_15", "late_mav2"],
    "c8b proxy +b1": ["mavv2_15", "mavv2_15_b1", "late_mav2"],
    "shares 08+15+25": ["mavv2_08", "mavv2_15", "mavv2_25"],
    "all five": list(f),
}
ref, rows = None, []
for k, a in COMPS.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k.startswith("ref") else ref)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
