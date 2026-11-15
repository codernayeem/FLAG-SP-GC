"""Round-9 mix check (14:45, 11-14): the 'less' variants in place of SH15 inside the c8b proxy (SH15+SH15b1+SHL),
and added as a 4th member. Plain means, nothing fitted."""
import numpy as np
import pandas as pd

import read as R

f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SH15b1": "S:mavv2_15_b1", "SHL": "S:late_mav2",
     "d128": "S:mav2_dim128", "lr05": "S:mav2_lr05", "lr03": "S:mav2_lr03", "pin08": "S:mav2_pin08"}.items()}
P = ["SH15", "SH15b1", "SHL"]
C = {"proxy c8b": P}
for k in ("d128", "lr05", "lr03", "pin08"):
    C[f"swap SH15->{k}"] = [k, "SH15b1", "SHL"]
    C[f"+{k}"] = P + [k]
C["+d128+lr05+pin08"] = P + ["d128", "lr05", "pin08"]
ref, rows = None, []
for k, a in C.items():
    s = np.mean([f[m] for m in a], 0)
    ref = s if ref is None else ref
    rows.append({"comp": k, **R.reading(s, None if k == "proxy c8b" else ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15i.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
