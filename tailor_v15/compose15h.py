"""Lane C1 reading (written 11:05, 11-14, before the runs exist): gender-specialist heads S:mav2_monly / S:mav2_fonly
(training identities of one gender only, `train.drop`), routed per trial by the trial's own face P(male) (frozen MiVOLO,
threshold 0.5 fixed) or mixed softly by it. Predefined list; plain means otherwise; nothing fitted on eval."""
import numpy as np
import pandas as pd

import read as R
from tv1.data import p_male

e = R.ev()
pm = p_male("face", np.full(len(e), "lists_eval"), e.face_sha1.to_numpy())
print("face p_male: share >= 0.5:", round(float((pm >= 0.5).mean()), 3), " NaN:", int(np.isnan(pm).sum()))
f = {k: R.fam(v) for k, v in {"SH15": "S:mavv2_15", "SH15b1": "S:mavv2_15_b1", "SHL": "S:late_mav2",
                              "Mo": "S:mav2_monly", "Fo": "S:mav2_fonly"}.items()}
hard = np.where(pm >= 0.5, f["Mo"], f["Fo"])
soft = pm * f["Mo"] + (1 - pm) * f["Fo"]
P = np.mean([f["SH15"], f["SH15b1"], f["SHL"]], 0)
C = {"SH15": f["SH15"], "Mo alone": f["Mo"], "Fo alone": f["Fo"], "route hard": hard, "route soft": soft,
     "SH15+Mo+Fo": np.mean([f["SH15"], f["Mo"], f["Fo"]], 0), "SH15+hard": (f["SH15"] + hard) / 2,
     "proxy c8b": P, "proxy+hard": (3 * P + hard) / 4, "proxy+soft": (3 * P + soft) / 4,
     "proxy+Mo+Fo": (3 * P + f["Mo"] + f["Fo"]) / 5}
rows = []
for k, s in C.items():
    ref = None if k in ("SH15", "proxy c8b") else (P if k.startswith("proxy") else f["SH15"])
    rows.append({"comp": k, **R.reading(s, ref)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "compose15h.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
