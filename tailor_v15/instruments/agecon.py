"""Lane G2 INSIGHT (17:23, predefined): p032's voice-age confidence 1/(1+(sv/8)^2) on the age cue, applied to the
Hindi linear family (members carry age 0.06 on no_gender, 0 on gender). Calibrations from fold-1 training ids.
Variants: conf on no_gender only; conf + gender-track weights 0.03 / 0.06. Reading only."""
import numpy as np
import pandas as pd

import read as R
from tv1 import split as SP
from tv1.attrs import age_agreement, age_calibration, age_confidence, fit_voice_age

e = R.ev()
held = SP.holdout_ids(0, 1)
calib, calib24 = age_calibration(held, voice_age="age"), age_calibration(held, voice_age="age24")
ch = np.array(["lists_eval"] * len(e))
agr = age_agreement(ch, e.face_sha1.to_numpy(), ch, e.voice_sha1.to_numpy(), calib, "age", None)
conf = age_confidence(ch, e.voice_sha1.to_numpy(), calib, calib24, fit_voice_age(set(held)), 8.0)
print("conf mean %.3f  min %.3f" % (conf.mean(), conf.min()))
ng = (e.track == "no_gender").to_numpy()
g = ~ng
sh15 = R.fam("S:mavv2_15")
sh = (sh15 + R.fam("S:late_mav2")) / 2
rows = []
for nm, s in {"SH15": sh15, "SH": sh}.items():
    base = s - 0.06 * agr * ng
    var = {"as is": s, "no age": base, "conf ng": base + 0.06 * agr * conf * ng,
           "conf ng + g03": base + 0.06 * agr * conf * ng + 0.03 * agr * conf * g,
           "conf ng + g06": base + 0.06 * agr * conf * ng + 0.06 * agr * conf * g,
           "conf ng09": base + 0.09 * agr * conf * ng}
    for k, v in var.items():
        rows.append({"sys": nm, "var": k, **R.reading(v, None if k == "as is" else s)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
