"""Lane G INSIGHT: additive score cues on family similarities. age term = tv1.attrs.age_agreement (calibration
from training identities of fold 1), added with weight w on the gender track (it is already in the no_gender score of
S and M at 0.06). Reading only; a shipped weight must come from training data."""
import numpy as np
import pandas as pd

import read as R
from tv1 import split as SP
from tv1.attrs import age_agreement, age_calibration

e = R.ev()
held = SP.holdout_ids(0, 1)
calib = age_calibration(held, voice_age="age")
ch = np.array(["lists_eval"] * len(e))
agr = age_agreement(ch, e.face_sha1.to_numpy(), ch, e.voice_sha1.to_numpy(), calib, "age", None)
g = (e.track == "gender").to_numpy()
np.save(R.REPO / "tailor_data/work/v15/eval_age_agr.npy", agr)
sg, ml = R.fam("S:"), R.fam("M:")
rows = []
for nm, s in {"S": sg, "M": ml, "sg+mlp": (sg + ml) / 2}.items():
    for w in (0.0, 0.03, 0.06, 0.09, 0.12):
        rows.append({"sys": nm, "w_gender": w, **R.reading(s + w * agr * g, s if w else None)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
