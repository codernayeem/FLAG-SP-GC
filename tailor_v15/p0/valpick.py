"""11-18 (USER: a submission may not be selected with the eval score): TRAIN-ONLY recipe selection. Recipes with fold
reruns (vf_*, held-out training ids) are scored on V2 (v2k10, track score) at the validation steps (ng 1000, g 1500),
current cues; greedy over recipes on V2. The chosen recipes' FULL-data models (same seeds) are then read on the eval
estimator and dev estimator (reporting only, not CodaBench). usage: valpick.py [SIG] -> valpick.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG, valfold as VF
from selsplit import eer_fast
SIG = sys.argv[1] if len(sys.argv) > 1 else "v2k10"
STEP = {"no_gender": 1000, "gender": 1500}
same2, agr2, track2, vscore = VF.setup(SIG)
vcue = {"no_gender": (0.06 - 0.09) * same2 + (0.01 - 0.06) * agr2, "gender": 0.0 * same2}
E = {}
for mode in ("eval", "dev"):
    e, same, agr, masks, ys = VG.setup(mode)
    E[mode] = (masks, ys, {"no_gender": (0.06 - 0.09) * same + (0.01 - 0.06) * agr, "gender": 0.0 * same})
def est(mode, S, tk):
    ms, ys, _ = E[mode]; return np.mean([[eer_fast(S[m], y[m]) for y in ys] for m in (ms[:2] if tk == "no_gender" else ms[2:])])
def vpath(r, s, t): return VF.VAL / VF.vdir(r) / f"{SIG}_seed{s}_step{t}.npy"
rows = []
for rn, seeds in {"S1": [0], "S6": list(range(6))}.items():
    for tk, t in STEP.items():
        recs = [r for r in VG.RECIPES if all(vpath(r, s, t).exists() for s in seeds)]
        V = {r: np.mean([np.load(vpath(r, s, t)).astype(np.float64) for s in seeds], 0) + vcue[tk] for r in recs}
        F = {m: {r: np.mean([np.load(VG.head(m, r, s, t)).astype(np.float64) for s in seeds], 0) + E[m][2][tk] for r in recs} for m in E}
        ch = []
        for k in range(1, len(recs) + 1):
            b = min((r for r in recs if r not in ch), key=lambda r: vscore(np.mean([V[x] for x in ch + [r]], 0), tk)); ch.append(b)
            rows.append({"rule": rn, "track": tk, "k": k, "v2": vscore(np.mean([V[x] for x in ch], 0), tk),
                         "eval": est("eval", np.mean([F["eval"][x] for x in ch], 0), tk), "dev": est("dev", np.mean([F["dev"][x] for x in ch], 0), tk), "recipes": ",".join(ch)})
        print(rn, tk, len(recs), flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / f"valpick_{SIG}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(df.round(2).to_string(index=False))
