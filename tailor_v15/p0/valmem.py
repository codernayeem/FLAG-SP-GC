"""PLAN_V (11-17): the declared members of the frozen systems (same runs and seeds; USER: members do not matter) with
steps and cues from the TRAINING-DATA validation set instead of the eval-picked ones. Rules: one step per track for
every member (V2 pooled 2750 / 3000; V2 FLAG group 2250 / 2250; window mean 1000-3000), V2 cues (= current cues
gender_agree .06, age ng .01, age g 0). Eval estimator, not CodaBench."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG, valsys as VS
H = VG.WORK / "heads"
SYS = {"cand_c17i_greedy10": ("gsel17_pick.csv", 10), "cand_c17h_greedy8": ("gsel17_pick.csv", 8), "cand_c17g_all8_cue2": ("sel17_pick.csv", 8)}
RULES = {"eval-picked (frozen)": None, "V2 pooled ng 2750 / g 3000": {"no_gender": [2750], "gender": [3000]},
         "V2 FLAG group 2250 / 2250": {"no_gender": [2250], "gender": [2250]},
         "window 1000-3000": {"no_gender": list(range(1000, 3001, 250)), "gender": list(range(1000, 3001, 250))},
         "final step": "final"}
rows = []
for name, (f, k) in SYS.items():
    pk = pd.read_csv(HERE / f); pk = pk[pk["rank"] <= k]
    for rn, rule in RULES.items():
        out = np.zeros(len(VS.e)); miss = 0
        for tk, m in (("no_gender", VS.ng), ("gender", ~VS.ng)):
            hs = []
            for r in pk[pk.track == tk].itertuples():
                have = sorted(int(p.stem.split("step")[1]) for p in (H / r.run).glob(f"seed{r.seed}_step*.npy"))
                want = [r.step] if rule is None else [max(have)] if rule == "final" else rule[tk]
                ts = [min(have, key=lambda s: abs(s - w)) for w in want]
                miss += sum(t != w for t, w in zip(ts, want))
                hs.append(np.mean([np.load(H / r.run / f"seed{r.seed}_step{t}.npy").astype(np.float64) for t in ts], 0))
            S = np.mean(hs, 0)
            # cached heads carry gender_agree .09 / age .06 on no_gender: shift to the V2 (= current) cues
            S = S + ((0.06 - 0.09) * VS.same + (0.01 - 0.06) * VS.agr if tk == "no_gender" else 0.0)
            out[m] = S[m]
        rows.append({"system members": name, "steps": rn, **VS.reading(out), "off_grid": miss})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
