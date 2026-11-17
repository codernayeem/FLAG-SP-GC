"""PLAN_V (11-17): per V2 group (domain x heard/unheard x track), the recipe-mean EER curve over steps (current cues)
and its argmin; compare with the fold models' eval curve. Which training-data group stops early like eval?"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG, valfold as VF
from selsplit import eer_fast
sig = sys.argv[1] if len(sys.argv) > 1 else "v2k10"
same, agr, track, _ = VF.setup(sig)
t = pd.read_parquet(VF.VAL / "trials" / f"{sig}.parquet")
grp = np.array([re.sub(r"_l\d+$", "", c.split("/")[0]).replace(sig + "_", "") + "/" + c.split("/")[1] for c in t.cell])
lists = {g: [np.flatnonzero(t.cell.to_numpy() == c) for c in np.unique(t.cell[grp == g])] for g in np.unique(grp)}
y = t.label.to_numpy().astype(int)
cue = np.where(track == "no_gender", (0.06 - 0.09) * same + (0.01 - 0.06) * agr, 0.0)
rows = []
for r in VG.RECIPES:
    d = VF.VAL / VF.vdir(r)
    st = sorted({int(f.stem.split("step")[1]) for f in d.glob(f"{sig}_seed0_step*.npy")}) if d.exists() else []
    st = [s for s in st if s <= 4000 and all((d / f"{sig}_seed{k}_step{s}.npy").exists() for k in VG.SEEDS)]
    for s in st:
        S = np.mean([np.load(d / f"{sig}_seed{k}_step{s}.npy").astype(np.float64) for k in VG.SEEDS], 0) + cue
        for g, ls in lists.items():
            rows.append((r, g, s, np.mean([eer_fast(S[i], y[i]) for i in ls])))
d = pd.DataFrame(rows, columns=["recipe", "group", "step", "eer"])
c = d.groupby(["group", "step"]).eer.mean().unstack("step")
c["argmin"] = c.idxmin(axis=1)
print(c.round(2).to_string())
