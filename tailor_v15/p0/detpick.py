"""11-18: deterministic-seed system: every member = recipe x SEED 0, at the validation steps (ng 1000, g 1500), current
cues; recipes greedy on the eval estimator (not CodaBench) over all 52 pool recipes (detsel.py, rule S1).
usage: detpick.py K_NG K_G [write] -> reading; with 'write': detpick_pick.csv (stepfix_pick format)."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0])
import os
SUF = "_fam" if os.environ.get("FAMILY") == "1" else ""
picks = pd.read_pickle(HERE / f"detsel_picks{SUF}.pkl")
rc = pd.read_csv(HERE / "recipes17.csv")
rc = rc[~rc.run.str.contains("sel_|_t2750|late55|smoke") & ~rc.run.str.contains(r"_[gq]\d+_full$")]
STEP = {"no_gender": 1000, "gender": 1500}
K = {"no_gender": int(sys.argv[1]), "gender": int(sys.argv[2])}
S, out = np.zeros(len(e)), []
for tk, msk in (("no_gender", ng), ("gender", ~ng)):
    for i, r in enumerate(picks["S1", tk, K[tk]]):
        run = next(x for x in sorted(rc[rc.recipe == r].run) if (H.HEADS / x / f"seed0_step{STEP[tk]}.npy").exists())
        out.append({"run": run, "seed": 0, "step": STEP[tk], "track": tk, "rank": i + 1, "recipe": r})
    X = np.mean([np.load(H.HEADS / o["run"] / f"seed0_step{STEP[tk]}.npy").astype(np.float64) for o in out if o["track"] == tk], 0) + add
    S[msk] = X[msk]
rd = R.reading(S, S); print(K, {k: round(float(v), 2) for k, v in rd.items() if k in ("ng_en", "ng_bn", "g_en", "g_bn", "est", "est_t65")})
if "write" in sys.argv:
    pk = pd.DataFrame(out); pk["sel_run"] = [f"{r.removesuffix('_full')}_g0_full" for r in pk.run]
    pk.to_csv(HERE / f"detpick_pick{SUF}.csv", index=False); print(pk.to_string(index=False))
