"""11-17: the validation-step system: no_gender members at step 1000, gender members at step 1500 (V2 early stopping,
500-step check interval, min_delta 0.2 EER; agreed by v2k05/k10/k10av/k20), current cues; members greedy on the eval
estimator (not CodaBench) among all pool heads at that step. Writes stepfix_pick.csv (gsel17 format)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
exec(open(HERE / "greedy17b.py").read().split("pk = pd.read_csv")[0])
m, X = P.load_all(250, 4000); X += add[None]
out, S = [], np.zeros(len(e))
for tr, ci, t, k, msk in (("no_gender", [0, 1], 1000, 6, ng), ("gender", [2, 3], 1500, 4, ~ng)):
    pool = list(np.flatnonzero((m.step == t).to_numpy()))
    p = SL.greedy(ev, X, pool, ci, k)[k - 1]
    S[msk] = X[p].mean(0)[msk]
    out.append(m.iloc[p].assign(track=tr, rank=range(1, k + 1)))
pk = pd.concat(out); pk.to_csv(HERE / "stepfix_pick.csv", index=False); print(pk.to_string(index=False))
print(R.reading(S, S))
