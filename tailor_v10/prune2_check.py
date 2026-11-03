"""Report-only robustness of the prune2 result (6 configs: 3 kinds x {g_peg, g_pemg}): every single seed and both
3-seed halves, against p029 (72 heads). Not used for selection. Writes tailor_v10/runs/prune2_check.csv"""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import seeds as S  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

ms = [(k, v) for k in S.KINDS[:3] for v in ("g_peg", "g_pemg")]
hold = {m: S.seeds(*m, False) for m in ms}
full = {m: S.seeds(*m, True) for m in ms}
with snapshot(member_snapshot([f"{k}_{S.VARIANTS[v][0]}" for k, v in ms])):
    trials = SP.build_trials(SP.holdout_ids(0), 0)
pairs = D.dev_pairs()
tmp = Path(tempfile.mkdtemp(dir=D.REPO / "tailor_v10" / "runs"))
rows = []
for sub in [(i,) for i in range(6)] + [(0, 1, 2), (3, 4, 5), (0, 1, 2, 3)]:
    f = lambda d, k: np.mean([d[m][k][list(sub)].mean(0) for m in ms], 0)
    r = {"seeds": "".join(map(str, sub)), "heads": 6 * len(sub), "cv": cv_from_scores(f(hold, "cv"), trials)["cv_overall"],
         "new_hold": S.new_est(f(hold, "dev"), pairs, tmp), "new_full": S.new_est(f(full, "dev"), pairs, tmp)}
    rows.append(r); print(r, flush=True)
(tmp / "s.zip").unlink(missing_ok=True); tmp.rmdir()
df = pd.DataFrame(rows); df.to_csv(D.REPO / "tailor_v10/runs/prune2_check.csv", index=False)
print(df.round(2).to_string(index=False))
