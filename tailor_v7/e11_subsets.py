"""tailor_v7 E11c (2026-10-29): per-track member subsets of p025, chosen on holdout CV only (all 255 non-empty subsets
of the 8 members, equal weights; criterion = the track half of cv_overall: mean of its flag_heard and mav_unheard cells). Prints the best subsets per track;
the chosen ones are then built with tv2.family (holdout + full) and judged once on the estimator."""

import itertools

import numpy as np

from tv1 import split as SP
from tv1.run import cv_from_scores
from tv2.family import member_snapshot, run_dir
from tv2.system import snapshot

M = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
NAMES = [f"{m}_{t}" for m in M for t in ("e_s2", "g_pe")]
with snapshot(member_snapshot(NAMES)):
    held = SP.holdout_ids(0)
    trials = SP.build_trials(held, 0)
X = np.stack([np.load(run_dir(n) / "cv_sim.npy").astype(np.float64) for n in NAMES])
res = []
for k in range(1, 9):
    for s in itertools.combinations(range(8), k):
        c = cv_from_scores(X[list(s)].mean(0), trials)
        ng = (c["flag_heard/no_gender"] + c["mav_unheard/no_gender"]) / 2
        g = (c["flag_heard/gender"] + c["mav_unheard/gender"]) / 2
        res.append((s, ng, g, c["flag_heard/no_gender"], c["flag_heard/gender"]))
full = [r for r in res if len(r[0]) == 8][0]
print(f"all 8: ng {full[1]:.3f} g {full[2]:.3f} (FLAG ng {full[3]:.2f} g {full[4]:.2f})")
for tr, j in (("no_gender", 1), ("gender", 2)):
    print(f"best {tr} subsets:")
    for s, ng, g, fn, fg in sorted(res, key=lambda r: r[j])[:6]:
        print(f"  {ng if j == 1 else g:.3f} (FLAG {fn if j == 1 else fg:.2f})  {[NAMES[i] for i in s]}")
