"""11-17 Rule 12: CV optimum of the age-cue weight on gender lists for the CURRENT recipe, on held-out TRAINING
identities only (fold runs p2r1_sg_al618_mav2_snap_k1..k4 and snap8k_k1..k4, cv_sim.npy = gender age weight 0).
Cue is additive: cv_sim + w * agr on gender trials. No dev/eval data. Grid fixed: 0, .01, .02, .03, .04, .06, .09."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path[:0] = ["tailor_v15", "tailor_v1", "tailor_v2", "tailor_v0", "src"]
from tv1 import data as D, split as SP, attrs as A
from tv1.run import cv_from_scores
from tv2.system import snapshot
RUNS = Path("tailor_v7/x8/v15/runs")
W = (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.09)
rows = []
for d in sorted(RUNS.glob("*_p2r1_sg_al618_mav2_snap*_k[1-4]")):
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
    with snapshot(cfg.get("rows_snapshot")):
        trials = SP.build_trials(held, cfg.get("split_seed", 0))
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        calib = A.age_calibration(SP.holdout_ids(0, None))
        calib_f = A.age_calibration(held)
    cv = np.load(d / "cv_sim.npy").astype(np.float64)
    agr = A.age_agreement(fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
                          vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice], calib_f)
    g = np.array([c.split("/")[1] == "gender" for c in trials.cell])
    for w in W:
        r = cv_from_scores(cv + w * agr * g, trials)
        gc = {k: v for k, v in r.items() if k.endswith("/gender")}
        rows.append({"run": d.name.split("_", 1)[1], "w": w, "cv_overall": r["cv_overall"], "cv_gender": np.mean(list(gc.values())), **gc})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))
print("\nmean over runs:\n" + df.groupby("w")[["cv_overall", "cv_gender"]].mean().round(3).to_string())
df.to_csv("tailor_v15/p0/agecv17.csv", index=False)
