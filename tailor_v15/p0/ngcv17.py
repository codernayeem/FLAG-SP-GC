"""11-17: training-CV optimum of the no_gender cue weights for the CURRENT recipe (fold runs k1..k4, snap8k_k1..k4;
cv_sim.npy already has age 0.06 + gender 0.09 on no_gender trials). Additive: cv + (wa-0.06)*agr + (wg-0.09)*same."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path[:0] = ["tailor_v15", "tailor_v1", "tailor_v2", "tailor_v0", "src"]
from tv1 import data as D, split as SP, attrs as A
from tv1.run import cv_from_scores
from tv2.system import snapshot
rows = []
for d in sorted(Path("tailor_v7/x8/v15/runs").glob("*_p2r1_sg_al618_mav2_snap*_k[1-4]")):
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["score"]["gender_agree"]["w"] == 0.09 and cfg["score"]["age_agree"]["w"]["no_gender"] == 0.06
    held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
    with snapshot(cfg.get("rows_snapshot")):
        trials = SP.build_trials(held, cfg.get("split_seed", 0))
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        calib = A.age_calibration(held)
    fs, fh, vs, vh = fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face], vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]
    agr = A.age_agreement(fs, fh, vs, vh, calib)
    pf, pv = D.p_male("face", fs, fh), D.p_male("voice", vs, vh)
    same = pf * pv + (1 - pf) * (1 - pv)
    ng = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    cv = np.load(d / "cv_sim.npy").astype(np.float64)
    for wa in (0.06,):
        for wg in (0.09, 0.12, 0.18, 0.24, 0.3, 0.4, 0.5, 0.75, 1.0):
            r = cv_from_scores(cv + ((wa - 0.06) * agr + (wg - 0.09) * same) * ng, trials)
            rows.append({"run": d.name.split("_", 1)[1], "wa": wa, "wg": wg, "cv_overall": r["cv_overall"],
                         "cv_ng": np.mean([v for k, v in r.items() if k.endswith("/no_gender")])})
df = pd.DataFrame(rows)
print(df.groupby(["wa", "wg"])[["cv_overall", "cv_ng"]].mean().unstack("wg")["cv_ng"].round(3).to_string())
df.to_csv("tailor_v15/p0/ngcv17_wide.csv", index=False)
