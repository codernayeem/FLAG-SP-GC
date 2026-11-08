"""tailor_v11 step A (2026-11-03): p031 (p030 members + face flip) with the confidence-weighted age cue of p028,
settings unchanged (V spread, s0 8, a_ng 0.06, a_g 0.075; chosen on p027's holdout CV, tailor_v10 step 5). No
training, no re-tuning. Rule (tailor_v11/PLAN.md): new-estimator full gain >= 0.2 with CV not worse by > 0.1 =
replacement, 0.1-0.2 = candidate. Estimator = ground_truth_v0/new, not CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/agecon_flip.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import ages as AG  # noqa: E402
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from agecon import FIXED  # noqa: E402
from track import BASE  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
# p031 = 4 kinds x {g_peg, g_pemg} x {seeds 0-2, 3-5}, flip-scored twins (tailor_v10/flip_score.py --p029)
MEM = [f"{k}_{t}" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]


def main() -> None:
    hold = [f"{n}_flipb" for n in MEM]
    full = [f"{n}_full_flipb" for n in MEM]
    with snapshot(member_snapshot(hold + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv_h, dev_h = mean_of(hold, None)
    _, dev_f = mean_of(full, None)
    base_cv = C.add(0, cues["gen_cv"], cues["age_age_cv"], ng_cv, BASE)
    base_dev = C.add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, BASE)
    raw = (cv_h - base_cv, dev_h - base_dev, dev_f - base_dev)
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    ng = (ng_cv, ng_dev, ng_dev)
    sv = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0)) for i in (0, 1, 1)]

    def score(s0, w):
        return [C.add(raw[i], gen[i], age[i] * (1.0 if s0 is None else 1.0 / (1.0 + (sv[i] / s0) ** 2)), ng[i], w)
                for i in range(3)]

    rows = []

    def report(tag, s, zname=None):
        cv = cv_from_scores(s[0], trials)["cv_overall"]
        r = {"what": tag, "cv": cv}
        lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
        h, f = C.new_eer(s[1], pairs, lab), C.new_eer(s[2], pairs, lab)
        r.update({"new_hold": h["overall"], "new_full": f["overall"], **{f"full:{c}": v for c, v in f.items() if c != "overall"}})
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    report("p031 (reconstructed; logged CV 15.16 / full 16.18)", score(None, BASE), "a_p031_check.zip")
    u, s0, a_ng, a_g = FIXED
    assert u == "V"
    report(f"p031 + agecon FIXED s0 {s0} a_ng {a_ng} a_g {a_g}", score(s0, {**BASE, "a_ng": a_ng, "a_g": a_g}),
           "a_p031_agecon_full.zip")
    # diagnostics only (not used for the decision): agecon weights without confidence, and confidence only
    report(f"diag: a_ng {a_ng} a_g {a_g}, no confidence", score(None, {**BASE, "a_ng": a_ng, "a_g": a_g}))
    report(f"diag: confidence s0 {s0}, p031 weights", score(s0, BASE), "a_p031_conf_full.zip")
    # robustness of the post-hoc "confidence only" variant: each seed half on its own (seeds 0-2 | 3-5)
    for half, keep in (("seeds 0-2", lambda n: "s345" not in n), ("seeds 3-5", lambda n: "s345" in n)):
        hh, ff = [n for n in hold if keep(n)], [n for n in full if keep(n)]
        cvh, devh = mean_of(hh, None)
        _, devf = mean_of(ff, None)
        raw = (cvh - base_cv, devh - base_dev, devf - base_dev)
        report(f"{half}: p031", score(None, BASE))
        report(f"{half}: confidence s0 {s0}, p031 weights", score(s0, BASE))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "agecon_flip.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
