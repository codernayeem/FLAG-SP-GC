"""tailor_v11 pruning confirmation (2026-11-05): p031 retrained without wespeaker_r34 (phase 2's only drop that helped on
CV, holdout-run and full-run readings). All 8 configs x 6 seeds, members `<kind>_<tag>_nor34[_full]_flipb` with tag in
g_peg_s0 (= g_peg_g09 config, seeds 0-2), g_peg_s345, g_pemg, g_pemg_s345. Compared with p031 (same configs with r34).
Bar fixed before running (NOTES phase 2, insight 4): full-run gain >= 0.2 with CV not worse by > 0.1 = replacement;
the g_peg-only family (not in phase 2 = independent test) must not be worse. Estimator = new dev estimator, not CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/nor34.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
OLD = {"g_peg_s0": "g_peg_g09", "g_peg_s345": "g_peg_s345", "g_pemg": "g_pemg", "g_pemg_s345": "g_pemg_s345"}


def names(tags, new: bool, full: bool) -> list[str]:
    s = "_full" if full else ""
    return [f"{k}_{t}_nor34{s}_flipb" if new else f"{k}_{OLD[t]}{s}_flipb" for t in tags for k in SD.KINDS]


def main() -> None:
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    with snapshot(member_snapshot(names(OLD, False, False))):
        trials = SP.build_trials(SP.holdout_ids(0), 0)
    groups = {"all 8 configs x 6 seeds": list(OLD), "seeds 0-2": ["g_peg_s0", "g_pemg"],
              "seeds 3-5": ["g_peg_s345", "g_pemg_s345"], "g_peg only (independent of phase 2)": ["g_peg_s0", "g_peg_s345"],
              "g_pemg only": ["g_pemg", "g_pemg_s345"]}
    rows = []
    for g, tags in groups.items():
        for new in (False, True):
            cv, dh = mean_of(names(tags, new, False), None)
            _, df = mean_of(names(tags, new, True), None)
            f = C.new_eer(df, pairs, lab)
            r = {"group": g, "system": "no r34" if new else "p031 (with r34)",
                 "cv": cv_from_scores(cv, trials)["cv_overall"], "hold": C.new_eer(dh, pairs, lab)["overall"],
                 "full": f["overall"], **{c: f[c] for c in CELLS}}
            if g.startswith("all") and new:
                z = E.write_dev_zip(pd.Series(df, index=pairs.index), pairs, OUT / "nor34_full.zip")
                est = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                                     capture_output=True, text=True).stdout
                r["zip_estimator"] = [ln for ln in est.splitlines() if "OVERALL" in ln.upper()][-1].strip()
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "nor34.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
