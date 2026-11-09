"""tailor_v12 step 2 (2026-11-08, USER "Start working. pc is ours"): new non-linear member kinds added to p032.

The pruning study found that member variety helps more than seeds and that Bangla leans on the only non-linear kind
(p2r1_mlp_l12). New kinds = the MLP head settings of p2r1_mlp_l12 (p_in 0.5, hidden 1024, p_hidden 0.6) on the input
sets of the 3 linear kinds: mlpr100 (fn_r100_clip set), mlpfc7r (fn_r100_fc7_clip set), mlpfarl (fn_farl_cliph set);
x {g_peg, g_pemg} x 6 seeds, holdout + full runs, face flip (sweeps/v12_2_mlpkinds.sh). Nothing tuned.
Fixed before any result:
  REF      p032 = 8 configs x 6 seeds, flip, age cue x voice-age confidence (logged CV 15.21 / new estimator full 15.91)
  PRIMARY  p032 + the 3 new kinds = 14 configs x 6 seeds, equal mean, p032 scoring. Only PRIMARY can replace p032.
  diag     p032 + one new kind (10 configs); the 6 new configs alone; seed halves (0-2, 3-5) of REF and PRIMARY
  bar      full-run gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload candidate; the holdout-run
           reading must not contradict; both seed halves must point the same way.
Estimator = ground_truth_v0/new, NOT CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/mlpkinds.py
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
from track import BASE  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
S0 = 8.0
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
NEW = ["p2r1_mlpr100_l12", "p2r1_mlpfc7r_l12", "p2r1_mlpfarl_l12"]
OLD_TAGS = {"s012": ("g_peg_g09", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}
NEW_TAGS = {"s012": ("g_peg_s0", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}


def names(kinds: list[str], tags: dict, halves=("s012", "s345")) -> list[str]:
    return [f"{k}_{t}" for h in halves for t in tags[h] for k in kinds]


def w(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (s / S0) ** 2)


def main() -> None:
    allm = names(SD.KINDS, OLD_TAGS) + names(NEW, NEW_TAGS)
    hold = [f"{n}_flipb" for n in allm]
    full = [f"{n}_full_flipb" for n in allm]
    with snapshot(member_snapshot(hold + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng = (np.array([c.split("/")[1] == "no_gender" for c in trials.cell]), pairs.track.to_numpy() == "no_gender")
    idx = (0, 1, 1)  # cv, dev (holdout runs), dev (full runs)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    ngs = (ng[0], ng[1], ng[1])
    wv = [w(np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0))) for i in idx]
    rows = []

    def report(tag, members, zname=None, group="all"):
        cv, dh = mean_of([f"{n}_flipb" for n in members], None)
        _, df = mean_of([f"{n}_full_flipb" for n in members], None)
        raw = [s - C.add(0, gen[i], age[i], ngs[i], BASE) for i, s in enumerate((cv, dh, df))]
        s = [C.add(raw[i], gen[i], age[i] * wv[i], ngs[i], BASE) for i in range(3)]
        f = C.new_eer(s[2], pairs, lab)
        r = {"group": group, "what": tag, "configs": len(members) // 2, "cv": cv_from_scores(s[0], trials)["cv_overall"],
             "hold": C.new_eer(s[1], pairs, lab)["overall"], "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    ref = names(SD.KINDS, OLD_TAGS)
    report("REF p032 (logged CV 15.21 / full 15.91)", ref, "mk_p032_check.zip")
    report("PRIMARY p032 + 3 MLP kinds", ref + names(NEW, NEW_TAGS), "mk_primary_full.zip")
    for k in NEW:
        report(f"diag: p032 + {k}", ref + names([k], NEW_TAGS))
    report("diag: 6 new configs alone", names(NEW, NEW_TAGS))
    for h in ("s012", "s345"):
        report("REF", names(SD.KINDS, OLD_TAGS, (h,)), group=h)
        report("PRIMARY", names(SD.KINDS, OLD_TAGS, (h,)) + names(NEW, NEW_TAGS, (h,)), group=h)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mlpkinds.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
