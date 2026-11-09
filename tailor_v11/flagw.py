"""tailor_v12 step 8 (2026-11-09, USER "Go"): more weight on FLAG (challenge) data late in training.

Step 5: only the FLAG domain predicts dev (the South Asian cell ranks families unrelated to dev). p032's configs sample
FLAG identities with share 0.2, and 0.3 in the last 15% of steps (late phase). New members = the 8 p032 configs with the
late FLAG share 0.5, the other late shares scaled by 0.5/0.7 (same proportions), nothing else changed
(`<kind>_<tag>_fl50[_full]_flipb`, sweeps/v12_8_flagw.sh). Training-only change.
Fixed before any result:
  GATE     seeds 0-2: NEW (8 configs, tags g_peg_s0 + g_pemg) vs p032's seed-0-2 half (8 configs, g_peg_g09 + g_pemg),
           p032 scoring. Pass = full-run gain >= 0.1 with CV not worse by > 0.1 and the holdout-run reading not
           worse -> train seeds 3-5.
  FINAL    (when seeds 3-5 exist) NEW 6 seeds vs p032 (CV 15.21 / full 15.91): full gain >= 0.2 with CV not worse by
           > 0.1 = replacement, 0.1-0.2 = upload candidate; holdout reading must not contradict; both halves agree.
  diag     old + new members together (16 configs per half), report only.
Estimator = ground_truth_v0/new, NOT CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/flagw.py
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
from tv2.run import ROOT  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
S0 = 8.0
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
OLD_TAGS = {"s012": ("g_peg_g09", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}
NEW_TAGS = {"s012": ("g_peg_s0", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}


def old(halves) -> list[str]:
    return [f"{k}_{t}" for h in halves for t in OLD_TAGS[h] for k in SD.KINDS]


def new(halves) -> list[str]:
    return [f"{k}_{t}_fl50" for h in halves for t in NEW_TAGS[h] for k in SD.KINDS]


def done(members) -> bool:
    return all(sorted((ROOT / "runs").glob(f"*_{n}{s}_flipb/result.json")) for n in members for s in ("", "_full"))


def w(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (s / S0) ** 2)


def main() -> None:
    halves = ["s012"] + (["s345"] if done(new(["s345"])) else [])
    assert done(new(["s012"])), "gate runs incomplete"
    allm = old(("s012", "s345")) + new(halves)
    with snapshot(member_snapshot([f"{n}{s}_flipb" for n in allm for s in ("", "_full")])):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng = (np.array([c.split("/")[1] == "no_gender" for c in trials.cell]), pairs.track.to_numpy() == "no_gender")
    idx = (0, 1, 1)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    ngs = (ng[0], ng[1], ng[1])
    wv = [w(np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0))) for i in idx]
    rows = []

    def report(tag, members, group, zname=None):
        cv, dh = mean_of([f"{n}_flipb" for n in members], None)
        _, df = mean_of([f"{n}_full_flipb" for n in members], None)
        raw = [s - C.add(0, gen[i], age[i], ngs[i], BASE) for i, s in enumerate((cv, dh, df))]
        s = [C.add(raw[i], gen[i], age[i] * wv[i], ngs[i], BASE) for i in range(3)]
        f = C.new_eer(s[2], pairs, lab)
        r = {"group": group, "what": tag, "configs": len(members), "cv": cv_from_scores(s[0], trials)["cv_overall"],
             "hold": C.new_eer(s[1], pairs, lab)["overall"], "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    for h in halves:
        report("p032 half", old([h]), h)
        report("NEW fl50", new([h]), h)
        report("diag: old + new", old([h]) + new([h]), h)
    if len(halves) == 2:
        report("REF p032 (logged CV 15.21 / full 15.91)", old(halves), "6 seeds", "al_p032_check.zip")
        report("NEW fl50 6 seeds", new(halves), "6 seeds", "fl50_full.zip")
        report("diag: old + new", old(halves) + new(halves), "6 seeds")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "flagw.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
