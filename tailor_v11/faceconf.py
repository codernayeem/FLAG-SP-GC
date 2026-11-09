"""tailor_v12 step 1 (2026-11-08, USER "DO 1"): face-side confidence on the age cue of p032. CPU only, no training.

p032 = p031 members (flip) + age cue x wv, wv = 1/(1+(sv/8)^2), sv = std of 3 voice-age estimates (aud, aud24, ridge).
New: face-age confidence wf = 1/(1+(sf/8)^2), sf = std of 2 face-age estimates (MiVOLO v2, InsightFace genderage; the
InsightFace age mapped to the MiVOLO scale by a linear fit on per-identity means of TRAINING identities, tailor_v9
ages.py). Same formula and s0 as the voice side; nothing tuned. Per pair, frozen models, training-only maps.
Fixed before any result:
  PRIMARY  p032 + wf (age term x wv x wf), cue weights unchanged
  diag     wf only (no wv); joint spread s = sqrt(sv^2 + sf^2), weight 1/(1+(s/8)^2) (report only)
  bar vs p032 (CV 15.21 / new estimator full 15.91): full gain >= 0.2 with CV not worse by > 0.1 = replacement,
           0.1-0.2 = upload candidate; the holdout-run reading must not contradict; seed halves reported.
Estimator = ground_truth_v0/new, NOT CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/faceconf.py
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
MEM = [f"{k}_{t}" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]
S0 = 8.0
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]


def w(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (s / S0) ** 2)


def main() -> None:
    hold = [f"{n}_flipb" for n in MEM]
    full = [f"{n}_full_flipb" for n in MEM]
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
    sv = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0)) for i in idx]
    sf = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("mivolo", "insight")]), 0)) for i in idx]
    for name, s in (("voice", sv[0]), ("face", sf[0])):
        print(f"{name}-age spread on CV pairs: median {np.median(s):.2f} y, mean weight {w(s).mean():.3f}", flush=True)
    for name, s in (("voice", sv[1]), ("face", sf[1])):
        bn = pairs.lang.to_numpy() == "Bangla"
        print(f"{name}-age spread on dev pairs: median English {np.median(s[~bn]):.2f} y / Bangla {np.median(s[bn]):.2f} y"
              f" (description only, not used)", flush=True)

    def sims(names_h, names_f):
        cv, dh = mean_of(names_h, None)
        _, df = mean_of(names_f, None)
        base = [C.add(0, gen[i], age[i], ngs[i], BASE) for i in range(3)]
        return [s - b for s, b in zip((cv, dh, df), base, strict=True)]

    rows = []

    def report(tag, raw, weight, zname=None, group="all"):
        s = [C.add(raw[i], gen[i], age[i] * weight[i], ngs[i], BASE) for i in range(3)]
        f = C.new_eer(s[2], pairs, lab)
        r = {"group": group, "what": tag, "cv": cv_from_scores(s[0], trials)["cv_overall"],
             "hold": C.new_eer(s[1], pairs, lab)["overall"], "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    raw = sims(hold, full)
    wv = [w(sv[i]) for i in range(3)]
    wf = [w(sf[i]) for i in range(3)]
    report("p032 (reconstructed; logged CV 15.21 / full 15.91)", raw, wv, "fc_p032_check.zip")
    report("PRIMARY p032 + face confidence (wv x wf)", raw, [wv[i] * wf[i] for i in range(3)], "fc_p032_faceconf_full.zip")
    report("diag: face confidence only (wf)", raw, wf)
    report("diag: joint spread sqrt(sv^2+sf^2)", raw, [w(np.sqrt(sv[i] ** 2 + sf[i] ** 2)) for i in range(3)])
    for half, keep in (("seeds 0-2", lambda n: "s345" not in n), ("seeds 3-5", lambda n: "s345" in n)):
        r_h = sims([n for n in hold if keep(n)], [n for n in full if keep(n)])
        report("p032", r_h, wv, group=half)
        report("PRIMARY", r_h, [wv[i] * wf[i] for i in range(3)], group=half)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "faceconf.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
