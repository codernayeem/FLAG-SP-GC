"""tailor_v12 step 6 (2026-11-09, USER "Go"): p032's holdout-run models as extra members. CPU, no training.

p032 averages its 16 full-run member runs (8 configs x 2 seed halves, 48 heads). The 16 holdout-run twins (same
configs and seeds, trained without the 502 held-out ids) are trained already; step 4 showed p032's gain is an ensemble
effect, and the holdout runs saw a different identity set. Rules: training-only models, every pair scored on its own.
Fixed before any result:
  PRIMARY  mean of the 16 full-run + 16 holdout-run members (equal weight per member run), flip, p032 scoring
  REF      p032 (new estimator full 15.91)
  diag     the same per seed half (s012, s345); full + hold with weight 2:1 (report only)
  bar      full-run gain >= 0.2 = replacement, 0.1-0.2 = upload candidate; there is no independent CV or holdout
           reading for a family that contains full runs, so BOTH seed halves must show the gain (>= 0.1 each).
Estimator = ground_truth_v0/new, NOT CodaBench.
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/holdmix.py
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
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
HALVES = {"s012": ("g_peg_g09", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}


def names(halves) -> list[str]:
    return [f"{k}_{t}" for h in halves for t in HALVES[h] for k in SD.KINDS]


def main() -> None:
    allm = names(HALVES)
    with snapshot(member_snapshot([f"{n}{s}_flipb" for n in allm for s in ("", "_full")])):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ngd = pairs.track.to_numpy() == "no_gender"
    sv = np.nan_to_num(np.nanstd(np.stack([ag[k][1] for k in ("aud", "aud24", "ridge")]), 0))
    wv = 1.0 / (1.0 + (sv / 8.0) ** 2)

    def dev(members, w_full: float = 1.0) -> np.ndarray:
        _, df = mean_of([f"{n}_full_flipb" for n in members], None)
        if w_full is None:
            raw = df
        else:
            _, dh = mean_of([f"{n}_flipb" for n in members], None)
            raw = (w_full * df + dh) / (w_full + 1)
        raw = raw - C.add(0, cues["gen_dev"], cues["age_age_dev"], ngd, BASE)
        return C.add(raw, cues["gen_dev"], cues["age_age_dev"] * wv, ngd, BASE)

    rows = []

    def report(what, s, group, zname=None):
        f = C.new_eer(s, pairs, lab)
        r = {"group": group, "what": what, "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s, index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    report("REF p032 (full runs only; logged 15.91)", dev(allm, None), "6 seeds", "hm_p032_check.zip")
    report("PRIMARY full + hold (1:1)", dev(allm, 1.0), "6 seeds", "hm_primary_full.zip")
    report("diag full + hold (2:1)", dev(allm, 2.0), "6 seeds")
    for h in HALVES:
        report("p032 half", dev(names([h]), None), h)
        report("PRIMARY half", dev(names([h]), 1.0), h)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "holdmix.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
