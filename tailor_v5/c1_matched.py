"""C1 (tailor_v5): local CV EER of probe families on attribute-MATCHED vs mismatched negatives (B4 definition: same
predicted gender and |face age - calibrated voice age| <= 5 years; positives kept in both).

TV_ROOT=tailor_v5 python tailor_v5/c1_matched.py c1_ref c1_wg03 ...   -> prints a table, appends to analysis/c1_matched.md
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from b4_attr import SNAP, cells, find_run
from tv1 import data as D
from tv1 import split as SP
from tv1.attrs import age_calibration, attr
from tv2.system import snapshot

OUT = D.REPO / "tailor_v5" / "analysis" / "c1_matched.md"


def masks():
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        calib = age_calibration(held)
    fs, fh = fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face]
    vs, vh = vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]
    pf, pv = D.p_male("face", fs, fh), D.p_male("voice", vs, vh)
    gap = np.abs(attr("face", "age", fs, fh) - (calib[0] + calib[1] * attr("voice", "age", vs, vh)))
    matched = ((pf > 0.5) == (pv > 0.5)) & (gap <= 5)
    return trials, matched, trials.label == 1


def main(names: list[str]) -> None:
    trials, matched, pos = masks()
    rows = []
    for n in names:
        cv = np.load(find_run(n) / "cv_sim.npy").astype(np.float64)
        r = {"family": n, "cv_all": cells(trials, cv)["cv_overall"],
             "cv_matched": cells(trials, cv, pos | (~pos & matched))["cv_overall"],
             "cv_mismatched": cells(trials, cv, pos | (~pos & ~matched))["cv_overall"]}
        rows.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    with OUT.open("a") as fh:
        fh.write(f"\n## {pd.Timestamp.now():%Y-%m-%d %H:%M}\n\n" + t.to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
