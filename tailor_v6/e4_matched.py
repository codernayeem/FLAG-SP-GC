"""E4 step 1 (tailor_v6): which encoder carries face-voice information beyond gender and age?

TV_ROOT=tailor_v6 python tailor_v6/e4_matched.py [run names ...]   (default: every e4_* run) -> analysis/e4_matched.md

For each probe head (one face encoder or one voice encoder swapped, sweeps/e4_probe.sh) local CV EER (holdout ids,
mean of the 8 CV cells) on all trials, on attribute-MATCHED negatives (same predicted gender and |face age - calibrated
voice age| <= 5 years; positives kept) and on MISMATCHED negatives. "emb" = the learned embedding cosine alone (the
additive gender and age cues removed), so matched-negative EER measures what the features carry beyond the two
attributes. Training ids only; no dev data.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from e1_cues import AW, SNAP, cells, find_run
from tv1 import data as D
from tv1 import split as SP
from tv1.attrs import age_calibration, attr
from tv2.system import snapshot

GW = 0.03
OUT = D.REPO / os.environ.get("E4_OUT", "tailor_v6/analysis/e4_matched.md")


def setup():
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
    track = np.array([c.split("/")[1] for c in trials.cell])
    cues = GW * (pf * pv + (1 - pf) * (1 - pv)) * (track == "no_gender") + AW * np.nan_to_num(-gap / 10.0)
    return trials, matched, trials.label == 1, cues


def main(names: list[str]) -> None:
    trials, matched, pos, cues = setup()
    if not names:
        names = sorted({d.name.split("_", 1)[1] for d in (D.REPO / "tailor_v6" / "runs").glob("*_e4_*")
                        if (d / "cv_sim.npy").exists()})
    rows = []
    for n in names:
        cv = np.load(find_run(n) / "cv_sim.npy").astype(np.float64)
        r = {"run": n}
        for k, s in (("sys", cv), ("emb", cv - cues)):
            r[f"{k}_all"] = cells(trials, s)["cv_overall"]
            r[f"{k}_matched"] = _masked(trials, s, pos | (~pos & matched))
            r[f"{k}_mismatched"] = _masked(trials, s, pos | (~pos & ~matched))
        rows.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    share = float((~pos & matched).sum() / (~pos).sum())
    with OUT.open("a") as fh:
        fh.write(f"\n## {pd.Timestamp.now():%Y-%m-%d %H:%M} (matched negatives: {100 * share:.1f}% of negatives)\n\n"
                 + t.to_markdown(index=False) + "\n")


def _masked(trials, s, m) -> float:
    from flag.metrics import eer

    out = []
    for c in SP.CV_CELLS:
        k = (trials.cell == c) & m
        out.append(100 * eer(trials.label[k], s[k]))
    return float(np.mean(out))


if __name__ == "__main__":
    main(sys.argv[1:])
