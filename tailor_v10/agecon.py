"""tailor_v10 step 5: confidence-weighted age cue on p027's member scores (plan and rule: tailor_v10/NOTES.md step 5).
New dev estimator = ground_truth_v0/new (estimator, not CodaBench). No training.

TV_ROOT=tailor_v7/x8 python tailor_v10/agecon.py          # grid on p027, CV-selected setting
TV_ROOT=tailor_v7/x8 python tailor_v10/agecon.py pemg     # the p027-selected setting, unchanged, on fam12_pemg_s6
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import ages as AG  # noqa: E402
import cues as C  # noqa: E402
from errors import P027  # noqa: E402
from track import BASE  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v10" / "runs"
S0 = [2, 3, 4, 6, 8]
AW = [0.06, 0.075, 0.09, 0.12]


PEMG = [n.replace("g_pemc_g09", "g_pemg").replace("g_pemc_s345", "g_pemg_s345") for n in P027]
FIXED = ("V", 8, 0.06, 0.075)  # agecon_top.csv SELECTED on p027 (2026-11-01)


def main() -> None:
    pemg = sys.argv[1:] == ["pemg"]
    mem = PEMG if pemg else P027
    full = [f"{n}_full" for n in mem]
    with snapshot(member_snapshot(mem + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv_h, dev_h = mean_of(mem, None)
    _, dev_f = mean_of(full, None)
    base_cv = C.add(0, cues["gen_cv"], cues["age_age_cv"], ng_cv, BASE)
    base_dev = C.add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, BASE)
    raw = (cv_h - base_cv, dev_h - base_dev, dev_f - base_dev)
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    ng = (ng_cv, ng_dev, ng_dev)

    def spread(i):
        v = np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")])
        sv = np.nan_to_num(np.nanstd(v, 0))
        sf = np.nan_to_num(np.abs(ag["mivolo"][i] - ag["insight"][i]))
        return {"V": sv, "VF": np.sqrt(sv ** 2 + sf ** 2)}

    U = [spread(0), spread(1), spread(1)]
    for k in ("V", "VF"):
        print(f"spread {k}: CV median {np.median(U[0][k]):.2f} p90 {np.percentile(U[0][k], 90):.2f}; "
              f"dev median {np.median(U[1][k]):.2f} p90 {np.percentile(U[1][k], 90):.2f}", flush=True)

    def score(u, s0, w):
        out = []
        for i in range(3):
            c = 1.0 if u is None else 1.0 / (1.0 + (U[i][u] / s0) ** 2)
            out.append(C.add(raw[i], gen[i], age[i] * c, ng[i], w))
        return out

    def est(s, tag, cv):
        h, f = C.new_eer(s[1], pairs, lab), C.new_eer(s[2], pairs, lab)
        return {"what": tag, "cv": cv, "new_hold": h["overall"], "new_full": f["overall"],
                **{f"full:{c}": v for c, v in f.items() if c != "overall"}}

    s = score(None, 1, BASE)
    ref = cv_from_scores(s[0], trials)["cv_overall"]
    tag = "fam12_pemg_s6" if pemg else "p027"
    print(f"check: {tag} reconstruction CV {ref:.3f} (logged {15.09 if pemg else 15.224})", flush=True)
    res = [est(s, tag, ref)]
    if pemg:
        u, s0, a_ng, a_g = FIXED
        w = {**BASE, "a_ng": a_ng, "a_g": a_g}
        sc = score(u, s0, w)
        res.append(est(sc, f"FIXED {u} s0 {s0} a_ng {a_ng} a_g {a_g}", cv_from_scores(sc[0], trials)["cv_overall"]))
        out = pd.DataFrame(res)
        out.to_csv(OUT / "agecon_pemg.csv", index=False)
        print(out.round(3).to_string(index=False))
        return
    rows = []
    for u, s0, a_ng, a_g in itertools.product(("V", "VF"), S0, AW, AW):
        w = {**BASE, "a_ng": a_ng, "a_g": a_g}
        rows.append({"u": u, "s0": s0, "a_ng": a_ng, "a_g": a_g, "cv": cv_from_scores(score(u, s0, w)[0], trials)["cv_overall"]})
    g = pd.DataFrame(rows).sort_values("cv")
    g.to_csv(OUT / "agecon_grid.csv", index=False)
    pd.set_option("display.width", 250)
    print("best per (u, s0):")
    print(g.groupby(["u", "s0"]).head(1).sort_values(["u", "s0"]).round(3).to_string(index=False))
    b = g.iloc[0]
    res.append(est(score(b.u, b.s0, {**BASE, "a_ng": b.a_ng, "a_g": b.a_g}),
                   f"SELECTED {b.u} s0 {b.s0} a_ng {b.a_ng} a_g {b.a_g}", b.cv))
    for u in ("V", "VF"):  # diagnostic: the CV-best of the other spread type
        r = g[g.u == u].iloc[0]
        if r.u != b.u:
            res.append(est(score(r.u, r.s0, {**BASE, "a_ng": r.a_ng, "a_g": r.a_g}),
                           f"best {r.u} s0 {r.s0} a_ng {r.a_ng} a_g {r.a_g}", r.cv))
    out = pd.DataFrame(res)
    out.to_csv(OUT / "agecon_top.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
