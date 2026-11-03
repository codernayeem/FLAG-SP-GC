"""tailor_v10 step 2 (2026-10-31): age-cue shape (A) and a gender-track member mix (B) on p027's member scores,
selected on holdout CV, checked on the NEW dev estimator (ground_truth_v0/new, estimator, not CodaBench). No training.
Plan and rule: tailor_v10/NOTES.md step 2.

TV_ROOT=tailor_v7/x8 python tailor_v10/track.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
from errors import KINDS, P027, TAGS  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v10" / "runs"
BASE = {"g_ng": 0.09, "g_g": 0.0, "a_ng": 0.06, "a_g": 0.06}  # p027
SHAPES = [("cap", c) for c in (8, 10, 12, 15, 20, np.inf)] + [("dead", d) for d in (1, 2, 3)]
AW = [0.045, 0.06, 0.075, 0.09]
KW = [0, 0.5, 1, 1.5]
G_CELLS = ("flag_heard/gender", "mav_unheard/gender")


def shape(gap: np.ndarray, kind: str, p: float) -> np.ndarray:
    return -(np.minimum(gap, p) if kind == "cap" else np.maximum(gap - p, 0.0)) / 10.0


def main() -> None:
    full = [f"{n}_full" for n in P027]
    with snapshot(member_snapshot(P027 + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    gap_cv, gap_dev = -10.0 * cues["age_age_cv"], -10.0 * cues["age_age_dev"]
    assert np.isfinite(gap_cv).all() and np.isfinite(gap_dev).all()
    cue_cv = C.add(0, cues["gen_cv"], cues["age_age_cv"], ng_cv, BASE)
    cue_dev = C.add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, BASE)
    # cue-free similarity per member kind: holdout CV, holdout dev, full dev
    raw = {}
    for k in KINDS:
        cv, dh = mean_of([f"{k}_{t}" for t in TAGS], None)
        _, df_ = mean_of([f"{k}_{t}_full" for t in TAGS], None)
        raw[k] = (cv - cue_cv, dh - cue_dev, df_ - cue_dev)

    def score(kw, sk, sp, w):
        """(cv, dev holdout, dev full) similarities: no_gender = equal kind mean, gender = kind weights kw."""
        out = []
        for i, (ng, gen, age_gap) in enumerate(((ng_cv, cues["gen_cv"], gap_cv), (ng_dev, cues["gen_dev"], gap_dev),
                                                (ng_dev, cues["gen_dev"], gap_dev))):
            a = np.mean([raw[k][i] for k in KINDS], 0)
            b = sum(x * raw[k][i] for k, x in zip(KINDS, kw)) / sum(kw)
            out.append(C.add(np.where(ng, a, b), gen, shape(age_gap, sk, sp), ng, w))
        return out

    def est(s, tag):
        h = C.new_eer(s[1], pairs, lab)
        f = C.new_eer(s[2], pairs, lab)
        return {"what": tag, "new_hold": h["overall"], "new_full": f["overall"], **{f"full:{c}": v for c, v in f.items() if c != "overall"}}

    eq = (1, 1, 1, 1)
    s0 = score(eq, "cap", np.inf, BASE)
    ref_cv = cv_from_scores(s0[0], trials)
    print(f"check: p027 reconstruction CV {ref_cv['cv_overall']:.3f} (logged 15.224)")
    res = [{**est(s0, "p027 (reconstructed)"), "cv": ref_cv["cv_overall"], "cv_g": np.mean([ref_cv[c] for c in G_CELLS])}]

    # A: age-cue shape x age weights per track, selection on cv_overall
    rows = []
    for (sk, sp), a_ng, a_g in itertools.product(SHAPES, AW, AW):
        w = {**BASE, "a_ng": a_ng, "a_g": a_g}
        cv = cv_from_scores(score(eq, sk, sp, w)[0], trials)
        rows.append({"shape": sk, "p": sp, "a_ng": a_ng, "a_g": a_g, "cv": cv["cv_overall"],
                     "cv_g": np.mean([cv[c] for c in G_CELLS]), **{f"cv:{c}": cv[c] for c in SP.CV_CELLS}})
    A = pd.DataFrame(rows).sort_values("cv")
    A.to_csv(OUT / "track_A.csv", index=False)
    print("\nA: best per shape (CV)")
    print(A.groupby(["shape", "p"]).head(1).sort_values(["shape", "p"]).round(3).to_string(index=False))
    a = A.iloc[0]
    wA = {**BASE, "a_ng": a.a_ng, "a_g": a.a_g}
    sA = score(eq, a["shape"], a.p, wA)
    res.append({**est(sA, f"A: {a['shape']} {a.p} a_ng {a.a_ng} a_g {a.a_g}"), "cv": a.cv, "cv_g": a.cv_g})

    # B: gender-track kind weights, selection on the CV gender-cell mean; with p027 cues, then on top of A
    for tag, (sk, sp, w) in (("B", ("cap", np.inf, BASE)), ("A+B", (a["shape"], a.p, wA))):
        rows = []
        for kw in itertools.product(KW, repeat=len(KINDS)):
            if sum(kw) == 0:
                continue
            cv = cv_from_scores(score(kw, sk, sp, w)[0], trials)
            rows.append({"kw": kw, "cv": cv["cv_overall"], "cv_g": np.mean([cv[c] for c in G_CELLS])})
        B = pd.DataFrame(rows).sort_values("cv_g")
        B.to_csv(OUT / f"track_{tag.replace('+', '')}.csv", index=False)
        print(f"\n{tag}: top 8 gender-track kind weights {[k.removeprefix('p2r1_') for k in KINDS]} (CV gender mean)")
        print(B.head(8).round(3).to_string(index=False))
        b = B.iloc[0]
        res.append({**est(score(b.kw, sk, sp, w), f"{tag}: kw {b.kw}"), "cv": b.cv, "cv_g": b.cv_g})
    out = pd.DataFrame(res)
    out.to_csv(OUT / "track_top.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nSelected settings (CV; new estimator, not CodaBench)")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
