"""tailor_v9 step 5 (2026-10-31, USER: "Start & go from step 2"): re-tune the score cue weights of p026 on CV, checked on
the NEW dev estimator (ground_truth_v0/new, estimator, not CodaBench).

Every p026 member adds the same cues to its similarity (gender agreement w 0.03 on no_gender lists, age agreement w 0.06
on both tracks; Scorer statistics from training identities only, `held` = the holdout ids for holdout and full runs).
The cue terms do not depend on the model, so the family's cue-free similarity is family - cues, and any other weights
can be added back without rescoring. `--check RUN_RAW` compares that reconstruction with one member rescored with both
cues at 0 (tv2.rescore). Weights may switch by track (allowed), never by language.

TV_ROOT=tailor_v7/x8 python tailor_v9/cues.py [--check RUN_RAW]
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from flag.metrics import eer
from tv1 import data as D
from tv1 import score as S
from tv1 import split as SP
from tv1.run import cv_from_scores
from tv2.family import mean_of, member_snapshot, run_dir
from tv2.system import snapshot

REPO = D.REPO
OUT = REPO / "tailor_v9" / "runs" / "cues"
M = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
P026 = [f"{m}_{t}" for t in ("e_s2", "g_peg") for m in M]
BASE = {"g_ng": 0.03, "g_g": 0.0, "a_ng": 0.06, "a_g": 0.06}
# fixed before any result: age weights per track, gender weight per track, two voice-age sources
GRID = {"g_ng": [0, 0.015, 0.03, 0.045, 0.06, 0.09], "g_g": [0, 0.03], "a_ng": [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2],
        "a_g": [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2]}
LAB = REPO / "ground_truth_v0" / "new" / "labels.csv"


class _Rows:
    def __init__(self, rows):
        self.rows = rows


def cue_terms(held, trials, pairs) -> dict:
    """Unweighted cue features for CV trials and dev pairs: gender agreement, age agreement (audeering voice age with
    the training calibration, and the ridge voice-age regressor)."""
    fb, vb = _Rows(D.rows_table("face")), _Rows(D.rows_table("voice"))
    out = {}
    for voice in ("age", "ridge"):
        sc = S.Scorer({"gender_agree": {"w": 1.0, "tracks": ["no_gender", "gender"]}, "age_agree": {"w": 1.0, "voice": voice}},
                      None, fb, vb, None, held)
        tcv = np.array([c.split("/")[1] for c in trials.cell])
        z = np.zeros(len(trials.cell))
        fr, vr = fb.rows, vb.rows
        out[f"age_{voice}_cv"] = sc.age(z, fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
                                       vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice], tcv)
        ch = np.array(["challenge"] * len(pairs))
        out[f"age_{voice}_dev"] = sc.age(np.zeros(len(pairs)), ch, pairs.face_sha1.to_numpy(), ch,
                                         pairs.voice_sha1.to_numpy(), pairs.track.to_numpy())
        if voice == "age":
            pf = D.p_male("face", fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face])
            pv = D.p_male("voice", vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice])
            out["gen_cv"] = sc.agree(z, pf, pv, tcv)
            pf = D.p_male("face", ch, pairs.face_sha1.to_numpy())
            pv = D.p_male("voice", ch, pairs.voice_sha1.to_numpy())
            out["gen_dev"] = sc.agree(np.zeros(len(pairs)), pf, pv, pairs.track.to_numpy())
    return out


def add(raw, gen, age, ng, w) -> np.ndarray:
    return (raw + np.where(ng, w["g_ng"], w["g_g"]) * gen + np.where(ng, w["a_ng"], w["a_g"]) * age)


def new_eer(dev, pairs, lab) -> dict:
    j = pairs[["pair_id", "track", "lang"]].assign(sim=dev).merge(lab, on=["pair_id", "track"])
    out = {f"{t}/{lang}": 100 * eer(g.label, g.sim) for (t, lang), g in j.groupby(["track", "lang"])}
    out["overall"] = float(np.mean(list(out.values())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    full = [f"{n}_full" for n in P026]
    with snapshot(member_snapshot(P026 + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = cue_terms(held, trials, pairs)
    lab = pd.read_csv(LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv_h, dev_h = mean_of(P026, None)
    _, dev_f = mean_of(full, None)
    for voice in ("age",):  # members were scored with the audeering voice age
        raw_cv = cv_h - add(0, cues["gen_cv"], cues[f"age_{voice}_cv"], ng_cv, BASE)
        raw_h = dev_h - add(0, cues["gen_dev"], cues[f"age_{voice}_dev"], ng_dev, BASE)
        raw_f = dev_f - add(0, cues["gen_dev"], cues[f"age_{voice}_dev"], ng_dev, BASE)
    if a.check:
        r = run_dir(a.check)
        mem = a.check.removesuffix("_raw")
        orig = pd.read_parquet(run_dir(mem) / "dev_sim.parquet").sim.to_numpy(np.float64)
        rr = pd.read_parquet(r / "dev_sim.parquet").sim.to_numpy(np.float64)
        rec = orig - add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, BASE)
        oc = np.load(run_dir(mem) / "cv_sim.npy").astype(np.float64)
        rc = np.load(r / "cv_sim.npy").astype(np.float64)
        recc = oc - add(0, cues["gen_cv"], cues["age_age_cv"], ng_cv, BASE)
        print(f"check {mem}: dev max |rec - raw| {np.abs(rec - rr).max():.2e}, cv {np.abs(recc - rc).max():.2e}")
    rows = []
    for voice in ("age", "ridge"):
        for vals in itertools.product(*GRID.values()):
            w = dict(zip(GRID, vals))
            r = {"voice": voice, **w,
                 "cv": cv_from_scores(add(raw_cv, cues["gen_cv"], cues[f"age_{voice}_cv"], ng_cv, w), trials)["cv_overall"]}
            rows.append(r)
    df = pd.DataFrame(rows).sort_values("cv")
    # the new estimator only for the base, the CV-best and the top CV settings (selection is on CV)
    top = df.head(10).to_dict("records")
    base = {"voice": "age", **BASE}
    base["cv"] = cv_from_scores(add(raw_cv, cues["gen_cv"], cues["age_age_cv"], ng_cv, BASE), trials)["cv_overall"]
    out = []
    for r in [base] + top:
        w = {k: r[k] for k in GRID}
        age = cues[f"age_{r['voice']}_dev"]
        h = new_eer(add(raw_h, cues["gen_dev"], age, ng_dev, w), pairs, lab)
        f = new_eer(add(raw_f, cues["gen_dev"], age, ng_dev, w), pairs, lab)
        out.append({**r, "new_hold": h["overall"], "new_full": f["overall"], **{f"full:{k}": v for k, v in f.items() if k != "overall"}})
    res = pd.DataFrame(out)
    df.to_csv(OUT / "grid_cv.csv", index=False)
    res.to_csv(OUT / "top.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    # marginal views on CV (all other weights at their CV-best values)
    best = df.iloc[0]
    for k in GRID:
        m = df[(df.voice == best.voice) & np.all([df[o] == best[o] for o in GRID if o != k], axis=0)].sort_values(k)
        print(k, " ".join(f"{v}:{c:.2f}" for v, c in zip(m[k], m.cv)))
    print("best per voice-age source:", df.groupby("voice").cv.min().round(3).to_dict())
    (OUT / "base_check.json").write_text(json.dumps({"base_cv": base["cv"]}))


if __name__ == "__main__":
    main()
