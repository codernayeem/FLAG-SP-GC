"""D score-level fusion (tailor_v5): fuse the members of a fam6 family with weights and statistics from local CV only.

TV_ROOT=tailor_v5 python tailor_v5/d_scorefuse.py TAG   (members <m>_TAG = holdout, <m>_TAG_full = all identities)
e.g. TAG = add100ft (p021/p022 members), or the D final tag. Output: analysis/d_scorefuse.md, zips in analysis/d_fuse/.

Each member's similarity minus its additive cues (read from the member's own score config) is its base score. The
holdout members' CV scores (trials of held-out TRAINING identities) fix every weight and statistic; the all-identity
members' dev scores are only scored with them (no dev statistics, every pair on its own):
  mean    equal weights (= tv2.family)
  znorm   each member standardised by the mean / std of its CV impostor scores, then averaged
  cvw     per track, weights on a 0.1 simplex grid minimising that track's CV EER (mean of its two CV cells)
  lr      per track, logistic regression on the standardised member scores (CV trials), coefficients as weights
The fused base is mapped affinely (CV impostor statistics) onto the scale of the mean fusion, then the p022 cues are
added back: 0.03 * P(same gender) on no_gender lists, 0.06 * age agreement on English lists (all CV trials).
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
import yaml
from b4_attr import OUT, SNAP, cells, find_run
from sklearn.linear_model import LogisticRegression
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.attrs import age_agreement, age_calibration
from tv2.system import snapshot

from flag.metrics import eer

MEMBERS = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
P022 = {"gender_agree": {"w": 0.03, "tracks": ["no_gender"]}, "age_agree": {"w": 0.06, "langs": ["English"]}}
TRACKS = ("no_gender", "gender")


def cue(score: dict, track, lang, g, a) -> np.ndarray:
    out = np.zeros(len(track))
    ga = score.get("gender_agree")
    if ga:
        out += ga.get("w", 0.03) * g * np.isin(track, ga.get("tracks", ["no_gender"]))
    aa = score.get("age_agree")
    if aa:
        if aa.get("voice", "age") != "age":
            raise ValueError("only the audeering age cue is handled")
        m = np.isin(track, aa.get("tracks", list(TRACKS)))
        if lang is not None and "langs" in aa:
            m &= np.isin(lang, aa["langs"])
        out += aa.get("w", 0.06) * a * m
    return out


def track_eer(trials, s, track: str) -> float:
    return float(np.mean([100 * eer(trials.label[trials.cell == c], s[trials.cell == c])
                          for c in SP.CV_CELLS if c.endswith("/" + track)]))


def main(tag: str) -> None:
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        calib = age_calibration(held)
    pairs = D.dev_pairs()
    ch = np.array(["challenge"] * len(pairs))
    fs, fh = fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face]
    vs, vh = vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]
    same = lambda a, b: a * b + (1 - a) * (1 - b)  # noqa: E731
    side = {"cv": (np.array([c.split("/")[1] for c in trials.cell]), None,
                   same(D.p_male("face", fs, fh), D.p_male("voice", vs, vh)), age_agreement(fs, fh, vs, vh, calib)),
            "dev": (pairs.track.to_numpy(), pairs.lang.to_numpy(),
                    same(D.p_male("face", ch, pairs.face_sha1.to_numpy()), D.p_male("voice", ch, pairs.voice_sha1.to_numpy())),
                    age_agreement(ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy(), calib))}
    cvb, devb = [], []
    for m in MEMBERS:
        h, f = find_run(f"{m}_{tag}"), find_run(f"{m}_{tag}_full")
        sc_h = (yaml.safe_load((h / "config.yaml").read_text()).get("score") or {})
        sc_f = (yaml.safe_load((f / "config.yaml").read_text()).get("score") or {})
        cvb.append(np.load(h / "cv_sim.npy").astype(np.float64) - cue(sc_h, *side["cv"]))
        dv = pd.read_parquet(f / "dev_sim.parquet")
        assert (dv.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all(), f"{f.name}: dev order differs"
        devb.append(dv.sim.to_numpy(np.float64) - cue(sc_f, *side["dev"]))
    cvb, devb = np.stack(cvb, 1), np.stack(devb, 1)
    imp = trials.label == 0
    mu, sd = cvb[imp].mean(0), cvb[imp].std(0)
    cv_tr, dev_tr = side["cv"][0], side["dev"][0]

    def per_track(wfun) -> tuple[np.ndarray, np.ndarray, dict]:
        """Weights per track on standardised (z) or raw base scores; returns fused CV and dev bases."""
        cv, dev, ws = np.zeros(len(cvb)), np.zeros(len(devb)), {}
        for t in TRACKS:
            w, zs = wfun(t)
            a, b = (cvb - mu) / sd if zs else cvb, (devb - mu) / sd if zs else devb
            cv[cv_tr == t], dev[dev_tr == t] = a[cv_tr == t] @ w, b[dev_tr == t] @ w
            ws[t] = np.round(w, 3).tolist()
        return cv, dev, ws

    eq = np.ones(len(MEMBERS)) / len(MEMBERS)
    ref_cv = cvb @ eq
    grid = [np.array(c) / 10 for c in itertools.product(range(11), repeat=len(MEMBERS)) if sum(c) == 10]

    def cvw(t: str):
        def score(w):
            s = cvb @ w
            return track_eer(trials, s + cue(P022, *side["cv"]), t)
        return min(grid, key=score), False

    def lr(t: str):
        k = cv_tr == t
        z = (cvb[k] - mu) / sd
        c = LogisticRegression(C=1.0, max_iter=1000).fit(z, trials.label[k]).coef_[0]
        return c / c.sum(), True

    methods = {"mean": lambda t: (eq, False), "znorm": lambda t: (eq, True), "cvw": cvw, "lr": lr}
    rows = []
    (OUT / "d_fuse").mkdir(parents=True, exist_ok=True)
    for name, wfun in methods.items():
        cv, dev, ws = per_track(wfun)
        # affine map onto the mean fusion's scale (CV impostor mean / std), so the fixed cue weights keep their effect
        a = ref_cv[imp].std() / cv[imp].std()
        b = ref_cv[imp].mean() - a * cv[imp].mean()
        cv, dev = a * cv + b + cue(P022, *side["cv"]), a * dev + b + cue(P022, *side["dev"])
        r = {"method": name, **{k: round(v, 2) for k, v in cells(trials, cv).items()}, "weights": ws}
        zp = E.write_dev_zip(pd.Series(dev, index=pairs.index), pairs, OUT / "d_fuse" / f"{tag}_{name}.zip")
        r.update({f"est_{k}": round(v, 2) for k, v in E.estimate(zp).items()})
        rows.append(r)
        print(name, r["cv_overall"], r["est_overall"], ws, flush=True)
    t = pd.DataFrame(rows)
    md = [f"## {tag} ({pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          "CV: holdout members; est_*: all-identity members, estimator (NOT CodaBench); p022 cues added back.", "",
          t[["method", "cv_overall", "est_ng_en", "est_ng_bn", "est_g_en", "est_g_bn", "est_overall", "weights"]]
          .to_markdown(index=False), ""]
    with (OUT / "d_scorefuse.md").open("a") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
