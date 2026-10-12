"""B4 (tailor_v5): how much of each EER cell do demographic attributes alone explain?

TV_ROOT=tailor_v5 python tailor_v5/b4_attr.py [family run names ...]   (default: p020 and fam6_add100ft, holdout + _full)

Per pair, from fixed pretrained attribute models only (no test statistics, every pair scored on its own):
  gender     P(same gender) = pf*pv + (1-pf)*(1-pv)   (MiVOLO face, audeering voice)
  age        -|face age - calibrated voice age| / 10  (MiVOLO face age; audeering voice age mapped to the face scale
             by a linear fit on TRAINING identities, as in the system's age cue)
  attrs      gender + w * age, w chosen on local CV (overall) from a small grid, then applied unchanged to dev
For each family run (holdout members: CV valid):
  system         the family's similarity (embedding cosine + its cues)
  system-agecue / system-gendercue   minus one cue only
  system-cues    the same minus the additive cues (0.03 * gender on no_gender lists, 0.06 * age on all lists; every
                 fam6 member uses exactly these), i.e. the learned embedding alone
  CV only: system EER on attribute-MATCHED negatives (same predicted gender and |age gap| <= 5 years) and on
  MISMATCHED negatives (positives kept in both): how much of the system's accuracy rests on attribute differences.
Dev numbers come from the estimator (not CodaBench). Output: tailor_v5/analysis/b4_attr.md (+ zips in b4/).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from flag.metrics import eer
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.attrs import age_agreement, age_calibration, attr
from tv2.system import snapshot

ROOT = D.REPO / "tailor_v5"
OUT = ROOT / "analysis"
SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}
W_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
GW, AW = 0.03, 0.06  # fam6 cue weights (gender on no_gender lists only, age on both tracks)


def find_run(name: str):
    c = sorted(d for r in ("tailor_v5", "tailor_v4", "tailor_v3", "tailor_v2") for d in (D.REPO / r / "runs").glob(f"*_{name}")
               if (d / "cv_sim.npy").exists())
    if not c:
        raise FileNotFoundError(name)
    return c[-1]


def cells(trials, s, mask=None) -> dict[str, float]:
    m = np.ones(len(s), bool) if mask is None else mask
    out = {}
    for c in np.unique(trials.cell):
        k = (trials.cell == c) & m
        out[c] = 100 * eer(trials.label[k], s[k])
    out["cv_overall"] = float(np.mean([out[c] for c in SP.CV_CELLS]))
    return out


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "b4").mkdir(exist_ok=True)
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        fs, fh = fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face]
        vs, vh = vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]
        calib = age_calibration(held)
    track = np.array([c.split("/")[1] for c in trials.cell])
    pf, pv = D.p_male("face", fs, fh), D.p_male("voice", vs, vh)
    g_cv = pf * pv + (1 - pf) * (1 - pv)
    a_cv = age_agreement(fs, fh, vs, vh, calib)
    gap = np.abs(attr("face", "age", fs, fh) - (calib[0] + calib[1] * attr("voice", "age", vs, vh)))
    matched = ((pf > 0.5) == (pv > 0.5)) & (gap <= 5)
    pos = trials.label == 1

    pairs = D.dev_pairs()
    ch = np.array(["challenge"] * len(pairs))
    g_dev = (lambda a, b: a * b + (1 - a) * (1 - b))(D.p_male("face", ch, pairs.face_sha1.to_numpy()),
                                                       D.p_male("voice", ch, pairs.voice_sha1.to_numpy()))
    a_dev = age_agreement(ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy(), calib)
    dtrack = pairs.track.to_numpy()

    grid = {w: cells(trials, g_cv + w * a_cv)["cv_overall"] for w in W_GRID}
    w_best = min(grid, key=grid.get)
    rows = []

    def add(label: str, cv_s, dev_s, extra: dict | None = None):
        r = {"scorer": label, **{k: round(v, 2) for k, v in cells(trials, cv_s).items()}}
        if dev_s is not None:
            zp = E.write_dev_zip(pd.Series(dev_s, index=pairs.index), pairs, OUT / "b4" / f"{label.replace(' ', '_')}.zip")
            r.update({f"est_{k}": round(v, 2) for k, v in E.estimate(zp).items()})
        r.update(extra or {})
        rows.append(r)
        print(label, r.get("cv_overall"), r.get("est_overall"), flush=True)

    add("gender only", g_cv, g_dev)
    add("age only", a_cv, a_dev)
    add(f"attrs (w={w_best})", g_cv + w_best * a_cv, g_dev + w_best * a_dev)
    for n in names:
        d = find_run(n)
        cv = np.load(d / "cv_sim.npy").astype(np.float64)
        dev = pd.read_parquet(d / "dev_sim.parquet")
        assert len(cv) == len(trials.label) and (dev.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all(), n
        dv = dev.sim.to_numpy(np.float64)
        cues_cv = GW * g_cv * (track == "no_gender") + AW * a_cv
        cues_dev = GW * g_dev * (dtrack == "no_gender") + AW * a_dev
        add(f"{n} system", cv, dv)
        add(f"{n} system-cues", cv - cues_cv, dv - cues_dev)
        add(f"{n} system-agecue", cv - AW * a_cv, dv - AW * a_dev)
        add(f"{n} system-gendercue", cv - GW * g_cv * (track == "no_gender"), dv - GW * g_dev * (dtrack == "no_gender"))
        if n.endswith("_full"):
            continue  # all-identity members: CV is contaminated, only the estimator rows mean something
        for tag, m in (("matched negs", matched), ("mismatched negs", ~matched)):
            r = {"scorer": f"{n} system, {tag}", **{k: round(v, 2) for k, v in cells(trials, cv, pos | (~pos & m)).items()}}
            rows.append(r)
    t = pd.DataFrame(rows)
    share = pd.Series({c: float((matched & ~pos & (trials.cell == c)).sum() / (~pos & (trials.cell == c)).sum())
                       for c in np.unique(trials.cell)}).round(3)
    md = [f"# B4 attribute analysis ({pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          "CV cells: local holdout (split seed 0, snapshot s2). est_*: ground-truth estimator on dev lists, NOT CodaBench.",
          f"attrs weight grid on CV overall: {grid}", "",
          "Share of negatives that are attribute-matched (same predicted gender, |age gap| <= 5 y), per CV cell:",
          share.to_string(), "", t.to_markdown(index=False)]
    (OUT / "b4_attr.md").write_text("\n".join(md) + "\n")
    t.to_csv(OUT / "b4_attr.csv", index=False)
    print(f"wrote {OUT / 'b4_attr.md'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["fam6_v4_5050", "fam6_add100ft", "fam6_v4_5050_full", "fam6_add100ft_full"])
