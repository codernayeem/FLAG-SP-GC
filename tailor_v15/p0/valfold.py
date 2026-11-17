"""PLAN_V step 4 (11-17): step x cue grids of the FOLD reruns (vf_*: held-out training ids of split seed 0), per signal:
  feval   eval estimator on the fold models' own eval heads (val/heads/vf_*; the truth for these models; not CodaBench)
  fdev    dev lists with ground-v0 pseudo-labels (reported only; USER 11-17: never a selector)
  cv      V0: tv1.split.build_trials(held, 0) (current training CV)
  <v2*>   V2 eval-like variants (val/trials/<name>.parquet, p0/v2trials.py)
Training-trial signals: track score = mean(mean over heard groups, mean over unheard groups); a group's EER is the mean
over its lists. Cues additive as in valgrid.py (cached: gender_agree .09 ng, age .06 ng / 0 g; calibration = the
scorer's, age_calibration(holdout_ids(0)) under the members' rows snapshot).
usage: valfold.py SIGNAL...   -> p0/valgrid_<signal>.csv (same schema as valgrid.py; regret: TRUTH=feval valregret.py)"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import valgrid as VG  # noqa: E402
from selsplit import eer_fast  # noqa: E402
from tv1 import attrs as A, data as D, split as SP  # noqa: E402
from tv2.system import snapshot  # noqa: E402

VAL = VG.WORK / "val"
SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}


def vdir(recipe):
    return f"{VG.PRE}vf_{'base' if recipe == 'full' else recipe}_full"


def train_terms(fsrc, fsha, vsrc, vsha, calib):
    pf, pv = D.p_male("face", fsrc, fsha), D.p_male("voice", vsrc, vsha)
    return pf * pv + (1 - pf) * (1 - pv), A.age_agreement(fsrc, fsha, vsrc, vsha, calib)


def setup(sig):
    """-> file prefix, folder fn, same, agr, track arrays, scorer(sim, track) -> per-track EER"""
    with snapshot(SNAP):
        calib = A.age_calibration(SP.holdout_ids(0, None))
        if sig == "cv":
            tr = SP.build_trials(SP.holdout_ids(0, None), 0)
            fr, vr = D.rows_table("face").reset_index(drop=True), D.rows_table("voice").reset_index(drop=True)
            cell, y = tr.cell, tr.label.astype(int)
            same, agr = train_terms(fr.source.to_numpy()[tr.face], fr.sha1.to_numpy()[tr.face],
                                    vr.source.to_numpy()[tr.voice], vr.sha1.to_numpy()[tr.voice], calib)
            lst = cell  # one list per cell
            grp = np.array([c.split("/")[0] for c in cell])
        elif sig.startswith("v2"):
            t = pd.read_parquet(VAL / "trials" / f"{sig}.parquet")
            cell, y = t.cell.to_numpy(), t.label.to_numpy().astype(int)
            same, agr = train_terms(t.face_source.to_numpy(), t.face_sha1.to_numpy(), t.voice_source.to_numpy(),
                                    t.voice_sha1.to_numpy(), calib)
            lst = cell
            grp = np.array([re.sub(r"_l\d+$", "", c.split("/")[0]) for c in cell])
    track = np.array([c.split("/")[1] for c in cell])
    heard = np.array(["_heard" in g for g in grp])
    idx = {}
    for tk in ("no_gender", "gender"):
        gs = {}
        for g in np.unique(grp[track == tk]):
            ls = [np.flatnonzero(lst == l) for l in np.unique(lst[(grp == g) & (track == tk)])]
            gs[g] = ls
        idx[tk] = gs

    def score(sim, tk):
        h, u = [], []
        for g, ls in idx[tk].items():
            v = np.mean([eer_fast(sim[i], y[i]) for i in ls])
            (h if "_heard" in g else u).append(v)
        return np.mean([np.mean(h), np.mean(u)])

    return same, agr, track, score


def grid(sig):
    rows = []
    if sig in ("feval", "fdev"):
        mode = "eval" if sig == "feval" else "dev"
        e, same, agr, masks, ys = VG.setup(mode)
        cellf = lambda sim, m: np.mean([eer_fast(sim[m], yy[m]) for yy in ys])
        score = lambda sim, tk: np.mean([cellf(sim, m) for m in (masks[:2] if tk == "no_gender" else masks[2:])])
        pat = (lambda s, t: VAL / "heads" / vdir(r) / f"seed{s}_step{t}.npy") if sig == "feval" else \
              (lambda s, t: VAL / vdir(r) / f"dev_seed{s}_step{t}.npy")
    else:
        same, agr, track, score = setup(sig)
        pat = lambda s, t: VAL / vdir(r) / f"{sig}_seed{s}_step{t}.npy"
    for r in VG.RECIPES:
        d = pat(0, 0).parent
        st = sorted({int(f.stem.split("step")[1]) for f in d.glob("*seed0_step*.npy")}) if d.exists() else []
        st = [t for t in st if all(pat(s, t).exists() for s in VG.SEEDS)]
        if not st:
            continue
        for t in st:
            S = np.mean([np.load(pat(s, t)).astype(np.float64) for s in VG.SEEDS], 0)
            for wg, wa in itertools.product(VG.WG, VG.WAN):
                rows.append((r, "no_gender", t, wg, wa, score(S + (wg - 0.09) * same + (wa - 0.06) * agr, "no_gender")))
            for wa in VG.WAG:
                rows.append((r, "gender", t, np.nan, wa, score(S + wa * agr, "gender")))
        print(f"{sig} {r}: {len(st)} steps", flush=True)
    df = pd.DataFrame(rows, columns=["recipe", "track", "step", "wg", "wa", "eer"])
    df.to_csv(HERE / f"valgrid_{sig}.csv", index=False)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        grid(s)
