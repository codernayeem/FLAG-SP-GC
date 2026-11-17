"""PLAN_V (11-17): per recipe bag (mean of seeds 0-5), per track EER over every cached step x cue-weight grid, on the
eval estimator (truth; not CodaBench) or on the dev lists with ground-v0 pseudo-labels (candidate V1).
Cache heads carry cues gender_agree .09 (no_gender) and age .06 (no_gender) / 0 (gender); cues are additive, so a
weight w is applied as sim + (w - w_cache) * term. Age calibration = members' rows snapshot (as frozen systems).
usage: valgrid.py eval|dev      -> p0/valgrid_<mode>.csv (recipe, track, step, wg, wa, eer)"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
from selsplit import eer_fast  # noqa: E402
from tv1 import attrs as A, data as D, split as SP  # noqa: E402
from tv2 import evallists as EL  # noqa: E402
from tv2.system import snapshot  # noqa: E402

RECIPES = ["full", "p1nolate", "p3vb15", "p4b256vb15", "sh35", "p2b256", "p3sh100", "p2d64", "p4b256st6k", "p2tau03",
           "r_b256d96vb15_s0", "lr03"]
SEEDS = range(6)
WG = (0.0, 0.03, 0.06, 0.09, 0.15, 0.3)          # gender_agree, no_gender lists
WAN = (0.0, 0.01, 0.02, 0.04, 0.06, 0.09)         # age, no_gender lists
WAG = (0.0, 0.01, 0.02, 0.04)                     # age, gender lists
PRE = "p2r1_sg_al618_mav2_snap_"
WORK = R.REPO / "tailor_data/work/v15"


def _calib():
    with snapshot({"voxblink2": {"voice": 32326, "face": 32569}}):
        return A.age_calibration(SP.holdout_ids(0, None))


def setup(mode):
    if mode == "eval":
        e = R.ev(); p = EL.pairs("eval").reset_index(drop=True); src = "lists_eval"
        ys = [e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)]
    else:
        e = R.dv(); p = e; src = "challenge"
        assert e.label.notna().all()
        ys = [e.label.to_numpy().astype(int)]
    n = len(p); s = np.array([src] * n)
    pf, pv = D.p_male("face", s, p.face_sha1.to_numpy()), D.p_male("voice", s, p.voice_sha1.to_numpy())
    same = pf * pv + (1 - pf) * (1 - pv)
    agr = A.age_agreement(s, p.face_sha1.to_numpy(), s, p.voice_sha1.to_numpy(), _calib())
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    return e, same, agr, masks, ys


def head(mode, recipe, seed, step):
    if mode == "eval":
        return WORK / "heads" / (f"{PRE}full" if recipe == "full" else f"{PRE}{recipe}_full") / f"seed{seed}_step{step}.npy"
    return WORK / "val" / f"{PRE}v_{'base' if recipe == 'full' else recipe}_full" / f"dev_seed{seed}_step{step}.npy"


def steps_of(mode, recipe):
    d = head(mode, recipe, 0, 0).parent
    pat = "seed0_step*.npy" if mode == "eval" else "dev_seed0_step*.npy"
    return sorted(int(f.stem.split("step")[1]) for f in d.glob(pat))


def main(mode):
    e, same, agr, masks, ys = setup(mode)
    cell = lambda sim, m: np.mean([eer_fast(sim[m], y[m]) for y in ys])
    ng_m, g_m = masks[:2], masks[2:]
    rows = []
    for r in RECIPES:
        st = steps_of(mode, r)
        if not st:
            print(f"{r}: no {mode} sims yet"); continue
        for t in st:
            fs = [head(mode, r, s, t) for s in SEEDS]
            if not all(f.exists() for f in fs):
                continue
            S = np.mean([np.load(f).astype(np.float64) for f in fs], 0)
            for wg, wa in itertools.product(WG, WAN):
                x = S + (wg - 0.09) * same + (wa - 0.06) * agr
                rows.append((r, "no_gender", t, wg, wa, np.mean([cell(x, m) for m in ng_m])))
            for wa in WAG:
                x = S + wa * agr
                rows.append((r, "gender", t, np.nan, wa, np.mean([cell(x, m) for m in g_m])))
        print(f"{r}: {len(st)} steps", flush=True)
    df = pd.DataFrame(rows, columns=["recipe", "track", "step", "wg", "wa", "eer"])
    df.to_csv(HERE / f"valgrid_{mode}.csv", index=False)
    best = df.loc[df.groupby(["recipe", "track"]).eer.idxmin()]
    pd.set_option("display.width", 200)
    print(best.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
