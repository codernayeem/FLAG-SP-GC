"""11-17 (USER: best EER first): cue weights on the eval estimator (not CodaBench) for the greedy gsel17 k8/k10 bags (c17h/c17i). Cache heads
have age ng .06, age g 0, gender ng .09; cues are additive. Also a 10-split pair-half check of the picked weights."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, selsplit as SL, harvest_sel as H
from tv1 import data as D, split as SP, attrs as A
from tv2 import evallists as EL
from tv2.system import snapshot


def _calib():  # as the frozen systems: training rows of the members' snapshot (11-17 fix)
    with snapshot({"voxblink2": {"voice": 32326, "face": 32569}}):
        return A.age_calibration(SP.holdout_ids(0, None))


e = R.ev(); ng = (e.track == "no_gender").to_numpy()
p = EL.pairs("eval"); n = len(p); src = np.array(["lists_eval"] * n)
pf, pv = D.p_male("face", src, p.face_sha1.to_numpy()), D.p_male("voice", src, p.voice_sha1.to_numpy())
same = pf * pv + (1 - pf) * (1 - pv)
agr = A.age_agreement(src, p.face_sha1.to_numpy(), src, p.voice_sha1.to_numpy(), _calib())
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
bag = lambda d, tr: np.mean([ld(r.run, r.seed, r.step) for r in d[d.track == tr].itertuples()], 0)
pk = pd.read_csv(HERE / "gsel17_pick.csv")
masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
ev = SL.Ev(masks, y, y2)
WG, WAN, WAG = (0.0, 0.015, 0.03, 0.045, 0.06, 0.09, 0.12), (0.0, 0.01, 0.02, 0.03, 0.04, 0.06), (0.0, 0.005, 0.01)
for k in (8, 10):
    d = pk[pk["rank"] <= k]; s0 = np.where(ng, bag(d, "no_gender"), bag(d, "gender"))
    f = lambda wg, wan, wag: s0 + np.where(ng, (wg - 0.09) * same + (wan - 0.06) * agr, wag * agr)
    c0 = ev.cells(s0)
    ngr = sorted(((ev.cells(f(wg, wan, 0))[:2].mean(), wg, wan) for wg, wan in itertools.product(WG, WAN)))
    gr = sorted(((ev.cells(f(.09, .06, wag))[2:].mean(), wag) for wag in WAG))
    print(f"k{k}: current ng {c0[:2].mean():.2f} g {c0[2:].mean():.2f} overall {c0.mean():.2f}")
    print("  best ng (EER, wg, wa_ng):", [tuple(round(x, 3) for x in t) for t in ngr[:5]])
    print("  g by wa_g:", [tuple(round(x, 3) for x in t) for t in gr])
    b = ngr[0]; sb = f(b[1], b[2], gr[0][1])
    print(f"  best combo overall {ev.cells(sb).mean():.2f}", R.reading(sb, s0))
    # pair-half check: pick weights on A, read gain on B
    rng = np.random.default_rng(17); gains = []
    for rep in range(10):
        Am = np.zeros(n, bool)
        for m in masks:
            idx = np.flatnonzero(m); Am[rng.choice(idx, len(idx) // 2, replace=False)] = True
        eA, eB = SL.Ev([m & Am for m in masks], y, y2), SL.Ev([m & ~Am for m in masks], y, y2)
        bn = min(itertools.product(WG, WAN), key=lambda w: eA.cells(f(w[0], w[1], 0))[:2].mean())
        bg = min(WAG, key=lambda w: eA.cells(f(.09, .06, w))[2:].mean())
        gains.append(eB.cells(f(bn[0], bn[1], bg)).mean() - eB.cells(s0).mean())
    print(f"  out-of-sample gain {np.mean(gains):+.2f} sd {np.std(gains):.2f}")
