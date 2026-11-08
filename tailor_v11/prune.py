"""tailor_v11 pruning study, phase 1 (2026-11-04, USER "Do extensive pruning test. Get some real insights").

CPU only, no training, nothing selected for upload. Pool = p031 (flip): 8 configs (4 head kinds x {g_peg, g_pemg})
x 6 seeds, per-seed similarities from the `_flipb` runs (seed_sims.npz). Readings for every system: holdout CV,
new dev estimator (ground_truth_v0/new, label column only, NOT CodaBench) on the holdout-run sims and on the
full-run sims, plus the 4 full-run cells.
  S0 reconstruction check: all 8 x 6 must give p031 (CV 15.16 / hold 16.73 / full 16.18)
  S1 all 255 config subsets, 6 seeds; and again with seeds 0-2 and seeds 3-5 alone (independent head sets)
  S2 contribution of each config: leave-one-out delta and Shapley value over non-empty coalitions (overall + cells)
  S3 groups: drop each head kind, each face variant
  S4 trust: Spearman between readings over the 255 subsets; the same subset ranking on two independent seed halves;
     regret of picking the best subset by CV / by the holdout-run reading (its full-run value vs p031)
  S5 seeds: every seed subset of the 8-config pool (63), by seed count
  S6 cues: p031 member mean with the gender and age terms removed / changed (BASE weights 0.09 ng gender, 0.06 age)
Writes tailor_v11/runs/prune_{subsets,shapley,seeds,cues}.csv

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/prune.py
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from track import BASE  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
VARS = {"g_peg": SD.VARIANTS["g_peg"], "g_pemg": SD.VARIANTS["g_pemg"]}
SHORT = {"p2r1_fn_r100_clip_l12": "r100_clip", "p2r1_fn_r100_fc7_clip_l12": "r100_fc7", "p2r1_mlp_l12": "mlp",
         "p2r1_fn_farl_cliph_l12": "farl"}
CONFIGS = [(k, v) for v in VARS for k in SD.KINDS]
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]


def cname(c) -> str:
    return f"{SHORT[c[0]]}/{c[1]}"


def load():
    hold, full = {}, {}
    for k, v in CONFIGS:
        hold[(k, v)] = {x: np.concatenate([SD.per_seed(f"{k}_{t}_flipb", x) for t in VARS[v]]) for x in ("cv", "dev")}
        full[(k, v)] = np.concatenate([SD.per_seed(f"{k}_{t}_full_flipb", "dev") for t in VARS[v]])
    return hold, full


def main() -> None:
    hold, full = load()
    names = [f"{k}_{VARS[v][0]}_flipb" for k, v in CONFIGS]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]

    def read(cv, dh, df) -> dict:
        f = C.new_eer(df, pairs, lab)
        return {"cv": cv_from_scores(cv, trials)["cv_overall"], "hold": C.new_eer(dh, pairs, lab)["overall"],
                "full": f["overall"], **{c: f[c] for c in CELLS}}

    def system(cfgs, seeds) -> dict:
        s = list(seeds)
        return read(np.mean([hold[c]["cv"][s].mean(0) for c in cfgs], 0),
                    np.mean([hold[c]["dev"][s].mean(0) for c in cfgs], 0),
                    np.mean([full[c][s].mean(0) for c in cfgs], 0))

    # S0
    ref = system(CONFIGS, range(6))
    print("S0 p031 reconstruction:", {k: round(v, 3) for k, v in ref.items()}, flush=True)
    assert abs(ref["cv"] - 15.16) < 0.01 and abs(ref["full"] - 16.18) < 0.01, ref

    # S1
    rows = []
    for half, seeds in (("s6", range(6)), ("s012", range(3)), ("s345", range(3, 6))):
        for n in range(1, 9):
            for sub in itertools.combinations(range(8), n):
                cf = [CONFIGS[i] for i in sub]
                rows.append({"seeds": half, "n_cfg": n, "mask": sum(1 << i for i in sub),
                             "configs": "+".join(cname(c) for c in cf), **system(cf, seeds)})
        print(f"S1 {half} done", flush=True)
    sub = pd.DataFrame(rows)
    sub.to_csv(OUT / "prune_subsets.csv", index=False)
    s6 = sub[sub.seeds == "s6"].set_index("mask")
    metrics = ["cv", "hold", "full", *CELLS]

    # S2: LOO and Shapley over non-empty coalitions (weights renormalised over coalition sizes 1..7)
    allm = (1 << 8) - 1
    shap = []
    for i, c in enumerate(CONFIGS):
        bit = 1 << i
        others = [m for m in s6.index if not m & bit]
        w = {m: math.factorial(bin(m).count("1")) * math.factorial(8 - bin(m).count("1") - 1) / math.factorial(8)
             for m in others}
        z = sum(w.values())
        r = {"config": cname(c), "alone_full": s6.loc[bit, "full"], "alone_cv": s6.loc[bit, "cv"]}
        for x in metrics:
            r[f"loo_{x}"] = s6.loc[allm, x] - s6.loc[allm & ~bit, x]  # > 0: the config HURTS (EER up with it)
            r[f"shap_{x}"] = sum(w[m] * (s6.loc[m | bit, x] - s6.loc[m, x]) for m in others) / z
        shap.append(r)
    shap = pd.DataFrame(shap)
    shap.to_csv(OUT / "prune_shapley.csv", index=False)

    # S3 groups
    grp = []
    for k in SD.KINDS:
        grp.append({"drop": f"kind {SHORT[k]}", **system([c for c in CONFIGS if c[0] != k], range(6))})
    for v in VARS:
        grp.append({"drop": f"variant {v}", **system([c for c in CONFIGS if c[1] != v], range(6))})
    grp = pd.DataFrame(grp)

    # S4 trust
    a, b = sub[sub.seeds == "s012"].set_index("mask"), sub[sub.seeds == "s345"].set_index("mask")
    multi = s6[s6.n_cfg >= 2]
    trust = {
        "spearman cv~full (s6, 255)": spearmanr(s6.cv, s6.full)[0],
        "spearman hold~full (s6, 255)": spearmanr(s6.hold, s6.full)[0],
        "spearman cv~hold (s6, 255)": spearmanr(s6.cv, s6.hold)[0],
        "spearman cv~full (s6, n_cfg>=2)": spearmanr(multi.cv, multi.full)[0],
        "spearman hold~full (s6, n_cfg>=2)": spearmanr(multi.hold, multi.full)[0],
        "halves: spearman full s012~s345": spearmanr(a.full, b.loc[a.index, "full"])[0],
        "halves: spearman cv s012~s345": spearmanr(a.cv, b.loc[a.index, "cv"])[0],
        "halves: spearman full s012~s345 (n_cfg>=2)": spearmanr(a.full[a.n_cfg >= 2], b.loc[a.index[a.n_cfg >= 2], "full"])[0],
    }
    for by in ("cv", "hold"):
        best = s6[by].idxmin()
        trust[f"pick by {by}: {s6.loc[best, 'configs']}"] = (
            f"cv {s6.loc[best, 'cv']:.2f} hold {s6.loc[best, 'hold']:.2f} full {s6.loc[best, 'full']:.2f}")
        top = s6.nsmallest(10, by)
        trust[f"top-10 by {by}: mean full"] = top.full.mean()
    best = s6.full.idxmin()
    trust[f"oracle best full: {s6.loc[best, 'configs']}"] = f"cv {s6.loc[best, 'cv']:.2f} full {s6.loc[best, 'full']:.2f}"

    # S5 seeds
    srows = []
    for n in range(1, 7):
        for ss in itertools.combinations(range(6), n):
            srows.append({"k": n, "seeds": "".join(map(str, ss)), **system(CONFIGS, ss)})
    seeds = pd.DataFrame(srows)
    seeds.to_csv(OUT / "prune_seeds.csv", index=False)

    # S6 cues on the full p031 mean (raw = member mean - BASE cue terms; same decomposition as agecon_flip.py)
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv0 = np.mean([hold[c]["cv"].mean(0) for c in CONFIGS], 0)
    dh0 = np.mean([hold[c]["dev"].mean(0) for c in CONFIGS], 0)
    df0 = np.mean([full[c].mean(0) for c in CONFIGS], 0)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    ng = (ng_cv, ng_dev, ng_dev)
    raw = [s - C.add(0, gen[i], age[i], ng[i], BASE) for i, s in enumerate((cv0, dh0, df0))]
    crow = []
    variants = {"p031 (BASE)": BASE,
                "no gender cue": {**BASE, "g_ng": 0.0, "g_g": 0.0},
                "no age cue": {**BASE, "a_ng": 0.0, "a_g": 0.0},
                "no cues (heads only)": {"g_ng": 0.0, "g_g": 0.0, "a_ng": 0.0, "a_g": 0.0},
                "age cue only on gender lists": {**BASE, "a_ng": 0.0},
                "age cue only on no_gender lists": {**BASE, "a_g": 0.0},
                "gender cue x2 (0.18)": {**BASE, "g_ng": 0.18},
                "age cue x2 (0.12)": {**BASE, "a_ng": 0.12, "a_g": 0.12}}
    for tag, w in variants.items():
        s = [C.add(raw[i], gen[i], age[i], ng[i], w) for i in range(3)]
        crow.append({"cues": tag, **read(*s)})
    # attributes alone: the cue terms without any head (scale irrelevant per track)
    s = [C.add(np.zeros_like(raw[i]), gen[i], age[i], ng[i], {**BASE, "g_g": 0.0}) for i in range(3)]
    crow.append({"cues": "cues alone (no heads; gender lists: age only)", **read(*s)})
    cues_df = pd.DataFrame(crow)
    cues_df.to_csv(OUT / "prune_cues.csv", index=False)

    # report
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print("\n== S1 best / worst subsets by size (6 seeds; full = new estimator, not CodaBench)")
    g = s6.groupby("n_cfg")
    print(pd.DataFrame({"n": g.size(), "cv_mean": g.cv.mean(), "full_mean": g.full.mean(), "full_min": g.full.min(),
                        "full_max": g.full.max(), "hold_mean": g.hold.mean()}).round(3).to_string())
    print(s6.nsmallest(12, "full")[["configs", "cv", "hold", "full", *CELLS]].round(2).to_string(index=False))
    print("\n== S2 per-config contribution (EER points; negative = the config LOWERS EER = helps)")
    cols = ["config", "alone_cv", "alone_full", "loo_cv", "loo_hold", "loo_full", "shap_cv", "shap_hold", "shap_full",
            *[f"shap_{c}" for c in CELLS]]
    print(shap[cols].round(3).to_string(index=False))
    print("\n== S3 group drops (ref p031 cv %.2f hold %.2f full %.2f)" % (ref["cv"], ref["hold"], ref["full"]))
    print(grp.round(3).to_string(index=False))
    print("\n== S4 trust")
    for k, v in trust.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\n== S5 seeds (8 configs)")
    g = seeds.groupby("k")
    print(pd.DataFrame({"heads": g.k.first() * 8, "n": g.size(), "cv_mean": g.cv.mean(), "full_mean": g.full.mean(),
                        "full_min": g.full.min(), "full_max": g.full.max(), "hold_mean": g.hold.mean(),
                        "hold_min": g.hold.min(), "hold_max": g.hold.max()}).round(3).to_string())
    print("\n== S6 cues")
    print(cues_df.round(3).to_string(index=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
