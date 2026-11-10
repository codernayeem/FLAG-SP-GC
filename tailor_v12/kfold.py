"""tailor_v12 step 4 (2026-11-10): K-fold reading over the 70 FLAG train ids (design and adoption rule fixed in
tailor_v12/NOTES.md step 4 before any fold run). CPU only.

Per fold k: held = tv1.split.holdout_ids(0, k), CV trials from it; members = the fold-0 holdout runs (k = 0) or their
`_k<k>` retrains; family = equal mean of the members' plain cv_sim (no flip); p032 cues re-applied with cue statistics
of fold k (gender w 0.09 on no_gender, age x voice-age confidence s0 8). K5 = mean over folds of
mean(flag_heard/no_gender, flag_heard/gender). Candidates whose fold runs are incomplete are skipped.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice python tailor_v12/kfold.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import ages as AG  # noqa: E402
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from track import BASE  # noqa: E402
from flag.metrics import eer  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.run import ROOT  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v12" / "runs"
S0 = 8.0
MK = ["p2r1_mlpr100_l12", "p2r1_mlpfc7r_l12", "p2r1_mlpfarl_l12"]
P032 = [f"{k}_{t}" for t in ("g_peg_g09", "g_pemg") for k in SD.KINDS]
CANDS = {
    "p032": P032,
    "nor34": [f"{k}_{t}_nor34" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
    "mlpk": P032 + [f"{k}_{t}" for t in ("g_peg_s0", "g_pemg") for k in MK],
    "emo6": [f"{k}_{t}_emo6" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
    "al618": [f"{k}_{t}_al618" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
}
FLAG = ("flag_heard/no_gender", "flag_heard/gender")


def names(c: str, k: int) -> list[str]:
    return [n if k == 0 else f"{n}_k{k}" for n in CANDS[c]]


def exists(n: str) -> bool:
    return bool(sorted((ROOT / "runs").glob(f"*_{n}/result.json")))


def main() -> None:
    ready = [c for c in CANDS if all(exists(n) for k in range(SP.N_FLAG_FOLDS) for n in names(c, k))]
    print("candidates with all folds:", ready, flush=True)
    assert "p032" in ready, "reference folds incomplete"
    rows, pooled = [], {c: ([], []) for c in ready}
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    dev = {}
    for k in range(SP.N_FLAG_FOLDS):
        allm = [n for c in ready for n in names(c, k)]
        with snapshot(member_snapshot(allm)):
            held = SP.holdout_ids(0, k)
            trials = SP.build_trials(held, 0)
            pairs = D.dev_pairs()
            cues = C.cue_terms(held, trials, pairs)
            ag = AG.ages(held, trials, pairs)
        ng = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
        sv = np.nan_to_num(np.nanstd(np.stack([ag[s][0] for s in ("aud", "aud24", "ridge")]), 0))
        wv = 1.0 / (1.0 + (sv / S0) ** 2)
        plain = C.add(0, cues["gen_cv"], cues["age_age_cv"], ng, BASE)
        if k == 0:  # dev reading of every candidate on one basis: full runs, flip, p032 scoring (new estimator)
            ngd = pairs.track.to_numpy() == "no_gender"
            svd = np.nan_to_num(np.nanstd(np.stack([ag[s][1] for s in ("aud", "aud24", "ridge")]), 0))
            wvd = 1.0 / (1.0 + (svd / S0) ** 2)
            pld = C.add(0, cues["gen_dev"], cues["age_age_dev"], ngd, BASE)
            for c in ready:
                _, df = mean_of([f"{n}_full_flipb" for n in CANDS[c]], None)
                dev[c] = C.new_eer(C.add(df - pld, cues["gen_dev"], cues["age_age_dev"] * wvd, ngd, BASE), pairs,
                                   lab)["overall"]
            print("dev (new estimator, not CodaBench):", {c: round(v, 3) for c, v in dev.items()}, flush=True)
        for c in ready:
            cv, _ = mean_of(names(c, k), None)
            assert len(cv) == len(trials.cell), f"{c} fold {k}: cv_sim length {len(cv)} vs {len(trials.cell)} trials"
            s = C.add(cv - plain, cues["gen_cv"], cues["age_age_cv"] * wv, ng, BASE)
            r = cv_from_scores(s, trials)
            rows.append({"cand": c, "fold": k, **{f: r[f] for f in FLAG}, "flag_mean": np.mean([r[f] for f in FLAG]),
                         "cv_overall": r["cv_overall"]})
            for f in FLAG:
                m = trials.cell == f
                pooled[c][0].append((f, trials.label[m]))
                pooled[c][1].append(s[m])
            print(rows[-1], flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "kfold_folds.csv", index=False)
    piv = per.pivot(index="cand", columns="fold", values="flag_mean")
    ref = piv.loc["p032"]
    out = []
    for c in ready:
        d = piv.loc[c] - ref
        pool = {}
        for f in FLAG:
            y = np.concatenate([lab for (ff, lab) in pooled[c][0] if ff == f])
            sc = np.concatenate([s for (ff, _), s in zip(pooled[c][0], pooled[c][1]) if ff == f])
            pool[f] = 100 * eer(y, sc)
        out.append({"cand": c, "K5": piv.loc[c].mean(), "d_vs_p032": d.mean(),
                    "se": d.std(ddof=1) / np.sqrt(len(d)) if c != "p032" else np.nan,
                    "folds_worse": int((d > 0).sum()) if c != "p032" else np.nan,
                    "pooled": np.mean(list(pool.values())),
                    "cv_overall_fold0": per[(per.cand == c) & (per.fold == 0)].cv_overall.iloc[0],
                    "dev_full_s012": dev[c], "dev_d_vs_p032": dev[c] - dev["p032"],
                    **{f"fold{k}": piv.loc[c, k] for k in piv.columns}})
    res = pd.DataFrame(out)
    res.to_csv(OUT / "kfold.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    others = [c for c in ready if c != "p032"]
    R = res.set_index("cand")
    cv0 = R.cv_overall_fold0 - R.loc["p032", "cv_overall_fold0"]
    agree = [c for c in others if abs(R.loc[c, "d_vs_p032"]) > R.loc[c, "se"]
             and np.sign(R.loc[c, "d_vs_p032"]) == np.sign(R.loc[c, "dev_d_vs_p032"])]
    cv_wrong = [c for c in others if np.sign(cv0[c]) != np.sign(R.loc[c, "dev_d_vs_p032"])]
    print(f"K5 agrees with dev (sign, gap > se) on {agree}; fold-0 CV disagrees with dev on {cv_wrong}; "
          f"K5 right where CV was wrong: {[c for c in agree if c in cv_wrong]}")
    if len(others) == 4:
        need = min(2, len(cv_wrong))
        ok = len(agree) >= 3 and len([c for c in agree if c in cv_wrong]) >= need
        print("ADOPTION RULE:", "ADOPT K5 as a second local check" if ok else "NOT adopted")


if __name__ == "__main__":
    main()
