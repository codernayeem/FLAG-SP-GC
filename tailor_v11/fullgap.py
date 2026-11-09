"""tailor_v12 step 4 (2026-11-08, USER "Do 2"): why do new members gain little from full-set training?

p032's members gain ~0.8 on the new dev estimator from holdout runs to full runs (family 16.71 -> 15.91), new members
almost nothing (MLP kinds 16.80 -> 16.72, al618 16.90 -> 16.77). Diagnostics, no selection, nothing goes to CodaBench:
  members   per member run (3-seed mean, flip, as trained): estimator on its holdout-run and full-run sims, the gap,
            and CV; p032 members vs the retrained ones (nor34, MLP kinds, al618). Writes runs/fullgap_members.csv
  rep       p032 runs retrained unchanged (`<name>_rep`, sweeps/v12_4_rep.sh) vs the originals: correlation and max
            difference of the dev / CV sims, estimator of each (reproducibility / code drift)
  fresh     p032's 8 configs unchanged with fresh seeds 6-8 (sweeps/v12_4_fresh.sh), p032 scoring, vs p032's halves.
            Readout fixed before any result: FRESH full <= 16.30 (within the 0.3 family noise floor of the halves'
            mean 16.00) = p032's full-run advantage belongs to its configs (structural); FRESH full >= 16.40 with a
            hold -> full gain < 0.4 = the advantage came with the selected runs (dev selection / luck), so candidates
            must be compared with fresh retrains, not with p032's runs; in between = inconclusive.
Estimator = ground_truth_v0/new, NOT CodaBench.
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/fullgap.py CMD
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot, run_dir  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]


def sims(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = run_dir(name)
    return np.load(d / "cv_sim.npy").astype(np.float64), pd.read_parquet(d / "dev_sim.parquet").sim.to_numpy(np.float64)


def groups() -> dict[str, list[str]]:
    g = {"p032": [f"{k}_{t}" for t in ("g_peg_g09", "g_peg_s345", "g_pemg", "g_pemg_s345") for k in SD.KINDS]}
    g["nor34"] = [f"{k}_{t}_nor34" for t in ("g_peg_s0", "g_peg_s345", "g_pemg", "g_pemg_s345") for k in SD.KINDS]
    g["mlpkinds"] = [f"{k}_{t}" for t in ("g_peg_s0", "g_peg_s345", "g_pemg", "g_pemg_s345")
                     for k in ("p2r1_mlpr100_l12", "p2r1_mlpfc7r_l12", "p2r1_mlpfarl_l12")]
    g["al618"] = [f"{k}_{t}_al618" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS]
    return g


def members() -> None:
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    g = groups()
    with snapshot(member_snapshot([f"{n}_flipb" for n in g["p032"]])):
        trials = SP.build_trials(SP.holdout_ids(0), 0)
    rows = []
    for grp, ns in g.items():
        for n in ns:
            cv, dh = sims(f"{n}_flipb")
            _, df = sims(f"{n}_full_flipb")
            fh, ff = C.new_eer(dh, pairs, lab), C.new_eer(df, pairs, lab)
            r = {"group": grp, "member": n, "cv": cv_from_scores(cv, trials)["cv_overall"], "hold": fh["overall"],
                 "full": ff["overall"], "gap": ff["overall"] - fh["overall"],
                 "r_hold_full": float(np.corrcoef(dh, df)[0, 1]),
                 **{f"gap_{c}": ff[c] - fh[c] for c in CELLS}}
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fullgap_members.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.groupby("group")[["cv", "hold", "full", "gap", "r_hold_full", *[f"gap_{c}" for c in CELLS]]]
          .mean().round(3).to_string())


def rep() -> None:
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    for n in sys.argv[2:]:
        cv0, d0 = sims(n)
        cv1, d1 = sims(f"{n}_rep")
        print(f"{n}: dev r {np.corrcoef(d0, d1)[0, 1]:.6f} max|d| {np.abs(d0 - d1).max():.2e}; cv r "
              f"{np.corrcoef(cv0, cv1)[0, 1]:.6f}; est orig {C.new_eer(d0, pairs, lab)['overall']:.3f} "
              f"rep {C.new_eer(d1, pairs, lab)['overall']:.3f}", flush=True)


def fresh() -> None:
    import ages as AG
    from track import BASE

    from tv2.family import mean_of

    tags = {"s012": ("g_peg_g09", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345"), "s678": ("g_peg_s678", "g_pemg_s678")}
    fam = {h: [f"{k}_{t}" for t in ts for k in SD.KINDS] for h, ts in tags.items()}
    allm = [f"{n}{s}_flipb" for ns in fam.values() for n in ns for s in ("", "_full")]
    with snapshot(member_snapshot(allm)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng = (np.array([c.split("/")[1] == "no_gender" for c in trials.cell]), pairs.track.to_numpy() == "no_gender")
    idx = (0, 1, 1)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    ngs = (ng[0], ng[1], ng[1])
    sv = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0)) for i in idx]
    wv = [1.0 / (1.0 + (x / 8.0) ** 2) for x in sv]

    def score(names, full: bool):
        cv, dh = mean_of([f"{n}_flipb" for n in names], None)
        _, df = mean_of([f"{n}_full_flipb" for n in names], None)
        out = []
        for i, x in enumerate((cv, dh, df)):
            raw = x - C.add(0, gen[i], age[i], ngs[i], BASE)
            out.append(C.add(raw, gen[i], age[i] * wv[i], ngs[i], BASE))
        return out

    rows = []
    for what, names in (("p032 s012", fam["s012"]), ("p032 s345", fam["s345"]), ("FRESH s678", fam["s678"]),
                        ("p032 6 seeds (ref 15.21 / 15.91)", fam["s012"] + fam["s345"]),
                        ("s012 + s678", fam["s012"] + fam["s678"]), ("s345 + s678", fam["s345"] + fam["s678"]),
                        ("all 9 seeds", fam["s012"] + fam["s345"] + fam["s678"])):
        s = score(names, True)
        f = C.new_eer(s[2], pairs, lab)
        h = C.new_eer(s[1], pairs, lab)["overall"]
        mem_h = np.mean([C.new_eer(sims(f"{n}_flipb")[1], pairs, lab)["overall"] for n in names])
        mem_f = np.mean([C.new_eer(sims(f"{n}_full_flipb")[1], pairs, lab)["overall"] for n in names])
        r = {"what": what, "cv": cv_from_scores(s[0], trials)["cv_overall"], "hold": h, "full": f["overall"],
             "hold_to_full": h - f["overall"], "ens_gain_hold": mem_h - h, "ens_gain_full": mem_f - f["overall"],
             **{c: f[c] for c in CELLS}}
        rows.append(r)
        print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fullgap_fresh.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    {"members": members, "rep": rep, "fresh": fresh}[sys.argv[1]]()
