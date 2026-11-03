"""tailor_v10 step 8 evaluation (2026-11-03): each pre-registered system with and without flip averaging, same models.
Unflipped per-seed sims from seeds.per_seed, flipped from the `<member>_flipb` runs (flip_score.py --p029).
Pass = new dev estimator (not CodaBench) full-run gain >= 0.1 with holdout CV not worse by > 0.1.
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v1:tailor_v2:tailor_v0:src python tailor_v10/flip_eval.py
Writes tailor_v10/runs/flip_eval.csv"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import seeds as S
from tv1 import data as D
from tv1 import split as SP
from tv1.run import cv_from_scores
from tv2.family import member_snapshot, run_dir
from tv2.system import snapshot

SYSTEMS = {"p029": (S.KINDS, list(S.VARIANTS), 6), "cand_fam8_pg_s6": (S.KINDS, ["g_peg", "g_pemg"], 6),
           "fam6_pg_s6": (S.KINDS[:3], ["g_peg", "g_pemg"], 6), "fam6_pg_s4": (S.KINDS[:3], ["g_peg", "g_pemg"], 4)}


def flipped(kind: str, var: str, full: bool) -> dict[str, np.ndarray]:
    s = "_full" if full else ""
    z = [np.load(run_dir(f"{kind}_{t}{s}_flipb") / "seed_sims.npz") for t in S.VARIANTS[var]]
    return {k: np.concatenate([x[k] for x in z]).astype(np.float64) for k in ("cv", "dev")}


def main() -> None:
    ms = [(k, v) for k in S.KINDS for v in S.VARIANTS]
    src = {f: {(m, full): (flipped if f else S.seeds)(*m, full) for m in ms for full in (False, True)} for f in (0, 1)}
    with snapshot(member_snapshot([f"{k}_{S.VARIANTS[v][0]}" for k, v in ms])):
        trials = SP.build_trials(SP.holdout_ids(0), 0)
    pairs = D.dev_pairs()
    tmp = Path(tempfile.mkdtemp(dir=D.REPO / "tailor_v10" / "runs"))
    rows = []
    for name, (kinds, vars_, k) in SYSTEMS.items():
        mm = [(a, b) for a in kinds for b in vars_]
        for f in (0, 1):
            d = src[f]
            g = lambda full, key: np.mean([d[(m, full)][key][:k].mean(0) for m in mm], 0)
            r = {"system": name, "flip": f, "heads": len(mm) * k, "cv": cv_from_scores(g(False, "cv"), trials)["cv_overall"],
                 "new_hold": S.new_est(g(False, "dev"), pairs, tmp), "new_full": S.new_est(g(True, "dev"), pairs, tmp)}
            rows.append(r)
            print(r, flush=True)
    (tmp / "s.zip").unlink(missing_ok=True)
    tmp.rmdir()
    df = pd.DataFrame(rows)
    df.to_csv(D.REPO / "tailor_v10/runs/flip_eval.csv", index=False)
    w = df.pivot(index="system", columns="flip", values=["cv", "new_hold", "new_full"])
    w["gain_full"] = w[("new_full", 0)] - w[("new_full", 1)]
    w["cv_change"] = w[("cv", 1)] - w[("cv", 0)]
    w["pass"] = (w["gain_full"] >= 0.1) & (w["cv_change"] <= 0.1)
    print(w.round(3).to_string())


if __name__ == "__main__":

    main()
