"""tailor_v10 seed study (2026-11-03, USER: "6 seeds for the same thing, how does it help? what if we reduce it?").

CPU only, no training. p029 = 12 configs (4 kinds x {e_s2, g_peg, g_pemg}) x 6 seeds, equal mean. Every run stores
its per-seed similarities (seed_sims.npz), so any seed subset can be rescored exactly:
  A. for each subset S of the 6 seed indices (63 subsets): family = mean over the 12 configs of the mean over S;
     holdout CV from the holdout runs, new dev estimator (not CodaBench) from the full runs.
  B. same compute spent on fewer configs: drop one variant (8 configs x 6 seeds = 48 heads) vs all 12 configs x 4 seeds.
Usage: TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src python tailor_v10/seeds.py
Writes tailor_v10/runs/seeds.csv
"""

from __future__ import annotations

import itertools
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.run import cv_from_scores
from tv2.family import member_snapshot, run_dir
from tv2.system import snapshot

KINDS = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
VARIANTS = {"e_s2": ("e_s2_g09", "e_s2_s345"), "g_peg": ("g_peg_g09", "g_peg_s345"), "g_pemg": ("g_pemg", "g_pemg_s345")}
OUT = D.REPO / "tailor_v10" / "runs" / "seeds.csv"


def seeds(kind: str, var: str, full: bool) -> dict[str, np.ndarray]:
    """6 x n per-seed similarities (rows = seeds 0-5) for 'cv' and 'dev'."""
    s = "_full" if full else ""
    return {k: np.concatenate([per_seed(f"{kind}_{t}{s}", k) for t in VARIANTS[var]]) for k in ("cv", "dev")}


def mean_sim(d: Path, k: str) -> np.ndarray:
    if k == "cv":
        return np.load(d / "cv_sim.npy").astype(np.float64)
    return pd.read_parquet(d / "dev_sim.parquet").sim.to_numpy(np.float64)


def per_seed(name: str, k: str) -> np.ndarray:
    """3 x n per-seed similarities. The *_g09 runs are tv2.rescore copies (gender_agree.w 0.03 -> 0.09) that kept
    only the seed mean; the gender term does not depend on the head (the g09 - original shift is the same for all
    4 head kinds to 1.2e-7, checked 2026-11-03), so per seed = original per seed + that shift."""
    d = run_dir(name)
    if (d / "seed_sims.npz").exists():
        return np.load(d / "seed_sims.npz")[k].astype(np.float64)
    o = run_dir(name.replace("_g09", ""))
    z = np.load(o / "seed_sims.npz")[k].astype(np.float64)
    return z + (mean_sim(d, k) - mean_sim(o, k))


def new_est(dev: np.ndarray, pairs: pd.DataFrame, tmp: Path) -> float:
    zp = E.write_dev_zip(pd.Series(dev, index=pairs.index), pairs, tmp / "s.zip")
    out = subprocess.run([str(D.REPO / ".venv/bin/python"), str(D.REPO / "ground_truth_v0/new/evaluate_submission.py"),
                          str(zp)], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"OVERALL: mean EER over 4 cells = [\d.]+ \(([\d.]+)%\)", out).group(1))


def main() -> None:
    hold = {(k, v): seeds(k, v, False) for k in KINDS for v in VARIANTS}
    full = {(k, v): seeds(k, v, True) for k in KINDS for v in VARIANTS}
    names = [f"{k}_{VARIANTS[v][0]}" for k in KINDS for v in VARIANTS]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
    pairs = D.dev_pairs()
    rows = []
    tmp = Path(tempfile.mkdtemp(dir=D.REPO / "tailor_v10" / "runs"))

    def score(tag: str, members: list, sub: tuple[int, ...]) -> None:
        cv = np.mean([hold[m]["cv"][list(sub)].mean(0) for m in members], 0)
        dev = np.mean([full[m]["dev"][list(sub)].mean(0) for m in members], 0)
        r = {"study": tag, "configs": len(members), "seeds": "".join(map(str, sub)), "k": len(sub),
             "heads": len(members) * len(sub), "cv": cv_from_scores(cv, trials)["cv_overall"], "new_full": new_est(dev, pairs, tmp)}
        rows.append(r)
        print(r, flush=True)

    allm = list(hold)
    for k in range(1, 7):
        for sub in itertools.combinations(range(6), k):
            score("A_all12", allm, sub)
    for drop in VARIANTS:
        score(f"B_drop_{drop}", [m for m in allm if m[1] != drop], tuple(range(6)))
    (tmp / "s.zip").unlink(missing_ok=True)
    tmp.rmdir()
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    a = df[df.study == "A_all12"].groupby("k").agg(heads=("heads", "first"), n=("cv", "size"), cv_mean=("cv", "mean"),
                                                   cv_min=("cv", "min"), cv_max=("cv", "max"), new_mean=("new_full", "mean"),
                                                   new_min=("new_full", "min"), new_max=("new_full", "max"))
    print(a.round(3).to_string())
    print(df[df.study != "A_all12"][["study", "configs", "heads", "cv", "new_full"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
