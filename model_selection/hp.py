"""Stage H: hyperparameters on the system's encoders (PLAN.md).

    python model_selection/hp.py factorial      # batch x dim x tau, seeds 0-2
    python model_selection/hp.py refine         # lr x p_in at the best factorial cell, seeds 0-2
    python model_selection/hp.py cells --json '[{"train.batch": 1024}, ...]'
"""

from __future__ import annotations

import argparse
import itertools
import json

import pandas as pd

import core as C

SEEDS = (0, 1, 2)
PATH = C.RESULTS / "hp.csv"


def cell_means() -> pd.DataFrame:
    r = pd.read_csv(PATH)
    g = r.groupby("over").agg(mean=("mean", "mean"), ng=("no_gender", "mean"), g=("gender", "mean"),
                              seeds=("seed", "nunique")).reset_index()
    return g.sort_values("mean")


def run_cells(cells: list[dict]) -> None:
    for s in SEEDS:
        for over in cells:
            C.run("hp", PATH, None, None, over, s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["factorial", "refine", "cells"])
    ap.add_argument("--json", default="[]")
    a = ap.parse_args()
    if a.cmd == "factorial":
        cells = [{"train.batch": b, "model.dim": d, "model.tau": t}
                 for b, d, t in itertools.product([512, 256, 1024], [256, 128, 512], [0.05, 0.03, 0.07])]
        run_cells(cells)
    elif a.cmd == "refine":
        g = cell_means()
        g = g[g.seeds == len(SEEDS)]
        fac = [o for o in g.over if set(json.loads(o)) == {"train.batch", "model.dim", "model.tau"}]
        best = json.loads(fac[0])
        print("best factorial cell", best, flush=True)
        cells = [{**best, "train.lr": lr, "model.p_in": p}
                 for lr, p in itertools.product([1e-3, 3e-4, 3e-3], [0.7, 0.6, 0.8]) if (lr, p) != (1e-3, 0.7)]
        run_cells(cells)
    else:
        run_cells(json.loads(a.json))
    print(cell_means().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
