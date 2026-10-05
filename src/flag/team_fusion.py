"""Team fusion at the submission level: combine CodaBench zips from different team members.

    python -m flag.team_fusion --zips skt_v2/...zip nayeem_v3/...zip nayeem_v8/...zip \
        --out subs/<name>.zip [--norm rank|zscore] [--weights 1 1 1]

Per list, each system's similarities are normalised within the list (rank or z-score) and averaged
with FIXED weights (equal by default). Nothing is fitted on dev labels or CodaBench feedback.
Within-list normalisation uses the list's own scores, so it is Tier A (config switch required).
It never depends on which faces are paired with which voices beyond each pair's own score.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from flag import config
from flag.config import LIST_KEYS
from flag.data.index import load_index
from flag.submit import list_order, read_similarities, validate_zip, write_zip


def normalise(x: np.ndarray, norm: str) -> np.ndarray:
    if norm == "rank":
        return (rankdata(x) - 1) / max(len(x) - 1, 1)
    if norm == "zscore":
        return (x - x.mean()) / (x.std() + 1e-12)
    raise ValueError(norm)


def fuse(systems: list[dict], weights: list[float], norm: str) -> dict:
    if not config.TRANSDUCTIVE_TIER_A:
        raise PermissionError("within-list normalisation is Tier A; TRANSDUCTIVE_TIER_A is off")
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    out = {}
    for key in LIST_KEYS:
        ref = systems[0][key].index
        mats = []
        for s in systems:
            sims = s[key].reindex(ref)
            if sims.isna().any():
                raise ValueError(f"{key}: systems disagree on pair ids")
            mats.append(normalise(sims.to_numpy(dtype=float), norm))
        out[key] = pd.Series(np.average(np.vstack(mats), axis=0, weights=w), index=ref)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.team_fusion")
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm", choices=("rank", "zscore"), default="rank")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    a = ap.parse_args(argv)
    weights = a.weights or [1.0] * len(a.zips)
    if len(weights) != len(a.zips):
        raise SystemExit("one weight per zip")
    systems = [read_similarities(z) for z in a.zips]
    fused = fuse(systems, weights, a.norm)
    order = list_order(load_index())
    path = write_zip(fused, a.out, order)
    problems = validate_zip(path, order)
    if problems:
        raise SystemExit(f"invalid zip: {problems}")
    print(f"valid zip: {path}  ({a.norm}, weights {weights})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
