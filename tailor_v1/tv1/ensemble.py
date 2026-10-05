"""Average the per-pair scores of several finished runs (fixed weights, no test statistics).

python -m tv1.ensemble NAME run_name1 run_name2 ... [--weights w1 w2 ...] [--z]
Each run_name resolves to its newest run dir. CV trials must match (same split_seed).
--z standardises each run's scores with mean/std of ITS OWN CV scores (training-side statistics),
never with dev statistics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.run import ROOT, append_row, cv_from_scores, summary


def run_dir(name: str):
    c = sorted(ROOT.glob(f"runs/*_{name}"))
    if not c:
        raise FileNotFoundError(name)
    return c[-1]


def ensemble(name: str, members: list[str], weights=None, z: bool = False, split_seed: int = 0) -> dict:
    weights = weights or [1.0] * len(members)
    cv_sum, dev_sum, pairs = 0.0, 0.0, None
    for m, w in zip(members, weights, strict=True):
        d = run_dir(m)
        cv = np.load(d / "cv_sim.npy").astype(np.float64)
        dev = pd.read_parquet(d / "dev_sim.parquet")
        mu, sd = (cv.mean(), cv.std()) if z else (0.0, 1.0)
        cv_sum = cv_sum + w * (cv - mu) / sd
        dev_sum = dev_sum + w * (dev.sim.to_numpy() - mu) / sd
        pairs = dev if pairs is None else pairs
    held = SP.holdout_ids(split_seed)
    trials = SP.build_trials(held, split_seed)
    res = {"cv": cv_from_scores(cv_sum, trials)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    out.mkdir(parents=True)
    dp = D.dev_pairs()
    sim = pd.Series(dev_sum, index=dp.index)
    assert (pairs.pair_id.to_numpy() == dp.pair_id.to_numpy()).all()
    np.save(out / "cv_sim.npy", cv_sum.astype(np.float32))
    dp.assign(sim=dev_sum)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    res["est"] = E.estimate(E.write_dev_zip(sim, dp, out / f"{name}.zip"))
    res["minutes"] = 0.0
    cfg = {"ensemble": members, "weights": weights, "z": z}
    (out / "result.json").write_text(json.dumps({**res, **cfg}, indent=1))
    append_row(stamp, name, cfg, res)
    print(summary(name, res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("members", nargs="+")
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--z", action="store_true")
    a = ap.parse_args()
    ensemble(a.name, a.members, a.weights, a.z)


if __name__ == "__main__":
    main()
