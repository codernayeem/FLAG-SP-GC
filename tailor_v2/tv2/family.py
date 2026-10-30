"""Per-track family ensemble: python -m tv2.family NAME --ng run1,run2,... --g run3,run4,... [--w-ng ...] [--w-g ...]

no_gender lists = weighted mean of the NG members' similarities, gender lists = of the G members' (equal weights by
default; fixed weights, never dev statistics). Members are run names resolved to the newest run dir in tailor_v2/runs,
then tailor_v1/runs (both write cv_sim.npy and dev_sim.parquet in list order). Writes a run dir and a results row.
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
from tv1.run import cv_from_scores, summary
from tv2.run import ROOT, append_row


def run_dir(name: str):
    for root in dict.fromkeys((ROOT / "runs", D.REPO / "tailor_v2" / "runs", D.REPO / "tailor_v1" / "runs")):
        c = sorted(root.glob(f"*_{name}"))
        c = [d for d in c if (d / "dev_sim.parquet").exists()]
        if c:
            return c[-1]
    raise FileNotFoundError(name)


def mean_of(names: list[str], weights: list[float] | None):
    weights = weights or [1.0] * len(names)
    cv = sum(w * np.load(run_dir(n) / "cv_sim.npy").astype(np.float64) for n, w in zip(names, weights, strict=True))
    dev = sum(w * pd.read_parquet(run_dir(n) / "dev_sim.parquet").sim.to_numpy(np.float64) for n, w in zip(names, weights))
    s = sum(weights)
    return cv / s, dev / s


def member_snapshot(names: list[str]) -> dict | None:
    """The members' common rows_snapshot: CV trials must be built on the rows the members saw (the VoxBlink2 fetch
    appends rows between runs; 2026-10-25 a family built after a fetch round had shifted VoxCeleb2/VoxBlink2 trials)."""
    import yaml

    snaps = {json.dumps(yaml.safe_load((run_dir(n) / "config.yaml").read_text()).get("rows_snapshot"), sort_keys=True)
             for n in names if (run_dir(n) / "config.yaml").exists()}
    if len(snaps) > 1:
        raise ValueError(f"members have different rows_snapshot: {snaps}")
    return json.loads(snaps.pop()) if snaps else None


def family(name: str, ng: list[str], g: list[str], w_ng=None, w_g=None, split_seed: int = 0) -> dict:
    from tv2.system import snapshot

    with snapshot(member_snapshot(list(dict.fromkeys(ng + g)))):
        held = SP.holdout_ids(split_seed)
        trials = SP.build_trials(held, split_seed)
    pairs = D.dev_pairs()
    for n in set(ng + g):
        p = pd.read_parquet(run_dir(n) / "dev_sim.parquet")
        assert (p.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all(), f"{n}: dev order differs"
    cv_ng, dev_ng = mean_of(ng, w_ng)
    cv_g, dev_g = mean_of(g, w_g)
    ng_trial = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    cv = np.where(ng_trial, cv_ng, cv_g)
    dev = np.where(pairs.track.to_numpy() == "no_gender", dev_ng, dev_g)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    out.mkdir(parents=True)
    np.save(out / "cv_sim.npy", cv.astype(np.float32))
    pairs.assign(sim=dev)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    res = {"cv": cv_from_scores(cv, trials)}
    zp = E.write_dev_zip(pd.Series(dev, index=pairs.index), pairs, out / f"{name}.zip")
    res["est"] = E.estimate(zp)
    res["zip"] = str(zp.relative_to(D.REPO))
    res["minutes"] = 0.0
    cfg = {"family": {"ng": ng, "g": g, "w_ng": w_ng, "w_g": w_g}}
    (out / "result.json").write_text(json.dumps({**res, **cfg}, indent=1))
    append_row(stamp, name, cfg, res)
    print(summary(name, res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--ng", required=True)
    ap.add_argument("--g", required=True)
    ap.add_argument("--w-ng", nargs="*", type=float)
    ap.add_argument("--w-g", nargs="*", type=float)
    a = ap.parse_args()
    family(a.name, a.ng.split(","), a.g.split(","), a.w_ng, a.w_g)


if __name__ == "__main__":
    main()
