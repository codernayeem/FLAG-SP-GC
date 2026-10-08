"""Rescore a finished tv2.run with another `score` config (no retraining): its saved seed models, new scoring cues.

python -m tv2.rescore RUN NEW_NAME --set score.age_agree.voice=ridge score.age_agree.w=0.1 [--no-est]

Loads models/seed<k>.pt of the newest run dir named RUN, applies the run's rows_snapshot, rebuilds the Scorer with
the edited config (training-only statistics, as tv2.run), averages the seeds' CV and dev similarities and logs a
results row named NEW_NAME. The run dir gets cv_sim.npy and dev_sim.parquet, so tv2.family can use it.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import yaml
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.run import cv_from_scores, set_key, summary

from tv2.family import run_dir
from tv2.run import ROOT, append_row, sims
from tv2.system import load_model, snapshot


def rescore(run: str, name: str, sets: list[str], estimate: bool = True) -> dict:
    t0 = time.time()
    src = run_dir(run)
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    new = copy.deepcopy(cfg)
    for kv in sets:
        k, v = kv.split("=", 1)
        set_key(new, k, v)
    new["name"], new["rescored_from"] = name, str(src.relative_to(D.REPO))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(new, sort_keys=False))
    with snapshot(cfg.get("rows_snapshot")):
        fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
        held = SP.holdout_ids(cfg.get("split_seed", 0))
        trials = SP.build_trials(held, cfg.get("split_seed", 0))
        pairs = D.dev_pairs()
        cv_all, dev_all = [], []
        for ck in sorted((src / "models").glob("seed*.pt")):
            c = torch.load(ck, map_location="cpu", weights_only=False)
            model = load_model(c)
            cv, dev = sims(new, model, pd.Index(c["id_index"]), fbank, vbank, held, trials, pairs)
            cv_all.append(cv)
            dev_all.append(dev)
    cv_sim, dev_sim = np.mean(cv_all, 0), np.mean(dev_all, 0)
    np.save(out / "cv_sim.npy", cv_sim.astype(np.float32))
    res = {"cv": cv_from_scores(cv_sim, trials), "cv_valid": bool(cfg.get("holdout", True)),
           "cv_seeds": [cv_from_scores(c, trials)["cv_overall"] for c in cv_all]}
    pairs.assign(sim=dev_sim)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    if estimate:
        zp = E.write_dev_zip(pd.Series(dev_sim, index=pairs.index), pairs, out / f"{name}.zip")
        res["est"] = E.estimate(zp)
        res["zip"] = str(zp.relative_to(D.REPO))
    res["minutes"] = (time.time() - t0) / 60
    (out / "result.json").write_text(json.dumps(res, indent=1))
    append_row(stamp, name, new, res)
    print(summary(name, res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("name")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    rescore(a.run, a.name, a.set, not a.no_est)


if __name__ == "__main__":
    main()
