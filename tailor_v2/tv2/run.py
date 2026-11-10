"""One tailor_v2 head: python -m tv2.run cfg.yaml [--name X] [--set k=v ...] [--no-est]

Trains cfg["seeds"] seeds (default 3) from cfg["seed"], saves every model (weights + config + identity index), averages
the seeds' CV and dev similarities into one head, reports local CV v3 and the estimator, and appends a row to
tailor_v2/results.csv. Run dir: tailor_v2/runs/<stamp>_<name>/ with cv_sim.npy, dev_sim.parquet (pair_id, track,
lang, sim; the shared score format), per-seed sims, models/seed<k>.pt, the zip and result.json.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tv1 import data as D
from tv1 import estimate as E
from tv1 import score as S
from tv1 import split as SP
from tv1.run import cv_from_scores, set_key, summary
from tv1.train import project
from tv2.train import fit

ROOT = Path(os.environ.get("TV_ROOT", D.REPO / "tailor_v2")).resolve()  # TV_ROOT=tailor_v3: runs + results.csv there
RESULTS = ROOT / "results.csv"


def sims(cfg, model, id_index, fbank, vbank, held, trials, pairs) -> tuple[np.ndarray, np.ndarray]:
    """CV and dev similarities of one trained model (training-only statistics; every pair scored on its own)."""
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
    vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
    ff[fi] = project(model.face, fbank.x[fi])
    vv[vi] = project(model.voice, vbank.x[vi])
    scoring = S.Scorer(cfg.get("score", {}), model, fbank, vbank, id_index, held)
    cv = scoring.cv(ff[trials.face], vv[trials.voice], trials)
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dfz = project(model.face, D.dev_features("face", tuple(cfg["face"]), fu))
    dvz = project(model.voice, D.dev_features("voice", tuple(cfg["voice"]), vu))
    dev = scoring.dev(pairs, pd.Index(fu), dfz, pd.Index(vu), dvz)
    return np.asarray(cv, np.float64), dev.to_numpy(np.float64)


def run(cfg: dict, log=print, estimate: bool = True) -> dict:
    """rows_snapshot: {source: {modality: N}} trains on the first N rows of a growing source (tv2.system.snapshot),
    e.g. {voxblink2: {voice: 8764, face: 8777}} = the rows of 2026-10-08 that systems p014-p016 were trained on."""
    from tv2.system import snapshot

    with snapshot(cfg.get("rows_snapshot")):
        return _run(cfg, log, estimate)


def _run(cfg: dict, log=print, estimate: bool = True) -> dict:
    t0 = time.time()
    name = cfg["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", fe), D.bank("voice", ve)
    held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))  # split_fold: tailor_v12 step 4
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    # holdout: false trains on every identity (for final systems): CV is then contaminated and flagged in results
    train_held = held if cfg.get("holdout", True) else set()
    pairs = D.dev_pairs()
    seeds = [cfg.get("seed", 0) + k for k in range(cfg.get("seeds", 3))]
    log(f"[{name}] face {fe} {fbank.x.shape}, voice {ve} {vbank.x.shape}, seeds {seeds}")
    cv_all, dev_all = [], []
    for s in seeds:
        model, id_index = fit(cfg, fbank, vbank, train_held, s, log=log)
        torch.save({"state": model.state_dict(), "cfg": cfg, "seed": s, "id_index": list(id_index)},
                   out / "models" / f"seed{s}.pt")
        c, d = sims(cfg, model, id_index, fbank, vbank, held, trials, pairs)
        cv_all.append(c)
        dev_all.append(d)
        del model
        torch.cuda.empty_cache()
    cv_sim, dev_sim = np.mean(cv_all, 0), np.mean(dev_all, 0)
    np.savez(out / "seed_sims.npz", cv=np.array(cv_all, np.float32), dev=np.array(dev_all, np.float32))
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
    append_row(stamp, name, cfg, res)
    log(summary(name, res) + f"  CV per seed {[round(x, 2) for x in res['cv_seeds']]}")
    return res


def append_row(stamp: str, name: str, cfg: dict, res: dict) -> None:
    cv = res["cv"] if res.get("cv_valid", True) else {k: float("nan") for k in res["cv"]}  # contaminated CV is not logged
    row = {"stamp": stamp, "name": name, **{f"cv:{k}": round(v, 2) for k, v in cv.items()}}
    for k, v in res.get("est", {}).items():
        row[f"est:{k}"] = round(v, 2)
    row["minutes"] = round(res["minutes"], 1)
    row["config"] = json.dumps(cfg, sort_keys=True)
    with locked(RESULTS):  # parallel sweep workers (probe.py --shard) append to the same file
        df = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
        pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False)


@contextmanager
def locked(path: Path):
    """Exclusive advisory lock on <path>.lock for a read-modify-write of a shared csv."""
    with open(f"{path}.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name")
    ap.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    cfg = copy.deepcopy(yaml.safe_load(Path(a.config).read_text()))
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    if a.name:
        cfg["name"] = a.name
    run(cfg, estimate=not a.no_est)


if __name__ == "__main__":
    main()
