"""Run head configs, cache dev similarity scores per config, report GT EER.

python run.py <python-literal list of Cfg kwargs dicts> [--seeds N]
Scores go to out/scores/<tag>.npz (one array per list), results appended to out/results.csv.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import heads
import lib

OUT = Path(__file__).with_name("out")
SC = OUT / "scores"


def tag_of(kw: dict) -> str:
    if kw.get("tag"):
        return kw["tag"]
    s = json.dumps(kw, sort_keys=True)
    return "h_" + hashlib.sha1(s.encode()).hexdigest()[:10]


def save_scores(tag: str, scores: dict):
    SC.mkdir(parents=True, exist_ok=True)
    np.savez(SC / f"{tag}.npz", **scores)


def load_scores(tag: str) -> dict:
    z = np.load(SC / f"{tag}.npz")
    return {k: z[k] for k in z.files}


def log(tag, kw, res, secs):
    OUT.mkdir(exist_ok=True)
    p = OUT / "results.csv"
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "NG-En", "NG-Bn", "G-En", "G-Bn", "overall", "secs", "cfg"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), tag] + [f"{res[k]:.2f}" for k in
                    ["NG-En", "NG-Bn", "G-En", "G-Bn", "overall"]] + [f"{secs:.0f}", json.dumps(kw, sort_keys=True)])


def run(kw: dict, seeds: int = 1) -> dict:
    t = time.time()
    tag = tag_of(kw)
    acc = None
    data = None
    for s in range(seeds):
        cfg = heads.Cfg(**{**{k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}, "seed": s})
        model, data = heads.train_head(cfg, data)
        sc = heads.dev_scores(model, data)
        acc = sc if acc is None else {k: acc[k] + sc[k] for k in acc}
    acc = {k: v / seeds for k, v in acc.items()}
    save_scores(tag, acc)
    try:
        res = lib.score_gt(acc, tag=tag)
    except StopIteration:  # no GT file (Kaggle): scores are evaluated locally after the pull
        print(f"[done] {tag} {time.time() - t:.0f}s", flush=True)
        return {}
    log(tag, kw, res, time.time() - t)
    return res


def evaluate_pulled(folder):
    """Score every npz in a pulled scores folder against the local GT and log it."""
    import shutil
    cfgs = json.load(open(Path(folder) / "configs.json")) if (Path(folder) / "configs.json").exists() else {}
    for p in sorted(Path(folder).glob("*.npz")):
        shutil.copy(p, SC / p.name)
        sc = load_scores(p.stem)
        res = lib.score_gt(sc, tag=p.stem)
        log(p.stem, cfgs.get(p.stem, {}), res, 0)


if __name__ == "__main__":
    if sys.argv[1] == "--eval":
        evaluate_pulled(sys.argv[2])
        sys.exit()
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 1
    for kw in eval(sys.argv[1], {"dict": dict}):
        run(kw, seeds)
