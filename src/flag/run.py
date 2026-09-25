"""Run one experiment from a YAML config: local CV, then a full-data model scored on the dev lists.

    python -m flag.run configs/head_provided.yaml [--jobs 5] [--no-dev]

Writes runs/<utc>_<confighash>/{config.yaml, cv.csv, summary.json, dev_scores.parquet}.
dev_scores.parquet holds SIMILARITIES (higher = same); only flag.submit applies the sign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flag.config import REPO_ROOT, get_paths
from flag.data.index import load_index
from flag.ledger import git_sha
from flag.models.head import HeadConfig
from flag.models.train import HeadSystem, fit_head
from flag.validation.evaluate import CONDITIONS, evaluate, summary_line
from flag.validation.lists import official_lists


def load_config(path: str | Path) -> tuple[HeadConfig, dict]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    run_opts = raw.pop("run", {})
    known = {f.name for f in fields(HeadConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for k in ("face_encoders", "voice_encoders"):
        if k in raw:
            raw[k] = tuple(raw[k])
    return HeadConfig(**raw), run_opts


def config_hash(cfg: HeadConfig, run_opts: dict) -> str:
    blob = json.dumps({"head": asdict(cfg), "run": run_opts}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def rows_with_ids() -> pd.DataFrame:
    idx = load_index()
    return idx.assign(row_id=np.arange(len(idx)))


def dev_similarities(rows: pd.DataFrame, cfg: HeadConfig, seeds: list[int]) -> pd.DataFrame:
    train = rows[rows.split == "train"]
    heads = [fit_head(train, HeadConfig(**{**asdict(cfg), "seed": s})) for s in seeds]
    out = []
    for (track, lang), pairs in official_lists(rows).items():
        sims = np.mean([h.similarity(pairs.face_sha1, pairs.voice_sha1) for h in heads], axis=0)
        out.append(
            pd.DataFrame(
                {"track": track, "lang": lang, "pair_id": pairs.pair_id, "similarity": sims}
            )
        )
    return pd.concat(out, ignore_index=True)


def run(config_path: str, jobs: int = 5, do_dev: bool = True, fold_seed: int = 0) -> Path:
    cfg, run_opts = load_config(config_path)
    rows = rows_with_ids()
    folds = json.loads((get_paths().work / "folds.json").read_text())[str(fold_seed)]
    t0 = time.time()
    cv = evaluate(HeadSystem(cfg), rows, folds, seed=fold_seed, n_jobs=jobs)
    cv_time = time.time() - t0
    h = config_hash(cfg, run_opts)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = REPO_ROOT / "runs" / f"{stamp}_{h}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(Path(config_path).read_text())
    cv.to_csv(d / "cv.csv", index=False)
    pooled = cv.set_index("fold").loc["pooled"]
    summary = {
        "config": str(config_path),
        "config_hash": h,
        "git_sha": git_sha(),
        "cv_seconds": round(cv_time, 1),
        "local": {
            c: None if pd.isna(pooled[c]) else round(float(pooled[c]), 3) for c in CONDITIONS
        },
        "local_overall_available": round(float(pooled["overall"]), 3),
    }
    if do_dev:
        seeds = run_opts.get("final_seeds", [0, 1, 2])
        dev = dev_similarities(rows, cfg, seeds)
        dev.to_parquet(d / "dev_scores.parquet", index=False)
        summary["final_seeds"] = seeds
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary_line(cv), f"| cv {cv_time:.0f} s | {d.name}")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.run")
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no-dev", action="store_true")
    ap.add_argument("--fold-seed", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.config, a.jobs, not a.no_dev, a.fold_seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
