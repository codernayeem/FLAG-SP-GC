"""Run one experiment from a YAML config: local CV, then a full-data model scored on the dev lists.

    python -m flag.run configs/head_provided.yaml [--jobs 5] [--no-dev] [--save-oof]

Writes runs/<utc>_<confighash>/{config.yaml, cv.csv, summary.json, dev_scores.parquet}.
With --save-oof (or `run: {save_oof: true}` in the config) it also writes oof.parquet: the
out-of-fold local-CV similarities (fold, condition, pair_id, label, group, similarity) that
flag.fusion fits weights on.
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

from flag.config import get_paths, runs_dir
from flag.data.index import load_index
from flag.ledger import git_sha
from flag.models.head import HeadConfig
from flag.models.train import HeadSystem, fit_head
from flag.validation.evaluate import (
    ALL_CONDITIONS,
    PROTOCOL,
    cv_table,
    fold_results,
    oof_frame,
    summary_line,
)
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


def rows_with_ids(external: bool = False) -> pd.DataFrame:
    idx = load_index()
    if external:
        from flag.data.external_train import load_external_rows

        idx = pd.concat([idx, load_external_rows()], ignore_index=True)
    return idx.assign(row_id=np.arange(len(idx)))


def _release_workers() -> None:
    from joblib.externals.loky import get_reusable_executor

    get_reusable_executor().shutdown(wait=True)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def make_system(cfg: HeadConfig, run_opts: dict):
    """HeadSystem (cosine) or, when the config has run.scoring, a PipelineSystem."""
    steps = run_opts.get("scoring")
    if not steps:
        return HeadSystem(cfg), None
    from flag.scoring.pipeline import PipelineSystem, ScoringPipeline

    pipe = ScoringPipeline(list(steps))
    return PipelineSystem(cfg, pipe), pipe


def dev_similarities(
    rows: pd.DataFrame, cfg: HeadConfig, seeds: list[int], pipeline=None
) -> pd.DataFrame:
    train = rows[(rows.split == "train") | rows.split.str.startswith("ext_")]
    heads = [fit_head(train, HeadConfig(**{**asdict(cfg), "seed": s})) for s in seeds]
    out = []
    for (track, lang), pairs in official_lists(rows).items():
        if pipeline is None:
            per_head = [h.similarity(pairs.face_sha1, pairs.voice_sha1) for h in heads]
        else:  # the track is list metadata: gender lists come from the gender/ folder
            per_head = [pipeline.score(h, train, pairs, track == "gender") for h in heads]
        sims = np.mean(per_head, axis=0)
        out.append(
            pd.DataFrame(
                {"track": track, "lang": lang, "pair_id": pairs.pair_id, "similarity": sims}
            )
        )
    return pd.concat(out, ignore_index=True)


def load_folds(fold_seed: int) -> list[list[str]]:
    return json.loads((get_paths().work / "folds.json").read_text())[str(fold_seed)]


def oof_for_config(config_path: str | Path, fold_seed: int = 0, jobs: int = 5) -> pd.DataFrame:
    """Out-of-fold local-CV similarities for a config, without writing a run directory."""
    cfg, run_opts = load_config(config_path)
    system, _ = make_system(cfg, run_opts)
    res = fold_results(system, rows_with_ids(), load_folds(fold_seed), fold_seed, None, jobs)
    return oof_frame(res)


def run(
    config_path: str,
    jobs: int = 5,
    do_dev: bool = True,
    fold_seed: int = 0,
    save_oof: bool = False,
) -> Path:
    cfg, run_opts = load_config(config_path)
    save_oof = save_oof or bool(run_opts.get("save_oof", False))
    use_ext = bool(run_opts.get("external", False))
    rows = rows_with_ids(external=use_ext)
    extra = unheard = None
    if use_ext:
        from flag.data.external_train import split_external

        extra, unheard = split_external(rows)
    fold_seeds = list(run_opts.get("fold_seeds", [fold_seed]))
    system, pipeline = make_system(cfg, run_opts)
    t0 = time.time()
    results = []  # folds of several fold seeds pooled: less split noise, tighter CI
    for fs in fold_seeds:
        results += fold_results(
            system,
            rows,
            load_folds(fs),
            seed=fs,
            n_jobs=jobs,
            unheard_rows=unheard,
            extra_train=extra,
        )
    cv = cv_table(results, seed=fold_seeds[0])
    cv_time = time.time() - t0
    h = config_hash(cfg, run_opts)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = runs_dir() / f"{stamp}_{h}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(Path(config_path).read_text())
    cv.to_csv(d / "cv.csv", index=False)
    if save_oof:
        oof_frame(results).to_parquet(d / "oof.parquet", index=False)
    pooled = cv.set_index("fold").loc["pooled"]
    summary = {
        "config": str(config_path),
        "config_hash": h,
        "git_sha": git_sha(),
        "cv_seconds": round(cv_time, 1),
        "fold_seed": fold_seed,
        "fold_seeds": fold_seeds,
        "protocol": PROTOCOL,
        "external": use_ext,
        "scoring": pipeline.label() if pipeline is not None else "cosine",
        "local": {
            c: None if pd.isna(pooled[c]) else round(float(pooled[c]), 3) for c in ALL_CONDITIONS
        },
        "local_overall": round(float(pooled["overall"]), 3),
        "local_overall_available": round(float(pooled["overall"]), 3),
    }
    if do_dev:
        seeds = run_opts.get("final_seeds", [0, 1, 2])
        _release_workers()  # idle CV workers keep GPU memory; free it before the final fits
        dev = dev_similarities(rows, cfg, seeds, pipeline)
        dev.to_parquet(d / "dev_scores.parquet", index=False)
        summary["final_seeds"] = seeds
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    from flag import results

    row = results.row_for_run(d)
    if row:
        results.append(**row)
    print(summary_line(cv), f"| cv {cv_time:.0f} s | {d.name}")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.run")
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--no-dev", action="store_true")
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--save-oof", action="store_true", help="also write oof.parquet for fusion")
    a = ap.parse_args(argv)
    run(a.config, a.jobs, not a.no_dev, a.fold_seed, a.save_oof)
    return 0


if __name__ == "__main__":
    sys.exit(main())
