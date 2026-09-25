"""Fuse several runs: fit weights on their local-CV out-of-fold lists, apply them to dev.

    python -m flag.fusion --runs runs/A runs/B [runs/C ...] --out runs/<new>
        [--norm auto|zscore|rank|zscore_fixed] [--methods grid logistic] [--per-condition]
        [--rerun-missing] [--jobs 5]

Each run needs oof.parquet (write it with `python -m flag.run <config> --save-oof`) or, with
--rerun-missing, its config.yaml is re-scored on the local-CV folds and oof.parquet is cached.
Writes <out>/dev_scores.parquet (similarities, higher = same) and <out>/fusion.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from flag.config import TRANSDUCTIVE_TIER_A
from flag.fusion.core import NORMS, PER_LIST_NORMS
from flag.fusion.data import align_dev, align_oof, load_run_frame
from flag.fusion.fit import GRID_STEP, METHODS
from flag.fusion.select import RHO_MAX, apply_to_dev, fit_fusion
from flag.ledger import git_sha


def resolve_norm(norm: str, tier_a: bool = TRANSDUCTIVE_TIER_A) -> str:
    """'auto' is per-list z-score only when Tier A transduction is allowed."""
    if norm == "auto":
        return "zscore" if tier_a else "zscore_fixed"
    if norm in PER_LIST_NORMS and not tier_a:
        raise SystemExit(
            f"--norm {norm} normalises each official list with its own statistics (Tier A); "
            "TRANSDUCTIVE_TIER_A is False. Use --norm zscore_fixed or auto."
        )
    return norm


def load_oof(run_dir: Path, rerun_missing: bool, jobs: int) -> pd.DataFrame:
    path = run_dir / "oof.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if not rerun_missing:
        raise SystemExit(
            f"{path} missing: rerun with `python -m flag.run <config> --save-oof` "
            "or pass --rerun-missing"
        )
    from flag.run import oof_for_config  # heavy imports only when needed

    summary = run_dir / "summary.json"
    fold_seed = json.loads(summary.read_text()).get("fold_seed", 0) if summary.exists() else 0
    oof = oof_for_config(run_dir / "config.yaml", fold_seed=fold_seed, jobs=jobs)
    oof.to_parquet(path, index=False)
    return oof


def fuse_runs(
    run_dirs: list[Path],
    out: Path,
    norm: str = "auto",
    methods: tuple[str, ...] = METHODS,
    per_condition: bool = False,
    rerun_missing: bool = False,
    jobs: int = 5,
    n_boot: int = 500,
    seed: int = 0,
    tier_a: bool = TRANSDUCTIVE_TIER_A,
) -> dict:
    run_dirs = [Path(d) for d in run_dirs]
    names = [d.name for d in run_dirs]
    if len(set(names)) != len(names):
        raise SystemExit(f"run directory names must be unique: {names}")
    norm = resolve_norm(norm, tier_a)
    lists = align_oof({d.name: load_oof(d, rerun_missing, jobs) for d in run_dirs})
    groups = fit_fusion(
        lists, names, norm, per_condition, methods=methods, seed=seed, n_boot=n_boot
    )
    dev = align_dev({d.name: load_run_frame(d, "dev_scores.parquet") for d in run_dirs})
    fused = apply_to_dev(dev, groups)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fused.to_parquet(out / "dev_scores.parquet", index=False)
    report = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "runs": [str(d) for d in run_dirs],
        "norm": norm,
        "methods": list(methods),
        "grid_step": GRID_STEP,
        "rho_max": RHO_MAX,
        "per_condition": per_condition,
        "weights_source": "out-of-fold local-CV lists only (no dev labels, no CodaBench)",
        "groups": groups,
        "accepted": all(g["acceptance"]["accepted"] for g in groups.values()),
    }
    (out / "fusion.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.fusion")
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--norm", default="auto", choices=("auto", *NORMS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--per-condition", action="store_true")
    ap.add_argument("--rerun-missing", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep = fuse_runs(
        a.runs,
        a.out,
        a.norm,
        tuple(a.methods),
        a.per_condition,
        a.rerun_missing,
        a.jobs,
        a.n_boot,
        a.seed,
    )
    for key, g in rep["groups"].items():
        acc = g["acceptance"]
        print(
            f"[{key}] {g['method']} {g['weights']} | fused {acc['fused_overall_nested']:.2f} "
            f"vs {acc['best_single']} {acc['best_single_overall']:.2f} "
            f"(+/- {acc['best_single_ci_half_width']:.2f}) | {acc['recommendation']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
