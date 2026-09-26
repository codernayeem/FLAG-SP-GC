"""Ablation of scoring steps on local CV.

    python -m flag.scoring.ablate --config configs/head_provided.yaml \
        --steps cosine,as_norm_train_cohort,gender_mismatch_penalty [--fold-seed 0] [--jobs 5]

Variants: cumulative prefixes of --steps, and the full list with each step left out. Heads are
fitted once per fold and shared by every variant. Appends a table (pooled EER per condition,
percent) to docs/ablations/<date>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from flag.config import docs_dir, get_paths
from flag.scoring.pipeline import PipelineSystem, ScoringPipeline, head_key, parse_step
from flag.validation.evaluate import ALL_CONDITIONS as CONDITIONS
from flag.validation.evaluate import evaluate


def variants(step_texts: list[str]) -> list[tuple[str, ScoringPipeline]]:
    """(kind, pipeline) for cumulative prefixes and leave-one-out; duplicates dropped."""
    steps = [parse_step(s) for s in step_texts]
    out, seen = [], set()

    def add(kind: str, sub):
        pipe = ScoringPipeline(sub)
        key = pipe.label()
        if key not in seen:
            seen.add(key)
            out.append((kind, pipe))

    for i in range(1, len(steps) + 1):
        add("cumulative", steps[:i])
    for i, s in enumerate(steps):
        rest = steps[:i] + steps[i + 1 :]
        if rest:
            add(f"without {s.name}", rest)
    return out


def _fold_train(rows: pd.DataFrame, held: list[str]) -> pd.DataFrame:
    return rows[(rows.split == "train") & ~rows.identity.isin(held)].copy()


def fit_heads(cfg, rows: pd.DataFrame, folds: list[list[str]], jobs: int = 1) -> dict:
    from flag.models.train import fit_head

    trains = [_fold_train(rows, held) for held in folds]
    heads = Parallel(n_jobs=jobs)(delayed(fit_head)(t, cfg) for t in trains)
    return {head_key(t, cfg): h for t, h in zip(trains, heads, strict=True)}


def ablate(
    cfg,
    step_texts: list[str],
    rows: pd.DataFrame,
    folds: list[list[str]],
    seed: int = 0,
    jobs: int = 1,
    attrs=None,
    n_boot: int = 500,
) -> pd.DataFrame:
    """One row per variant: kind, steps, pooled EER (percent) per condition, overall."""
    pipes = variants(step_texts)
    for _, pipe in pipes:
        pipe.check_allowed()  # fail before any training
    head_cache = fit_heads(cfg, rows, folds, jobs)
    records = []
    for kind, pipe in pipes:
        system = PipelineSystem(cfg, pipe, attrs=attrs, head_cache=head_cache)
        cv = evaluate(system, rows, folds, seed=seed, n_jobs=1, n_boot=n_boot)
        pooled = cv.set_index("fold").loc["pooled"]
        rec = {"variant": kind, "steps": pipe.label()}
        rec.update({c: float(pooled[c]) for c in CONDITIONS + ["overall"]})
        records.append(rec)
    return pd.DataFrame(records)


def _fmt(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.2f}"


def report_markdown(table: pd.DataFrame, header: dict) -> str:
    lines = [f"## {header.get('utc', '')} {header.get('config', '')}", ""]
    lines += [f"- {k}: {v}" for k, v in header.items() if k not in ("utc", "config")]
    cols = ["variant", "steps"] + CONDITIONS + ["overall"]
    lines += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for d in table.to_dict("records"):
        cells = [d["variant"], f"`{d['steps']}`"] + [_fmt(d[c]) for c in CONDITIONS + ["overall"]]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("EER in percent, pooled over folds. overall = mean of the available conditions.")
    return "\n".join(lines) + "\n\n"


def write_report(table: pd.DataFrame, header: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.md"
    if not path.exists():
        path.write_text("# Scoring ablations\n\n")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(report_markdown(table, header))
    return path


def main(argv: list[str] | None = None) -> int:
    from flag.ledger import git_sha
    from flag.run import load_config, rows_with_ids

    ap = argparse.ArgumentParser(prog="flag.scoring.ablate")
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--steps", required=True, help="comma-separated, e.g. cosine,as_norm_train_cohort"
    )
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    cfg, _ = load_config(a.config)
    rows = rows_with_ids()
    folds = json.loads((get_paths().work / "folds.json").read_text())[str(a.fold_seed)]
    steps = [s for s in a.steps.split(",") if s.strip()]
    table = ablate(cfg, steps, rows, folds, seed=a.fold_seed, jobs=a.jobs)
    header = {
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "config": a.config,
        "git_sha": git_sha(),
        "fold_seed": a.fold_seed,
        "steps": a.steps,
    }
    path = write_report(table, header, Path(a.out) if a.out else docs_dir() / "ablations")
    from flag import results

    for d in table.to_dict("records"):
        res = ", ".join(f"{c} {d[c]:.2f}" for c in CONDITIONS + ["overall"] if np.isfinite(d[c]))
        results.append(
            name=f"ablate {Path(a.config).stem}",
            method=f"scoring pipeline [{d['variant']}]: {d['steps']}",
            result=f"local CV (fold seed {a.fold_seed}): {res}",
            comment=f"P07 ablation; head config {a.config}",
            key=f"ablate:{header['utc']}:{Path(a.config).stem}:{d['variant']}:{d['steps']}",
        )
    print(table.to_string(index=False))
    print(f"appended to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
