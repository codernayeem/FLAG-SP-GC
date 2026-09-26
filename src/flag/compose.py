"""Per-track composition: one run scores the standard (no_gender) lists, another the gender lists.

The track of an official list is metadata (which file the list came from), not a label, so using
a different system per track uses no test information. Standard lists keep gender as evidence;
gender-constrained lists use a gender-invariant system. Selection is made on local CV only.

    python -m flag.compose --std runs/<run_a> --gen runs/<run_b> [--name NAME]

Writes runs/<utc>_compose/{summary.json, cv.csv, dev_scores.parquet, compose.json} and a
docs/RESULTS.md row. The local CV table is exact per condition, because every condition is its
own set of lists: Std-* and Std-Seen come from the standard run, Gen-* from the gender run.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from flag.config import runs_dir
from flag.ledger import git_sha
from flag.validation.evaluate import ALL_CONDITIONS, overall_score

STD_COLS = ["Std-En", "Std-Un", "Std-Shift", "Std-Seen"]
GEN_COLS = ["Gen-En", "Gen-Un", "Gen-Shift"]


def compose_cv(std_cv: pd.DataFrame, gen_cv: pd.DataFrame) -> pd.DataFrame:
    a, b = std_cv.set_index("fold"), gen_cv.set_index("fold")
    if list(a.index) != list(b.index):
        raise ValueError("runs used different folds; compose runs with the same fold seeds")
    out = pd.DataFrame(index=a.index)
    for c in ALL_CONDITIONS:
        src = b if c in GEN_COLS else a
        out[c] = src[c] if c in src else float("nan")
    out["overall"] = out.apply(overall_score, axis=1)
    return out.reset_index()


def compose_dev(std_dev: pd.DataFrame, gen_dev: pd.DataFrame) -> pd.DataFrame:
    parts = [std_dev[std_dev.track == "no_gender"], gen_dev[gen_dev.track == "gender"]]
    out = pd.concat(parts, ignore_index=True)
    for track in ("no_gender", "gender"):
        if not (out.track == track).any():
            raise ValueError(f"no {track} rows in the composed dev scores")
    return out


def _summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text())


def compose(std_run: Path, gen_run: Path, name: str = "") -> Path:
    sa, sb = _summary(std_run), _summary(gen_run)
    if sa.get("fold_seeds") != sb.get("fold_seeds") or sa.get("protocol") != sb.get("protocol"):
        raise ValueError("runs differ in fold seeds or protocol; local CV would not be comparable")
    cv = compose_cv(pd.read_csv(std_run / "cv.csv"), pd.read_csv(gen_run / "cv.csv"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = runs_dir() / f"{stamp}_compose"
    d.mkdir(parents=True, exist_ok=True)
    cv.to_csv(d / "cv.csv", index=False)
    has_dev = (std_run / "dev_scores.parquet").exists() and (
        gen_run / "dev_scores.parquet"
    ).exists()
    if has_dev:
        dev = compose_dev(
            pd.read_parquet(std_run / "dev_scores.parquet"),
            pd.read_parquet(gen_run / "dev_scores.parquet"),
        )
        dev.to_parquet(d / "dev_scores.parquet", index=False)
    pooled = cv.set_index("fold").loc["pooled"]
    name = name or f"compose {std_run.name} + {gen_run.name}"
    summary = {
        "config": name,
        "kind": "per-track composition",
        "std_run": std_run.name,
        "gen_run": gen_run.name,
        "git_sha": git_sha(),
        "fold_seeds": sa.get("fold_seeds"),
        "protocol": sa.get("protocol"),
        "local": {
            c: None if pd.isna(pooled[c]) else round(float(pooled[c]), 3) for c in ALL_CONDITIONS
        },
        "local_overall": round(float(pooled["overall"]), 3),
        "dev_scores": has_dev,
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    (d / "compose.json").write_text(
        json.dumps({"std": str(std_run), "gen": str(gen_run)}, indent=1)
    )
    from flag import results

    loc = ", ".join(f"{c} {v:.2f}" for c, v in summary["local"].items() if v is not None)
    results.append(
        name=name,
        method=f"per-track composition: no_gender lists <- {sa.get('config')}, gender lists <- {sb.get('config')}",
        result=f"local CV: {loc}, overall {summary['local_overall']:.2f}",
        comment=f"protocol {summary['protocol']}; CI half-widths as in the source runs; run {d.name}",
        key=d.name,
    )
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.compose")
    ap.add_argument("--std", required=True, help="run scoring the standard (no_gender) lists")
    ap.add_argument("--gen", required=True, help="run scoring the gender-constrained lists")
    ap.add_argument("--name", default="")
    a = ap.parse_args(argv)
    d = compose(Path(a.std), Path(a.gen), a.name)
    s = json.loads((d / "summary.json").read_text())
    print(json.dumps(s["local"]), "overall", s["local_overall"], "->", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
