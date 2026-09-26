"""Package a run's dev similarities as a CodaBench zip (the sign is applied inside flag.submit).

    python -m flag.make_submission --run runs/<run_dir> --out subs/<name>.zip [--ledger "hypothesis"]

Reads runs/<run_dir>/dev_scores.parquet (track, lang, pair_id, similarity), writes and validates
the zip, and with --ledger records it (local CV numbers from the run's summary.json; the unheard
columns use the shift proxy when the real unheard ones are missing).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from flag.config import LIST_KEYS
from flag.data.index import load_index
from flag.submit import list_order, validate_zip, write_zip


def build(run_dir: Path, out: Path) -> Path:
    dev = pd.read_parquet(run_dir / "dev_scores.parquet")
    scores = {}
    for track, lang in LIST_KEYS:
        g = dev[(dev.track == track) & (dev.lang == lang)]
        scores[(track, lang)] = pd.Series(g.similarity.to_numpy(), index=g.pair_id.to_numpy())
    order = list_order(load_index())
    path = write_zip(scores, out, order)
    problems = validate_zip(path, order)
    if problems:
        raise SystemExit(f"invalid zip {path}: {problems}")
    return path


def local_numbers(run_dir: Path) -> list[float] | None:
    """[ng_en, ng_bn, g_en, g_bn] in ledger order; unheard <- real Un, else the shift proxy."""
    loc = json.loads((run_dir / "summary.json").read_text()).get("local", {})

    def pick(*keys):
        return next((loc[k] for k in keys if loc.get(k) is not None), None)

    vals = [
        pick("Std-En"),
        pick("Std-Un", "Std-Shift"),
        pick("Gen-En"),
        pick("Gen-Un", "Gen-Shift"),
    ]
    return None if any(v is None for v in vals) else [float(v) for v in vals]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.make_submission")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default="", help="hypothesis; records the zip in the ledger")
    a = ap.parse_args(argv)
    run_dir = Path(a.run)
    path = build(run_dir, Path(a.out))
    print(f"valid zip: {path}")
    if a.ledger:
        from flag import ledger

        ledger.add(str(path), a.ledger, run_ids=run_dir.name, local=local_numbers(run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
