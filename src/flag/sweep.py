"""Grid / random search over head configs, judged on local CV only.

    python -m flag.sweep configs/sweep_p06.yaml [--max 40] [--random 20] [--jobs 5]

Sweep file: `base:` (a head config dict) and `grid:` (key -> list of values). Each variant runs local
CV through flag.run (no dev scoring) and the ranked table goes to docs/sweeps/<utc>.md. A difference
counts as real only if it exceeds the CI half-width of the better config.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flag.config import REPO_ROOT
from flag.run import run

MAX_CONFIGS = 40


def expand(spec: dict, n_random: int = 0, seed: int = 0, cap: int = MAX_CONFIGS) -> list[dict]:
    base, grid = spec.get("base", {}), spec.get("grid", {})
    keys = list(grid)
    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*grid.values())]
    if n_random and n_random < len(combos):
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in sorted(rng.choice(len(combos), n_random, replace=False))]
    if len(combos) > cap:
        raise ValueError(f"{len(combos)} configs exceed the cap of {cap}; use --random")
    return [{**base, **c, "_variant": c} for c in combos]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.sweep")
    ap.add_argument("spec")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--max", type=int, default=MAX_CONFIGS)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args(argv)
    spec = yaml.safe_load(Path(a.spec).read_text())
    variants = expand(spec, a.random, cap=a.max)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmp = REPO_ROOT / "runs" / f"sweep_{stamp}"
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(variants):
        label = json.dumps(v.pop("_variant"), sort_keys=True)
        cfg_path = tmp / f"v{i:02d}.yaml"
        cfg_path.write_text(yaml.safe_dump(v))
        d = run(str(cfg_path), jobs=a.jobs, do_dev=False)
        cv = pd.read_csv(d / "cv.csv").set_index("fold")
        rec = {"variant": label, "run": d.name}
        for c in ("Std-En", "Gen-En", "Std-Un", "Gen-Un", "overall"):
            rec[c] = cv.loc["pooled", c]
        rec["ci_half"] = float(
            np.nanmean((cv.loc["ci_high"] - cv.loc["ci_low"])[["Std-En", "Gen-En"]]) / 2
        )
        rows.append(rec)
    table = pd.DataFrame(rows).sort_values("overall").reset_index(drop=True)
    best = table.iloc[0]
    table["within_ci_of_best"] = (table.overall - best.overall) <= best.ci_half
    out = REPO_ROOT / "docs" / "sweeps" / f"{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# Sweep {a.spec} ({stamp})\n\nLocal CV pooled EER (%), sorted by overall of available "
        f"conditions. `within_ci_of_best`: not distinguishable from the best.\n\n"
        + table.round(2).to_markdown(index=False)
        + "\n"
    )
    print(table.round(2).to_string(index=False))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
