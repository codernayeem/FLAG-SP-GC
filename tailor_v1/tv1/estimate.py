"""Dev submission zip + the teammate's ground-truth estimator (score-only use, see CLAUDE.md).

Only the printed EER table is read. The label files are never opened here.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from flag.submit import write_zip
from tv1 import data as D

ESTIMATOR = D.REPO / "ground_truth_estimator" / "evaluate_submission.py"
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\S+\s+\d+\s+\d+\s+([\d.]+)%")
KEYS = [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]
SHORT = {("no_gender", "English"): "ng_en", ("no_gender", "Bangla"): "ng_bn",
         ("gender", "English"): "g_en", ("gender", "Bangla"): "g_bn"}


def write_dev_zip(sim: pd.Series, pairs: pd.DataFrame, out: Path) -> Path:
    """sim: similarity per row of `pairs` (higher = same). SCORE_SIGN is applied by flag.submit."""
    scores, order = {}, {}
    for (track, lang), g in pairs.assign(sim=sim.to_numpy()).groupby(["track", "lang"]):
        g = g.sort_values("row_in_list")
        scores[(track, lang)] = pd.Series(g.sim.to_numpy(), index=g.pair_id.to_numpy())
        order[(track, lang)] = g.pair_id.tolist()
    return write_zip(scores, out, order)


def estimate(zip_path: Path) -> dict[str, float]:
    res = subprocess.run([sys.executable, str(ESTIMATOR), str(zip_path), "--polarity", "distance"],
                         capture_output=True, text=True, check=True)
    out = {}
    for line in res.stdout.splitlines():
        m = ROW.match(line.strip())
        if m:
            out[SHORT[(m.group(1), m.group(2))]] = float(m.group(3))
    if len(out) != 4:
        raise RuntimeError(f"could not parse estimator output:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    out["overall"] = sum(out[SHORT[k]] for k in KEYS) / 4
    return out
