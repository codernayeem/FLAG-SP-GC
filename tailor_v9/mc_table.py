"""tailor_v9 step 4 table: MetaCLIP2 families vs p026 with holdout CV, old estimator and the NEW dev estimator
(ground_truth_v0/new/evaluate_submission.py, run as a separate process; estimator, not CodaBench).

python tailor_v9/mc_table.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NEW = REPO / "ground_truth_v0" / "new" / "evaluate_submission.py"
FAMS = ["fam8_peg", "fam8_mix", "fam8_pemc_mix", "fam12_peg_pemc", "fam8_peg_pemc", "fam8_pegmc", "fam12_pegmc",
        "fam16_mc"]


def new_est(zip_path: Path) -> float:
    out = subprocess.run([sys.executable, str(NEW), str(zip_path)], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"\(([0-9.]+)%\)", out.splitlines()[-2]).group(1))


def main() -> None:
    runs = REPO / "tailor_v7" / "x8" / "runs"
    rows = []
    for f in FAMS:
        r = {"family": f}
        for s, tag in (("", "hold"), ("_full", "full")):
            c = sorted(runs.glob(f"*_{f}{s}"))
            if not c:
                continue
            res = json.loads((c[-1] / "result.json").read_text())
            if tag == "hold":
                r["cv"] = res["cv"]["cv_overall"]
            r[f"old_{tag}"] = res["est"]["overall"]
            r[f"new_{tag}"] = new_est(REPO / res["zip"])
        rows.append(r)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
