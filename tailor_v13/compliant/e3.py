"""tailor_v13/compliant step E3 (pre-registered 2026-11-13 00:05): sg slot = plain mean of sg_al618 and all its
one-change variants; composition with the mlp family (plain mean), fold proxies, eval estimator. Bar: >= 0.5 better
than sg + mlp (19.58).  -> prints and appends to e_eval.csv rows 'E3*'
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_fam as F  # noqa: E402

SG, MLP = "p2r1_sg_al618", "p2r1_mlp_sg_al618"
VARS = ["peg", "siglip", "wg0", "mav", "steps6k"]


def main() -> None:
    mlp = F.fam_sim(MLP)
    fams = [F.fam_sim(SG)] + [F.fam_sim(f"{SG}_{v}") for v in VARS]
    assert all(s is not None for s in fams)
    sgbag = np.mean(fams, 0)
    rows = [{"cand": "E3 sg-variant bag alone", **F.eval_est(sgbag, "e3__sgbag")},
            {"cand": "E3 sg-variant bag + mlp", **F.eval_est(0.5 * (sgbag + mlp), "e3__sgbag_mlp")},
            {"cand": "ref sg + mlp", **F.eval_est(0.5 * (fams[0] + mlp), "e3__ref")}]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "e3.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
