"""tailor_v13/compliant step E reading: sg_al618 one-change variants on the eval estimator, alone (4-fold mean) and in
the sg slot of the sg + mlp fold-proxy composition (plain mean). Pre-registered bar: >= 0.5 better than sg_al618 in
the composition (19.58). -> tailor_v13/compliant/e_eval.csv

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v13:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES= nice .venv/bin/python \
    tailor_v13/compliant/e_eval.py [FAM...]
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


def main() -> None:
    fams = sys.argv[1:] or ["peg", "siglip", "wg0", "mav", "steps6k"]
    mlp, sg = F.fam_sim(MLP), F.fam_sim(SG)
    ref_a, ref_c = F.eval_est(sg, "e__sg_alone"), F.eval_est(0.5 * (sg + mlp), "e__sg_comp")
    rows = [{"fam": "(sg_al618)", **{f"a_{k}": v for k, v in ref_a.items()}, **{f"c_{k}": v for k, v in ref_c.items()}}]
    for f in fams:
        s = F.fam_sim(f"{SG}_{f}")
        if s is None:
            print("not ready:", f, flush=True)
            continue
        a, c = F.eval_est(s, f"e__{f}_alone"), F.eval_est(0.5 * (s + mlp), f"e__{f}_comp")
        rows.append({"fam": f, **{f"a_{k}": v for k, v in a.items()}, **{f"c_{k}": v for k, v in c.items()},
                     "d_alone": a["eval_est"] - ref_a["eval_est"], "d_comp": c["eval_est"] - ref_c["eval_est"],
                     "passes": c["eval_est"] - ref_c["eval_est"] <= -0.5})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "e_eval.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
