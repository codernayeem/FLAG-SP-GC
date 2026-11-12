"""tailor_v13/compliant step E2: scoring-only switches on the existing sg_al618 / mlp_sg_al618 fold runs (no retrain),
read on the eval estimator as the sg + mlp fold-proxy composition. Predefined list, plain mean, nothing fitted.

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v13:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES= nice .venv/bin/python \
    tailor_v13/compliant/switches.py      -> tailor_v13/compliant/switches.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_fam as F  # noqa: E402

SW = {  # tag -> score override (merged into each member's own score config)
    "own": None,
    "degender_g": {"degender": ["gender"]},
    "age_g": {"age_agree": {"w": {"no_gender": 0.06, "gender": 0.06}}},
    "age_conf": {"age_agree": {"conf": {"s0": 8}}},
    "p032scoring": {"degender": ["gender"], "age_agree": {"w": {"no_gender": 0.06, "gender": 0.06}, "conf": {"s0": 8}}},
    "nocues": {"gender_agree": {"w": 0.0}, "age_agree": {"w": {"no_gender": 0.0, "gender": 0.0}}},
}
FAMS = ["p2r1_sg_al618", "p2r1_mlp_sg_al618"]


def main() -> None:
    rows = []
    for tag, ov in SW.items():
        sims = [F.fam_sim(m, ov, tag) for m in FAMS]
        for m, s in zip(FAMS, sims):
            rows.append({"switch": tag, "comp": m, **F.eval_est(s, f"sw__{tag}__{m}")})
        rows.append({"switch": tag, "comp": "sg+mlp", **F.eval_est(np.mean(sims, 0), f"sw__{tag}__sgmlp")})
        for r in rows[-3:]:
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "switches.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
