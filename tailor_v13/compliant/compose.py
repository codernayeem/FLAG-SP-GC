"""tailor_v13/compliant: predefined equal-mean compositions of fold-run families, read on the eval estimator.

A composition = per track (no_gender / gender) a list of member families; score = plain mean of the members' eval
similarities (each member = mean of its 4 fold runs x 3 seeds). No weights, no statistics fitted on eval labels; the
estimator only ranks this fixed, predefined list (system-level selection). Fold runs stand in for the _full runs.

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v13:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES= nice .venv/bin/python \
    tailor_v13/compliant/compose.py      -> tailor_v13/compliant/compose.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_fam as F  # noqa: E402

KINDS = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
P032 = [f"{k}_{t}" for t in ("g_peg_g09", "g_pemg") for k in KINDS]
SG, SA, MLP = "p2r1_sg_al618", "p2r1_sg_flag_sa", "p2r1_mlp_sg_al618"
AL618 = [f"{k}_{t}_al618" for t in ("g_peg_s0", "g_pemg") for k in KINDS]
# name -> (no_gender members, gender members); a member is a family name or a list (= one block, its own mean)
COMPS = {
    "p032": (P032, P032),
    "al618": (AL618, AL618),
    "sg_al618": ([SG], [SG]),
    "mlp_sg": ([MLP], [MLP]),
    "sg+mlp": ([SG, MLP], [SG, MLP]),
    "sg3": ([SG, SA, MLP], [SG, SA, MLP]),
    "p032blk+sg3": ([P032, SG, SA, MLP], [P032, SG, SA, MLP]),
    "p032blk+sg+mlp": ([P032, SG, MLP], [P032, SG, MLP]),
    "al618blk+sg+mlp": ([AL618, SG, MLP], [AL618, SG, MLP]),
    "trk: ng sg3 | g sg+mlp": ([SG, SA, MLP], [SG, MLP]),
    "trk: ng p032blk+sg3 | g sg+mlp": ([P032, SG, SA, MLP], [SG, MLP]),
    "trk: ng sg+mlp | g sg+mlp+sa": ([SG, MLP], [SG, SA, MLP]),
}


def block(m) -> np.ndarray:
    if isinstance(m, list):
        return np.mean([block(x) for x in m], 0)
    s = F.fam_sim(m)
    assert s is not None, m
    return s


def main() -> None:
    from tv2 import evallists as EL

    ev = F.X._memo("ev", lambda: EL.pairs("eval"))
    ng = (ev.track == "no_gender").to_numpy()
    rows = []
    for name, (mn, mg) in COMPS.items():
        s = np.where(ng, np.mean([block(m) for m in mn], 0), np.mean([block(m) for m in mg], 0))
        tag = "comp__" + "".join(c if c.isalnum() else "_" for c in name)
        r = {"comp": name, **F.eval_est(s, tag)}
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "compose.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
