"""Look-back on family composition (numbers only, nothing frozen or written to the main run dirs): equal-mean families of
member subsets from stored member predictions, with holdout CV (tv1 trials), the old estimator and the new one.

TV_ROOT=tailor_v7/x8 python -m ground_v0.lookback_fam
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from flag.metrics import eer
from ground_v0 import common as C
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.run import cv_from_scores
from tv2.family import mean_of, member_snapshot
from tv2.system import snapshot

KIND = {"fn_r100_clip": "p2r1_fn_r100_clip_l12", "fc7": "p2r1_fn_r100_fc7_clip_l12", "mlp": "p2r1_mlp_l12",
        "farl": "p2r1_fn_farl_cliph_l12"}
SUBSETS = {"all 4 kinds": ["fn_r100_clip", "fc7", "mlp", "farl"], "no mlp": ["fn_r100_clip", "fc7", "farl"],
           "no mlp, no farl": ["fn_r100_clip", "fc7"], "no farl": ["fn_r100_clip", "fc7", "mlp"],
           "fc7 only": ["fc7"], "fn_r100_clip only": ["fn_r100_clip"]}
FAMILIES = {"p024 (e_s2)": ["e_s2"], "p026 (e_s2 + g_peg)": ["e_s2", "g_peg"], "g_peg only": ["g_peg"],
            "p025 (e_s2 + g_pe)": ["e_s2", "g_pe"]}


def new_eer(dev: np.ndarray, pairs: pd.DataFrame, lab: pd.DataFrame) -> dict:
    j = pairs.assign(sim=dev).merge(lab, on=["pair_id", "track"])
    out = {f"{t}/{lang}": 100 * eer(g.label, g.sim) for (t, lang), g in j.groupby(["track", "lang"])}
    out["overall"] = float(np.mean(list(out.values())))
    return out


def main() -> None:
    lab = pd.read_csv(C.REPO / "ground_truth_v0/new/labels.csv", dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    rows = []
    for fam, suffixes in FAMILIES.items():
        for sub, kinds in SUBSETS.items():
            hold = [f"{KIND[k]}_{s}" for s in suffixes for k in kinds]
            full = [f"{n}_full" for n in hold]
            with snapshot(member_snapshot(hold)):
                held = SP.holdout_ids(0)
                trials = SP.build_trials(held, 0)
            cv, dev_h = mean_of(hold, None)
            _, dev_f = mean_of(full, None)
            r = {"family": fam, "members": sub, "n": len(hold), "cv": cv_from_scores(cv, trials)["cv_overall"]}
            for tag, dev in (("hold", dev_h), ("full", dev_f)):
                with tempfile.TemporaryDirectory() as td:
                    z = E.write_dev_zip(pd.Series(dev, index=pairs.index), pairs, Path(td) / "f.zip")
                    r[f"old_{tag}"] = E.estimate(z)["overall"]
                n = new_eer(dev, pairs, lab)
                r[f"new_{tag}"] = n["overall"]
                if tag == "full":
                    r.update({f"full:{k}": v for k, v in n.items() if k != "overall"})
            rows.append(r)
            print(" | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
    pd.DataFrame(rows).to_csv(C.OUT / "lookback_fam.csv", index=False)


if __name__ == "__main__":
    main()
