"""Look-back (USER 2026-10-31: numbers and insight only, no submission is picked): every logged run of tailor_v1-v9
rescored on the ground-v0 dev labels (ground_truth_v0/new/labels.csv), next to its logged CV and old estimator.

Reads tailor_v*/results.csv rows and the run's dev_sim.parquet (similarity, higher = same). CPU, minutes.
Writes tailor_data/work/ground_v0/lookback.csv.

python -m ground_v0.lookback
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from flag.metrics import eer
from ground_v0 import common as C

CELL = {"ng_en": ("no_gender", "English"), "ng_bn": ("no_gender", "Bangla"),
        "g_en": ("gender", "English"), "g_bn": ("gender", "Bangla")}


def run_dirs() -> dict[str, str]:
    out = {}
    for p in glob.glob(str(C.REPO / "tailor_v*/runs/*")) + glob.glob(str(C.REPO / "tailor_v7/x8/runs/*")):
        out.setdefault(p.rsplit("/", 1)[1], p)
    return out


def main() -> None:
    lab = pd.read_csv(C.REPO / "ground_truth_v0/new/labels.csv", dtype={"pair_id": str}).set_index(["pair_id", "track"])
    dirs = run_dirs()
    rows, miss = [], 0
    for f in sorted(glob.glob(str(C.REPO / "tailor_v*/results.csv")) + glob.glob(str(C.REPO / "tailor_v7/x8/results.csv"))):
        ver = "tailor_v7x8" if "/x8/" in f else f.split("/")[-2]
        res = pd.read_csv(f)
        for rr in res.to_dict("records"):
            d = dirs.get(f"{rr['stamp']}_{rr['name']}")
            if d is None or not (p := (C.REPO / d / "dev_sim.parquet")).exists():
                miss += 1
                continue
            ds = pd.read_parquet(p).set_index(["pair_id", "track"])
            j = ds.join(lab[["label"]], how="inner")
            if len(j) != 4864:
                miss += 1
                continue
            new = {k: 100 * eer(j.label[(j.index.get_level_values(1) == t) & (j.lang == lang)],
                                j.sim[(j.index.get_level_values(1) == t) & (j.lang == lang)]) for k, (t, lang) in CELL.items()}
            row = {"version": ver, "stamp": rr["stamp"], "name": rr["name"], "dir": str(d).replace(str(C.REPO) + "/", ""),
                   "cv": rr.get("cv:cv_overall"), **{f"old_{k}": rr.get(f"est:{k}") for k in CELL},
                   "old": rr.get("est:overall"), **{f"new_{k}": v for k, v in new.items()},
                   "new": float(np.mean(list(new.values()))), "full": str(rr["name"]).endswith("_full")}
            rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates(["stamp", "name"])
    df.to_csv(C.OUT / "lookback.csv", index=False)
    print(f"{len(df)} runs rescored, {miss} rows without a run dir or dev predictions")


if __name__ == "__main__":
    main()
