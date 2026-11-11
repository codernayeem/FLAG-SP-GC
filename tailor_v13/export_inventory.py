"""tailor_v13 export step A (USER 2026-11-12): inventory of every run with checkpoints + every frozen system, with dev
estimator (from stored dev predictions) and CV. -> tailor_v13/runs/export_inventory.csv

PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python tailor_v13/export_inventory.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
ROOTS = ["tailor_v7/x8/runs", "tailor_v7/runs", "tailor_v6/runs", "tailor_v2/runs", "tailor_v1/runs"]
TMP = REPO / "tailor_data" / "work" / "export" / "devzips"
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)
SHORT = {("no_gender", "English"): "ng_en", ("no_gender", "Bangla"): "ng_bn", ("gender", "English"): "g_en",
         ("gender", "Bangla"): "g_bn"}


def est(z: Path) -> dict:
    out = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "ground_truth_v0/new/evaluate_submission.py"), str(z)],
                         capture_output=True, text=True, check=True).stdout
    d = {SHORT[(m.group(1), m.group(2))]: float(m.group(3)) for m in ROW.finditer(out)}
    d["overall"] = float(np.mean(list(d.values())))
    return d


def one(d: str) -> dict | None:
    from tv1 import data as D
    from tv1 import estimate as E

    cfg = yaml.safe_load(open(f"{d}/config.yaml"))
    name = cfg.get("name", os.path.basename(d).split("_", 1)[1])
    r = {"kind": "run", "name": name, "run_dir": os.path.relpath(d, REPO), "seeds": len(glob.glob(f"{d}/models/seed*.pt")),
         "holdout": cfg.get("holdout", True) is not False, "split_fold": cfg.get("split_fold"),
         "face": "+".join(cfg["face"]), "voice": "+".join(cfg["voice"]), "score": json.dumps(cfg.get("score", {}))}
    sc = cfg.get("score", {}) or {}
    r["compliant"] = not ("asnorm" in sc or (sc.get("age_agree") or {}).get("langs"))
    try:
        res = json.load(open(f"{d}/result.json"))
        r["cv"] = res.get("cv", {}).get("cv_overall")
        r["cv_valid"] = bool(res.get("cv_valid", r["holdout"]))
    except Exception:
        r["cv"], r["cv_valid"] = None, False
    p = Path(d) / "dev_sim.parquet"
    if not p.exists():
        return {**r, "dev_est": None}
    sim = pd.read_parquet(p)
    pairs = D.dev_pairs()
    if len(sim) != len(pairs):
        return {**r, "dev_est": None}
    z = E.write_dev_zip(pd.Series(sim.sim.to_numpy(), index=pairs.index), pairs, TMP / f"{name}__{abs(hash(d)) % 10**8}.zip")
    e = est(z)
    return {**r, "dev_est": e["overall"], **{f"dev_{k}": v for k, v in e.items() if k != "overall"}}


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    dirs = {}
    for root in ROOTS:
        for d in glob.glob(str(REPO / root / "*")):
            if glob.glob(f"{d}/models/seed*.pt") and os.path.exists(f"{d}/config.yaml"):
                dirs.setdefault(os.path.realpath(d), d)
    print(len(dirs), "run dirs with checkpoints", flush=True)
    with ProcessPoolExecutor(6) as ex:
        rows = [r for r in ex.map(one, sorted(dirs), chunksize=4) if r]
    df = pd.DataFrame(rows)
    # full runs: CV is contaminated; take the CV of the holdout twin (same name without _full), if any
    cvmap = df[df.cv_valid & df.split_fold.isna()].drop_duplicates("name", keep="last").set_index("name").cv
    full = ~df.holdout
    df.loc[full, "cv_twin"] = df.loc[full, "name"].str.replace(r"_full$", "", regex=True).map(cvmap)
    df.to_csv(REPO / "tailor_v13/runs/export_inventory.csv", index=False)
    print(df.groupby(["holdout"]).dev_est.describe().round(2))
    print("dev_est < 18:", int((df.dev_est < 18).sum()), "of", len(df), "| compliant:", int((df.dev_est < 18)[df.compliant].sum()))


if __name__ == "__main__":
    main()
