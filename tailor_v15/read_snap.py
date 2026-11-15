"""Early-stopping study reader (16:55, 11-14). For a family with snapshots (train.snap_every; patches.py), per step:
eval estimator of the k1-k4 mean and of the full run (insight), and the held-out-identity CV of the fold runs
(training data only: the number a shipped stopping rule may be fitted on). Each snapshot step becomes a pseudo run
(symlinks) so the normal eval scorer reads it. usage: read_snap.py FAMILY_RUN_PREFIX [--ref FULL_RUN]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import read as R

SNAP = R.REPO / "tailor_data" / "work" / "v15" / "snaps"
PSEUDO = R.REPO / "tailor_v7" / "x8" / "v15" / "snapruns"
R.F.ROOTS.insert(0, PSEUDO)


def pseudo(name: str) -> dict[int, str]:
    """name = a trained run (e.g. ..._k1 or ..._full) -> {step: pseudo run name}; the final weights keep `name`."""
    real = R.F.run_dir(name)
    out = {}
    for f in sorted((SNAP / name).glob("seed*_step*.pt")):
        s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
        pn = f"{name}_s{t}"
        d = PSEUDO / f"{real.name.split('_')[0]}_{pn}"
        (d / "models").mkdir(parents=True, exist_ok=True)
        if not (d / "config.yaml").exists():
            (d / "config.yaml").symlink_to(real / "config.yaml")
        link = d / "models" / f"seed{s}.pt"
        if not link.exists():
            link.symlink_to(f)
        out[t] = pn
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fam")
    ap.add_argument("--ref", default="p2r1_sg_al618_mavv2_15_full")
    a = ap.parse_args()
    ref = R.run_sim(a.ref)
    rows = []
    folds = [f"{a.fam}_k{k}" for k in (1, 2, 3, 4)]
    steps_f = [pseudo(n) for n in folds]
    steps = sorted(set.intersection(*[set(s) for s in steps_f]))
    last = max(int(k) for k in json.loads((SNAP / folds[0] / "cv_seed0.json").read_text()))
    for t in steps + [last]:
        sim = np.mean([R.run_sim(sf[t] if t in sf else n) for sf, n in zip(steps_f, folds)], 0)
        cvs = []
        for n in folds:
            for j in sorted((SNAP / n).glob("cv_seed*.json")):
                cvs.append(json.loads(j.read_text())[str(t)]["cv_overall"])
        rows.append({"step": t, "src": "k1-k4", "cv": round(float(np.mean(cvs)), 3), **R.reading(sim, ref)})
    fn = f"{a.fam}_full"
    if (SNAP / fn).exists():
        sf = pseudo(fn)
        for t in sorted(sf) + [last]:
            rows.append({"step": t, "src": "full", "cv": np.nan, **R.reading(R.run_sim(sf.get(t, fn)), ref)})
    df = pd.DataFrame(rows)
    df.to_csv(R.HERE / f"snap_{a.fam.replace('p2r1_sg_al618_', '')}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["jk_lo", "jk_hi"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
