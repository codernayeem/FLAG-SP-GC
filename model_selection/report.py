"""Summary of the study (reads results/*.csv; writes results/summary_*.csv and prints the tables).

    python model_selection/report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
SEEDS = {0, 1, 2}
TOL = 0.10


def read(name: str) -> pd.DataFrame:
    p = R / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def agg(r: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return (r.groupby(by).agg(mean=("mean", "mean"), sd=("mean", "std"), ng=("no_gender", "mean"),
                              g=("gender", "mean"), seeds=("seed", "nunique")).reset_index().sort_values("mean"))


def forward(mod: str, sysref: float | None) -> None:
    r = read(f"forward_{mod}.csv")
    if r.empty:
        return
    col = mod
    a = agg(r, [col, f"n_{mod}"])
    path = []
    for n in sorted(a[f"n_{mod}"].unique()):
        x = a[(a[f"n_{mod}"] == n) & (a.seeds == 3)]
        if x.empty:
            continue
        path.append(x.iloc[0])
    p = pd.DataFrame(path)
    print(f"\n=== {mod}: greedy forward path (3-seed mean; system {mod} set = {sysref})")
    if p.empty:
        return
    p["added"] = [s.split("+")[-1] for s in p[col]]
    best = p["mean"].min()
    pick = p[p["mean"] <= best + TOL].iloc[0] if len(p) else None
    print(p[[f"n_{mod}", "added", "mean", "sd", "ng", "g"]].round(3).to_string(index=False))
    if pick is not None:
        print(f"size rule pick (smallest within {TOL} of best {best:.3f}): {pick[col]} = {pick['mean']:.3f}")
    p.to_csv(R / f"summary_forward_{mod}.csv", index=False)
    s1 = r[r[f"n_{mod}"] == 1].groupby(col).agg(seed0=("mean", "first")).sort_values("seed0")
    print(f"single-encoder screen ({mod}, seed 0):")
    print(s1.round(3).to_string())


def main() -> None:
    s = read("system_ref.csv")
    sysm = None
    if not s.empty:
        sysm = s["mean"].mean()
        print(f"system configuration: {len(s)} seeds, mean {sysm:.3f} (sd {s['mean'].std():.3f}), "
              f"ng {s.no_gender.mean():.3f}, g {s.gender.mean():.3f}")
    forward("face", sysm)
    forward("voice", sysm)
    h = read("hp.csv")
    if not h.empty:
        a = agg(h, ["over"])
        a = a[a.seeds == 3]
        print("\n=== hyperparameters (system encoders, 3 seeds)")
        print(a.round(3).to_string(index=False))
        a.to_csv(R / "summary_hp.csv", index=False)
    j = read("joint.csv")
    if not j.empty:
        print("\n=== joint check")
        print(agg(j, ["stage"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
