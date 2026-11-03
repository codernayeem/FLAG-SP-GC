"""tailor_v10 pruning study (2026-11-03, USER: "in the final system, show minimum total heads without result loss").

CPU only, no training. Procedure fixed before any result (tailor_v10/NOTES.md "Pruning study"):
  pool = 4 kinds x {e_s2, g_peg, g_pemg} configs, 6 seeds each (per-seed sims from tailor_v10/seeds.py).
  J = (new dev estimator on the HOLDOUT-run zip + holdout CV) / 2. The full-run zip (what would be submitted) is only
  reported, never used to choose.
  1. backward elimination: drop the config whose removal gives the lowest J; accept while J rises by <= 0.05.
  2. seeds: for the chosen configs, the smallest k (seeds 0..k-1) with J within 0.05 of k = 6.
  3. stability: rerun 1 on seeds 0-2 only and on seeds 3-5 only; report which configs survive.
Usage: TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src python tailor_v10/prune.py
Writes tailor_v10/runs/prune.csv
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import seeds as S  # noqa: E402

from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

TOL = 0.05
OUT = D.REPO / "tailor_v10" / "runs" / "prune.csv"


def short(m) -> str:
    return f"{m[0].removeprefix('p2r1_').removesuffix('_l12')}/{m[1]}"


def main() -> None:
    hold = {(k, v): S.seeds(k, v, False) for k in S.KINDS for v in S.VARIANTS}
    full = {(k, v): S.seeds(k, v, True) for k in S.KINDS for v in S.VARIANTS}
    with snapshot(member_snapshot([f"{k}_{S.VARIANTS[v][0]}" for k in S.KINDS for v in S.VARIANTS])):
        trials = SP.build_trials(SP.holdout_ids(0), 0)
    pairs = D.dev_pairs()
    tmp = Path(tempfile.mkdtemp(dir=D.REPO / "tailor_v10" / "runs"))
    rows = []

    def ev(ms: list, sub: tuple[int, ...]) -> dict:
        cv = np.mean([hold[m]["cv"][list(sub)].mean(0) for m in ms], 0)
        dh = np.mean([hold[m]["dev"][list(sub)].mean(0) for m in ms], 0)
        df = np.mean([full[m]["dev"][list(sub)].mean(0) for m in ms], 0)
        r = {"cv": cv_from_scores(cv, trials)["cv_overall"], "new_hold": S.new_est(dh, pairs, tmp),
             "new_full": S.new_est(df, pairs, tmp)}
        r["J"] = (r["cv"] + r["new_hold"]) / 2
        return r

    def eliminate(tag: str, sub: tuple[int, ...]) -> list:
        ms = list(hold)
        cur = ev(ms, sub)
        rows.append({"study": tag, "step": 0, "dropped": "", "configs": len(ms), "seeds": len(sub), **cur})
        print(tag, 0, {k: round(v, 3) for k, v in cur.items()}, flush=True)
        step = 0
        while len(ms) > 1:
            trial = {m: ev([x for x in ms if x != m], sub) for m in ms}
            best = min(trial, key=lambda m: trial[m]["J"])
            if trial[best]["J"] > cur["J"] + TOL:
                break
            step += 1
            ms.remove(best)
            cur = trial[best]
            rows.append({"study": tag, "step": step, "dropped": short(best), "configs": len(ms), "seeds": len(sub), **cur})
            print(tag, step, "drop", short(best), {k: round(v, 3) for k, v in cur.items()}, flush=True)
        return ms

    chosen = eliminate("all6", tuple(range(6)))
    ref = [r for r in rows if r["study"] == "all6"][-1]["J"]
    for k in range(1, 7):
        r = ev(chosen, tuple(range(k)))
        rows.append({"study": "seeds", "step": k, "dropped": "", "configs": len(chosen), "seeds": k, **r,
                     "within_tol": r["J"] <= ref + TOL})
        print("seeds", k, {kk: round(v, 3) for kk, v in r.items()}, flush=True)
    halves = {tag: eliminate(tag, sub) for tag, sub in (("half012", (0, 1, 2)), ("half345", (3, 4, 5)))}
    (tmp / "s.zip").unlink(missing_ok=True)
    tmp.rmdir()
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print("\nchosen (6 seeds):", [short(m) for m in chosen])
    for tag, ms in halves.items():
        print(f"{tag}:", [short(m) for m in ms])
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
