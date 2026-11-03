"""tailor_v10 final group prune (2026-11-03, USER: "final system with minimum total heads without result loss").

CPU only, no training. Protocol fixed before running (tailor_v10/NOTES.md "Final group prune"): drop whole head kinds
or face variants from p029 while, versus p029 itself, the new dev estimator (not CodaBench) on the holdout-run zip and
on the full-run zip both stay within +0.05 and holdout CV within +0.10; then the smallest seed count with the same test.
Usage: TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src python tailor_v10/prune2.py
Writes tailor_v10/runs/prune2.csv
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

TOL_EST, TOL_CV = 0.05, 0.10
OUT = D.REPO / "tailor_v10" / "runs" / "prune2.csv"


def kshort(k: str) -> str:
    return k.removeprefix("p2r1_").removesuffix("_l12")


def main() -> None:
    hold = {(k, v): S.seeds(k, v, False) for k in S.KINDS for v in S.VARIANTS}
    full = {(k, v): S.seeds(k, v, True) for k in S.KINDS for v in S.VARIANTS}
    with snapshot(member_snapshot([f"{k}_{S.VARIANTS[v][0]}" for k in S.KINDS for v in S.VARIANTS])):
        trials = SP.build_trials(SP.holdout_ids(0), 0)
    pairs = D.dev_pairs()
    tmp = Path(tempfile.mkdtemp(dir=D.REPO / "tailor_v10" / "runs"))
    rows = []

    def ev(kinds: list, vars_: list, k: int) -> dict:
        ms = [(a, b) for a in kinds for b in vars_]
        sub = list(range(k))
        cv = np.mean([hold[m]["cv"][sub].mean(0) for m in ms], 0)
        dh = np.mean([hold[m]["dev"][sub].mean(0) for m in ms], 0)
        df = np.mean([full[m]["dev"][sub].mean(0) for m in ms], 0)
        return {"kinds": "+".join(map(kshort, kinds)), "variants": "+".join(vars_), "seeds": k,
                "heads": len(ms) * k, "cv": cv_from_scores(cv, trials)["cv_overall"],
                "new_hold": S.new_est(dh, pairs, tmp), "new_full": S.new_est(df, pairs, tmp)}

    def ok(r: dict, ref: dict) -> bool:
        return (r["new_hold"] <= ref["new_hold"] + TOL_EST and r["new_full"] <= ref["new_full"] + TOL_EST
                and r["cv"] <= ref["cv"] + TOL_CV)

    def log(tag: str, r: dict, allowed=None) -> None:
        rows.append({"study": tag, **r, "allowed": allowed})
        print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, allowed, flush=True)

    kinds, vars_ = list(S.KINDS), list(S.VARIANTS)
    ref = ev(kinds, vars_, 6)
    log("ref", ref)
    step = 0
    while True:
        step += 1
        cands = [([x for x in kinds if x != g], vars_) for g in kinds if len(kinds) > 1]
        cands += [(kinds, [x for x in vars_ if x != g]) for g in vars_ if len(vars_) > 1]
        res = [(c, ev(*c, 6)) for c in cands]
        for _, r in res:
            log(f"step{step}", r, ok(r, ref))
        good = [(c, r) for c, r in res if ok(r, ref)]
        if not good:
            break
        (kinds, vars_), cur = min(good, key=lambda cr: cr[1]["new_hold"] + cr[1]["new_full"])
        log(f"chosen{step}", cur, True)
    for k in range(1, 7):
        log("seeds", ev(kinds, vars_, k), None)
    seedrows = [r for r in rows if r["study"] == "seeds"]
    kmin = next(r["seeds"] for r in seedrows if ok(r, ref))
    final = ev(kinds, vars_, kmin)
    log("final", final, True)
    (tmp / "s.zip").unlink(missing_ok=True)
    tmp.rmdir()
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("\nREF  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ref.items()})
    print("FINAL", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in final.items()})


if __name__ == "__main__":
    main()
