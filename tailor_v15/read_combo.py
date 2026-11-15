"""Combination reader (03:10, 11-15; USER: "make sure u do proper combo of these ideas & leads"). Insight only, eval
estimator (not CodaBench), every number vs the S:mavv2_15 full run (17.23, final weights).

Part 1: every 6-seed full run with snapshots (chain_snap2 / chain_combo), eval estimator at every saved step.
Part 2: plain-mean compositions of (run, step) members. Pre-registered (03:10, before any combo run finished):
  - primary step = 2500 for every run (fixed by the first study, not re-picked per run);
  - secondary = the one step that minimises the MEAN estimator over all runs (pooled, one step for all);
  - per-run best steps are shown in part 1 but never used to build a composition (that would pick noise).
Compositions: base (s0+s6 seeds), each lead with base, the best stack, all-runs bag.
usage: read_combo.py [--step N]"""
import argparse

import numpy as np
import pandas as pd

import read as R
import read_snap as RS

def _run_dir(name: str):
    """eval_fam.run_dir needs models/seed2.pt; the seed-6 confirmation run has seeds 6-11. Same lookup, any seed
    (eval_fam is committed, so it is patched here, not edited)."""
    c = [d for r in R.F.ROOTS for d in sorted(r.glob(f"*_{name}")) if list((d / "models").glob("seed*.pt"))]
    return sorted(c, key=lambda d: d.name)[-1] if c else None


R.F.run_dir = _run_dir

REF = "p2r1_sg_al618_mavv2_15_full"
B = "p2r1_sg_al618_mav2_snap"
RUNS = ["", "_s6", "_d128lr05", "_sh35", "_lr03", "_d128", "_sh35d128lr05", "_sh35lr03", "_d128lr03",
        "_sh35d128lr03", "_late55", "_late55sh35d128lr05"]


def sims(suf: str) -> dict[int, np.ndarray]:
    n = f"{B}{suf}_full"
    sf = RS.pseudo(n)
    out = {t: R.run_sim(p) for t, p in sf.items()}
    out[4000] = R.run_sim(n)  # final weights (the 8k family is not in this list)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=2500)
    a = ap.parse_args()
    ref = R.run_sim(REF)
    have = {}
    for s in RUNS:
        try:
            have[s or "_base"] = sims(s)
        except Exception:
            print(f"missing {B}{s}_full")
    pd.set_option("display.width", 250)
    # part 1
    rows = []
    for k, d in have.items():
        for t in sorted(d):
            rows.append({"run": k[1:], "step": t, **R.reading(d[t], ref)})
    p1 = pd.DataFrame(rows)
    p1.to_csv(R.HERE / "combo_part1.csv", index=False)
    wide = p1.pivot(index="run", columns="step", values="est").reindex([k[1:] for k in have])
    print("est by run x step (eval estimator)\n", wide.round(2).to_string())
    pooled = wide.mean(0)
    s2 = int(pooled.idxmin())
    print(f"\npooled mean est per step: {pooled.round(2).to_dict()}  -> secondary step {s2}")
    # part 2
    def comp(members: list[str], t: int) -> np.ndarray:
        return np.mean([have[m][t] for m in members if m in have and t in have[m]], 0)
    base = [m for m in ("_base", "_s6") if m in have]
    leads = [m for m in have if m not in ("_base", "_s6")]
    cands = {"base(s0+s6)": base, **{f"base+{m[1:]}": base + [m] for m in leads}, "all": list(have)}
    rows = []
    for t in sorted({a.step, s2, 4000}):
        for c, mem in cands.items():
            rows.append({"comp": c, "step": t, "n": len(mem), **R.reading(comp(mem, t), ref)})
    p2 = pd.DataFrame(rows)
    p2.to_csv(R.HERE / "combo_part2.csv", index=False)
    print("\ncompositions (plain mean of 6-seed full runs)\n", p2.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
