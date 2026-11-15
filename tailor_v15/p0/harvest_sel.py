"""PLAN_B P4 head selection on the harvest (2026-11-15 21:55, written before any harvest head was read).
Eval estimator, not CodaBench. Seed luck allowed (USER 11-15); selection is per track (gender / no_gender switch only).
Pools (one entry per head = run, seed, step):
  G (gender lists): the 4 Hindi-0.35 recipes (sh35, sh35lr03, sh35d128lr05, sh35d128lr03), seeds 0-5 (old runs) +
    6-17 (harvest h*), steps 500-2000.
  N (no_gender lists): batch 256 + dim 96 nolate, seeds 0-5 (p4b256d96) + 6-41 (hb256d96), steps 3000-4000.
Rule (primary, pre-registered): score each head by its track's mean cell EER (2 cells, mean of both label sets);
keep the best step per (run, seed); top k = 12 per track. Also reported: k = 8, 16, 24 and the plain bags
(G all heads @1000, N all heads @4000).
Guards (PLAN_B): pair-split out-of-sample (20 random halves per cell: select on A, read on B; gain vs the plain bag),
both label sets, jackknife vs cand_c15a_pt (R.reading), >= 8 heads per track.
Writes harvest_sel.csv (readings), harvest_split.csv (out-of-sample), harvest_pick.csv (selected heads, full data)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R  # noqa: E402
import read_heads as RH  # noqa: E402
import selsplit as SL  # noqa: E402

HEADS = R.REPO / "tailor_data" / "work" / "v15" / "heads"
B = "p2r1_sg_al618_mav2_snap"
G_RUNS = [f"{B}_{p}{r}_full" for r in ("sh35", "sh35lr03", "sh35d128lr05", "sh35d128lr03") for p in ("", "h")]
N_RUNS = [f"{B}_p4b256d96_full", f"{B}_hb256d96_full"]
KS = (8, 12, 16, 24)
K0 = 12


def pool(runs, lo, hi):
    meta, X = [], []
    for r in runs:
        for f in sorted((HEADS / r).glob("*.npy")):
            s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
            if lo <= t <= hi:
                rec = r[len(B) + 1:].removesuffix("_full")
                meta.append({"run": r, "recipe": rec.removeprefix("h") if rec.startswith("hsh") else rec,
                             "seed": s, "step": t})
                X.append(np.load(f).astype(np.float64))
    return pd.DataFrame(meta), np.stack(X)


def pick(ev, meta, X, ci, k):
    sc = np.array([ev.cells(x)[ci].mean() for x in X])
    m = meta.assign(sc=sc)
    best = m.loc[m.groupby(["run", "seed"]).sc.idxmin()].sort_values("sc")
    return best.index.to_numpy()[:k], best.head(k)


def main():
    e = R.ev()
    masks = [((e.track == t) & (e.lang == l)).to_numpy() for t, l in R.CELLS]
    y, y2 = e.y.to_numpy().astype(int), e.y2.to_numpy().astype(int)
    ng = (e.track == "no_gender").to_numpy()
    gm, GX = pool(G_RUNS, 500, 2000)
    nm, NX = pool(N_RUNS, 3000, 4000)
    print(f"G pool {len(gm)} heads, {gm.groupby(['run', 'seed']).ngroups} seeds; "
          f"N pool {len(nm)} heads, {nm.groupby(['run', 'seed']).ngroups} seeds")
    g_plain = GX[(gm.step == 1000).to_numpy()].mean(0)
    n_plain = NX[(nm.step == 4000).to_numpy()].mean(0)
    # reference: cand_c15a_pt composition
    meta, X = RH.load()
    not55 = ~meta.rec.str.startswith("late55")
    sh = meta.rec.isin(["sh35", "sh35lr03", "sh35d128lr05", "sh35d128lr03"])
    ref = np.where(ng, X[(not55 & (meta.step == 2500)).to_numpy()].mean(0), X[(sh & (meta.step == 1000)).to_numpy()].mean(0))
    plain = np.where(ng, n_plain, g_plain)
    # out-of-sample pair split
    rng = np.random.default_rng(1115)
    rows = []
    for rep in range(20):
        A = np.zeros(len(e), bool)
        for m in masks:
            idx = np.flatnonzero(m)
            A[rng.choice(idx, len(idx) // 2, replace=False)] = True
        evA, evB = SL.Ev([m & A for m in masks], y, y2), SL.Ev([m & ~A for m in masks], y, y2)
        cP = evB.cells(plain)
        for k in KS:
            gi, _ = pick(evA, gm, GX, [2, 3], k)
            ni, _ = pick(evA, nm, NX, [0, 1], k)
            cB = evB.cells(np.where(ng, NX[ni].mean(0), GX[gi].mean(0)))
            rows.append({"rep": rep, "k": k, "gain_B": cB.mean() - cP.mean(), "gain_B_ng": cB[:2].mean() - cP[:2].mean(),
                         "gain_B_g": cB[2:].mean() - cP[2:].mean()})
    sp = pd.DataFrame(rows)
    sp.to_csv(HERE / "harvest_split.csv", index=False)
    s = sp.groupby("k")[["gain_B", "gain_B_ng", "gain_B_g"]].mean().round(2)
    s["sd_B"] = sp.groupby("k").gain_B.std().round(2)
    print("\nout-of-sample gain vs plain bag (select on half A of each cell, read on B; 20 splits):\n" + s.to_string())
    # full-data selection
    ev = SL.Ev(masks, y, y2)
    out = [{"cand": "cand_c15a_pt composition", **R.reading(ref, ref)},
           {"cand": "plain (N @4000, G @1000)", **R.reading(plain, ref)}]
    picks = []
    for k in KS:
        gi, gt = pick(ev, gm, GX, [2, 3], k)
        ni, nt = pick(ev, nm, NX, [0, 1], k)
        out.append({"cand": f"top{k} per track", **R.reading(np.where(ng, NX[ni].mean(0), GX[gi].mean(0)), ref)})
        for t, tr in ((gt, "gender"), (nt, "no_gender")):
            picks.append(t.assign(k=k, track=tr))
    for k in KS:  # selected on one track, plain on the other (which track carries the gain)
        gi, _ = pick(ev, gm, GX, [2, 3], k)
        out.append({"cand": f"N plain + G top{k}", **R.reading(np.where(ng, n_plain, GX[gi].mean(0)), ref)})
    df = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print("\n" + df.round(2).to_string(index=False))
    df.to_csv(HERE / "harvest_sel.csv", index=False)
    pk = pd.concat(picks)
    pk.to_csv(HERE / "harvest_pick.csv", index=False)
    print(f"\nprimary k={K0} picks:\n" + pk[pk.k == K0][["track", "run", "seed", "step", "sc"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
