"""tailor_v15 reader (PLAN §3). Family / composition readings on the eval estimator (both label sets), with a paired
jackknife over eval identities and the dev estimator for information. Insight tool: it reads eval pseudo-labels; it
never fits anything that enters a system.

Library: fam(member) -> eval sim (mean of k1-k4 runs, 3 seeds each); fam_dev(member) -> dev sim; table(cands, ref).
CLI:  TV_ROOT=tailor_v7 PYTHONPATH=tailor_v15:tailor_v13:tailor_v13/compliant:tailor_v1:tailor_v2:tailor_v0:src \
      CUDA_VISIBLE_DEVICES= nice .venv/bin/python tailor_v15/read.py FAM [FAM...] [--ref FAM] [--comp]
FAM = full family name (e.g. p2r1_mlp_sg_al618_late_mav) or M:x / S:x shorthand.
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "tailor_v13"), str(REPO / "tailor_v13" / "compliant")]
import eval_fam as F  # noqa: E402
import patches  # noqa: E402,F401  (tailor_v15 model options, for loading v15 checkpoints)

V15 = REPO / "tailor_v7" / "x8" / "v15" / "runs"
F.ROOTS.insert(0, V15)
CACHE_OLD = F.RUNS
CACHE = REPO / "tailor_data" / "work" / "v15" / "runs"
CELLS = [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]
CN = ["ng_en", "ng_bn", "g_en", "g_bn"]
BASES = {"M": "p2r1_mlp_sg_al618", "S": "p2r1_sg_al618"}


def full_name(s: str) -> str:
    if ":" in s:
        b, f = s.split(":", 1)
        return f"{BASES[b]}_{f}" if f else BASES[b]
    return s


def eer(y: np.ndarray, sim: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, sim)
    return 100 * float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


@lru_cache(None)
def ev() -> pd.DataFrame:
    from tv2 import evallists as EL

    e = EL.pairs("eval").reset_index(drop=True)
    key = ["pair_id", "track", "lang"]
    for nm, f in (("y", "labels.csv"), ("y2", "labels_t65_70.csv")):
        lab = pd.read_csv(REPO / "ground_truth_v0/eval" / f, dtype={"pair_id": str})[key + ["label"]]
        e = e.merge(lab.rename(columns={"label": nm}), on=key, how="left", validate="1:1")
    ids = pd.read_parquet(REPO / "tailor_data/work/v15/eval_ids.parquet")[key + ["fc", "vf", "vc", "fpm", "vpm"]]
    e = e.merge(ids, on=key, how="left", validate="1:1")
    assert e.y.notna().all() and e.fc.notna().all()
    return e


@lru_cache(None)
def dv() -> pd.DataFrame:
    from tv1 import data as D

    p = D.dev_pairs().reset_index(drop=True)
    lab = pd.read_csv(REPO / "ground_truth_v0/new/labels.csv", dtype={"pair_id": str})
    p = p.merge(lab[["pair_id", "track", "lang", "label"]], on=["pair_id", "track", "lang"], how="left", validate="1:1")
    return p


def cells(sim: np.ndarray, y: np.ndarray, df: pd.DataFrame, mask: np.ndarray | None = None) -> np.ndarray:
    out = []
    for t, lang in CELLS:
        m = ((df.track == t) & (df.lang == lang)).to_numpy().copy()
        if mask is not None:
            m &= mask
        out.append(eer(y[m].astype(int), sim[m]))
    return np.array(out)


def run_sim(name: str) -> np.ndarray:
    if (CACHE_OLD / f"{name}.npy").exists():
        return np.load(CACHE_OLD / f"{name}.npy")
    F.RUNS = CACHE
    try:
        return F.eval_sim(name)
    finally:
        F.RUNS = CACHE_OLD


def fam(member: str) -> np.ndarray:
    member = full_name(member)
    names = [f"{member}_k{k}" for k in (1, 2, 3, 4)]
    miss = [n for n in names if F.run_dir(n) is None]
    if miss:
        raise FileNotFoundError(f"not trained: {miss}")
    return np.mean([run_sim(n) for n in names], 0)


def fam_dev(member: str) -> np.ndarray:
    member = full_name(member)
    out = []
    for k in (1, 2, 3, 4):
        d = F.run_dir(f"{member}_k{k}")
        s = pd.read_parquet(d / "dev_sim.parquet")
        out.append(s.sim.to_numpy())
    return np.mean(out, 0)


def jack(sim: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Delta (overall, primary labels) of sim vs ref with one eval identity removed at a time (fc or vf)."""
    e = ev()
    y = e.y.to_numpy()
    out = []
    for i in sorted(e.fc.unique()):
        if (e.fc == i).sum() < 50:
            continue
        m = ((e.fc != i) & (e.vf != i)).to_numpy()
        out.append(cells(sim, y, e, m).mean() - cells(ref, y, e, m).mean())
    return np.array(out)


def reading(sim: np.ndarray, ref: np.ndarray | None = None, dev: np.ndarray | None = None) -> dict:
    e = ev()
    c = cells(sim, e.y.to_numpy(), e)
    r = {**dict(zip(CN, c.round(2))), "est": round(c.mean(), 3),
         "est_t65": round(cells(sim, e.y2.to_numpy(), e).mean(), 3)}
    if ref is not None:
        cr = cells(ref, e.y.to_numpy(), e)
        r["d"] = round(c.mean() - cr.mean(), 3)
        r["d_t65"] = round(r["est_t65"] - cells(ref, e.y2.to_numpy(), e).mean(), 3)
        j = jack(sim, ref)
        r["jk_lo"], r["jk_hi"] = round(j.min(), 2), round(j.max(), 2)
        r["d_ng"] = round(c[:2].mean() - cr[:2].mean(), 2)
        r["d_g"] = round(c[2:].mean() - cr[2:].mean(), 2)
    if dev is not None:
        p = dv()
        r["dev"] = round(cells(dev, p.label.to_numpy(), p).mean(), 3)
    return r


def table(cands: dict, ref: str | None = None) -> pd.DataFrame:
    """cands: name -> (eval sim, dev sim or None). ref: key of the reference."""
    rs = cands[ref][0] if ref else None
    rows = [{"cand": k, **reading(s, rs, d)} for k, (s, d) in cands.items()]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fams", nargs="+")
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    cands = {}
    for f in ([a.ref] if a.ref else []) + a.fams:
        try:
            cands[f] = (fam(f), fam_dev(f))
        except FileNotFoundError as ex:
            print(ex)
    pd.set_option("display.width", 250)
    print(table(cands, a.ref if a.ref in cands else None).to_string(index=False))


if __name__ == "__main__":
    main()
