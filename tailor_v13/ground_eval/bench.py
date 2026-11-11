"""Bench of cluster-count rules on labelled mirror sets (eval shape, n_ids 12-38; dev shape, 30 ids).

python bench.py SPECS_JSON [--sets eval|dev|all] [--tag t]   -> OUT/bench.csv rows
SPECS_JSON: list of [name, fspec, vspec, {kw}] with spec = int | ["thr", t] | ["rel", r].
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import est as E
from ground_v0 import mirror as M

NS = (12, 18, 24, 30, 38)


def sets(which: str):
    ns = [int(x) for x in sys.argv[sys.argv.index("--ns") + 1].split(",")] if "--ns" in sys.argv else NS
    seeds = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else (0, 1, 2)
    if which in ("eval", "all"):
        for n in ns:
            for s in seeds:
                try:
                    ls = E.eval_mirror(s, n)
                except Exception as e:  # small identity sets can run out of voices
                    print(f"skip emir_n{n}_s{s}: {e!r}"[:200], flush=True)
                    continue
                yield f"emir_n{n}_s{s}", n, ls
    if which in ("dev", "all"):
        for s in range(5):
            yield f"mirror_s{s}", 30, M.load(s)


def proxies(p) -> dict:
    tow = (p.ft[p.fi] * p.vt[p.vi]).sum(1)
    h = p.ft.shape[1] // 2
    half = (p.ft[p.fi, :h] * p.vt[p.vi, :h]).sum(1)
    gen = -np.abs(p.fpm[p.fi] - p.vpm[p.vi])
    return {"tower": tow, "tower_half": half, "tower_gen": tow + 0.1 * gen, "gender": gen + 0.01 * tow}


def main() -> None:
    specs = json.loads(open(sys.argv[1]).read()) if sys.argv[1].endswith(".json") else json.loads(sys.argv[1])
    which = sys.argv[sys.argv.index("--sets") + 1] if "--sets" in sys.argv else "all"
    rows = []
    for name, n, ls in sets(which):
        p = E.prep(ls, name)
        y = ls.label.to_numpy()
        px = proxies(p)
        truth = {k: E.cell_eers(ls, y, s) for k, s in px.items()}
        for sname, fs, vs, kw in specs:
            if fs == "vote":  # majority vote of member specs (vs = list of [fspec, vspec])
                bs = [E.labels(p, tuple(a), tuple(c), **kw) for a, c in vs]
                yl = (np.mean([(b >= 0.5) for b, _ in bs], 0) > 0.5).astype(int)
                info = bs[0][1]
            else:
                fs = fs if isinstance(fs, int) else tuple(fs)
                vs = vs if isinstance(vs, int) else tuple(vs)
                b, info = E.labels(p, fs, vs, **kw)
                yl = (b >= 0.5).astype(int)
            r = {"set": name, "n_ids": n, "spec": sname, **info, "label_err": 100 * float((yl != y).mean()),
                 "fn": 100 * float(((yl == 0) & (y == 1)).sum() / y.sum()), "fp": 100 * float(((yl == 1) & (y == 0)).sum() / (1 - y).sum())}
            errs = []
            for k, s in px.items():
                est = E.cell_eers(ls, yl, s)
                d = {c: est[c] - truth[k][c] for c in est}
                r[f"d_{k}"] = d["overall"]
                r[f"true_{k}"] = truth[k]["overall"]
                errs += [abs(d[c]) for c in d if c != "overall"]
            r["mae_cells"] = float(np.mean(errs))
            rows.append(r)
            pd.DataFrame([r]).to_csv(E.OUT / "bench.csv", mode="a", header=not (E.OUT / "bench.csv").exists(), index=False)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    main()
