"""tailor_v13/compliant step A (2026-11-12): do the v13 intra-gender families help WITHOUT any eval data?

Reads fold runs on the eval-like benchmark (tailor_v13/evallike.py: labelled lists from FLAG fold-held ids and MAV-Celeb
held ids, eval-shaped, no eval or dev data). Nothing here reads the eval set or the eval estimator labels.

Candidates are member mixes; scores = mean member model part + fixed cues (p032 cue weights, or the sg configs' weights).
Group weights per TRACK (gender / no_gender; no language switch) are fitted on benchmark folds {1,2} and tested on
{3,4}, and the reverse, so the reported mixed number is out-of-fold.

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python \
    tailor_v13/compliant/bench.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evallike as EV  # noqa: E402
from tv1 import data as D  # noqa: E402

ROOTS = [D.REPO / "tailor_v7" / "runs", D.REPO / "tailor_v7" / "x8" / "runs"]


def run_dir(name: str) -> Path:
    c = [d for r in ROOTS for d in sorted(r.glob(f"*_{name}")) if (d / "models" / "seed2.pt").exists()]
    if not c:
        raise FileNotFoundError(name)
    return sorted(c, key=lambda d: d.name)[-1]


EV.run_dir = run_dir  # same lookup, both run roots (v13 sg runs live in tailor_v7/runs only)

GROUPS = {
    "p032": EV.P032,
    "sg_al618": ["p2r1_sg_al618"],
    "sg_flag_sa": ["p2r1_sg_flag_sa"],
    "mlp_sg": ["p2r1_mlp_sg_al618"],
    "al618": EV.CANDS["al618"],
}
SPLITS = [((1, 2), (3, 4)), ((3, 4), (1, 2))]


def score(base, cu, t, wg_ng=0.09, wa_ng=0.06, wa_g=0.06):
    ng = np.array([c.endswith("/no_gender") for c in t.cell])
    a = cu["age"] * cu["conf"]
    return base + wg_ng * cu["same"] * ng + a * np.where(ng, wa_ng, wa_g)


def main() -> None:
    data, base = {}, {}
    with EV.snapshot(EV.SNAP):
        for k in EV.FOLDS:
            t = EV.make_lists(k)
            key = EV.lists_key(t)
            data[k] = (t, EV.cues(k, t))
            for g, mem in GROUPS.items():
                base[(g, k)] = np.mean([EV.member_base(m, k, t, key) for m in mem], 0)
            print(f"fold {k} ready ({key})", flush=True)

    def eers(s_by_fold, folds):
        return pd.concat([EV.list_eers(data[k][0], s_by_fold[k]).assign(fold=k) for k in folds])

    rows = []
    cues = {"p032cues": {}, "sgcues": {"wa_g": 0.0}, "nocues": {"wg_ng": 0, "wa_ng": 0, "wa_g": 0}}
    single = list(GROUPS) + ["sg3"]
    for k in EV.FOLDS:
        base[("sg3", k)] = np.mean([base[(g, k)] for g in ("sg_al618", "sg_flag_sa", "mlp_sg")], 0)
        base[("p032+sg3", k)] = 0.5 * base[("p032", k)] + 0.5 * base[("sg3", k)]
        base[("p032+al618+sg3", k)] = (base[("p032", k)] + base[("al618", k)] + base[("sg3", k)]) / 3
    for g in single + ["p032+sg3", "p032+al618+sg3"]:
        for cn, cw in cues.items():
            e = eers({k: score(base[(g, k)], data[k][1], data[k][0], **cw) for k in EV.FOLDS}, EV.FOLDS)
            r = {"cand": g, "cues": cn, **e.groupby("cell").eer.mean().round(2).to_dict(), "overall": e.eer.mean()}
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

    # out-of-fold per-track group weights (simplex grid, step 0.1) over p032 / sg_al618 / sg_flag_sa / mlp_sg
    G = ["p032", "sg_al618", "sg_flag_sa", "mlp_sg"]
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(G)) if abs(sum(w) - 1) < 1e-6]
    for cn, cw in cues.items():
        test_s = {}
        picked = []
        for fit, test in SPLITS:
            best = {}
            for track in ("no_gender", "gender"):
                res = []
                for w in grid:
                    s = {k: score(sum(wi * base[(g, k)] for wi, g in zip(w, G)), data[k][1], data[k][0], **cw)
                         for k in fit}
                    e = eers(s, fit)
                    res.append((e[e.cell.str.endswith("/" + track)].eer.mean(), w))
                best[track] = min(res)[1]
            picked.append((fit, best))
            for k in test:
                t = data[k][0]
                ng = np.array([c.endswith("/no_gender") for c in t.cell])
                bn = sum(wi * base[(g, k)] for wi, g in zip(best["no_gender"], G))
                bg = sum(wi * base[(g, k)] for wi, g in zip(best["gender"], G))
                test_s[k] = score(np.where(ng, bn, bg), data[k][1], t, **cw)
        e = eers(test_s, EV.FOLDS)
        r = {"cand": "pertrack_oof", "cues": cn, **e.groupby("cell").eer.mean().round(2).to_dict(),
             "overall": e.eer.mean(),
             "weights": "; ".join(f"fit{f}: ng {np.round(b['no_gender'], 1).tolist()} g {np.round(b['gender'], 1).tolist()}"
                                  for f, b in picked)}
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "bench_A.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
