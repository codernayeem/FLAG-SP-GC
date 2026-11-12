"""tailor_v13/compliant: paired reading of controlled fold-run families on the eval-like benchmark (no eval, no dev data).

d = variant - baseline per (fold, list draw), mean over the 4 cells; negative = the variant helps. Both sides use the same
p032 cues (gender 0.09 on no_gender, age 0.06 x confidence on both tracks). Also reported in the 'mix' row: baseline
members + variant members equal mean (does the variant add as an extra ensemble member?).

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python \
    tailor_v13/compliant/fam_eval.py [FAM...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402  (patches evallike.run_dir to both run roots)

EV = B.EV
import os
BASES = os.environ.get("BASES", "p2r1_fn_r100_clip_l12_g_peg_g09").split()


def ready(name: str) -> bool:
    try:
        return all(B.run_dir(f"{name}_k{k}") for k in EV.FOLDS)
    except FileNotFoundError:
        return False


def main() -> None:
    fams = sys.argv[1:] or ["wg05", "wg1", "wg1hard", "wg2", "hard"]
    rows = []
    with EV.snapshot(EV.SNAP):
        data = {}
        for k in EV.FOLDS:
            t = EV.make_lists(k)
            data[k] = (t, EV.lists_key(t), EV.cues(k, t))
        for b in BASES:
            for f in fams:
                v = f"{b}_{f}"
                if not ready(v):
                    print("not ready:", v, flush=True)
                    continue
                per = {"var": [], "base": [], "mix": []}
                for k in EV.FOLDS:
                    t, key, cu = data[k]
                    sb, sv = EV.member_base(b, k, t, key), EV.member_base(v, k, t, key)
                    for side, s in (("var", sv), ("base", sb), ("mix", 0.5 * (sb + sv))):
                        per[side].append(EV.list_eers(t, EV.score(s, cu, t)).assign(fold=k))
                e = {s: pd.concat(x).set_index(["fold", "cell", "draw"]).eer for s, x in per.items()}
                r = {"base": b, "fam": f, "base_eer": e["base"].mean(), "var_eer": e["var"].mean()}
                for side in ("var", "mix"):
                    d = (e[side] - e["base"]).groupby(["fold", "draw"]).mean()
                    r[f"d_{side}"] = d.mean()
                    r[f"se_{side}"] = d.std(ddof=1) / np.sqrt(len(d))
                cell = (e["var"] - e["base"]).groupby("cell").mean()
                r.update({f"d_{c.replace('/', '_')}": cell[c] for c in EV.CELLS})
                rows.append(r)
                print({k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    out = HERE / "fam_eval.csv"
    if out.exists():
        old = pd.read_csv(out)
        old = old[~old.set_index(["base", "fam"]).index.isin(df.set_index(["base", "fam"]).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
