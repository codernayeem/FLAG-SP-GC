"""Consensus pseudo labels: majority vote of the 0/1 labels of several pipe configs (reduces clustering noise).

python -m ground_v0.consensus --set mirror --members m.json        # mean label error over the mirror seeds
python -m ground_v0.consensus --set dev --members m.json --name c1  # dev labels + zip + old-estimator agreement
m.json: a JSON list of pipe config overrides.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ground_v0 import common as C
from ground_v0 import mirror as M
from ground_v0 import pipe as P


def vote(ls: pd.DataFrame, name: str, members: list[dict]) -> np.ndarray:
    labs = []
    for o in members:
        cfg = {**P.DEFAULT, **o}
        labs.append((P.run(P.Prep(ls, name, cfg), cfg)["score"] >= 0.5).astype(float))
    return np.mean(labs, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["mirror", "dev"], default="mirror")
    ap.add_argument("--members", required=True)
    ap.add_argument("--name", default="c")
    a = ap.parse_args()
    members = json.loads(open(a.members).read())
    if a.set == "mirror":
        acc = []
        for s in M.SEEDS:
            ls = M.load(s)
            v = vote(ls, f"mirror_s{s}", members)
            e = C.mirror_eers(ls, v)
            acc.append({**e, "label_err": 100 * float(((v > 0.5).astype(int) != ls.label.to_numpy()).mean()),
                        "unsure": 100 * float((v == 0.5).mean())})
            print(f"seed {s}: " + " ".join(f"{k} {x:.3f}" for k, x in acc[-1].items()), flush=True)
        print("MEAN " + " ".join(f"{k} {x:.3f}" for k, x in pd.DataFrame(acc).mean().items()))
    else:
        ls = C.dev_set()
        v = vote(ls, "dev", members)
        z = C.write_dev_zip(ls, v, a.name)
        lab = ls[["pair_id", "track", "lang"]].assign(score=v, label=(v > 0.5).astype(int))
        lab.to_parquet(C.OUT / f"dev_{a.name}_labels.parquet", index=False)
        print(f"dev {a.name}: positives {lab.groupby(['track', 'lang']).label.mean().round(3).to_dict()}; "
              f"estimator {C.estimator(z)}")


if __name__ == "__main__":
    main()
