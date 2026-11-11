"""Apply an eval-estimator rule to the DEV lists and back-test it against the real dev CodaBench cells of our ledger
submissions (ground_v0.backtest). Checks that a rule chosen on mirrors also tracks real labels.

python devtest.py NAME FSPEC VSPEC [w_gender]      e.g. devtest.py ge_t65_70 '["thr",0.65]' '["thr",0.70]'
"""

from __future__ import annotations

import json
import sys

import est as E
from ground_v0 import backtest as B
from ground_v0 import common as C


def main() -> None:
    name, fs, vs = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
    kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    fs = fs if isinstance(fs, int) else tuple(fs)
    vs = vs if isinstance(vs, int) else tuple(vs)
    p = E.prep(C.dev_set(), "dev")
    b, info = E.labels(p, fs, vs, **kw)
    lab = p.ls[["pair_id", "track", "lang"]].assign(score=b, label=(b >= 0.5).astype(int))
    print(name, info, "positives per cell", lab.groupby(["track", "lang"]).label.mean().round(3).to_dict(), flush=True)
    lab.to_parquet(C.OUT / f"dev_{name}_labels.parquet", index=False)
    B.main(name)


if __name__ == "__main__":
    main()
