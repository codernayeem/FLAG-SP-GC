"""tailor_v13 step 4/5: score frozen systems on dev and eval, read the dev estimator and the eval estimator.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python tailor_v13/score_all.py [names...]
-> subs/eval/<system>.zip (eval lists, CodaBench format), subs/v13_dev/<system>.zip, tailor_v13/runs/compare.csv
Eval estimator = tailor_data/work/ground_eval/estimator (analysis only; numbers "eval estimator, not CodaBench").
"""

from __future__ import annotations

import re
import subprocess
import sys

import pandas as pd

from tv1 import data as D
from tv1 import estimate as E
from tv2 import evallists as EL
from tv2.system import score

R = D.REPO
EV = R / "ground_truth_v0/eval"
SYSTEMS = ["p032_fam8_pg_s6_flip_conf", "p031_fam8_pg_s6_flip", "p030_fam8_pg_s6", "p029_fam12_pemg_s6",
           "p028_fam12_g09_s6_agecon", "p027_fam12_g09_s6", "p026_fam8_peg", "p025_fam8_pe_mix",
           "p024_fam6_d1_siglip_full_ageall", "cand_fam8_peg_g09", "cand_fam12_peg_pemc_g09",
           "cand_v13_p032half", "cand_v13_mlpk", "cand_v13_emo6", "cand_v13_al618"]
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)
KEYS = [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]
SHORT = dict(zip(KEYS, ["ng_en", "ng_bn", "g_en", "g_bn"]))


def read(script: str, z, *extra) -> dict:
    out = subprocess.run([str(R / ".venv/bin/python"), script, str(z), *extra], capture_output=True, text=True,
                         check=True).stdout
    d = {SHORT[(m.group(1), m.group(2))]: float(m.group(3)) for m in ROW.finditer(out)}
    assert len(d) == 4, out[-1500:]
    d["overall"] = sum(d.values()) / 4
    return d


def main() -> None:
    names = sys.argv[1:] or SYSTEMS
    dev, ev = D.dev_pairs(), EL.pairs("eval")
    (R / "subs/eval").mkdir(parents=True, exist_ok=True)
    (R / "subs/v13_dev").mkdir(parents=True, exist_ok=True)
    out = R / "tailor_v13/runs/compare.csv"
    for n in names:
        zd = E.write_dev_zip(score(n, dev).sim, dev, R / "subs/v13_dev" / f"{n}.zip")
        ze = E.write_dev_zip(score(n, ev, source="lists_eval").sim, ev, R / "subs/eval" / f"{n}.zip")
        d = read(str(R / "ground_truth_v0/new/evaluate_submission.py"), zd)
        e = read(str(EV / "evaluate_submission.py"), ze)
        e2 = read(str(EV / "evaluate_submission.py"), ze, "--labels", str(EV / "labels_t65_70.csv"))
        row = {"system": n, **{f"dev_est_{k}": v for k, v in d.items()}, **{f"eval_est_{k}": v for k, v in e.items()},
               "eval_est_t65_70": e2["overall"]}
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
