"""Full-run screen (16:30, 11-14; user: 'only run in full', small gains count): every trained *_full run of the
Hindi linear family vs the S:mavv2_15 full run (6 seeds each, no holdout, so no split noise). Eval estimator, both label
sets, jackknife. Insight only. usage: read_full.py [RUN_PREFIX ...] (default: all known)."""
import sys

import pandas as pd

import read as R

REF = "p2r1_sg_al618_mavv2_15_full"
DEFAULT = ["p2r1_sg_al618_mav2_less3", "p2r1_sg_al618_mav2_dim128", "p2r1_sg_al618_mav2_lr05", "p2r1_sg_al618_mav2_lr03",
           "p2r1_sg_al618_mav2_pin08", "p2r1_sg_al618_mavv2_35", "p2r1_sg_al618_late_mav2"] + \
          [f"p2r1_sg_al618_mavv2_15_{s}" for s in ("ema999", "ema995", "d128lr05", "d128pin08", "lr05pin08", "less3ema")]
names = sys.argv[1:] or DEFAULT
ref = R.run_sim(REF)
rows = [{"run": "mavv2_15 (ref)", **R.reading(ref)}]
for n in names:
    try:
        rows.append({"run": n.replace("p2r1_sg_al618_", ""), **R.reading(R.run_sim(n + "_full"), ref)})
    except Exception as ex:  # not trained yet
        rows.append({"run": n.replace("p2r1_sg_al618_", "") + " (missing)"})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
