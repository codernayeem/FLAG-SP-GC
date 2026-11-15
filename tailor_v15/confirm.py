"""Confirmation reading of a LEAD: the split-seed-1 retrain X_b1 read against both references (split 0 and split 1
base twins), alone and as the slot replacement in sg+mlp.  usage: confirm.py BASE FAM   (e.g. M late_mav2)"""
import sys

import pandas as pd

import read as R

b, f = sys.argv[1], sys.argv[2]
o = "S" if b == "M" else "M"
X0, X1 = R.fam(f"{b}:{f}"), R.fam(f"{b}:{f}_b1")
B0, B1 = R.fam(f"{b}:"), R.fam(f"{b}:b1")
O0, O1 = R.fam(f"{o}:"), R.fam(f"{o}:b1")
rows = [
    {"read": "split0 alone vs base0", **R.reading(X0, B0)},
    {"read": "split1 alone vs base1", **R.reading(X1, B1)},
    {"read": "split0 slot vs ref0", **R.reading((X0 + O0) / 2, (B0 + O0) / 2)},
    {"read": "split1 slot vs ref0", **R.reading((X1 + O0) / 2, (B0 + O0) / 2)},
    {"read": "split1 slot vs ref(base1)", **R.reading((X1 + O0) / 2, (B1 + O0) / 2)},
    {"read": "split1 slot, other split1 vs ref1", **R.reading((X1 + O1) / 2, (B1 + O1) / 2)},
    {"read": "bag X0+X1 slot vs bag ref", **R.reading(((X0 + X1) / 2 + O0) / 2, ((B0 + B1) / 2 + O0) / 2)},
]
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
