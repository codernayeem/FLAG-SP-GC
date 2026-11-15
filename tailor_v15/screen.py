"""Standard screen of every finished v15 family (PLAN §3): alone vs its base, as the slot replacement of its base in
sg+mlp, and as an added third member of sg+mlp. Both label sets, identity jackknife, dev estimator.
Writes tailor_v15/screen.csv (one row per family x reading)."""
import numpy as np
import pandas as pd

import read as R

rows = []
fam = [l.split("\t") for l in open(R.HERE / "families.tsv") if l.strip() and not l.startswith("#")]
S, M = R.fam("S:"), R.fam("M:")
Sd, Md = R.fam_dev("S:"), R.fam_dev("M:")
ref, refd = (S + M) / 2, (Sd + Md) / 2
for f in fam:
    name, base = f[0], f[1]
    try:
        x, xd = R.fam(f"{base}:{name}"), R.fam_dev(f"{base}:{name}")
    except FileNotFoundError:
        continue
    b, bd = (S, Sd) if base == "S" else (M, Md)
    o, od = (M, Md) if base == "S" else (S, Sd)
    for kind, s, d, r in (("alone", x, xd, b), ("slot", (x + o) / 2, (xd + od) / 2, ref),
                          ("add", (S + M + x) / 3, (Sd + Md + xd) / 3, ref)):
        rows.append({"fam": f"{base}:{name}", "lane": f[2], "read": kind, **R.reading(s, r, d)})
df = pd.DataFrame(rows)
df.to_csv(R.HERE / "screen.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
print(df.to_string(index=False))
