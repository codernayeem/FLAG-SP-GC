import sys, pandas as pd
d = pd.read_csv("bench.csv"); d["shape"] = d.set.str.startswith("emir").map({True: "eval", False: "dev"})
if len(sys.argv) > 1: d = d[d.spec.isin(sys.argv[1].split(","))]
pd.set_option("display.width", 250)
for m in ("label_err", "mae_cells", "d_tower"):
    t = d.groupby(["spec", "shape", "n_ids"])[m].mean().unstack(["shape", "n_ids"]).round(2)
    t["eval_worst"] = t["eval"].max(axis=1); t["eval_mean"] = t["eval"].mean(axis=1).round(2)
    print(m); print(t.sort_values("eval_mean"))
