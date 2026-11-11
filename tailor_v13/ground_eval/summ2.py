import sys, pandas as pd
d = pd.read_csv("bench.csv"); d = d[d.set.str.startswith("emir") & d.n_ids.isin([8, 10, 12])]
if len(sys.argv) > 1: d = d[d.spec.isin(sys.argv[1].split(","))]
d = d.drop_duplicates(["set", "spec"], keep="last")
pd.set_option("display.width", 250)
for m in ("label_err", "mae_cells", "d_tower", "d_gender"):
    t = d.groupby(["spec", "n_ids"])[m].mean().unstack().round(2); t["mean"] = t.mean(axis=1).round(2)
    t["worst"] = d.groupby("spec")[m].apply(lambda s: s.abs().max()).round(2)
    print(m); print(t.sort_values("mean", key=abs))
print("sets", d.groupby("n_ids").set.nunique().to_dict(), d.groupby("n_ids")[["true_tower", "true_gender"]].mean().round(2).to_dict())
