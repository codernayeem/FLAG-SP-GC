"""11-18: map every pool run (heads cache) to its RECIPE = config without seed/naming/snapshot-logging fields, so
runs of the same recipe with other seed ranges merge (e.g. h3_sh100_s6 = p3sh100 seeds 6-11). Configs from both
PCs (local run dirs, ML27 copies in the scratchpad). Writes recipes17.csv: run, recipe, recipe_key."""
import hashlib, json, re, sys
from pathlib import Path
import pandas as pd, yaml
HERE = Path(__file__).resolve().parent; REPO = HERE.parent.parent
HEADS = REPO / "tailor_data/work/v15/heads"
SRC = [REPO / "tailor_v7/x8/v15/runs", REPO / "tailor_v7/runs", Path(sys.argv[1]) if len(sys.argv) > 1 else None]
DROP = {"name", "seed", "seeds", "train.snap_every", "train.snap_save", "train.snap_eval", "holdout", "split_fold"}

def flat(d, p=""):
    o = {}
    for k, v in d.items():
        o.update(flat(v, p + k + ".")) if isinstance(v, dict) else o.__setitem__(p + k, v)
    return o

cfgs = {}
for s in SRC:
    if s and s.exists():
        for d in s.iterdir():
            f = d / "config.yaml"
            if f.exists():
                cfgs.setdefault(re.sub(r"^\d{8}T\d{6}Z_", "", d.name), f)
rows = []
for d in sorted(HEADS.iterdir()):
    if d.name not in cfgs:
        rows.append({"run": d.name, "recipe_key": None}); continue
    c = {k: v for k, v in flat(yaml.safe_load(cfgs[d.name].read_text())).items() if k not in DROP}
    rows.append({"run": d.name, "recipe_key": hashlib.sha1(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:10]})
df = pd.DataFrame(rows)
short = lambda r: r.replace("p2r1_sg_al618_mav2_snap_", "").removesuffix("_full")
df["recipe"] = df.groupby("recipe_key").run.transform(lambda s: min([x for x in map(short, s) if x] or ["base"], key=len))
df.to_csv(HERE / "recipes17.csv", index=False)
print(df.recipe_key.isna().sum(), "runs without config;", df.recipe_key.nunique(), "recipes")
print(df.groupby("recipe").run.apply(lambda s: ",".join(short(x) for x in s)).to_string())
