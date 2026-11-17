"""11-17 greedy picks (p0/greedy17.py, merged pool, c17g cues; eval estimator, not CodaBench; USER: best EER first).
greedy17_pick_k12.csv keeps greedy order per track, so the first k rows per track are the k-bag (k8 in-sample 12.35,
k10 12.30; half-split: greedy does NOT beat top-k out of sample, the gain is pair-specific). Retrains the k10 set,
one seed each (deterministic), named {run}_g{seed}_full, weights at every picked step (snap_every = gcd of the steps).
Writes gsel17_pick.csv (run, seed, step, track, rank, sel_run) and ../chain_g17.sh."""
import math
from pathlib import Path
import pandas as pd, yaml
HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "tailor_v7" / "x8" / "v15" / "runs"
pk = pd.read_csv(HERE / "greedy17_pick_k12.csv")
pk["rank"] = pk.groupby("track").cumcount() + 1
pk = pk[pk["rank"] <= 10].copy()
pk["sel_run"] = [f"{r.removesuffix('_full')}_g{s}_full" for r, s in zip(pk.run, pk.seed)]
pk.to_csv(HERE / "gsel17_pick.csv", index=False)
lines = []
for (run, seed), g in pk.groupby(["run", "seed"], sort=False):
    d = [x for x in sorted(RUNS.glob(f"*_{run}")) if (x / "config.yaml").exists()][-1]
    total = int(yaml.safe_load((d / "config.yaml").read_text())["train"]["steps"])
    steps = sorted(set(g.step))
    inner = [t for t in steps if t != total]
    every = math.gcd(*inner) if inner else 2000
    for t in steps:  # each picked step: run(...) skips once its weight file exists
        lines.append(f"run {d} {g.sel_run.iloc[0]} {seed} {every} {int(t == total)} {t}")
sh = HERE.parent / "chain_g17.sh"
tpl = (HERE.parent / "chain_sel17.sh").read_text().split("\nrun ")[0]
tpl = tpl.replace("p0/sel17.py", "p0/gsel17.py").replace("chain_sel17", "chain_g17")
sh.write_text(tpl + "\n" + "\n".join(lines) + '\necho "$(date \'+%F %T\') chain_g17 ALLDONE" >> $L\n')
sh.chmod(0o755)
print(pk[["track", "rank", "run", "seed", "step"]].to_string(index=False)); print(len(lines), "lines")
