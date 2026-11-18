"""11-18 (USER: criterion = eval est + dev est; also seed ensembles): small-set search at step 1000.
Part 1: the 48 distinct family models, seed 0: every set of <= 3 distinct models; each track uses its best non-empty
subset of the set on (eval + dev) of that track. Part 2: 8 key models with seed ensembles of the FIRST k seeds
(k = 1..6): every set of <= 3 of them, same rule. Eval estimator and dev estimator ground-v0, not CodaBench.
Score sources: eval seed 0 = pool heads; dev seed 0 = val/vdx18_*; seeds 1-5 = val/vsx18_* (dev) + val/heads/vsx18_* (eval)."""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG
from selsplit import eer_fast
T = 1000; PRE = "p2r1_sg_al618_mav2_snap_"; VAL = VG.WORK / "val"; HEADS = VG.WORK / "heads"
E = {}
for mode in ("eval", "dev"):
    e, same, agr, masks, ys = VG.setup(mode)
    E[mode] = (masks, ys, (0.06 - 0.09) * same + (0.01 - 0.06) * agr)
def score(mode, S, tk):
    ms, ys, c = E[mode]; S = S + (c if tk == "no_gender" else 0)
    return np.mean([[eer_fast(S[m], y[m]) for y in ys] for m in (ms[:2] if tk == "no_gender" else ms[2:])])
m = pd.read_csv(HERE / "mix18.csv").fillna(""); rc = pd.read_csv(HERE / "recipes17.csv")
lab = lambda r: f"{r.batch}/{r.dim}/{r.vb}/{r.mav}/{'1e-3' if r.lr == 0.001 else '3e-4'}"
def ev0(rec):
    for run in sorted(rc[rc.recipe == rec].run):
        f = HEADS / run / f"seed0_step{T}.npy"
        if f.exists(): return np.load(f).astype(np.float64)
def load(r, s):
    if s == 0:
        return {"eval": ev0(r.exists or r.name), "dev": np.load(VAL / f"{PRE}vd{r.name}_full" / f"dev_seed0_step{T}.npy").astype(np.float64)}
    return {"eval": np.load(VAL / "heads" / f"{PRE}vs{r.name}_full" / f"seed{s}_step{T}.npy").astype(np.float64),
            "dev": np.load(VAL / f"{PRE}vs{r.name}_full" / f"dev_seed{s}_step{T}.npy").astype(np.float64)}
def search(models, kmax=3):
    n = len(models); C = {}
    for k in range(1, kmax + 1):
        for c in itertools.combinations(range(n), k):
            for tk in ("no_gender", "gender"):
                C[c, tk] = {md: score(md, np.mean([models[i][1][md] for i in c], 0), tk) for md in ("eval", "dev")}
    rows = []
    for k in range(1, kmax + 1):
        for c in itertools.combinations(range(n), k):
            subs = [s for r in range(1, k + 1) for s in itertools.combinations(c, r)]
            row = {"k": k, "models": " | ".join(models[i][0] for i in c)}
            for tk in ("no_gender", "gender"):
                b = min(subs, key=lambda s: C[s, tk]["eval"] + C[s, tk]["dev"])
                row[f"{tk[:2]} uses"] = ",".join(models[i][0] for i in b); row[f"eval_{tk[:2]}"] = C[b, tk]["eval"]; row[f"dev_{tk[:2]}"] = C[b, tk]["dev"]
            row["eval"] = (row["eval_no"] + row["eval_ge"]) / 2; row["dev"] = (row["dev_no"] + row["dev_ge"]) / 2; row["sum"] = row["eval"] + row["dev"]
            rows.append(row)
    return pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 70)
cols = ["k", "no uses", "ge uses", "eval", "dev", "sum"]
ok = [r for r in m.itertuples() if (VAL / f"{PRE}vd{r.name}_full" / f"dev_seed0_step{T}.npy").exists()]
print(f"PART 1: {len(ok)} of 48 seed-0 models with dev")
d1 = search([(lab(r), load(r, 0)) for r in ok]); d1.to_csv(HERE / "evdev18_p1.csv", index=False)
for k in (1, 2, 3):
    print(f"\n-- {k} model(s), by eval+dev"); print(d1[d1.k == k].sort_values("sum").head(5)[cols].round(2).to_string(index=False))
key = ["x18_b512d256vb25m35", "x18_b256d256vb25m15", "x18_b512d256vb05m35", "x18_b512d256vb05m35lr03",
       "x18_b512d96vb25m35", "x18_b512d256vb25m35lr03", "x18_b512d256vb15m15", "x18_b512d256vb05m15"]
kr = [r for r in m.itertuples() if r.name in key]
have = [r for r in kr if all((VAL / f"{PRE}vs{r.name}_full" / f"dev_seed{s}_step{T}.npy").exists() and (VAL / "heads" / f"{PRE}vs{r.name}_full" / f"seed{s}_step{T}.npy").exists() for s in range(1, 6))]
print(f"\nPART 2: {len(have)} of 8 key models with seeds 1-5")
if have:
    L = {(r.name, s): load(r, s) for r in have for s in range(6)}
    out = []
    for ks in range(1, 7):
        models = [(lab(r), {md: np.mean([L[r.name, s][md] for s in range(ks)], 0) for md in ("eval", "dev")}) for r in have]
        d2 = search(models).assign(seeds=f"0-{ks - 1}"); out.append(d2)
        b = d2.sort_values("sum").iloc[0]; b1 = d2[d2.k == 1].sort_values("sum").iloc[0]
        print(f"seeds 0-{ks - 1}: best set {b['models']} | ng {b['no uses']} | g {b['ge uses']} | eval {b['eval']:.2f} dev {b['dev']:.2f} sum {b['sum']:.2f}"
              f"   || best single model {b1['models']}: eval {b1['eval']:.2f} dev {b1['dev']:.2f} sum {b1['sum']:.2f}")
    pd.concat(out).to_csv(HERE / "evdev18_p2.csv", index=False)
