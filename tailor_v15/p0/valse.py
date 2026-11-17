"""11-17: training-data V2 step curves per track (recipe-mean over fold reruns, 6-seed bags, current cues) with list
bootstrap; step rules: argmin, one-SE rule (earliest step within 1 SE of the min), half-SE. Score = track score
(mean of heard / unheard group means) and the FLAG group alone. usage: valse.py SIG..."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import valgrid as VG, valfold as VF
from selsplit import eer_fast
out = []; es = []
for sig in sys.argv[1:]:
    same, agr, track, _ = VF.setup(sig)
    t = pd.read_parquet(VF.VAL / "trials" / f"{sig}.parquet")
    cell = t.cell.to_numpy(); y = t.label.to_numpy().astype(int)
    cue = np.where(track == "no_gender", (0.06 - 0.09) * same + (0.01 - 0.06) * agr, 0.0)
    L = np.unique(cell); li = [np.flatnonzero(cell == c) for c in L]
    E = {}  # step -> recipe list of per-list EER arrays
    for r in VG.RECIPES:
        d = VF.VAL / VF.vdir(r)
        st = sorted({int(f.stem.split("step")[1]) for f in d.glob(f"{sig}_seed0_step*.npy")}) if d.exists() else []
        for s in st:
            if s > 4000 or s % int(__import__("os").environ.get("GRID", 250)) or not all((d / f"{sig}_seed{k}_step{s}.npy").exists() for k in VG.SEEDS):
                continue
            S = np.mean([np.load(d / f"{sig}_seed{k}_step{s}.npy").astype(np.float64) for k in VG.SEEDS], 0) + cue
            E.setdefault(s, {})[r] = np.array([eer_fast(S[i], y[i]) for i in li])
    recs = sorted(set.intersection(*[set(v) for v in E.values()]))
    steps = sorted(E); M = np.array([np.mean([E[s][r] for r in recs], 0) for s in steps])  # steps x lists
    grp = np.array([re.sub(r"_l\d+$", "", c.split("/")[0]).replace(sig + "_", "") for c in L]); tk = np.array([c.split("/")[1] for c in L])
    rng = np.random.default_rng(0)
    for trk in ("no_gender", "gender"):
        for scope in ("track", "flag"):
            gs = [g for g in np.unique(grp[tk == trk]) if scope == "track" or g.startswith("flag")]
            def score(Mx, pick):
                h = [Mx[:, pick[g]].mean(1) for g in gs if "_heard" in g]; u = [Mx[:, pick[g]].mean(1) for g in gs if "unheard" in g]
                return np.mean([np.mean(h, 0), np.mean(u, 0)], 0) if h and u else np.mean(h or u, 0)
            if not gs: continue
            idx = {g: np.flatnonzero((grp == g) & (tk == trk)) for g in gs}
            sc = score(M, idx)
            bs = np.array([score(M, {g: rng.choice(v, len(v)) for g, v in idx.items()}) for _ in range(300)])
            a = int(sc.argmin()); se = (bs - bs[:, [a]]).std(0)
            r1 = next(i for i in range(len(steps)) if sc[i] <= sc[a] + se[i])
            r5 = next(i for i in range(len(steps)) if sc[i] <= sc[a] + 0.5 * se[i])
            for dl in (0.02, 0.05, 0.1, 0.2):
                for pat in (500, 750, 1000):
                    k = next((i for i in range(len(steps)) if all(sc[j] > sc[i] - dl for j in range(i + 1, len(steps)) if steps[j] - steps[i] <= pat)), len(steps) - 1)
                    es.append({"sig": sig, "track": trk, "scope": scope, "min_delta": dl, "patience": pat, "step": steps[k]})
            out.append({"sig": sig, "track": trk, "scope": scope, "n_rec": len(recs), "argmin": steps[a], "se1": steps[r1], "se05": steps[r5],
                        "curve": " ".join(f"{steps[i]}:{sc[i]:.2f}" for i in range(len(steps)))})
    print(sig, "done", flush=True)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 200)
print(pd.DataFrame(out).to_string(index=False))
e2 = pd.DataFrame(es); e2.to_csv(HERE / f"valse_es{__import__("os").environ.get("GRID", 250)}.csv", index=False)
print(e2.pivot_table(index=["sig", "scope", "min_delta", "patience"], columns="track", values="step").to_string())
