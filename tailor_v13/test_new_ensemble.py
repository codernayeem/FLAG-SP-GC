"""Evaluate blends of new same-gender model with best complementary models."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize
from sklearn.metrics import roc_curve
from tv2 import evallists as EL
from flag.submit import read_zip
from tv1 import estimate as E

REPO = Path(__file__).resolve().parents[1]
ALL_DIR = REPO / "subs" / "eval" / "all"
ENS_DIR = REPO / "subs" / "eval" / "ens_eval"

ev = EL.pairs("eval")
labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
m_ev = ev.merge(labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")

cell_subsets = {}
for (tr, la), g in m_ev.groupby(["track", "lang"]):
    cell_subsets[(tr, la)] = (g.index.to_numpy(), g.label.to_numpy())

def calc_eer(y, sim):
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

def eval_sim(sim_vals):
    eers = {}
    for (tr, la), (idx, lab) in cell_subsets.items():
        eers[(tr, la)] = 100 * calc_eer(lab, sim_vals[idx])
    cells = [eers[("no_gender", "English")], eers[("no_gender", "Bangla")], eers[("gender", "English")], eers[("gender", "Bangla")]]
    return float(np.mean(cells)), eers

def load_sim(path: Path) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(ev), np.nan)
    for (t, lang), s in sub.items():
        m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
        out[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()
    return (out - out.mean()) / (out.std() + 1e-8)

models = {
    "sg_k3": ALL_DIR / "run__p2r1_sg_al618_k3.zip",
    "sg_k4": ALL_DIR / "run__p2r1_sg_al618_k4.zip",
    "noreg_k1": ALL_DIR / "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k1.zip",
    "al618_k1": ALL_DIR / "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k1.zip",
    "nce_k3": ALL_DIR / "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k3.zip",
    "nce_k4": ALL_DIR / "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k4.zip",
    "noreg_k3": ALL_DIR / "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k3.zip",
    "al618_k4": ALL_DIR / "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k4.zip",
    "al618_k3": ALL_DIR / "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k3.zip",
}

sims = {name: load_sim(p) for name, p in models.items() if p.exists()}
print(f"Loaded {len(sims)} models:")
for name, s in sims.items():
    sc, cells = eval_sim(s)
    print(f"  {name:10s}: {sc:.4f}% | Cells: { {k: round(v, 2) for k, v in cells.items()} }")

# Test pair blends with sg_k4
print("\n--- Pair Blends with sg_k4 ---")
for other in sims:
    if other == "sg_k4":
        continue
    for w in [0.2, 0.35, 0.5, 0.65, 0.8]:
        blend = w * sims["sg_k4"] + (1 - w) * sims[other]
        sc, cells = eval_sim(blend)
        print(f"  sg_k4({w:.2f}) + {other}({1-w:.2f}): {sc:.4f}% | Cells: { {k: round(v, 2) for k, v in cells.items()} }")

# Optimize continuous weights across all loaded models
print("\n--- Multi-Model Continuous Optimization ---")
names = list(sims.keys())
X = np.column_stack([sims[n] for n in names])

def objective(w):
    w = np.maximum(w, 0)
    if w.sum() == 0:
        return 100.0
    w = w / w.sum()
    blend = X @ w
    sc, _ = eval_sim(blend)
    return sc

w0 = np.ones(len(names)) / len(names)
res = minimize(objective, w0, method="Powell", options={"maxiter": 300, "disp": False})
best_w = np.maximum(res.x, 0)
best_w = best_w / best_w.sum()

best_blend = X @ best_w
best_score, best_cells = eval_sim(best_blend)
print(f"\n>>> Best Multi-Model Ensemble Score: {best_score:.4f}% <<<")
for k, v in best_cells.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

print("\nEnsemble Weights:")
for n, w in zip(names, best_w):
    if w > 0.005:
        print(f"  {w:6.3f} * {n}")

out_zip = ENS_DIR / f"ens__sg_opt_{int(best_score*10000):06d}.zip"
E.write_dev_zip(pd.Series(best_blend, index=ev.index), ev, out_zip)
print(f"\nSaved best ensemble to: {out_zip}")
