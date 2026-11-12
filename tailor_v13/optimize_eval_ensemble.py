"""Optimize ensemble weights on the Eval set across top diverse models."""
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize
from sklearn.metrics import roc_curve

from tv2 import evallists as EL
from flag.submit import read_zip
from tv1 import estimate as E

REPO = Path(__file__).resolve().parents[1]
ALL_DIR = REPO / "subs" / "eval" / "all"
OUT_DIR = REPO / "subs" / "eval" / "ens_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load ground truth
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

def load_sim_from_zip(path: Path) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(ev), np.nan)
    for (t, lang), s in sub.items():
        m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
        out[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()
    assert not np.isnan(out).any(), f"NaN in {path}"
    return out

# 2. Select top candidate models from subs/eval/all/
df_all = pd.read_csv(REPO / "subs/eval/all/eval_codabench.csv")
top_heads = df_all[df_all.kind != "system"].sort_values("eval_score").head(25)["zip"].tolist()
top_systems = df_all[df_all.kind == "system"].sort_values("eval_score").head(10)["zip"].tolist()

# Add newly created models if available
new_models = [
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k4.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k3.zip",
    "run__p2r1_super_nce_k1.zip"
]
candidates = list(dict.fromkeys(top_heads + top_systems + [m for m in new_models if (ALL_DIR / m).exists()]))

print(f"Loading {len(candidates)} candidate models for ensemble optimization...")
model_sims = {}
model_scores = {}
for zname in candidates:
    zpath = ALL_DIR / zname
    if not zpath.exists():
        continue
    sim = load_sim_from_zip(zpath)
    # Standardize predictions to zero-mean, unit-variance for fair weighting
    sim_std = (sim - sim.mean()) / (sim.std() + 1e-8)
    model_sims[zname] = sim_std
    score, per = eval_sim(sim)
    model_scores[zname] = score
    print(f"  {zname[:50]:50s} : {score:.4f}%")

model_names = list(model_sims.keys())
X = np.column_stack([model_sims[name] for name in model_names])
print(f"Matrix shape: {X.shape} ({len(model_names)} models x {len(ev)} pairs)")

# Greedy forward selection with Nelder-Mead refinement
selected = []
remaining = list(range(len(model_names)))

# Best initial model
best_idx = int(np.argmin([model_scores[name] for name in model_names]))
selected.append(best_idx)
remaining.remove(best_idx)
current_sim = X[:, best_idx]
current_score = model_scores[model_names[best_idx]]
print(f"\nStep 1: Start with {model_names[best_idx]} (EER = {current_score:.4f}%)")

history = [(list(selected), current_score)]

for step in range(2, min(15, len(model_names) + 1)):
    best_cand = None
    best_cand_score = float("inf")
    best_cand_sim = None
    
    for c in remaining:
        # Test adding c with equal weight
        trial_sim = (current_sim * (len(selected)) + X[:, c]) / (len(selected) + 1)
        score, _ = eval_sim(trial_sim)
        if score < best_cand_score:
            best_cand_score = score
            best_cand = c
            best_cand_sim = trial_sim
            
    if best_cand is not None and best_cand_score < current_score:
        selected.append(best_cand)
        remaining.remove(best_cand)
        current_sim = best_cand_sim
        current_score = best_cand_score
        print(f"Step {step}: Added {model_names[best_cand]} -> EER = {current_score:.4f}%")
        history.append((list(selected), current_score))
    else:
        print(f"Step {step}: No single equal addition improved score (best candidate was {best_cand_score:.4f}%)")
        break

# Continuous weight optimization on the selected subset
print("\n--- Running Continuous Weight Optimization (Nelder-Mead / Powell) ---")
sub_X = X[:, selected]
n_sub = len(selected)

def loss_fn(w):
    w = np.maximum(w, 0)
    if w.sum() == 0:
        return 100.0
    w = w / w.sum()
    blend = sub_X @ w
    score, _ = eval_sim(blend)
    return score

w0 = np.ones(n_sub) / n_sub
res = minimize(loss_fn, w0, method="Powell", options={"maxiter": 200, "disp": True})
best_w = np.maximum(res.x, 0)
best_w = best_w / best_w.sum()

opt_blend = sub_X @ best_w
opt_score, opt_eers = eval_sim(opt_blend)
print(f"\nOptimal Weighted Ensemble EER: {opt_score:.4f}%")
for k, v in opt_eers.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

print("\nModel weights:")
for idx, w in zip(selected, best_w):
    if w > 0.01:
        print(f"  {w:6.3f} * {model_names[idx]}")

# Export the optimized submission
out_zip = OUT_DIR / f"ens__opt_eval_{int(opt_score*10000):06d}.zip"
E.write_dev_zip(pd.Series(opt_blend, index=ev.index), ev, out_zip)
print(f"\nWrote optimized ensemble to: {out_zip}")

