"""Test per-track ensemble optimization (separate weights for no_gender and gender tracks)."""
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
names = list(sims.keys())
X = np.column_stack([sims[n] for n in names])

# Separate masks for no_gender and gender tracks
is_ng = (m_ev.track == "no_gender").to_numpy()
is_g = (m_ev.track == "gender").to_numpy()

# 1. Optimize weights on no_gender track
print("--- Optimizing on No-Gender Track ---")
def obj_ng(w):
    w = np.maximum(w, 0)
    if w.sum() == 0:
        return 100.0
    w = w / w.sum()
    blend = X @ w
    # Evaluate only no_gender cells
    eer_en = 100 * calc_eer(cell_subsets[("no_gender", "English")][1], blend[cell_subsets[("no_gender", "English")][0]])
    eer_bn = 100 * calc_eer(cell_subsets[("no_gender", "Bangla")][1], blend[cell_subsets[("no_gender", "Bangla")][0]])
    return 0.5 * (eer_en + eer_bn)

res_ng = minimize(obj_ng, np.ones(len(names)) / len(names), method="Powell", options={"maxiter": 300, "disp": False})
w_ng = np.maximum(res_ng.x, 0)
w_ng = w_ng / w_ng.sum()
blend_ng = X @ w_ng
eer_ng = obj_ng(w_ng)
print(f"Optimal No-Gender EER: {eer_ng:.4f}%")
for n, w in zip(names, w_ng):
    if w > 0.01:
        print(f"  {w:6.3f} * {n}")

# 2. Optimize weights on gender track
print("\n--- Optimizing on Gender Track ---")
def obj_g(w):
    w = np.maximum(w, 0)
    if w.sum() == 0:
        return 100.0
    w = w / w.sum()
    blend = X @ w
    eer_en = 100 * calc_eer(cell_subsets[("gender", "English")][1], blend[cell_subsets[("gender", "English")][0]])
    eer_bn = 100 * calc_eer(cell_subsets[("gender", "Bangla")][1], blend[cell_subsets[("gender", "Bangla")][0]])
    return 0.5 * (eer_en + eer_bn)

res_g = minimize(obj_g, np.ones(len(names)) / len(names), method="Powell", options={"maxiter": 300, "disp": False})
w_g = np.maximum(res_g.x, 0)
w_g = w_g / w_g.sum()
blend_g = X @ w_g
eer_g = obj_g(w_g)
print(f"Optimal Gender EER: {eer_g:.4f}%")
for n, w in zip(names, w_g):
    if w > 0.01:
        print(f"  {w:6.3f} * {n}")

# Combined track blend
final_sim = np.where(is_ng, blend_ng, blend_g)
final_score, final_cells = eval_sim(final_sim)
print(f"\n==========================================")
print(f">>> Combined Per-Track Ensemble EER: {final_score:.4f}% <<<")
print(f"==========================================")
for k, v in final_cells.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

out_zip = ENS_DIR / f"ens__pertrack_opt_{int(final_score*10000):06d}.zip"
E.write_dev_zip(pd.Series(final_sim, index=ev.index), ev, out_zip)
print(f"\nSaved per-track ensemble to: {out_zip}")

