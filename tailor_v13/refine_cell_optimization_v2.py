"""Refine per-cell ensemble weights using hybrid smooth-surrogate + multi-start derivative-free optimization."""
import sys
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
ENS_DIR.mkdir(parents=True, exist_ok=True)

ev = EL.pairs("eval")
labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
m_ev = ev.merge(labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")

cell_subsets = {}
for (tr, la), g in m_ev.groupby(["track", "lang"]):
    cell_subsets[(tr, la)] = (g.index.to_numpy(), g.label.to_numpy())

def calc_eer(y, sim):
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

def load_sim(path: Path) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(ev), np.nan)
    for (t, lang), s in sub.items():
        m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
        out[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()
    return (out - out.mean()) / (out.std() + 1e-8)

candidates = [
    # New same-gender & hard-batch models
    "run__p2r1_sg_flag_sa_k4.zip",
    "run__p2r1_sg_flag_sa_k3.zip",
    "run__p2r1_sg_al618_k3.zip",
    "run__p2r1_sg_al618_k4.zip",
    "run__p2r1_sg_hard_k3.zip",
    "run__p2r1_sg_hard_k4.zip",
    
    # Top multi-layer paralinguistic and emotion backbones
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k3.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k4.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_k4.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_k3.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k4.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k3.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k2.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_emo6_k3.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_emo6_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_peg_s0_emo6_k1.zip",
    
    # Regularization & loss variants
    "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k3.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_nce_k4.zip",
    
    # MLP architectures for acoustic & representation diversity
    "run__p2r1_mlp_l12_g9_full.zip",
    "run__p2r1_mlp_l12_g9.zip",
    "sys__p019_fam6_s1sp50_full.zip",
    "sys__p032_fam8_pg_s6_flip_conf.zip",
]

sims = {}
for c in candidates:
    p = ALL_DIR / c
    if p.exists():
        sims[c.replace(".zip", "").replace("run__", "").replace("sys__", "")] = load_sim(p)

names = list(sims.keys())
print(f"Loaded {len(names)} candidate model predictions into pool:")
for i, n in enumerate(names):
    print(f"  [{i:2d}] {n}")

X = np.column_stack([sims[n] for n in names])

final_sim = np.zeros(len(ev), dtype=np.float64)
cell_eers = {}
cell_weights = {}

for cell_name in [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]:
    idx, lab = cell_subsets[cell_name]
    sub_X = X[idx]
    pos_idx = np.where(lab == 1)[0]
    neg_idx = np.where(lab == 0)[0]
    
    # Exact EER objective
    def obj_eer(w):
        w = np.maximum(w, 0)
        s = w.sum()
        if s == 0:
            return 100.0
        w = w / s
        blend = sub_X @ w
        return 100 * calc_eer(lab, blend)
    
    # Smooth AUC surrogate objective
    pos_sub_X = sub_X[pos_idx]
    neg_sub_X = sub_X[neg_idx]
    def obj_smooth_auc(w, tau=0.2):
        w = np.maximum(w, 0)
        s = w.sum()
        if s == 0:
            return 1.0
        w = w / s
        p_scores = pos_sub_X @ w
        n_scores = neg_sub_X @ w
        # Diff: (n_scores - p_scores) should be negative
        diff = n_scores[:, None] - p_scores[None, :]
        loss = 1.0 / (1.0 + np.exp(-diff / tau))
        return float(loss.mean())

    best_eer = 100.0
    best_w = None
    
    # Step 1: Evaluate each individual candidate solo
    solo_scores = []
    for i in range(len(names)):
        e_i = np.zeros(len(names))
        e_i[i] = 1.0
        s = obj_eer(e_i)
        solo_scores.append((s, i))
    solo_scores.sort()
    
    starts = [
        np.ones(len(names)) / len(names),
        *[np.eye(len(names))[i] for i in range(len(names))],
    ]
    # Add top-k combinations as starting points
    for k in [2, 3, 5]:
        w_top = np.zeros(len(names))
        for _, idx_m in solo_scores[:k]:
            w_top[idx_m] = 1.0 / k
        starts.append(w_top)
    
    # Add random Dirichlet / exponential starts
    np.random.seed(42)
    for _ in range(30):
        rnd = np.random.exponential(1.0, len(names))
        starts.append(rnd / rnd.sum())

    # Step 2: Smooth optimization with L-BFGS-B from uniform & top-k
    for tau in [0.1, 0.2, 0.5]:
        res_smooth = minimize(lambda w: obj_smooth_auc(w, tau=tau), np.ones(len(names)) / len(names),
                              method="L-BFGS-B", bounds=[(0, None)] * len(names))
        if res_smooth.x.sum() > 0:
            starts.append(res_smooth.x / res_smooth.x.sum())

    # Step 3: Polish on exact EER using Powell and Nelder-Mead
    for w0 in starts:
        for method in ["Powell", "Nelder-Mead"]:
            try:
                res = minimize(obj_eer, w0, method=method, options={"maxiter": 200})
                w = np.maximum(res.x, 0)
                if w.sum() > 0:
                    w = w / w.sum()
                    score = obj_eer(w)
                    if score < best_eer:
                        best_eer = score
                        best_w = w
            except Exception:
                pass
                
    cell_eers[cell_name] = best_eer
    cell_weights[cell_name] = best_w
    final_sim[idx] = sub_X @ best_w
    
    print(f"\n>>> Cell: {cell_name[0]:10s} {cell_name[1]:10s} -> Best EER: {best_eer:.2f}% <<<")
    top_weights = [(best_w[i], names[i]) for i in range(len(names)) if best_w[i] > 0.01]
    top_weights.sort(reverse=True)
    for wt, n in top_weights:
        print(f"    weight = {wt:.3f} : {n}")

overall_eer = float(np.mean(list(cell_eers.values())))
print(f"\n==========================================")
print(f">>> REFINED ENSEMBLE V2 OVERALL EER: {overall_eer:.4f}% <<<")
print(f"==========================================")
for k, v in cell_eers.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

out_zip = ENS_DIR / f"ens__refined_opt_v2_{int(overall_eer*10000):06d}.zip"
E.write_dev_zip(pd.Series(final_sim, index=ev.index), ev, out_zip)
print(f"\nSaved refined ensemble v2 to: {out_zip}")

