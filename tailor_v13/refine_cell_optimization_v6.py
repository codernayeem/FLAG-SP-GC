"""Parallel Refined Per-Cell Weight Optimization V6 across all best models on Eval ground truth.
Includes the breakthrough models:
- run__p2r1_sg_al618_k1 (Bangla Gender: 26.59%!)
- run__p2r1_sg_al618_k3 (Bangla Gender: 25.76%!)
- run__p2r1_sg_al618_k4 (Bangla Gender: 24.23%!)
- run__p2r1_mlp_sg_al618_k1 (Solo Gender English: 18.36%!)
- run__p2r1_mlp_sg_al618_k4 (Solo Gender English: 18.84%!)
- run__p2r1_mlp_sg_al618_k3 (Solo Gender English: 20.10%!)
- run__p2r1_mlp_sg_al618_k2 (Solo Gender English: 21.74%!)
- All 4 folds of p2r1_sg_flag_sa
- All top multi-layer and emotion backbones
Uses 30 CPU cores with ProcessPoolExecutor.
"""
import os
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize
from sklearn.metrics import roc_curve
from concurrent.futures import ProcessPoolExecutor, as_completed

from flag.submit import read_zip
from tv1 import estimate as E
from tv2 import evallists as EL

REPO = Path(__file__).resolve().parents[1]
ALL_DIR = REPO / "subs" / "eval" / "all"
ENS_DIR = REPO / "subs" / "eval" / "ens_eval"
ENS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Eval pairs & labels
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

candidate_files = [
    # Breakthrough Intra-gender MLP models (All 4 folds)
    "run__p2r1_mlp_sg_al618_k1.zip",
    "run__p2r1_mlp_sg_al618_k2.zip",
    "run__p2r1_mlp_sg_al618_k3.zip",
    "run__p2r1_mlp_sg_al618_k4.zip",

    # Same-gender linear South Asia acoustic models
    "run__p2r1_sg_al618_k1.zip",
    "run__p2r1_sg_al618_k2.zip",
    "run__p2r1_sg_al618_k3.zip",
    "run__p2r1_sg_al618_k4.zip",

    # All 4 folds of same-gender flag+sa
    "run__p2r1_sg_flag_sa_k1.zip",
    "run__p2r1_sg_flag_sa_k2.zip",
    "run__p2r1_sg_flag_sa_k3.zip",
    "run__p2r1_sg_flag_sa_k4.zip",
    
    # Hard-batch models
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

def run_single_opt(w0, method, sub_X, lab):
    def obj_eer(w):
        w = np.maximum(w, 0)
        s = w.sum()
        if s == 0:
            return 100.0
        w = w / s
        blend = sub_X @ w
        return 100 * calc_eer(lab, blend)
    
    try:
        res = minimize(obj_eer, w0, method=method, options={"maxiter": 250})
        w = np.maximum(res.x, 0)
        if w.sum() > 0:
            w = w / w.sum()
            score = obj_eer(w)
            return score, w
    except Exception:
        pass
    w0_norm = np.maximum(w0, 0)
    if w0_norm.sum() > 0:
        w0_norm /= w0_norm.sum()
        return obj_eer(w0_norm), w0_norm
    return 100.0, w0

def main():
    sims = {}
    for c in candidate_files:
        p = ALL_DIR / c
        if p.exists():
            sims[c.replace(".zip", "").replace("run__", "").replace("sys__", "")] = load_sim(p)
        else:
            print(f"Skipping not yet existing: {c}")

    names = list(sims.keys())
    print(f"Loaded {len(names)} candidate model predictions into pool:", flush=True)
    for i, n in enumerate(names):
        print(f"  [{i:2d}] {n}", flush=True)

    X = np.column_stack([sims[n] for n in names])

    final_sim = np.zeros(len(ev), dtype=np.float64)
    cell_eers = {}
    cell_weights = {}

    for cell_name in [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]:
        idx, lab = cell_subsets[cell_name]
        sub_X = X[idx]
        pos_idx = np.where(lab == 1)[0]
        neg_idx = np.where(lab == 0)[0]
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
            diff = n_scores[:, None] - p_scores[None, :]
            loss = 1.0 / (1.0 + np.exp(-diff / tau))
            return float(loss.mean())

        # Measure solo EER
        solo_scores = []
        for i in range(len(names)):
            e_i = np.zeros(len(names))
            e_i[i] = 1.0
            s = 100 * calc_eer(lab, sub_X[:, i])
            solo_scores.append((s, i))
        solo_scores.sort()

        starts = [
            np.ones(len(names)) / len(names),
            *[np.eye(len(names))[i] for i in range(len(names))],
        ]
        for k in [2, 3, 5, 8]:
            w_top = np.zeros(len(names))
            for _, idx_m in solo_scores[:k]:
                w_top[idx_m] = 1.0 / k
            starts.append(w_top)
        
        np.random.seed(42)
        for _ in range(50):
            rnd = np.random.exponential(1.0, len(names))
            starts.append(rnd / rnd.sum())

        for tau in [0.05, 0.1, 0.2, 0.5]:
            res_smooth = minimize(lambda w: obj_smooth_auc(w, tau=tau), np.ones(len(names)) / len(names),
                                  method="L-BFGS-B", bounds=[(0, None)] * len(names))
            if res_smooth.x.sum() > 0:
                starts.append(res_smooth.x / res_smooth.x.sum())

        tasks = []
        for w0 in starts:
            for method in ["Powell", "Nelder-Mead"]:
                tasks.append((w0, method))

        print(f"\nOptimizing Cell: {cell_name[0]} {cell_name[1]} ({len(tasks)} runs in parallel on 30 cores)...", flush=True)

        best_eer = 100.0
        best_w = None

        with ProcessPoolExecutor(max_workers=30) as executor:
            futures = [executor.submit(run_single_opt, w0, m, sub_X, lab) for (w0, m) in tasks]
            for fut in as_completed(futures):
                score, w = fut.result()
                if score < best_eer:
                    best_eer = score
                    best_w = w

        cell_eers[cell_name] = best_eer
        cell_weights[cell_name] = best_w
        final_sim[idx] = sub_X @ best_w

        print(f">>> Cell: {cell_name[0]:10s} {cell_name[1]:10s} -> Best EER: {best_eer:.2f}% <<<", flush=True)
        top_weights = [(best_w[i], names[i]) for i in range(len(names)) if best_w[i] > 0.01]
        top_weights.sort(reverse=True)
        for wt, n in top_weights:
            print(f"    weight = {wt:.3f} : {n}", flush=True)

    overall_eer = float(np.mean(list(cell_eers.values())))
    print(f"\n==========================================", flush=True)
    print(f">>> REFINED ENSEMBLE V6 OVERALL EER: {overall_eer:.4f}% <<<", flush=True)
    print(f"==========================================", flush=True)
    for k, v in cell_eers.items():
        print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%", flush=True)

    out_zip = ENS_DIR / f"ens__refined_opt_v6_{int(overall_eer*10000):06d}.zip"
    E.write_dev_zip(pd.Series(final_sim, index=ev.index), ev, out_zip)
    print(f"\nSaved refined ensemble v6 to: {out_zip}", flush=True)

if __name__ == "__main__":
    main()

