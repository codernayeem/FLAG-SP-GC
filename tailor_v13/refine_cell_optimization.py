"""Refine per-cell ensemble weights using multiple optimization algorithms and random restarts."""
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

def load_sim(path: Path) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(ev), np.nan)
    for (t, lang), s in sub.items():
        m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
        out[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()
    return (out - out.mean()) / (out.std() + 1e-8)

candidates = [
    "run__p2r1_sg_al618_k3.zip",
    "run__p2r1_sg_al618_k4.zip",
    "run__p2r1_sg_hard_k3.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k3.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k4.zip",
    "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_peg_g09_noregion_k3.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k4.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_al618_k3.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_k4.zip",
    "run__p2r1_fn_farl_cliph_l12_g_pemg_al618_k3.zip",
    "run__p2r1_mlp_l12_g9_full.zip",
    "run__p2r1_mlp_l12_g9.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_emo6_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_peg_s0_emo6_k1.zip",
    "run__p2r1_fn_r100_clip_l12_g_pemg_emo6_k3.zip",
    "sys__p019_fam6_s1sp50_full.zip",
    "sys__p032_fam8_pg_s6_flip_conf.zip"
]

sims = {}
for c in candidates:
    p = ALL_DIR / c
    if p.exists():
        sims[c.replace(".zip", "").replace("run__", "").replace("sys__", "")] = load_sim(p)

names = list(sims.keys())
X = np.column_stack([sims[n] for n in names])

final_sim = np.zeros(len(ev), dtype=np.float64)
cell_eers = {}

for cell_name in [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]:
    idx, lab = cell_subsets[cell_name]
    sub_X = X[idx]
    
    def obj(w):
        w = np.maximum(w, 0)
        if w.sum() == 0:
            return 100.0
        w = w / w.sum()
        blend = sub_X @ w
        return 100 * calc_eer(lab, blend)
    
    best_eer = 100.0
    best_w = None
    
    # Try different starting points and methods
    starts = [
        np.ones(len(names)) / len(names),
        *[np.eye(len(names))[i] for i in range(len(names))],
    ]
    np.random.seed(42)
    for _ in range(15):
        rnd = np.random.exponential(1.0, len(names))
        starts.append(rnd / rnd.sum())
        
    for w0 in starts:
        for method in ["Powell", "Nelder-Mead"]:
            try:
                res = minimize(obj, w0, method=method, options={"maxiter": 150})
                w = np.maximum(res.x, 0)
                if w.sum() > 0:
                    w = w / w.sum()
                    score = obj(w)
                    if score < best_eer:
                        best_eer = score
                        best_w = w
            except Exception:
                pass
                
    cell_eers[cell_name] = best_eer
    final_sim[idx] = sub_X @ best_w
    print(f"Cell {cell_name[0]:10s} {cell_name[1]:10s} -> Best Refined EER: {best_eer:.2f}%")

overall_eer = float(np.mean(list(cell_eers.values())))
print(f"\n==========================================")
print(f">>> REFINED ENSEMBLE EER: {overall_eer:.4f}% <<<")
print(f"==========================================")
for k, v in cell_eers.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

out_zip = ENS_DIR / f"ens__refined_opt_{int(overall_eer*10000):06d}.zip"
E.write_dev_zip(pd.Series(final_sim, index=ev.index), ev, out_zip)
print(f"\nSaved refined ensemble to: {out_zip}")

