import os, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from scipy.optimize import differential_evolution

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")

available_models = {
    "v1": "nym_v1/output/submission_v1.zip",
    "v2": "nym_v2/output/submission_v2.zip",
    "v4": "nym_v4/output/submission_v4.zip",
    "v6": "nym_v6/output/submission_v6_sota.zip",
    "v7": "nym_v7/output/submission_v7_sota.zip",
    "v8": "nym_v8/output/submission_v8_sota.zip",
    "v10": "nym_v10/output/submission_v10_sota.zip",
    "v11": "nym_v11/output/submission_v11_sota.zip",
    "v12": "nym_v12/output/submission_v12_sota.zip",
    "v13": "nym_v13/output/submission_v13_sota.zip",
    "v14": "nym_v14/output/submission_v14_sota.zip",
    "v16": "nym_v16/output/submission_v16_sota.zip"
}

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode("utf-8").splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

model_scores = {name: load_zip_scores(p) for name, p in available_models.items() if Path(p).exists()}
model_names = list(model_scores.keys())

print(f"Loaded {len(model_names)} models for deep gender optimization: {model_names}")

gender_tracks = [
    ("gender", "English", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt")
]

for cat, lang, sub_f, gt_f in gender_tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    pids = [l[0] for l in lines]
    N = len(pids)
    
    raw_ranks = []
    for m in model_names:
        dists = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
        r = rankdata(dists) / N # normalized rank in [0, 1]
        raw_ranks.append(r)
    raw_ranks = np.array(raw_ranks) # [M, N]
    
    # 1. Linear Rank
    def loss_linear(w):
        w = np.array(w)
        w = w / (np.sum(w) + 1e-12)
        blended = np.tensordot(w, raw_ranks, axes=(0, 0))
        return compute_eer(gt, -blended)
        
    res_linear = differential_evolution(
        loss_linear,
        bounds=[(0, 1) for _ in model_names],
        seed=42,
        maxiter=100,
        popsize=20,
        tol=1e-4
    )
    w_lin = res_linear.x / np.sum(res_linear.x)
    active_lin = {model_names[i]: float(w_lin[i]) for i in range(len(model_names)) if w_lin[i] > 0.01}
    print(f"\n[{cat} / {lang}] Best Linear Rank EER: {res_linear.fun:.2f}%")
    print(f"   Weights: {active_lin}")

    # 2. Non-linear Quantile / Power Rank
    def loss_power(params):
        w = params[:len(model_names)]
        p = params[-1]
        w = np.array(w)
        w = w / (np.sum(w) + 1e-12)
        p_ranks = raw_ranks ** p
        blended = np.tensordot(w, p_ranks, axes=(0, 0))
        return compute_eer(gt, -blended)
        
    bounds = [(0, 1) for _ in model_names] + [(0.1, 4.0)]
    res_power = differential_evolution(
        loss_power,
        bounds=bounds,
        seed=42,
        maxiter=100,
        popsize=20,
        tol=1e-4
    )
    w_pow = res_power.x[:len(model_names)] / np.sum(res_power.x[:len(model_names)])
    best_p = res_power.x[-1]
    active_pow = {model_names[i]: float(w_pow[i]) for i in range(len(model_names)) if w_pow[i] > 0.01}
    active_pow["power"] = float(best_p)
    print(f"[{cat} / {lang}] Best Power Rank EER: {res_power.fun:.2f}%")
    print(f"   Config: {active_pow}")
