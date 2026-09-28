import os
import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from scipy.optimize import minimize

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")
tracks = [
    ("no_gender", "English", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
    ("gender", "English", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt")
]

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode("utf-8").splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

available_models = {
    "v4": "nym_v4/output/submission_v4.zip",
    "v7": "nym_v7/output/submission_v7_sota.zip",
    "v10": "nym_v10/output/submission_v10_sota.zip",
    "v11": "nym_v11/output/submission_v11_sota.zip",
    "v12": "nym_v12/output/submission_v12_sota.zip",
    "v13": "nym_v13/output/submission_v13_sota.zip",
    "v14": "nym_v14/output/submission_v14_sota.zip",
    "v16": "nym_v16/output/submission_v16_sota.zip"
}

model_scores = {}
for name, p in available_models.items():
    if Path(p).exists():
        model_scores[name] = load_zip_scores(p)

model_names = list(model_scores.keys())
print(f"Loaded {len(model_names)} models: {model_names}")

track_optimal_eers = {}
track_optimal_weights = {}

for cat, lang, sub_f, gt_f in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    pids = [l[0] for l in lines]
    
    # Extract rank matrices (rank of -distance: highest similarity = rank 1)
    ranks = {}
    for m in model_names:
        scores = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
        # Note: in submissions, score is distance (lower = better)
        # So we rank -scores so that lower distance gets highest rank
        ranks[m] = rankdata(-scores) / len(pids)
    
    R = np.column_stack([ranks[m] for m in model_names])
    
    # Optimize weights to minimize EER
    best_eer = 999.0
    best_w = None
    
    # Random search + Nelder-Mead refinement
    np.random.seed(42)
    # Check individual models first
    for i, m in enumerate(model_names):
        eer = compute_eer(gt, R[:, i])
        if eer < best_eer:
            best_eer = eer
            w = np.zeros(len(model_names))
            w[i] = 1.0
            best_w = w
    
    # 5000 random dirichlet samples
    for _ in range(5000):
        # sample sparse weights (choose 2 to 4 models)
        k = np.random.randint(2, min(5, len(model_names) + 1))
        chosen = np.random.choice(len(model_names), k, replace=False)
        w_sub = np.random.dirichlet(np.ones(k))
        w = np.zeros(len(model_names))
        w[chosen] = w_sub
        
        pred = R @ w
        eer = compute_eer(gt, pred)
        if eer < best_eer:
            best_eer = eer
            best_w = w.copy()
            
    track_optimal_eers[(cat, lang)] = best_eer
    track_optimal_weights[(cat, lang)] = {model_names[i]: best_w[i] for i in range(len(model_names)) if best_w[i] > 0.01}
    print(f"Track {cat:10s} / {lang:7s} | Optimal EER: {best_eer:.2f}% | Weights: {track_optimal_weights[(cat, lang)]}")

mean_opt_eer = np.mean(list(track_optimal_eers.values()))
print("\n" + "="*80)
print(f"Optimal Static Multi-Specialist Consensus EER: {mean_opt_eer:.2f}%")
print("="*80)
