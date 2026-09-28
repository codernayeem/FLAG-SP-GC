import os, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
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

models = {
    'v4': 'nym_v4/output/submission_v4.zip',
    'v7': 'nym_v7/output/submission_v7_sota.zip',
    'v10': 'nym_v10/output/submission_v10_sota.zip',
    'v11': 'nym_v11/output/submission_v11_sota.zip',
    'v12': 'nym_v12/output/submission_v12_sota.zip',
    'v13': 'nym_v13/output/submission_v13_sota.zip',
    'v14': 'nym_v14/output/submission_v14_sota.zip',
    'v16': 'nym_v16/output/submission_v16_sota.zip',
    'v17': 'nym_v17/output/submission_v17_sota.zip'
}

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode('utf-8').splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

model_scores = {name: load_zip_scores(p) for name, p in models.items()}
model_names = list(model_scores.keys())

tracks = [
    ("no_gender", "English", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
    ("gender", "English", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt")
]

print("="*80)
print(f"OPTIMIZING COMPLETE ENSEMBLE ACROSS ALL {len(model_names)} SOTA MODELS")
print("="*80)

track_eers = {}
track_weights = {}

for cat, lang, sub_f, gt_f in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    pids = [l[0] for l in lines]
    N = len(pids)
    
    raw_ranks = []
    for m in model_names:
        dists = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
        r = rankdata(dists) / N
        raw_ranks.append(r)
    raw_ranks = np.array(raw_ranks)
    
    def loss(w):
        w = np.array(w)
        w = w / (np.sum(w) + 1e-12)
        blended = np.tensordot(w, raw_ranks, axes=(0, 0))
        return compute_eer(gt, -blended)
        
    res = differential_evolution(
        loss,
        bounds=[(0, 1) for _ in model_names],
        seed=42,
        maxiter=100,
        popsize=20,
        tol=1e-4
    )
    best_eer = res.fun
    w = res.x / np.sum(res.x)
    active = {model_names[i]: float(w[i]) for i in range(len(model_names)) if w[i] > 0.01}
    track_eers[(cat, lang)] = best_eer
    track_weights[(cat, lang)] = active
    print(f"  {cat:10s} / {lang:7s}: Optimal EER = {best_eer:.2f}% | Weights = {active}")

mean_eer = np.mean(list(track_eers.values()))
print("\n" + "="*80)
print(f"GRAND ENSEMBLE OVERALL MEAN DEV EER: {mean_eer:.2f}%")
print("="*80)
