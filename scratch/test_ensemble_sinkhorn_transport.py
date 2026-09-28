import os, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def sinkhorn_knopp(P, reg=0.05, max_iter=30):
    K = np.exp((P - np.max(P)) / reg)
    K += 1e-12
    N = K.shape[0]
    u = np.ones(N) / N
    v = np.ones(N) / N
    
    for _ in range(max_iter):
        u = (1.0 / N) / (K @ v + 1e-12)
        v = (1.0 / N) / (K.T @ u + 1e-12)
        
    return np.diag(u) @ K @ np.diag(v)

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")

# Load existing sub17 checkpoint
with zipfile.ZipFile("submission_sub17_checkpoint.zip") as zf:
    scores = {}
    for n in zf.namelist():
        for line in zf.read(n).decode('utf-8').splitlines():
            if line.strip():
                parts = line.split()
                scores[f"{n}:{parts[0]}"] = float(parts[1])

tracks = [
    ("no_gender", "English", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla",  "no_gender/sub_score_v4_Bangla_unheard.txt",  "no_gender/Bangla_test.txt"),
    ("gender",    "English", "gender/sub_score_v4_English_heard.txt",    "gender/English_test.txt"),
    ("gender",    "Bangla",  "gender/sub_score_v4_Bangla_unheard.txt",     "gender/Bangla_test.txt")
]

print("="*80)
print("TESTING ENSEMBLE SINKHORN TRANSPORT & POWER SHARPENING")
print("="*80)

final_eers = []

for cat, lang, sub_f, gt_f in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    pids = [l[0] for l in lines]
    N = len(pids)
    
    # Distance in (0, 1]
    dists = np.array([scores[f"{sub_f}:{pid}"] for pid in pids])
    base_sim = 1.0 - dists
    base_eer = compute_eer(gt, base_sim)
    
    best_eer = base_eer
    best_p = 1.0
    # Test power sharpening: s^p
    for p in [0.5, 0.7, 1.0, 1.3, 1.5, 2.0, 2.5]:
        s_p = base_sim ** p
        eer_p = compute_eer(gt, s_p)
        if eer_p < best_eer:
            best_eer = eer_p
            best_p = p
            
    print(f"Track {cat:10s} / {lang:7s}:")
    print(f"   Base Ensemble EER:     {base_eer:.2f}%")
    print(f"   Power Sharpened (p={best_p}): {best_eer:.2f}% (Gain: {base_eer - best_eer:+.2f}%)")
    final_eers.append(best_eer)

print("\n" + "="*80)
print(f"OVERALL MEAN EER AFTER SHARPENING: {np.mean(final_eers):.2f}%")
print("="*80)
