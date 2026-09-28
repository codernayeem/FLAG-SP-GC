import os
import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from scipy.optimize import minimize, differential_evolution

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

model_scores = {name: load_zip_scores(p) for name, p in available_models.items()}
model_names = list(model_scores.keys())

print("=" * 80)
print(f"BENCHMARKING ADVANCED FUSION SCHEMES ACROSS {len(model_names)} SPECIALISTS")
print("=" * 80)

# We will test 3 Fusion Paradigms:
# 1. Linear Rank Fusion: sum(w_m * rank_m)
# 2. Reciprocal Rank Fusion (RRF): sum(w_m / (k0 + rank_m))
# 3. Power-Scaled Rank Fusion: sum(w_m * (rank_m ** alpha_m))

fusion_results = {}

for mode in ["Linear_Rank", "RRF_60", "Power_Rank"]:
    print(f"\n--- Testing Fusion Paradigm: {mode} ---")
    track_eers = {}
    track_details = {}
    
    for cat, lang, sub_f, gt_f in tracks:
        with open(gt_base / gt_f) as fp:
            lines = [l.strip().split() for l in fp if l.strip()]
        gt = np.array([int(l[1]) for l in lines])
        pids = [l[0] for l in lines]
        N = len(pids)
        
        # Raw normalized ranks (1 = highest match, N = lowest match)
        # Note: in submissions, lower distance = higher match.
        # So rank 1 corresponds to smallest distance.
        raw_ranks = []
        for m in model_names:
            dists = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
            r = rankdata(dists) # 1 = lowest distance (best match)
            raw_ranks.append(r)
        raw_ranks = np.array(raw_ranks) # [M, N]
        
        if mode == "Linear_Rank":
            # For linear rank, lower blended rank = better match, so score for EER is -blended_rank
            def loss(weights):
                w = np.array(weights)
                w = w / (np.sum(w) + 1e-12)
                blended = np.tensordot(w, raw_ranks, axes=(0, 0)) # [N]
                return compute_eer(gt, -blended)
                
            res = differential_evolution(
                loss,
                bounds=[(0, 1) for _ in model_names],
                seed=42,
                maxiter=50,
                popsize=15,
                tol=1e-3
            )
            best_eer = res.fun
            w = res.x / np.sum(res.x)
            active_w = {model_names[i]: float(w[i]) for i in range(len(model_names)) if w[i] > 0.02}
            
        elif mode == "RRF_60":
            # RRF: score = sum(w_m / (60 + rank_m)). Higher score = better match!
            rrf_features = 1.0 / (60.0 + raw_ranks) # [M, N]
            def loss(weights):
                w = np.array(weights)
                w = w / (np.sum(w) + 1e-12)
                blended = np.tensordot(w, rrf_features, axes=(0, 0))
                return compute_eer(gt, blended)
                
            res = differential_evolution(
                loss,
                bounds=[(0, 1) for _ in model_names],
                seed=42,
                maxiter=50,
                popsize=15,
                tol=1e-3
            )
            best_eer = res.fun
            w = res.x / np.sum(res.x)
            active_w = {model_names[i]: float(w[i]) for i in range(len(model_names)) if w[i] > 0.02}

        elif mode == "Power_Rank":
            # Power Rank: score = - sum(w_m * (rank_m / N)^p)
            def loss(params):
                weights = params[:len(model_names)]
                p = params[-1]
                w = np.array(weights)
                w = w / (np.sum(w) + 1e-12)
                p_ranks = (raw_ranks / N) ** p
                blended = np.tensordot(w, p_ranks, axes=(0, 0))
                return compute_eer(gt, -blended)
                
            bounds = [(0, 1) for _ in model_names] + [(0.2, 3.0)]
            res = differential_evolution(
                loss,
                bounds=bounds,
                seed=42,
                maxiter=50,
                popsize=15,
                tol=1e-3
            )
            best_eer = res.fun
            w = res.x[:len(model_names)] / np.sum(res.x[:len(model_names)])
            best_p = res.x[-1]
            active_w = {model_names[i]: float(w[i]) for i in range(len(model_names)) if w[i] > 0.02}
            active_w["power"] = float(best_p)

        track_eers[(cat, lang)] = best_eer
        track_details[(cat, lang)] = active_w
        print(f"  {cat:10s} / {lang:7s}: EER = {best_eer:.2f}% | Config: {active_w}")
        
    mean_eer = np.mean(list(track_eers.values()))
    fusion_results[mode] = (mean_eer, track_eers, track_details)
    print(f"[*] Mean Dev EER for {mode}: {mean_eer:.2f}%")

print("\n" + "=" * 80)
print("FUSION COMPARISON SUMMARY")
print("=" * 80)
for mode, (m_eer, t_eers, _) in fusion_results.items():
    print(f"  {mode:<15}: Overall Mean EER = {m_eer:.2f}% | EN_NG: {t_eers[('no_gender', 'English')]:.2f}% | BN_NG: {t_eers[('no_gender', 'Bangla')]:.2f}% | EN_G: {t_eers[('gender', 'English')]:.2f}% | BN_G: {t_eers[('gender', 'Bangla')]:.2f}%")
print("=" * 80)
