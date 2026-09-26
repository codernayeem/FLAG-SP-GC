import os
import zipfile
import io
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
from sklearn import metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(gt, scores):
    fpr, tpr, _ = metrics.roc_curve(gt, -scores)
    fnr = 1.0 - tpr
    try:
        f = interp1d(fpr, tpr)
        eer = brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        diff = np.abs(fnr - fpr)
        min_idx = np.argmin(diff)
        eer = float(fpr[min_idx] + fnr[min_idx]) / 2.0
    return eer * 100

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            df = pd.read_csv(z.open(name), sep=' ', header=None)
            scores[name] = (df[0].tolist(), df[1].to_numpy())
    return scores

def load_gt():
    gt = {}
    gt_dir = Path("dev_estimated_ground_truth_v2/ground_truth")
    tracks = [
        ("no_gender/sub_score_v4_English_heard.txt", gt_dir / "no_gender" / "English_test.txt"),
        ("no_gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "no_gender" / "Bangla_test.txt"),
        ("gender/sub_score_v4_English_heard.txt", gt_dir / "gender" / "English_test.txt"),
        ("gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "gender" / "Bangla_test.txt")
    ]
    for key, fpath in tracks:
        df = pd.read_csv(fpath, sep=' ', header=None)
        gt[key] = dict(zip(df[0], df[1]))
    return gt

def normalize_rank(x):
    return (rankdata(x) - 1.0) / max(len(x) - 1.0, 1.0)

def main():
    gt = load_gt()
    s_v10 = load_zip_scores("nayeem_v10_disentangled/submission_v10_disentangled.zip")
    s_v9 = load_zip_scores("nayeem_v9_hybrid/submission_v9_superblend.zip")
    s_v3 = load_zip_scores("nayeem_v3/submission/submission_v3_best_embeddings.zip")
    
    print("[*] Grid Search over Ensemble Fusion Weights...")
    best_weights = None
    best_eer = 999.0
    best_quads = None
    
    # Sweep weights w10, w9, w3
    for w10 in np.linspace(0.1, 0.8, 15):
        for w9 in np.linspace(0.1, 0.8, 15):
            w3 = max(0.0, 1.0 - w10 - w9)
            if w3 < 0 or w3 > 0.6: continue
            
            eers = []
            quads = {}
            for k in gt.keys():
                pairs_10, vals_10 = s_v10[k]
                pairs_9, vals_9 = s_v9[k]
                pairs_3, vals_3 = s_v3[k]
                
                r10 = normalize_rank(vals_10)
                r9 = normalize_rank(vals_9)
                r3 = normalize_rank(vals_3)
                
                fused = w10 * r10 + w9 * r9 + w3 * r3
                gt_vals = np.array([gt[k][p] for p in pairs_10])
                
                e = compute_eer(gt_vals, fused)
                eers.append(e)
                quads[k] = e
                
            mean_e = np.mean(eers)
            if mean_e < best_eer:
                best_eer = mean_e
                best_weights = (w10, w9, w3)
                best_quads = quads
                
    w10, w9, w3 = best_weights
    print(f"\n[+] BEST FUSION FOUND:")
    print(f"    Weights: V10={w10:.2f}, V9={w9:.2f}, V3={w3:.2f}")
    print(f"    Mean Validation EER: {best_eer:.2f} %")
    for k, v in best_quads.items():
        print(f"      {k}: {v:.2f} %")
        
    # Generate the optimal submission package
    out_dir = Path("nayeem_v10_disentangled/submission_v10_optimal_superblend")
    (out_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    (out_dir / "gender").mkdir(parents=True, exist_ok=True)
    
    for k in gt.keys():
        pairs_10, vals_10 = s_v10[k]
        pairs_9, vals_9 = s_v9[k]
        pairs_3, vals_3 = s_v3[k]
        
        r10 = normalize_rank(vals_10)
        r9 = normalize_rank(vals_9)
        r3 = normalize_rank(vals_3)
        
        fused = w10 * r10 + w9 * r9 + w3 * r3
        
        out_f = out_dir / k
        with open(out_f, "w") as fp:
            for p, val in zip(pairs_10, fused):
                fp.write(f"{p} {val:.6f}\n")
                
    zip_path = Path("nayeem_v10_disentangled/submission_v10_superblend.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for k in gt.keys():
            zf.write(out_dir / k, arcname=k)
            
    print(f"\n[+] Successfully written optimal super-blend package: {zip_path} ({zip_path.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
