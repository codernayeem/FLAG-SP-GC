import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

# Verified CodaBench Submissions (Real Dev EER per cell)
# Order: [no_gender_English, no_gender_Bangla, gender_English, gender_Bangla]
KNOWN_BENCHMARKS = [
    {
        "name": "nayeem_v1 (Baseline)",
        "sub_path": "nayeem_v1/submission/submission.zip",
        "real": [32.54, 38.12, 32.99, 44.01],
        "real_avg": 36.92
    },
    {
        "name": "skt_p003 (SKT-V2)",
        "sub_path": "skt_v2/submission/submission_v2_pertrack_composite.zip",
        "real": [25.99, 30.58, 32.18, 40.05],
        "real_avg": 32.20
    },
    {
        "name": "nayeem_v8 (DualAudio SOTA)",
        "sub_path": "nayeem_v8_sota_submission/submission_v6_sota.zip",
        "real": [25.20, 28.59, 31.77, 38.83],
        "real_avg": 31.10
    },
    {
        "name": "nayeem_v3 (3-Seed Ensemble)",
        "sub_path": "nayeem_v3/submission/submission_v3_best_embeddings.zip",
        "real": [24.21, 29.02, 31.36, 39.65],
        "real_avg": 31.06
    },
    {
        "name": "skt_p005 (SKT-V3 TierA)",
        "sub_path": "skt_v3/submission/submission_v3_tierA.zip",
        "real": [28.57, 25.60, 29.74, 35.97],
        "real_avg": 29.97
    },
    {
        "name": "nayeem_v9 (Super-Blend)",
        "sub_path": "nayeem_v9_hybrid/submission_v9_superblend.zip",
        "real": [20.44, 26.03, 29.74, 38.28],
        "real_avg": 28.62
    },
    {
        "name": "nayeem_v10 (Super-Blend)",
        "sub_path": "nayeem_v10_disentangled/submission_v10_superblend.zip",
        "real": [20.63, 26.17, 29.53, 37.47],
        "real_avg": 28.45
    },
    {
        "name": "skt_p006 (Team Fusion)",
        "sub_path": "skt_v3/submission/submission_v3_team_fusion.zip",
        "real": [21.73, 25.46, 27.70, 35.83],
        "real_avg": 27.68
    }
]

def compute_eer(gt, scores):
    gt = np.asarray(gt, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, _ = metrics.roc_curve(gt, -scores)
    fnr = 1.0 - tpr
    try:
        f = interp1d(fpr, tpr)
        eer = brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        diff = np.abs(fnr - fpr)
        min_idx = np.argmin(diff)
        eer = float(fpr[min_idx] + fnr[min_idx]) / 2.0
    return eer * 100.0

def load_submission_dict(target_path, member):
    target = Path(target_path)
    res = {}
    if target.is_file() and target.suffix == ".zip":
        with zipfile.ZipFile(target) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"Missing {member} in {target}")
            lines = zf.read(member).decode('utf-8').strip().split('\n')
            for l in lines:
                if not l.strip(): continue
                p = l.strip().split()
                res[p[0]] = float(p[-1])
    elif target.is_dir():
        fpath = target / member
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}")
        with open(fpath) as fp:
            for l in fp:
                if not l.strip(): continue
                p = l.strip().split()
                res[p[0]] = float(p[-1])
    else:
        raise ValueError(f"Invalid target: {target}")
    return res

def evaluate_raw_proxy_v3(sub_path, gt_dir=None):
    if gt_dir is None:
        gt_dir = Path(__file__).parent / "ground_truth"
    else:
        gt_dir = Path(gt_dir)

    tracks = [
        ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", gt_dir / "no_gender" / "English_test.txt"),
        ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "no_gender" / "Bangla_test.txt"),
        ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", gt_dir / "gender" / "English_test.txt"),
        ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "gender" / "Bangla_test.txt")
    ]

    cell_eers = []
    cell_dict = {}
    for track, lang, cond, mem, gt_file in tracks:
        gt_dict = {}
        with open(gt_file) as fp:
            for line in fp:
                parts = line.strip().split()
                if len(parts) >= 2:
                    gt_dict[parts[0]] = int(parts[1])

        sub_scores = load_submission_dict(sub_path, mem)
        pids = list(gt_dict.keys())
        gt = [gt_dict[p] for p in pids]
        scores = [sub_scores[p] for p in pids]

        eer = compute_eer(gt, scores)
        cell_eers.append(eer)
        cell_dict[(track, lang)] = eer

    mean_eer = float(np.mean(cell_eers))
    return mean_eer, cell_dict, cell_eers

def fit_calibration_models():
    """Fits linear regression: real_dev_EER = a * proxy + b per cell across the 8 known submissions."""
    from scipy.stats import linregress
    repo_root = Path(__file__).parent.parent
    
    proxy_matrix = []
    real_matrix = []
    for item in KNOWN_BENCHMARKS:
        sub_file = repo_root / item["sub_path"]
        _, _, eers = evaluate_raw_proxy_v3(sub_file)
        proxy_matrix.append(eers)
        real_matrix.append(item["real"])
        
    proxy_mat = np.array(proxy_matrix) # (8, 4)
    real_mat = np.array(real_matrix)   # (8, 4)
    
    calibrators = []
    for c in range(4):
        x = proxy_mat[:, c]
        y = real_mat[:, c]
        res = linregress(x, y)
        # LOO MAE
        loo_errors = []
        for i in range(len(x)):
            x_train = np.delete(x, i)
            y_train = np.delete(y, i)
            r_loo = linregress(x_train, y_train)
            pred = r_loo.slope * x[i] + r_loo.intercept
            loo_errors.append(abs(pred - y[i]))
        
        calibrators.append({
            "slope": res.slope,
            "intercept": res.intercept,
            "rvalue": res.rvalue,
            "r_squared": res.rvalue**2,
            "loo_mae": float(np.mean(loo_errors))
        })
    return calibrators

def predict_calibrated_eer(sub_path, calibrators=None):
    if calibrators is None:
        calibrators = fit_calibration_models()
        
    mean_raw, cell_dict, raw_eers = evaluate_raw_proxy_v3(sub_path)
    calibrated_cells = []
    for c in range(4):
        pred = calibrators[c]["slope"] * raw_eers[c] + calibrators[c]["intercept"]
        calibrated_cells.append(float(pred))
        
    calibrated_mean = float(np.mean(calibrated_cells))
    return {
        "raw_proxy_avg": mean_raw,
        "raw_cells": raw_eers,
        "calibrated_avg": calibrated_mean,
        "calibrated_cells": calibrated_cells,
        "calibrators": calibrators
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_proxy_v3.py <path_to_submission_zip_or_dir>")
        sys.exit(1)
        
    sub = sys.argv[1]
    res = predict_calibrated_eer(sub)
    print("\n" + "=" * 75)
    print(f" V3 DEV ESTIMATOR RESULTS FOR: {sub}")
    print("=" * 75)
    print(f" Raw V3 Proxy Average EER:       {res['raw_proxy_avg']:.2f}%")
    print(f" Calibrated Predicted Dev EER:   {res['calibrated_avg']:.2f}%")
    print("-" * 75)
    names = ["no_gender / English (heard)", "no_gender / Bangla  (unheard)", "gender    / English (heard)", "gender    / Bangla  (unheard)"]
    for i, name in enumerate(names):
        cal = res['calibrators'][i]
        print(f" {name:<30}: Raw={res['raw_cells'][i]:6.2f}% | Predicted Real={res['calibrated_cells'][i]:6.2f}% (R^2={cal['r_squared']:.3f}, LOO-MAE={cal['loo_mae']:.2f}%)")
    print("=" * 75)
