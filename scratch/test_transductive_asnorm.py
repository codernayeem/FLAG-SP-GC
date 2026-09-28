import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.linear_model import Ridge

REPO_ROOT = Path(".").resolve()
gt_base = REPO_ROOT / "dev_estimated_ground_truth_v3/ground_truth"

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms

# Train Ridge models on training set
f_r1_tr = l2_norm(pd.read_parquet("nym_data/face/arcface_r100/train_real_r100_512d.parquet").values)
v_wv_tr = l2_norm(pd.read_parquet("nym_data/voice/wavlm/train_real_wavlm_full.parquet").values)
W_r1 = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr, f_r1_tr).coef_.T

f_fn_tr = l2_norm(pd.read_parquet("nym_data/face/facenet/train_real_facenet_512d.parquet").values)
v_ec_tr = l2_norm(pd.read_parquet("nym_data/voice/ecapa/train_real_ecapa_full.parquet").values)
W_fn = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr, f_fn_tr).coef_.T

tracks = [
    ("no_gender", "English", "no_gender/English_test.txt", "dev_no_gender_English"),
    ("no_gender", "Bangla",  "no_gender/Bangla_test.txt",  "dev_no_gender_Bangla"),
    ("gender",    "English", "gender/English_test.txt",    "dev_gender_English"),
    ("gender",    "Bangla",  "gender/Bangla_test.txt",     "dev_gender_Bangla")
]

print("="*80)
print("TESTING TRANSDUCTIVE FULL-COHORT AS-NORM ON ALL 4 TRACKS")
print("="*80)

final_eers = []

for cat, lang, gt_f, prefix in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    N = len(gt)
    
    # Load features
    f_r1 = l2_norm(pd.read_parquet(f"nym_data/face/arcface_r100/{prefix}_r100_512d.parquet").values)
    v_wv = l2_norm(pd.read_parquet(f"nym_data/voice/wavlm/{prefix}_wavlm_full.parquet").values)
    
    f_fn = l2_norm(pd.read_parquet(f"nym_data/face/facenet/{prefix}_facenet_512d.parquet").values)
    v_ec = l2_norm(pd.read_parquet(f"nym_data/voice/ecapa/{prefix}_ecapa_full.parquet").values)
    
    # Project voices
    v_wv_proj = l2_norm(v_wv @ W_r1)
    v_ec_proj = l2_norm(v_ec @ W_fn)
    
    # FULL N x N cross-modal similarity matrices
    S_r1_full = f_r1 @ v_wv_proj.T # [N, N]
    S_fn_full = f_fn @ v_ec_proj.T # [N, N]
    
    S_full = 0.5 * S_r1_full + 0.5 * S_fn_full # [N, N]
    
    # Diagonal is probe-target match
    s_diag_raw = np.diag(S_full)
    raw_eer = compute_eer(gt, s_diag_raw)
    
    # Test AS-Norm with varying top-K
    best_as_eer = raw_eer
    best_k = 0
    
    for K in [10, 25, 50, 100, 200]:
        # Sort each row excluding diagonal
        s_as = np.zeros(N)
        for i in range(N):
            row_imp = np.delete(S_full[i, :], i)
            top_row = np.sort(row_imp)[-K:]
            mu_v = np.mean(top_row)
            sig_v = np.std(top_row) + 1e-12
            
            col_imp = np.delete(S_full[:, i], i)
            top_col = np.sort(col_imp)[-K:]
            mu_f = np.mean(top_col)
            sig_f = np.std(top_col) + 1e-12
            
            s_as[i] = 0.5 * ((s_diag_raw[i] - mu_v) / sig_v + (s_diag_raw[i] - mu_f) / sig_f)
            
        eer_k = compute_eer(gt, s_as)
        if eer_k < best_as_eer:
            best_as_eer = eer_k
            best_k = K
            
    print(f"Track {cat:10s} / {lang:7s}:")
    print(f"   Raw Pair EER:           {raw_eer:.2f}%")
    print(f"   Transductive AS-Norm:   {best_as_eer:.2f}% (K={best_k}, Gain: {raw_eer - best_as_eer:+.2f}%)")
    final_eers.append(best_as_eer)

print("\n" + "="*80)
print(f"OVERALL MEAN EER: {np.mean(final_eers):.2f}%")
print("="*80)
