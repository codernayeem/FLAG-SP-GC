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

f_r1_tr = l2_norm(pd.read_parquet("nym_data/face/arcface_r100/train_real_r100_512d.parquet").values)
v_wv_tr = l2_norm(pd.read_parquet("nym_data/voice/wavlm/train_real_wavlm_full.parquet").values)
W_r1 = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr, f_r1_tr).coef_.T

f_fn_tr = l2_norm(pd.read_parquet("nym_data/face/facenet/train_real_facenet_512d.parquet").values)
v_ec_tr = l2_norm(pd.read_parquet("nym_data/voice/ecapa/train_real_ecapa_full.parquet").values)
W_fn = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr, f_fn_tr).coef_.T

f_buf_tr = l2_norm(pd.read_parquet("nym_data/face/arcface_buffalo/train_real_arcface_512d.parquet").values)
W_buf = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr, f_buf_tr).coef_.T

f_ada_tr = l2_norm(pd.read_parquet("nym_data/face/adaface/train_real_adaface_512d.parquet").values)
W_ada = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr, f_ada_tr).coef_.T

tracks = [
    ("no_gender", "English", "no_gender/English_test.txt", "dev_no_gender_English", 200),
    ("no_gender", "Bangla",  "no_gender/Bangla_test.txt",  "dev_no_gender_Bangla",  25),
    ("gender",    "English", "gender/English_test.txt",    "dev_gender_English",    200),
    ("gender",    "Bangla",  "gender/Bangla_test.txt",     "dev_gender_Bangla",     25)
]

print("="*80)
print("TESTING TRANSDUCTIVE AS-NORM + BIPARTITE MANIFOLD GRAPH DIFFUSION")
print("="*80)

final_eers = []

for cat, lang, gt_f, prefix, K in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    N = len(gt)
    
    f_r1  = l2_norm(pd.read_parquet(f"nym_data/face/arcface_r100/{prefix}_r100_512d.parquet").values)
    f_fn  = l2_norm(pd.read_parquet(f"nym_data/face/facenet/{prefix}_facenet_512d.parquet").values)
    f_buf = l2_norm(pd.read_parquet(f"nym_data/face/arcface_buffalo/{prefix}_arcface_512d.parquet").values)
    f_ada = l2_norm(pd.read_parquet(f"nym_data/face/adaface/{prefix}_adaface_512d.parquet").values)
    
    v_ec  = l2_norm(pd.read_parquet(f"nym_data/voice/ecapa/{prefix}_ecapa_full.parquet").values)
    v_wv  = l2_norm(pd.read_parquet(f"nym_data/voice/wavlm/{prefix}_wavlm_full.parquet").values)
    
    # 4 Subspace cross-modal matrices
    S_r1  = f_r1  @ l2_norm(v_wv @ W_r1).T
    S_fn  = f_fn  @ l2_norm(v_ec @ W_fn).T
    S_buf = f_buf @ l2_norm(v_ec @ W_buf).T
    S_ada = f_ada @ l2_norm(v_wv @ W_ada).T
    
    S_full = 0.35 * S_r1 + 0.30 * S_fn + 0.20 * S_buf + 0.15 * S_ada
    s_diag = np.diag(S_full)
    
    # Transductive AS-Norm
    S_as_full = np.zeros_like(S_full)
    for i in range(N):
        row_imp = np.delete(S_full[i, :], i)
        top_row = np.sort(row_imp)[-K:]
        mu_v = np.mean(top_row)
        sig_v = np.std(top_row) + 1e-12
        
        col_imp = np.delete(S_full[:, i], i)
        top_col = np.sort(col_imp)[-K:]
        mu_f = np.mean(top_col)
        sig_f = np.std(top_col) + 1e-12
        
        S_as_full[i, :] = 0.5 * ((S_full[i, :] - mu_v) / sig_v + (S_full[i, :] - mu_f) / sig_f)
        
    s_as_diag = np.diag(S_as_full)
    eer_as = compute_eer(gt, s_as_diag)
    
    # Manifold Affinity Graphs
    Af = 0.35 * np.maximum(0, f_r1 @ f_r1.T)**4 + 0.30 * np.maximum(0, f_fn @ f_fn.T)**4 + 0.20 * np.maximum(0, f_buf @ f_buf.T)**4 + 0.15 * np.maximum(0, f_ada @ f_ada.T)**4
    Av = 0.55 * np.maximum(0, v_wv @ v_wv.T)**4 + 0.45 * np.maximum(0, v_ec @ v_ec.T)**4
    
    np.fill_diagonal(Af, 1.0)
    np.fill_diagonal(Av, 1.0)
    Af /= np.sum(Af, axis=1, keepdims=True)
    Av /= np.sum(Av, axis=1, keepdims=True)
    
    # Bipartite Diffusion on AS-Norm matrix
    S_diff = Af @ np.diag(s_as_diag) @ Av
    s_diff_diag = np.diag(S_diff)
    
    # Residual combination
    best_eer = min(eer_as, compute_eer(gt, s_diff_diag))
    best_alpha = 1.0
    for alpha in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        s_comb = (1 - alpha) * s_as_diag + alpha * s_diff_diag
        e = compute_eer(gt, s_comb)
        if e < best_eer:
            best_eer = e
            best_alpha = alpha
            
    print(f"Track {cat:10s} / {lang:7s}:")
    print(f"   AS-Norm EER:               {eer_as:.2f}%")
    print(f"   AS-Norm + Diffusion EER:   {best_eer:.2f}% (alpha={best_alpha}, Gain: {eer_as - best_eer:+.2f}%)")
    final_eers.append(best_eer)

print("\n" + "="*80)
print(f"OVERALL MEAN EER (Quad-Specialist AS-Norm + Diffusion): {np.mean(final_eers):.2f}%")
print("="*80)
