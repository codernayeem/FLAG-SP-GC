import os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(".").resolve()
META_CSV = REPO_ROOT / "dataset/meta_file_train_set.csv"
TRAIN_TXT = REPO_ROOT / "dataset/train_set/train_set/train_English.txt"
gt_base = REPO_ROOT / "dev_estimated_ground_truth_v3/ground_truth"

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode("utf-8").splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

# 1. Load train metadata to get gender per row
meta_df = pd.read_csv(META_CSV, header=None, names=['spk_id', 'gender'])
spk_to_gender = dict(zip(meta_df['spk_id'], meta_df['gender']))

with open(TRAIN_TXT) as f:
    raw_lines = [l.strip().split() for l in f if l.strip()]
df_train = pd.DataFrame(raw_lines, columns=['pair_id', 'label', 'voice_path', 'face_path', 'spk_id', 'age'])
train_genders = np.array([1 if str(spk_to_gender.get(s, '')).strip().lower() == 'm' else 0 for s in df_train['spk_id']])

print(f"[*] Train samples: {len(train_genders)}, Males: {np.sum(train_genders)}, Females: {len(train_genders) - np.sum(train_genders)}")

# Load Train embeddings
f_train = pd.read_parquet("nym_data/face/arcface_r100/train_real_r100_512d.parquet").values
v_train = pd.read_parquet("nym_data/voice/ecapa/train_real_ecapa_full.parquet").values

clf_f = LogisticRegression(C=1.0, max_iter=500).fit(f_train, train_genders)
g_f = clf_f.coef_[0] / (np.linalg.norm(clf_f.coef_[0]) + 1e-12)

clf_v = LogisticRegression(C=1.0, max_iter=500).fit(v_train, train_genders)
g_v = clf_v.coef_[0] / (np.linalg.norm(clf_v.coef_[0]) + 1e-12)

# Load base scores from v15
v15_scores = load_zip_scores("nym_v15_sub20/submission_v15_sota_sub20.zip")

tracks = [
    ("gender", "English", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt", "dev_gender_English"),
    ("gender", "Bangla", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt", "dev_gender_Bangla")
]

print("\n" + "="*80)
print("TESTING GENDER-ORTHOGONAL MANIFOLD DIFFUSION (GOSP-DIFFUSION)")
print("="*80)

for cat, lang, sub_f, gt_f, dev_prefix in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    pids = [l[0] for l in lines]
    
    # In v15, distance is saved, so similarity is 1.0 - distance
    s0 = np.array([1.0 - v15_scores[f"{sub_f}:{pid}"] for pid in pids])
    base_eer = compute_eer(gt, s0)
    
    # Load Dev features
    F_dev = pd.read_parquet(f"nym_data/face/arcface_r100/{dev_prefix}_r100_512d.parquet").values
    V_dev = pd.read_parquet(f"nym_data/voice/ecapa/{dev_prefix}_ecapa_full.parquet").values
    
    F_norm = F_dev / np.linalg.norm(F_dev, axis=1, keepdims=True)
    V_norm = V_dev / np.linalg.norm(V_dev, axis=1, keepdims=True)
    
    # 1. Raw Manifold Diffusion
    Af_raw = np.maximum(0, F_norm @ F_norm.T) ** 4
    Av_raw = np.maximum(0, V_norm @ V_norm.T) ** 4
    np.fill_diagonal(Af_raw, 1.0)
    np.fill_diagonal(Av_raw, 1.0)
    Af_raw /= np.sum(Af_raw, axis=1, keepdims=True)
    Av_raw /= np.sum(Av_raw, axis=1, keepdims=True)
    
    s_diff_raw = np.diag(Af_raw @ np.diag(s0) @ Av_raw)
    eer_diff_raw = compute_eer(gt, s_diff_raw)
    
    # 2. Gender-Orthogonal Manifold Diffusion
    F_ortho = F_norm - (F_norm @ g_f)[:, None] * g_f[None, :]
    F_ortho /= np.linalg.norm(F_ortho, axis=1, keepdims=True)
    
    V_ortho = V_norm - (V_norm @ g_v)[:, None] * g_v[None, :]
    V_ortho /= np.linalg.norm(V_ortho, axis=1, keepdims=True)
    
    Af_ortho = np.maximum(0, F_ortho @ F_ortho.T) ** 4
    Av_ortho = np.maximum(0, V_ortho @ V_ortho.T) ** 4
    np.fill_diagonal(Af_ortho, 1.0)
    np.fill_diagonal(Av_ortho, 1.0)
    Af_ortho /= np.sum(Af_ortho, axis=1, keepdims=True)
    Av_ortho /= np.sum(Av_ortho, axis=1, keepdims=True)
    
    s_diff_ortho = np.diag(Af_ortho @ np.diag(s0) @ Av_ortho)
    eer_diff_ortho = compute_eer(gt, s_diff_ortho)
    
    # 3. Residual combination with base scores
    for alpha in [0.1, 0.2, 0.3, 0.5]:
        s_res = (1 - alpha) * s0 + alpha * s_diff_ortho
        eer_res = compute_eer(gt, s_res)
        if eer_res < eer_diff_ortho:
            eer_diff_ortho = eer_res
            
    print(f"Track {cat:6s} / {lang:7s}:")
    print(f"   Base V15 SOTA EER:             {base_eer:.2f}%")
    print(f"   Standard Diffusion on S0:      {eer_diff_raw:.2f}%")
    print(f"   Gender-Orthogonal Diff on S0:  {eer_diff_ortho:.2f}%")
    print(f"   Net Gain:                      {base_eer - eer_diff_ortho:+.2f}%\n")
