import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression, Ridge

REPO_ROOT = Path(".").resolve()
META_CSV = REPO_ROOT / "dataset/meta_file_train_set.csv"
TRAIN_TXT = REPO_ROOT / "dataset/train_set/train_set/train_English.txt"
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

# 1. Load train metadata to get gender per row
meta_df = pd.read_csv(META_CSV, header=None, names=['spk_id', 'gender'])
spk_to_gender = dict(zip(meta_df['spk_id'], meta_df['gender']))

with open(TRAIN_TXT) as f:
    raw_lines = [l.strip().split() for l in f if l.strip()]
df_train = pd.DataFrame(raw_lines, columns=['pair_id', 'label', 'voice_path', 'face_path', 'spk_id', 'age'])
train_genders = np.array([1 if str(spk_to_gender.get(s, '')).strip().lower() == 'm' else 0 for s in df_train['spk_id']])

# 2. Load Train embeddings for FaceNet, R100, ECAPA, WavLM
f_fn_tr = l2_norm(pd.read_parquet("nym_data/face/facenet/train_real_facenet_512d.parquet").values)
f_r1_tr = l2_norm(pd.read_parquet("nym_data/face/arcface_r100/train_real_r100_512d.parquet").values)
v_ec_tr = l2_norm(pd.read_parquet("nym_data/voice/ecapa/train_real_ecapa_full.parquet").values)
v_wv_tr = l2_norm(pd.read_parquet("nym_data/voice/wavlm/train_real_wavlm_full.parquet").values)

# Train a Gender Classifier on Face (to partition test pairs into Male vs Female)
clf_gender_f = LogisticRegression(C=1.0, max_iter=500).fit(f_r1_tr, train_genders)
train_acc = clf_gender_f.score(f_r1_tr, train_genders)
print(f"[*] Face Gender Classifier Training Accuracy: {train_acc*100:.2f}%")

# 3. Train Global Projector vs Gender-Specific Projectors
# Global Projectors:
# Ridge: Voice -> Face
W_fn_global = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr, f_fn_tr).coef_.T
W_r1_global = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr, f_r1_tr).coef_.T

# Male-Specific Projectors:
male_mask = (train_genders == 1)
W_fn_male = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr[male_mask], f_fn_tr[male_mask]).coef_.T
W_r1_male = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr[male_mask], f_r1_tr[male_mask]).coef_.T

# Female-Specific Projectors:
female_mask = (train_genders == 0)
W_fn_female = Ridge(alpha=50.0, fit_intercept=False).fit(v_ec_tr[female_mask], f_fn_tr[female_mask]).coef_.T
W_r1_female = Ridge(alpha=50.0, fit_intercept=False).fit(v_wv_tr[female_mask], f_r1_tr[female_mask]).coef_.T

print("[+] Trained Global, Male-Specific, and Female-Specific Projectors.")

# 4. Evaluate on Dev Gender English and Dev Gender Bangla
tracks = [
    ("gender", "English", "gender/English_test.txt", "dev_gender_English"),
    ("gender", "Bangla",  "gender/Bangla_test.txt",  "dev_gender_Bangla")
]

print("\n" + "="*80)
print("BENCHMARKING GENDER-SPECIFIC CONDITIONAL EXPERTS ON GENDER TRACKS")
print("="*80)

for cat, lang, gt_f, prefix in tracks:
    with open(gt_base / gt_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    gt = np.array([int(l[1]) for l in lines])
    
    f_fn_dev = l2_norm(pd.read_parquet(f"nym_data/face/facenet/{prefix}_facenet_512d.parquet").values)
    f_r1_dev = l2_norm(pd.read_parquet(f"nym_data/face/arcface_r100/{prefix}_r100_512d.parquet").values)
    v_ec_dev = l2_norm(pd.read_parquet(f"nym_data/voice/ecapa/{prefix}_ecapa_full.parquet").values)
    v_wv_dev = l2_norm(pd.read_parquet(f"nym_data/voice/wavlm/{prefix}_wavlm_full.parquet").values)
    
    # Predict gender for each test probe face
    pred_genders = clf_gender_f.predict(f_r1_dev)
    num_males = np.sum(pred_genders == 1)
    num_females = np.sum(pred_genders == 0)
    print(f"\n[{cat} / {lang}] Test pairs: {len(gt)} | Classified Males: {num_males} | Classified Females: {num_females}")
    
    # A. Global Baseline Scoring
    s1_glob = np.sum(f_fn_dev * l2_norm(v_ec_dev @ W_fn_global), axis=1)
    s2_glob = np.sum(f_r1_dev * l2_norm(v_wv_dev @ W_r1_global), axis=1)
    s_glob = 0.5 * rankdata(s1_glob) + 0.5 * rankdata(s2_glob)
    eer_glob = compute_eer(gt, s_glob)
    
    # B. Gender-Conditional Expert Scoring
    s1_expert = np.zeros(len(gt))
    s2_expert = np.zeros(len(gt))
    
    m_idx = np.where(pred_genders == 1)[0]
    f_idx = np.where(pred_genders == 0)[0]
    
    if len(m_idx) > 0:
        s1_expert[m_idx] = np.sum(f_fn_dev[m_idx] * l2_norm(v_ec_dev[m_idx] @ W_fn_male), axis=1)
        s2_expert[m_idx] = np.sum(f_r1_dev[m_idx] * l2_norm(v_wv_dev[m_idx] @ W_r1_male), axis=1)
        
    if len(f_idx) > 0:
        s1_expert[f_idx] = np.sum(f_fn_dev[f_idx] * l2_norm(v_ec_dev[f_idx] @ W_fn_female), axis=1)
        s2_expert[f_idx] = np.sum(f_r1_dev[f_idx] * l2_norm(v_wv_dev[f_idx] @ W_r1_female), axis=1)
        
    # Standardize expert scores within gender before rank fusion to prevent scale mismatch
    for arr in [s1_expert, s2_expert]:
        if len(m_idx) > 0:
            arr[m_idx] = (arr[m_idx] - np.mean(arr[m_idx])) / (np.std(arr[m_idx]) + 1e-12)
        if len(f_idx) > 0:
            arr[f_idx] = (arr[f_idx] - np.mean(arr[f_idx])) / (np.std(arr[f_idx]) + 1e-12)
            
    s_expert = 0.5 * rankdata(s1_expert) + 0.5 * rankdata(s2_expert)
    eer_expert = compute_eer(gt, s_expert)
    
    print(f"   Global Projector EER:             {eer_glob:.2f}%")
    print(f"   Gender-Conditional Expert EER:    {eer_expert:.2f}%")
    print(f"   Net Gain:                         {eer_glob - eer_expert:+.2f}%")
