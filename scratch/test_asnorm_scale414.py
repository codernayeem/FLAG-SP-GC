import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

print("=" * 80)
print(" EXPERIMENT: COHORT AS-NORM ON FOLD 0 (414 IDENTITIES)")
print("=" * 80)

# 1. Load Challenge Features
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

face_chal_fused = np.hstack([l2_norm(arc_chal), l2_norm(fn_chal)])
voice_chal_fused = np.hstack([l2_norm(wav_chal), l2_norm(ec_chal)])

# 2. Load External Features
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

face_ext_fused = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
voice_ext_fused = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

# 3. Train on Fold 0
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

pos_train = f0_tr[f0_tr['label'] == 1]
f_chal_tr = face_chal_fused[pos_train['row_idx'].values]
v_chal_tr = voice_chal_fused[pos_train['voice_row_idx'].values]

f_all_tr = np.vstack([f_chal_tr, face_ext_fused])
v_all_tr = np.vstack([v_chal_tr, voice_ext_fused])

print(f"Fitting Ridge models on {len(f_all_tr)} pairs...")
v2f = Ridge(alpha=100.0).fit(v_all_tr, f_all_tr)
f2v = Ridge(alpha=100.0).fit(f_all_tr, v_all_tr)

# Build Cohort from External Data (1 sample per unique identity for clean cohort)
m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')['identity']
m2 = pd.read_parquet(p2 / 'ext_mavv1_metadata.parquet')['identity']
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')['identity']
ext_ids = pd.concat([m1, m2, m3], ignore_index=True)

# Select 1 representative pair per external identity as background cohort
cohort_indices = ext_ids.drop_duplicates().index.values
cohort_f = face_ext_fused[cohort_indices] # (358, 1024)
cohort_v = voice_ext_fused[cohort_indices] # (358, 704)
print(f"Formed Background Cohort of size: {len(cohort_f)} identities")

# Projected Cohort features
cohort_f_proj = l2_norm(cohort_f)
cohort_v_proj = l2_norm(v2f.predict(cohort_v)) # voice cohort mapped to face space

cohort_f_to_v = l2_norm(f2v.predict(cohort_f)) # face cohort mapped to voice space
cohort_v_to_v = l2_norm(cohort_v)

for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f"\n--- {val_name} ---")
    f_val = face_chal_fused[df_val['row_idx'].values]
    v_val = voice_chal_fused[df_val['voice_row_idx'].values]
    y_val = df_val['label'].values
    
    # Raw symmetric score
    pred_f = l2_norm(v2f.predict(v_val))
    norm_f = l2_norm(f_val)
    s_v2f = np.sum(pred_f * norm_f, axis=1)
    
    pred_v = l2_norm(f2v.predict(f_val))
    norm_v = l2_norm(v_val)
    s_f2v = np.sum(pred_v * norm_v, axis=1)
    
    s_raw = 0.5 * (s_v2f + s_f2v)
    eer_raw = compute_eer(y_val, s_raw)
    print(f"Raw Ridge EER: {eer_raw:.2f}%")
    
    # AS-Norm against Cohort:
    # 1. Face against Voice cohort (in face space)
    # Face norm_f vs cohort_v_proj: shape (N, C)
    sims_f_cohort = norm_f @ cohort_v_proj.T # (N, 358)
    # 2. Voice against Face cohort (in face space)
    sims_v_cohort = pred_f @ cohort_f_proj.T # (N, 358)
    
    for top_k in [50, 100, 200, 358]:
        # Top-K AS-Norm
        # Sort each row and pick top K
        top_f = np.sort(sims_f_cohort, axis=1)[:, -top_k:]
        mu_f = np.mean(top_f, axis=1)
        sigma_f = np.std(top_f, axis=1) + 1e-6
        
        top_v = np.sort(sims_v_cohort, axis=1)[:, -top_k:]
        mu_v = np.mean(top_v, axis=1)
        sigma_v = np.std(top_v, axis=1) + 1e-6
        
        s_norm_v2f = 0.5 * ((s_v2f - mu_f) / sigma_f + (s_v2f - mu_v) / sigma_v)
        eer_asnorm = compute_eer(y_val, s_norm_v2f)
        print(f"AS-Norm (top_k={top_k:3d}) EER: {eer_asnorm:.2f}% (diff={eer_asnorm - eer_raw:+.2f}%)")
