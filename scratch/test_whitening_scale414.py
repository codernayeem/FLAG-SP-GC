import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

# Load Challenge Features
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

face_chal_fused = np.hstack([l2_norm(arc_chal), l2_norm(fn_chal)])
voice_chal_fused = np.hstack([l2_norm(wav_chal), l2_norm(ec_chal)])

# Load External Features
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

face_ext_fused = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
voice_ext_fused = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

# Fold 0 splits
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

pos_train = f0_tr[f0_tr['label'] == 1]
f_chal_tr = face_chal_fused[pos_train['row_idx'].values]
v_chal_tr = voice_chal_fused[pos_train['voice_row_idx'].values]

f_all_tr = np.vstack([f_chal_tr, face_ext_fused])
v_all_tr = np.vstack([v_chal_tr, voice_ext_fused])

print(f"Total training pairs: {len(f_all_tr)}")

# 1. Baseline Ridge
v2f_raw = Ridge(alpha=100.0).fit(v_all_tr, f_all_tr)
f2v_raw = Ridge(alpha=100.0).fit(f_all_tr, v_all_tr)

# 2. Centered Ridge
f_mean = np.mean(f_all_tr, axis=0, keepdims=True)
v_mean = np.mean(v_all_tr, axis=0, keepdims=True)

f_centered = f_all_tr - f_mean
v_centered = v_all_tr - v_mean

v2f_center = Ridge(alpha=100.0).fit(v_centered, f_centered)
f2v_center = Ridge(alpha=100.0).fit(f_centered, v_centered)

# 3. ZCA Whitened Ridge
# Covariance
cov_f = (f_centered.T @ f_centered) / len(f_centered) + 1e-4 * np.eye(f_centered.shape[1])
cov_v = (v_centered.T @ v_centered) / len(v_centered) + 1e-4 * np.eye(v_centered.shape[1])

# SVD for whitening matrix W = U * S^(-1/2) * U.T
U_f, S_f, _ = np.linalg.svd(cov_f)
W_f = U_f @ np.diag(1.0 / np.sqrt(S_f)) @ U_f.T

U_v, S_v, _ = np.linalg.svd(cov_v)
W_v = U_v @ np.diag(1.0 / np.sqrt(S_v)) @ U_v.T

f_white = l2_norm(f_centered @ W_f)
v_white = l2_norm(v_centered @ W_v)

v2f_white = Ridge(alpha=50.0).fit(v_white, f_white)
f2v_white = Ridge(alpha=50.0).fit(f_white, v_white)

for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f"\n================= {val_name} =================")
    f_val = face_chal_fused[df_val['row_idx'].values]
    v_val = voice_chal_fused[df_val['voice_row_idx'].values]
    y_val = df_val['label'].values
    
    # 1. Raw
    s_raw = 0.5 * (np.sum(l2_norm(v2f_raw.predict(v_val)) * l2_norm(f_val), axis=1) + 
                   np.sum(l2_norm(f2v_raw.predict(f_val)) * l2_norm(v_val), axis=1))
    print(f"1. Raw Ridge EER          : {compute_eer(y_val, s_raw):.2f}%")
    
    # 2. Centered
    f_val_c = f_val - f_mean
    v_val_c = v_val - v_mean
    s_center = 0.5 * (np.sum(l2_norm(v2f_center.predict(v_val_c)) * l2_norm(f_val_c), axis=1) + 
                      np.sum(l2_norm(f2v_center.predict(f_val_c)) * l2_norm(v_val_c), axis=1))
    print(f"2. Centered Ridge EER     : {compute_eer(y_val, s_center):.2f}%")
    
    # 3. ZCA Whitened
    f_val_w = l2_norm(f_val_c @ W_f)
    v_val_w = l2_norm(v_val_c @ W_v)
    s_white = 0.5 * (np.sum(l2_norm(v2f_white.predict(v_val_w)) * f_val_w, axis=1) + 
                     np.sum(l2_norm(f2v_white.predict(f_val_w)) * v_val_w, axis=1))
    print(f"3. ZCA Whitened Ridge EER : {compute_eer(y_val, s_white):.2f}%")
    
    # Ensemble Raw + Centered + Whitened
    s_ens = 0.4 * s_raw + 0.3 * s_center + 0.3 * s_white
    print(f"4. Ensemble (Raw+C+W) EER : {compute_eer(y_val, s_ens):.2f}%")
