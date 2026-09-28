import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import CCA, PLSRegression
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

# Load Challenge Data
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

# Face
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values

# Voice
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

# External Datasets
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

# Challenge positives
f0_pos = f0_tr[f0_tr['label'] == 1]
f_chal_train = np.hstack([l2_norm(arc_chal[f0_pos['row_idx'].values]), l2_norm(fn_chal[f0_pos['row_idx'].values])])
v_chal_train = np.hstack([l2_norm(wav_chal[f0_pos['voice_row_idx'].values]), l2_norm(ec_chal[f0_pos['voice_row_idx'].values])])

f_ext_train = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
v_ext_train = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

# Unified 414-identity training pool
F_train = np.vstack([f_chal_train, f_ext_train])
V_train = np.vstack([v_chal_train, v_ext_train])

print(f'Training matrix shapes: F={F_train.shape}, V={V_train.shape}')

# Algorithm 1: Ridge Regression Multi-Scale
reg_v2f = Ridge(alpha=100.0).fit(V_train, F_train)
reg_f2v = Ridge(alpha=100.0).fit(F_train, V_train)

# Algorithm 2: PLS Regression (Partial Least Squares into 256-D shared latent space)
pls = PLSRegression(n_components=256, max_iter=500).fit(V_train, F_train)

# Algorithm 3: Orthogonal Procrustes on Whitened Subspaces
# Center and whiten
F_mean = np.mean(F_train, axis=0, keepdims=True)
V_mean = np.mean(V_train, axis=0, keepdims=True)

# Truncated SVD to align dimensions (from 1024/704 to 512)
u_f, s_f, vt_f = np.linalg.svd(F_train - F_mean, full_matrices=False)
u_v, s_v, vt_v = np.linalg.svd(V_train - V_mean, full_matrices=False)

dim_shared = 256
P_f = vt_f[:dim_shared].T # (1024, 256)
P_v = vt_v[:dim_shared].T # (704, 256)

Z_f = (F_train - F_mean) @ P_f
Z_v = (V_train - V_mean) @ P_v

# Orthogonal Procrustes rotation matrix R
R_proc, _ = orthogonal_procrustes(Z_v, Z_f)

# Evaluate on Fold 0
face_chal_full = np.hstack([l2_norm(arc_chal), l2_norm(fn_chal)])
voice_chal_full = np.hstack([l2_norm(wav_chal), l2_norm(ec_chal)])

for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f'\n================= {val_name} =================')
    f_val = face_chal_full[df_val['row_idx'].values]
    v_val = voice_chal_full[df_val['voice_row_idx'].values]
    y_val = df_val['label'].values
    
    # 1. Ridge Score
    s_ridge_v2f = np.sum(l2_norm(reg_v2f.predict(v_val)) * l2_norm(f_val), axis=1)
    s_ridge_f2v = np.sum(l2_norm(reg_f2v.predict(f_val)) * l2_norm(v_val), axis=1)
    s_ridge = 0.5 * (s_ridge_v2f + s_ridge_f2v)
    
    # 2. PLS Score
    v_pls_pred = l2_norm(pls.predict(v_val))
    s_pls = np.sum(v_pls_pred * l2_norm(f_val), axis=1)
    
    # 3. Procrustes Score
    z_f_val = l2_norm((f_val - F_mean) @ P_f)
    z_v_val = l2_norm(((v_val - V_mean) @ P_v) @ R_proc)
    s_proc = np.sum(z_f_val * z_v_val, axis=1)
    
    # 4. Direct Cosine (as anchor)
    # Cosine between top components
    s_cos_fn_ec = np.sum(l2_norm(fn_chal[df_val['row_idx'].values]) * l2_norm(ec_chal[df_val['voice_row_idx'].values][:, :512]), axis=1)
    
    print(f'1. Ridge Two-Tower EER     : {compute_eer(y_val, s_ridge):.2f}%')
    print(f'2. PLS Regression EER      : {compute_eer(y_val, s_pls):.2f}%')
    print(f'3. Orthogonal Procrustes   : {compute_eer(y_val, s_proc):.2f}%')
    
    # Ensemble of Ridge + PLS + Procrustes
    s_ens = 0.50 * s_ridge + 0.30 * s_pls + 0.20 * s_proc
    print(f'>>> Fused Ensemble EER     : {compute_eer(y_val, s_ens):.2f}%')
