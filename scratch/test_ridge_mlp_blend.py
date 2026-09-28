import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPRegressor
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

# Load Features (Exact R100)
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_r100/train_real_r100_512d.parquet').values
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

face_chal_fused = np.hstack([l2_norm(arc_chal), l2_norm(fn_chal)])
voice_chal_fused = np.hstack([l2_norm(wav_chal), l2_norm(ec_chal)])

p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

face_ext_fused = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
voice_ext_fused = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

pos_train = f0_tr[f0_tr['label'] == 1]
f_chal_tr = face_chal_fused[pos_train['row_idx'].values]
v_chal_tr = voice_chal_fused[pos_train['voice_row_idx'].values]

f_all_tr = np.vstack([f_chal_tr, face_ext_fused])
v_all_tr = np.vstack([v_chal_tr, voice_ext_fused])

f_mean = np.mean(f_all_tr, axis=0, keepdims=True)
v_mean = np.mean(v_all_tr, axis=0, keepdims=True)

f_tr_c = f_all_tr - f_mean
v_tr_c = v_all_tr - v_mean

print("[1] Fitting Ridge models...")
v2f_ridge = Ridge(alpha=50.0).fit(v_tr_c, f_tr_c)
f2v_ridge = Ridge(alpha=50.0).fit(f_tr_c, v_tr_c)

print("[2] Fitting MLP models...")
mlp_v2f = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
mlp_v2f.fit(v_tr_c, f_tr_c)

mlp_f2v = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
mlp_f2v.fit(f_tr_c, v_tr_c)

for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f"\n================= {val_name} =================")
    f_val = face_chal_fused[df_val['row_idx'].values] - f_mean
    v_val = voice_chal_fused[df_val['voice_row_idx'].values] - v_mean
    y_val = df_val['label'].values
    
    # Ridge
    s_ridge_v2f = np.sum(l2_norm(v2f_ridge.predict(v_val)) * l2_norm(f_val), axis=1)
    s_ridge_f2v = np.sum(l2_norm(f2v_ridge.predict(f_val)) * l2_norm(v_val), axis=1)
    s_ridge = 0.5 * (s_ridge_v2f + s_ridge_f2v)
    
    # MLP
    s_mlp_v2f = np.sum(l2_norm(mlp_v2f.predict(v_val)) * l2_norm(f_val), axis=1)
    s_mlp_f2v = np.sum(l2_norm(mlp_f2v.predict(f_val)) * l2_norm(v_val), axis=1)
    s_mlp = 0.5 * (s_mlp_v2f + s_mlp_f2v)
    
    print(f"Ridge EER: {compute_eer(y_val, s_ridge):.2f}%")
    print(f"MLP   EER: {compute_eer(y_val, s_mlp):.2f}%")
    
    for w_r in [0.3, 0.4, 0.5, 0.6, 0.7]:
        s_blend = w_r * s_ridge + (1 - w_r) * s_mlp
        print(f"Blend (w_ridge={w_r:.1f}) EER: {compute_eer(y_val, s_blend):.2f}%")
