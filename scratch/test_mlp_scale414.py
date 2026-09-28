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

print("[*] Training MLPRegressor (512-dim hidden layer)...")
mlp_v2f = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=25, alpha=0.01, random_state=42)
mlp_v2f.fit(v_tr_c, f_tr_c)

f_val_ng = face_chal_fused[f0_v_ng['row_idx'].values] - f_mean
v_val_ng = voice_chal_fused[f0_v_ng['voice_row_idx'].values] - v_mean

s_mlp_ng = np.sum(l2_norm(mlp_v2f.predict(v_val_ng)) * l2_norm(f_val_ng), axis=1)
print(f"MLP v2f Fold 0 No-Gender EER: {compute_eer(f0_v_ng['label'].values, s_mlp_ng):.2f}%")

f_val_g = face_chal_fused[f0_v_g['row_idx'].values] - f_mean
v_val_g = voice_chal_fused[f0_v_g['voice_row_idx'].values] - v_mean

s_mlp_g = np.sum(l2_norm(mlp_v2f.predict(v_val_g)) * l2_norm(f_val_g), axis=1)
print(f"MLP v2f Fold 0 Gender EER   : {compute_eer(f0_v_g['label'].values, s_mlp_g):.2f}%")
