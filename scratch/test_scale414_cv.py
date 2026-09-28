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

print('=' * 80)
print(' EXPERIMENT: IMPACT OF 414 IDENTITIES (358 EXTERNAL + 56 CHALLENGE) ON FOLD 0 CV')
print('=' * 80)

# 1. Load Challenge Data
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

# Face features
p_fn_tr = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
p_arc_tr = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values

# Voice features
p_ec_tr = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
p_wav_tr = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

print(f'Challenge Train data shapes: FaceNet={p_fn_tr.shape}, ArcFace={p_arc_tr.shape}, ECAPA={p_ec_tr.shape}, WavLM={p_wav_tr.shape}')

# 2. Load External Features (Datasets 1, 2, 3)
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

ext_fn = np.vstack([
    pd.read_parquet(p1 / 'ext_vox2test_facenet_512d.parquet').values,
    pd.read_parquet(p2 / 'ext_mavv1_facenet_512d.parquet').values,
    pd.read_parquet(p3 / 'ext_mavv3_facenet_512d.parquet').values
])

ext_arc = np.vstack([
    pd.read_parquet(p1 / 'ext_vox2test_arcface_r100_512d.parquet').values,
    pd.read_parquet(p2 / 'ext_mavv1_arcface_r100_512d.parquet').values,
    pd.read_parquet(p3 / 'ext_mavv3_arcface_r100_512d.parquet').values
])

ext_ec = np.vstack([
    pd.read_parquet(p1 / 'ext_vox2test_ecapa_192d.parquet').values,
    pd.read_parquet(p2 / 'ext_mavv1_ecapa_192d.parquet').values,
    pd.read_parquet(p3 / 'ext_mavv3_ecapa_192d.parquet').values
])

ext_wav = np.vstack([
    pd.read_parquet(p1 / 'ext_vox2test_wavlm_512d.parquet').values,
    pd.read_parquet(p2 / 'ext_mavv1_wavlm_512d.parquet').values,
    pd.read_parquet(p3 / 'ext_mavv3_wavlm_512d.parquet').values
])

m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')
m2 = pd.read_parquet(p2 / 'ext_mavv1_metadata.parquet')
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')
ext_meta = pd.concat([m1, m2, m3], ignore_index=True)

print(f'External Data stacked: {len(ext_meta)} pairs across {ext_meta["identity"].nunique()} unique identities!')
print(f'External Shapes: FaceNet={ext_fn.shape}, ArcFace={ext_arc.shape}, ECAPA={ext_ec.shape}, WavLM={ext_wav.shape}')

# 3. Concatenate Multi-Scale Features (L2-normalized)
def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

face_chal = np.hstack([l2_norm(p_fn_tr), l2_norm(p_arc_tr)])
voice_chal = np.hstack([l2_norm(p_ec_tr), l2_norm(p_wav_tr)])

face_ext = np.hstack([l2_norm(ext_fn), l2_norm(ext_arc)])
voice_ext = np.hstack([l2_norm(ext_ec), l2_norm(ext_wav)])

print(f'Combined Multi-Scale Dim: Face={face_chal.shape[1]}, Voice={voice_chal.shape[1]}')

# Filter Fold 0 Positives for Challenge training
f0_pos = f0_tr[f0_tr['label'] == 1]
f_chal_train = face_chal[f0_pos['row_idx'].values]
v_chal_train = voice_chal[f0_pos['voice_row_idx'].values]

print(f'Fold 0 Challenge Positive Training Pairs: {len(f_chal_train)}')
print(f'External Positive Training Pairs        : {len(face_ext)}')

# --- BASELINE MODEL (56 identities only) ---
print('\n[1] Training Baseline Two-Tower Ridge on 56 Challenge Identities...')
reg_base = Ridge(alpha=100.0)
reg_base.fit(v_chal_train, f_chal_train)

# --- EXPANDED MODEL (414 identities: 56 Challenge + 358 External) ---
print('[2] Training Scale-414 Two-Tower Ridge on 414 Identities (Challenge + 358 External)...')
f_all_train = np.vstack([f_chal_train, face_ext])
v_all_train = np.vstack([v_chal_train, voice_ext])
print(f'Total Unified Positive Pairs: {len(f_all_train)} across 414 unique identities!')

reg_414 = Ridge(alpha=100.0)
reg_414.fit(v_all_train, f_all_train)

# 4. Evaluate on Fold 0 Validation Sets (strictly held-out 14 unseen identities)
for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f'\n--- Evaluating on {val_name} ---')
    f_val = face_chal[df_val['row_idx'].values]
    v_val = voice_chal[df_val['voice_row_idx'].values]
    y_val = df_val['label'].values
    
    # Baseline predictions
    v_pred_base = l2_norm(reg_base.predict(v_val))
    f_norm = l2_norm(f_val)
    scores_base = np.sum(v_pred_base * f_norm, axis=1)
    eer_base = compute_eer(y_val, scores_base)
    
    # Scale-414 predictions
    v_pred_414 = l2_norm(reg_414.predict(v_val))
    scores_414 = np.sum(v_pred_414 * f_norm, axis=1)
    eer_414 = compute_eer(y_val, scores_414)
    
    delta = eer_414 - eer_base
    print(f'Baseline EER (56 IDs)  : {eer_base:.2f}%')
    print(f'Scale-414 EER (414 IDs): {eer_414:.2f}%  (Improvement: {delta:+.2f}%)')

print('=' * 80)
