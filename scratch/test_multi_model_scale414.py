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

# Challenge training positives
f0_pos = f0_tr[f0_tr['label'] == 1]
fn_train_chal = fn_chal[f0_pos['row_idx'].values]
arc_train_chal = arc_chal[f0_pos['row_idx'].values]
ec_train_chal = ec_chal[f0_pos['voice_row_idx'].values]
wav_train_chal = wav_chal[f0_pos['voice_row_idx'].values]

# Unified 414-identity training pool
fn_train_all = np.vstack([fn_train_chal, fn_ext])
arc_train_all = np.vstack([arc_train_chal, arc_ext])
ec_train_all = np.vstack([ec_train_chal, ec_ext])
wav_train_all = np.vstack([wav_train_chal, wav_ext])

print(f'Training scale: {len(fn_train_all)} pairs across 414 identities!')

# Train multiple specialist two-towers:
# Tower 1: ArcFace (512) <-> WavLM (512) Bidirectional
print('[*] Fitting Tower 1: ArcFace <-> WavLM...')
v2f_arc_wav = Ridge(alpha=50.0).fit(l2_norm(wav_train_all), l2_norm(arc_train_all))
f2v_arc_wav = Ridge(alpha=50.0).fit(l2_norm(arc_train_all), l2_norm(wav_train_all))

# Tower 2: FaceNet (512) <-> ECAPA (192) Bidirectional
print('[*] Fitting Tower 2: FaceNet <-> ECAPA...')
v2f_fn_ec = Ridge(alpha=50.0).fit(l2_norm(ec_train_all), l2_norm(fn_train_all))
f2v_fn_ec = Ridge(alpha=50.0).fit(l2_norm(fn_train_all), l2_norm(ec_train_all))

# Tower 3: ArcFace (512) <-> ECAPA (192)
print('[*] Fitting Tower 3: ArcFace <-> ECAPA...')
v2f_arc_ec = Ridge(alpha=50.0).fit(l2_norm(ec_train_all), l2_norm(arc_train_all))
f2v_arc_ec = Ridge(alpha=50.0).fit(l2_norm(arc_train_all), l2_norm(ec_train_all))

# Tower 4: FaceNet (512) <-> WavLM (512)
print('[*] Fitting Tower 4: FaceNet <-> WavLM...')
v2f_fn_wav = Ridge(alpha=50.0).fit(l2_norm(wav_train_all), l2_norm(fn_train_all))
f2v_fn_wav = Ridge(alpha=50.0).fit(l2_norm(fn_train_all), l2_norm(wav_train_all))

# Multi-Scale Fusion
print('[*] Fitting Tower 5: Fused Multi-Scale...')
face_fused_train = np.hstack([l2_norm(arc_train_all), l2_norm(fn_train_all)])
voice_fused_train = np.hstack([l2_norm(wav_train_all), l2_norm(ec_train_all)])
v2f_fused = Ridge(alpha=100.0).fit(voice_fused_train, face_fused_train)
f2v_fused = Ridge(alpha=100.0).fit(face_fused_train, voice_fused_train)

# Evaluate on Fold 0
for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f'\n================= {val_name} =================')
    fn_val = l2_norm(fn_chal[df_val['row_idx'].values])
    arc_val = l2_norm(arc_chal[df_val['row_idx'].values])
    ec_val = l2_norm(ec_chal[df_val['voice_row_idx'].values])
    wav_val = l2_norm(wav_chal[df_val['voice_row_idx'].values])
    y_val = df_val['label'].values
    
    # Tower 1 score
    s_arc_wav_v2f = np.sum(l2_norm(v2f_arc_wav.predict(wav_val)) * arc_val, axis=1)
    s_arc_wav_f2v = np.sum(l2_norm(f2v_arc_wav.predict(arc_val)) * wav_val, axis=1)
    s1 = 0.5 * (s_arc_wav_v2f + s_arc_wav_f2v)
    
    # Tower 2 score
    s_fn_ec_v2f = np.sum(l2_norm(v2f_fn_ec.predict(ec_val)) * fn_val, axis=1)
    s_fn_ec_f2v = np.sum(l2_norm(f2v_fn_ec.predict(fn_val)) * ec_val, axis=1)
    s2 = 0.5 * (s_fn_ec_v2f + s_fn_ec_f2v)
    
    # Tower 3 score
    s_arc_ec_v2f = np.sum(l2_norm(v2f_arc_ec.predict(ec_val)) * arc_val, axis=1)
    s_arc_ec_f2v = np.sum(l2_norm(f2v_arc_ec.predict(arc_val)) * ec_val, axis=1)
    s3 = 0.5 * (s_arc_ec_v2f + s_arc_ec_f2v)
    
    # Tower 4 score
    s_fn_wav_v2f = np.sum(l2_norm(v2f_fn_wav.predict(wav_val)) * fn_val, axis=1)
    s_fn_wav_f2v = np.sum(l2_norm(f2v_fn_wav.predict(fn_val)) * wav_val, axis=1)
    s4 = 0.5 * (s_fn_wav_v2f + s_fn_wav_f2v)
    
    # Tower 5 score
    f_fused_val = np.hstack([arc_val, fn_val])
    v_fused_val = np.hstack([wav_val, ec_val])
    s_fused_v2f = np.sum(l2_norm(v2f_fused.predict(v_fused_val)) * l2_norm(f_fused_val), axis=1)
    s_fused_f2v = np.sum(l2_norm(f2v_fused.predict(f_fused_val)) * l2_norm(v_fused_val), axis=1)
    s5 = 0.5 * (s_fused_v2f + s_fused_f2v)
    
    print(f'Tower 1 (ArcFace <-> WavLM) EER : {compute_eer(y_val, s1):.2f}%')
    print(f'Tower 2 (FaceNet <-> ECAPA) EER : {compute_eer(y_val, s2):.2f}%')
    print(f'Tower 3 (ArcFace <-> ECAPA) EER : {compute_eer(y_val, s3):.2f}%')
    print(f'Tower 4 (FaceNet <-> WavLM) EER : {compute_eer(y_val, s4):.2f}%')
    print(f'Tower 5 (Fused Multi-Scale) EER : {compute_eer(y_val, s5):.2f}%')
    
    # Multi-Tower Ensemble
    s_ens = 0.35 * s1 + 0.25 * s2 + 0.15 * s3 + 0.10 * s4 + 0.15 * s5
    print(f'>>> Multi-Tower Ensemble EER   : {compute_eer(y_val, s_ens):.2f}%')
