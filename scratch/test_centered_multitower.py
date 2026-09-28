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

# Load Features
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

pos_train = f0_tr[f0_tr['label'] == 1]

# Stacking
fn_train = np.vstack([fn_chal[pos_train['row_idx'].values], fn_ext])
arc_train = np.vstack([arc_chal[pos_train['row_idx'].values], arc_ext])
ec_train = np.vstack([ec_chal[pos_train['voice_row_idx'].values], ec_ext])
wav_train = np.vstack([wav_chal[pos_train['voice_row_idx'].values], wav_ext])

# Centering means
m_fn, m_arc = np.mean(fn_train, axis=0, keepdims=True), np.mean(arc_train, axis=0, keepdims=True)
m_ec, m_wav = np.mean(ec_train, axis=0, keepdims=True), np.mean(wav_train, axis=0, keepdims=True)

# Train 4 Centered Specialists:
# 1. FaceNet <-> ECAPA
v2f_1 = Ridge(alpha=50.0).fit(ec_train - m_ec, fn_train - m_fn)
f2v_1 = Ridge(alpha=50.0).fit(fn_train - m_fn, ec_train - m_ec)

# 2. ArcFace <-> WavLM
v2f_2 = Ridge(alpha=50.0).fit(wav_train - m_wav, arc_train - m_arc)
f2v_2 = Ridge(alpha=50.0).fit(arc_train - m_arc, wav_train - m_wav)

# 3. FaceNet <-> WavLM
v2f_3 = Ridge(alpha=50.0).fit(wav_train - m_wav, fn_train - m_fn)
f2v_3 = Ridge(alpha=50.0).fit(fn_train - m_fn, wav_train - m_wav)

# 4. ArcFace <-> ECAPA
v2f_4 = Ridge(alpha=50.0).fit(ec_train - m_ec, arc_train - m_arc)
f2v_4 = Ridge(alpha=50.0).fit(arc_train - m_arc, ec_train - m_ec)

# 5. Fused Multi-Scale
f_fused_tr = np.hstack([l2_norm(arc_train), l2_norm(fn_train)])
v_fused_tr = np.hstack([l2_norm(wav_train), l2_norm(ec_train)])
m_f_fus = np.mean(f_fused_tr, axis=0, keepdims=True)
m_v_fus = np.mean(v_fused_tr, axis=0, keepdims=True)

v2f_5 = Ridge(alpha=50.0).fit(v_fused_tr - m_v_fus, f_fused_tr - m_f_fus)
f2v_5 = Ridge(alpha=50.0).fit(f_fused_tr - m_f_fus, v_fused_tr - m_v_fus)

for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
    print(f"\n================= {val_name} =================")
    fn_v = fn_chal[df_val['row_idx'].values] - m_fn
    arc_v = arc_chal[df_val['row_idx'].values] - m_arc
    ec_v = ec_chal[df_val['voice_row_idx'].values] - m_ec
    wav_v = wav_chal[df_val['voice_row_idx'].values] - m_wav
    y_val = df_val['label'].values
    
    # Tower 1: FaceNet <-> ECAPA
    s1 = 0.5 * (np.sum(l2_norm(v2f_1.predict(ec_v)) * l2_norm(fn_v), axis=1) +
                np.sum(l2_norm(f2v_1.predict(fn_v)) * l2_norm(ec_v), axis=1))
    
    # Tower 2: ArcFace <-> WavLM
    s2 = 0.5 * (np.sum(l2_norm(v2f_2.predict(wav_v)) * l2_norm(arc_v), axis=1) +
                np.sum(l2_norm(f2v_2.predict(arc_v)) * l2_norm(wav_v), axis=1))
    
    # Tower 3: FaceNet <-> WavLM
    s3 = 0.5 * (np.sum(l2_norm(v2f_3.predict(wav_v)) * l2_norm(fn_v), axis=1) +
                np.sum(l2_norm(f2v_3.predict(fn_v)) * l2_norm(wav_v), axis=1))
    
    # Tower 4: ArcFace <-> ECAPA
    s4 = 0.5 * (np.sum(l2_norm(v2f_4.predict(ec_v)) * l2_norm(arc_v), axis=1) +
                np.sum(l2_norm(f2v_4.predict(arc_v)) * l2_norm(ec_v), axis=1))
    
    # Tower 5: Fused
    f_fus_v = np.hstack([l2_norm(arc_chal[df_val['row_idx'].values]), l2_norm(fn_chal[df_val['row_idx'].values])]) - m_f_fus
    v_fus_v = np.hstack([l2_norm(wav_chal[df_val['voice_row_idx'].values]), l2_norm(ec_chal[df_val['voice_row_idx'].values])]) - m_v_fus
    s5 = 0.5 * (np.sum(l2_norm(v2f_5.predict(v_fus_v)) * l2_norm(f_fus_v), axis=1) +
                np.sum(l2_norm(f2v_5.predict(f_fus_v)) * l2_norm(v_fus_v), axis=1))
    
    print(f"Tower 1 (FaceNet <-> ECAPA) EER : {compute_eer(y_val, s1):.2f}%")
    print(f"Tower 2 (ArcFace <-> WavLM) EER : {compute_eer(y_val, s2):.2f}%")
    print(f"Tower 3 (FaceNet <-> WavLM) EER : {compute_eer(y_val, s3):.2f}%")
    print(f"Tower 4 (ArcFace <-> ECAPA) EER : {compute_eer(y_val, s4):.2f}%")
    print(f"Tower 5 (Fused Multi-Scale) EER : {compute_eer(y_val, s5):.2f}%")
    
    # Weighted Ensemble
    for w_fus in [0.4, 0.5, 0.6]:
        rem = (1.0 - w_fus) / 4.0
        s_ens = w_fus * s5 + rem * (s1 + s2 + s3 + s4)
        print(f"Ensemble (w_fus={w_fus:.1f}) EER          : {compute_eer(y_val, s_ens):.2f}%")
