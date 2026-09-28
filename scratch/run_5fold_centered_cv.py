import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import time

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

print("=" * 80)
print(" 5-FOLD CV BENCHMARK: CENTERED MULTI-SCALE RIDGE (414 IDENTITIES)")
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

splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')

results = []

for alpha in [25.0, 50.0, 100.0]:
    print(f"\n--- EVALUATING ALL 5 FOLDS AT ALPHA = {alpha} ---")
    fold_res = []
    for fold in range(5):
        t0 = time.time()
        df_train = pd.read_parquet(splits_dir / f'fold_{fold}_train.parquet')
        df_val_ng = pd.read_parquet(splits_dir / f'fold_{fold}_val_no_gender.parquet')
        df_val_g = pd.read_parquet(splits_dir / f'fold_{fold}_val_gender.parquet')
        
        pos_train = df_train[df_train['label'] == 1]
        f_chal_tr = face_chal_fused[pos_train['row_idx'].values]
        v_chal_tr = voice_chal_fused[pos_train['voice_row_idx'].values]
        
        f_all_tr = np.vstack([f_chal_tr, face_ext_fused])
        v_all_tr = np.vstack([v_chal_tr, voice_ext_fused])
        
        # Center training features
        f_mean = np.mean(f_all_tr, axis=0, keepdims=True)
        v_mean = np.mean(v_all_tr, axis=0, keepdims=True)
        
        f_tr_c = f_all_tr - f_mean
        v_tr_c = v_all_tr - v_mean
        
        v2f = Ridge(alpha=alpha).fit(v_tr_c, f_tr_c)
        f2v = Ridge(alpha=alpha).fit(f_tr_c, v_tr_c)
        
        def score_val(df_val):
            f_val = face_chal_fused[df_val['row_idx'].values] - f_mean
            v_val = voice_chal_fused[df_val['voice_row_idx'].values] - v_mean
            y_val = df_val['label'].values
            
            s_v2f = np.sum(l2_norm(v2f.predict(v_val)) * l2_norm(f_val), axis=1)
            s_f2v = np.sum(l2_norm(f2v.predict(f_val)) * l2_norm(v_val), axis=1)
            return compute_eer(y_val, 0.5 * (s_v2f + s_f2v))
            
        eer_ng = score_val(df_val_ng)
        eer_g = score_val(df_val_g)
        fold_res.append({'fold': fold, 'ng': eer_ng, 'g': eer_g, 'mean': 0.5 * (eer_ng + eer_g)})
        print(f"Fold {fold}: NG = {eer_ng:.2f}% | G = {eer_g:.2f}% | Mean = {0.5 * (eer_ng + eer_g):.2f}%")
        
    df_cur = pd.DataFrame(fold_res)
    print(f"OVERALL MEAN (Alpha={alpha}): No-Gender = {df_cur['ng'].mean():.2f}% | Gender = {df_cur['g'].mean():.2f}% | Overall = {df_cur['mean'].mean():.2f}%")
