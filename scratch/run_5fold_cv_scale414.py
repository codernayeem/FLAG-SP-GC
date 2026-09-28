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
print(" 5-FOLD CROSS-VALIDATION BENCHMARK: 56 CHALLENGE IDs vs 414 UNIFIED IDs")
print("=" * 80)

# 1. Load Challenge Features
print("[*] Loading Challenge Features...")
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

face_chal_fused = np.hstack([l2_norm(arc_chal), l2_norm(fn_chal)])
voice_chal_fused = np.hstack([l2_norm(wav_chal), l2_norm(ec_chal)])

# 2. Load External Features
print("[*] Loading External Features (VoxCeleb2 Test + MAV-Celeb v1 + MAV-Celeb v3)...")
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

face_ext_fused = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
voice_ext_fused = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

print(f"Challenge fused shapes: Face={face_chal_fused.shape}, Voice={voice_chal_fused.shape}")
print(f"External fused shapes : Face={face_ext_fused.shape}, Voice={voice_ext_fused.shape}")

splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')

results = []

for fold in range(5):
    t0 = time.time()
    df_train = pd.read_parquet(splits_dir / f'fold_{fold}_train.parquet')
    df_val_ng = pd.read_parquet(splits_dir / f'fold_{fold}_val_no_gender.parquet')
    df_val_g = pd.read_parquet(splits_dir / f'fold_{fold}_val_gender.parquet')
    
    # Train positives for challenge
    pos_train = df_train[df_train['label'] == 1]
    f_chal_tr = face_chal_fused[pos_train['row_idx'].values]
    v_chal_tr = voice_chal_fused[pos_train['voice_row_idx'].values]
    
    # Combined with external
    f_all_tr = np.vstack([f_chal_tr, face_ext_fused])
    v_all_tr = np.vstack([v_chal_tr, voice_ext_fused])
    
    # --- MODEL A: BASELINE (Challenge 56 IDs only) ---
    v2f_base = Ridge(alpha=100.0).fit(v_chal_tr, f_chal_tr)
    f2v_base = Ridge(alpha=100.0).fit(f_chal_tr, v_chal_tr)
    
    # --- MODEL B: SCALE-414 (Challenge + 358 External IDs) ---
    v2f_414 = Ridge(alpha=100.0).fit(v_all_tr, f_all_tr)
    f2v_414 = Ridge(alpha=100.0).fit(f_all_tr, v_all_tr)
    
    # Evaluation function
    def score_model(v2f, f2v, df_val):
        f_val = face_chal_fused[df_val['row_idx'].values]
        v_val = voice_chal_fused[df_val['voice_row_idx'].values]
        y_val = df_val['label'].values
        
        s_v2f = np.sum(l2_norm(v2f.predict(v_val)) * l2_norm(f_val), axis=1)
        s_f2v = np.sum(l2_norm(f2v.predict(f_val)) * l2_norm(v_val), axis=1)
        s_sym = 0.5 * (s_v2f + s_f2v)
        return compute_eer(y_val, s_sym)
    
    eer_base_ng = score_model(v2f_base, f2v_base, df_val_ng)
    eer_base_g = score_model(v2f_base, f2v_base, df_val_g)
    
    eer_414_ng = score_model(v2f_414, f2v_414, df_val_ng)
    eer_414_g = score_model(v2f_414, f2v_414, df_val_g)
    
    elapsed = time.time() - t0
    print(f"Fold {fold} ({elapsed:.1f}s):")
    print(f"   No-Gender: Base={eer_base_ng:.2f}% -> Scale-414={eer_414_ng:.2f}%  (diff = {eer_414_ng - eer_base_ng:+.2f}%)")
    print(f"   Gender   : Base={eer_base_g:.2f}% -> Scale-414={eer_414_g:.2f}%  (diff = {eer_414_g - eer_base_g:+.2f}%)")
    
    results.append({
        'fold': fold,
        'base_ng': eer_base_ng,
        '414_ng': eer_414_ng,
        'base_g': eer_base_g,
        '414_g': eer_414_g
    })

df_res = pd.DataFrame(results)
print("\n" + "=" * 80)
print(" SUMMARY: 5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 80)
print(f"Mean No-Gender: Baseline = {df_res['base_ng'].mean():.2f}% -> Scale-414 = {df_res['414_ng'].mean():.2f}%  (diff = {df_res['414_ng'].mean() - df_res['base_ng'].mean():+.2f}%)")
print(f"Mean Gender   : Baseline = {df_res['base_g'].mean():.2f}% -> Scale-414 = {df_res['414_g'].mean():.2f}%  (diff = {df_res['414_g'].mean() - df_res['base_g'].mean():+.2f}%)")
print(f"Mean Overall  : Baseline = {(df_res['base_ng'].mean() + df_res['base_g'].mean())/2:.2f}% -> Scale-414 = {(df_res['414_ng'].mean() + df_res['414_g'].mean())/2:.2f}%")
print("=" * 80)
