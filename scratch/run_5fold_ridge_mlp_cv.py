import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPRegressor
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
print(" 5-FOLD CV BENCHMARK: HYBRID RIDGE + MLP ON 414 IDENTITIES")
print("=" * 80)

# 1. Load Features (Exact R100)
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

results = []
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
    
    f_mean = np.mean(f_all_tr, axis=0, keepdims=True)
    v_mean = np.mean(v_all_tr, axis=0, keepdims=True)
    
    f_tr_c = f_all_tr - f_mean
    v_tr_c = v_all_tr - v_mean
    
    # 1. Ridge
    v2f_r = Ridge(alpha=50.0).fit(v_tr_c, f_tr_c)
    f2v_r = Ridge(alpha=50.0).fit(f_tr_c, v_tr_c)
    
    # 2. MLP
    mlp_v2f = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
    mlp_v2f.fit(v_tr_c, f_tr_c)
    mlp_f2v = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
    mlp_f2v.fit(f_tr_c, v_tr_c)
    
    def score_val(df_val):
        f_val = face_chal_fused[df_val['row_idx'].values] - f_mean
        v_val = voice_chal_fused[df_val['voice_row_idx'].values] - v_mean
        y_val = df_val['label'].values
        
        # Ridge scores
        s_r_v2f = np.sum(l2_norm(v2f_r.predict(v_val)) * l2_norm(f_val), axis=1)
        s_r_f2v = np.sum(l2_norm(f2v_r.predict(f_val)) * l2_norm(v_val), axis=1)
        s_r = 0.5 * (s_r_v2f + s_r_f2v)
        
        # MLP scores
        s_m_v2f = np.sum(l2_norm(mlp_v2f.predict(v_val)) * l2_norm(f_val), axis=1)
        s_m_f2v = np.sum(l2_norm(mlp_f2v.predict(f_val)) * l2_norm(v_val), axis=1)
        s_m = 0.5 * (s_m_v2f + s_m_f2v)
        
        # Hybrid blend (0.6 Ridge + 0.4 MLP)
        s_hybrid = 0.65 * s_r + 0.35 * s_m
        return compute_eer(y_val, s_r), compute_eer(y_val, s_m), compute_eer(y_val, s_hybrid)
        
    ng_r, ng_m, ng_h = score_val(df_val_ng)
    g_r, g_m, g_h = score_val(df_val_g)
    
    elapsed = time.time() - t0
    print(f"Fold {fold} ({elapsed:.1f}s):")
    print(f"   No-Gender: Ridge={ng_r:.2f}% | MLP={ng_m:.2f}% | Hybrid={ng_h:.2f}%")
    print(f"   Gender   : Ridge={g_r:.2f}% | MLP={g_m:.2f}% | Hybrid={g_h:.2f}%")
    print(f"   Fold Mean: Ridge={0.5*(ng_r+g_r):.2f}% | Hybrid={0.5*(ng_h+g_h):.2f}%")
    
    results.append({
        'fold': fold,
        'ng_ridge': ng_r, 'ng_mlp': ng_m, 'ng_hybrid': ng_h,
        'g_ridge': g_r, 'g_mlp': g_m, 'g_hybrid': g_h,
        'mean_hybrid': 0.5 * (ng_h + g_h)
    })

df_all = pd.DataFrame(results)
print("\n" + "=" * 80)
print(" 5-FOLD CV SUMMARY: HYBRID RIDGE + MLP")
print("=" * 80)
print(f"Mean No-Gender: Ridge = {df_all['ng_ridge'].mean():.2f}% | MLP = {df_all['ng_mlp'].mean():.2f}% | Hybrid = {df_all['ng_hybrid'].mean():.2f}%")
print(f"Mean Gender   : Ridge = {df_all['g_ridge'].mean():.2f}% | MLP = {df_all['g_mlp'].mean():.2f}% | Hybrid = {df_all['g_hybrid'].mean():.2f}%")
print(f"Mean Overall  : Ridge = {0.5*(df_all['ng_ridge'].mean()+df_all['g_ridge'].mean()):.2f}% | Hybrid = {df_all['mean_hybrid'].mean():.2f}%")
print("=" * 80)
