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

# Test multi-regularization ensemble across all 5 folds
results = []
for fold in range(5):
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
    
    # Train multiple alphas: 10, 25, 50, 100
    alphas = [10.0, 25.0, 50.0, 100.0]
    models = []
    for a in alphas:
        v2f = Ridge(alpha=a).fit(v_tr_c, f_tr_c)
        f2v = Ridge(alpha=a).fit(f_tr_c, v_tr_c)
        models.append((v2f, f2v))
        
    def ensemble_score(df_val):
        f_val = face_chal_fused[df_val['row_idx'].values] - f_mean
        v_val = voice_chal_fused[df_val['voice_row_idx'].values] - v_mean
        y_val = df_val['label'].values
        
        all_scores = []
        for v2f, f2v in models:
            s_v2f = np.sum(l2_norm(v2f.predict(v_val)) * l2_norm(f_val), axis=1)
            s_f2v = np.sum(l2_norm(f2v.predict(f_val)) * l2_norm(v_val), axis=1)
            all_scores.append(0.5 * (s_v2f + s_f2v))
            
        s_ens = np.mean(all_scores, axis=0)
        return compute_eer(y_val, s_ens)
        
    eer_ng = ensemble_score(df_val_ng)
    eer_g = ensemble_score(df_val_g)
    results.append({'fold': fold, 'ng': eer_ng, 'g': eer_g, 'mean': 0.5 * (eer_ng + eer_g)})
    print(f"Fold {fold}: NG = {eer_ng:.2f}% | G = {eer_g:.2f}% | Mean = {0.5 * (eer_ng + eer_g):.2f}%")

df_all = pd.DataFrame(results)
print("\n" + "=" * 80)
print(f"MULTI-ALPHA ENSEMBLE 5-FOLD CV: NG = {df_all['ng'].mean():.2f}% | G = {df_all['g'].mean():.2f}% | Overall = {df_all['mean'].mean():.2f}%")
print("=" * 80)
