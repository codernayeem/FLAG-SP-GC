"""
nym_v0_1: Cross-Modal Verification Model Evaluation Engine
Evaluates simple, effective models across all 7/8 extracted foundation embeddings
using 5-Fold Stratified Speaker-Disjoint Cross-Validation matching Dev Set rules.
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression, RidgeClassifier
import lightgbm as lgb

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "nym_v0_1/splits"

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def load_all_embeddings():
    print("[*] Loading extracted foundation embeddings...")
    embeddings = {}
    
    # 4 Face Models (512-d each)
    embeddings['face_facenet'] = pd.read_parquet(REPO_ROOT / 'nym_data/face/facenet/train_real_facenet_512d.parquet').values.astype(np.float32)
    embeddings['face_adaface'] = pd.read_parquet(REPO_ROOT / 'nym_data/face/adaface/train_real_adaface_512d.parquet').values.astype(np.float32)
    embeddings['face_arcface_buffalo'] = pd.read_parquet(REPO_ROOT / 'nym_data/face/arcface_buffalo/train_real_arcface_512d.parquet').values.astype(np.float32)
    embeddings['face_arcface_r100'] = pd.read_parquet(REPO_ROOT / 'nym_data/face/arcface_r100/train_real_r100_512d.parquet').values.astype(np.float32)
    
    # Voice Models: WavLM (512-d) and ECAPA (192-d)
    embeddings['voice_wavlm_full'] = pd.read_parquet(REPO_ROOT / 'nym_data/voice/wavlm/train_real_wavlm_full.parquet').values.astype(np.float32)
    embeddings['voice_wavlm_seg_mean'] = pd.read_parquet(REPO_ROOT / 'nym_data/voice/wavlm/train_real_wavlm_seg_mean.parquet').values.astype(np.float32)
    embeddings['voice_ecapa_full'] = pd.read_parquet(REPO_ROOT / 'nym_data/voice/ecapa/train_real_ecapa_full.parquet').values.astype(np.float32)
    embeddings['voice_ecapa_seg_mean'] = pd.read_parquet(REPO_ROOT / 'nym_data/voice/ecapa/train_real_ecapa_seg_mean.parquet').values.astype(np.float32)
    
    # Normalize all vectors to unit sphere
    for k in embeddings:
        norms = np.linalg.norm(embeddings[k], axis=1, keepdims=True)
        embeddings[k] /= np.maximum(norms, 1e-12)
        
    print(f"[+] Loaded {len(embeddings)} normalized feature matrices.")
    return embeddings

def fit_ridge_head(V_train_pos, F_train_pos, reg=100.0):
    """
    Fits closed-form linear mapping from Voice space to Face space on positive pairs:
    W = (V^T V + reg * I)^-1 V^T F
    """
    D_v = V_train_pos.shape[1]
    A = V_train_pos.T @ V_train_pos + reg * np.eye(D_v, dtype=np.float32)
    B = V_train_pos.T @ F_train_pos
    W = np.linalg.solve(A, B)
    return W

def score_pairs_with_projection(F_all, V_all, W, f_indices, v_indices):
    """
    Given face indices and voice indices, projects voice into face space and computes cosine similarity.
    """
    F_sub = F_all[f_indices]
    V_sub = V_all[v_indices]
    V_proj = V_sub @ W
    V_proj /= np.maximum(np.linalg.norm(V_proj, axis=1, keepdims=True), 1e-12)
    scores = np.sum(F_sub * V_proj, axis=1)
    return scores

def run_5fold_evaluation():
    t0 = time.time()
    embs = load_all_embeddings()
    
    # Define Face and Voice combinations to test
    face_keys = ['face_facenet', 'face_adaface', 'face_arcface_buffalo', 'face_arcface_r100']
    voice_keys = ['voice_wavlm_full', 'voice_wavlm_seg_mean', 'voice_ecapa_full', 'voice_ecapa_seg_mean']
    
    # Pre-build concatenated embeddings for early fusion
    embs['face_all_concat'] = np.hstack([embs[k] for k in face_keys])
    embs['face_all_concat'] /= np.linalg.norm(embs['face_all_concat'], axis=1, keepdims=True)
    
    embs['voice_all_concat'] = np.hstack([embs[k] for k in voice_keys])
    embs['voice_all_concat'] /= np.linalg.norm(embs['voice_all_concat'], axis=1, keepdims=True)
    
    models_to_test = []
    
    # 1. Individual pairs
    for f_k in face_keys:
        for v_k in voice_keys:
            f_name = f_k.removeprefix('face_')
            v_name = v_k.removeprefix('voice_')
            name = f"{f_name} + {v_name}"
            models_to_test.append(('single_head', name, f_k, v_k))
            
    # 2. Concatenated early fusion
    models_to_test.append(('single_head', 'Concatenated Early Fusion (All 4 Face + All 4 Voice)', 'face_all_concat', 'voice_all_concat'))
    
    # Results dictionary: model_name -> list of (ng_eer, g_eer, avg_eer) per fold
    results = {m[1]: {'no_gender': [], 'gender': [], 'overall': []} for m in models_to_test}
    results['Top-4 Ensemble (Average)'] = {'no_gender': [], 'gender': [], 'overall': []}
    results['All-16 Ensemble (Average)'] = {'no_gender': [], 'gender': [], 'overall': []}
    results['Meta-Learner: Logistic Regression'] = {'no_gender': [], 'gender': [], 'overall': []}
    results['Meta-Learner: LightGBM GBDT'] = {'no_gender': [], 'gender': [], 'overall': []}
    
    print("\n" + "=" * 90)
    print(" EXECUTING 5-FOLD SPEAKER-DISJOINT CV EVALUATION (DEV-SET PROTOCOL)")
    print("=" * 90)
    
    for fold in range(5):
        print(f"\n--- Processing Fold {fold} ---")
        df_train = pd.read_parquet(SPLITS_DIR / f"fold_{fold}_train.parquet")
        df_val_ng = pd.read_parquet(SPLITS_DIR / f"fold_{fold}_val_no_gender.parquet")
        df_val_g = pd.read_parquet(SPLITS_DIR / f"fold_{fold}_val_gender.parquet")
        
        # Positive pairs in train for fitting projections
        train_pos = df_train[df_train['label'] == 1]
        tr_f_idx = train_pos['row_idx'].values
        tr_v_idx = train_pos['voice_row_idx'].values
        
        # Validation indices
        val_ng_f_idx = df_val_ng['row_idx'].values
        val_ng_v_idx = df_val_ng['voice_row_idx'].values
        y_val_ng = df_val_ng['label'].values
        
        val_g_f_idx = df_val_g['row_idx'].values
        val_g_v_idx = df_val_g['voice_row_idx'].values
        y_val_g = df_val_g['label'].values
        
        # Train and evaluate single-head projections
        head_scores_train = {}
        head_scores_val_ng = {}
        head_scores_val_g = {}
        
        for m_type, name, f_k, v_k in models_to_test:
            F = embs[f_k]
            V = embs[v_k]
            
            # Fit projection on positive training pairs
            W = fit_ridge_head(V[tr_v_idx], F[tr_f_idx], reg=100.0)
            
            # Predict validation scores
            s_val_ng = score_pairs_with_projection(F, V, W, val_ng_f_idx, val_ng_v_idx)
            s_val_g = score_pairs_with_projection(F, V, W, val_g_f_idx, val_g_v_idx)
            
            # Predict train scores (for meta-learner)
            s_train = score_pairs_with_projection(F, V, W, df_train['row_idx'].values, df_train['voice_row_idx'].values)
            
            head_scores_train[name] = s_train
            head_scores_val_ng[name] = s_val_ng
            head_scores_val_g[name] = s_val_g
            
            eer_ng = compute_eer(y_val_ng, s_val_ng)
            eer_g = compute_eer(y_val_g, s_val_g)
            eer_avg = (eer_ng + eer_g) / 2.0
            
            results[name]['no_gender'].append(eer_ng)
            results[name]['gender'].append(eer_g)
            results[name]['overall'].append(eer_avg)
            
        # Top-4 Ensemble: (facenet + wavlm_full, facenet + ecapa_full, arcface_r100 + wavlm_full, arcface_buffalo + wavlm_full)
        top4_names = [
            'facenet + wavlm_full',
            'facenet + ecapa_full',
            'arcface_r100 + wavlm_full',
            'arcface_buffalo + wavlm_full'
        ]
        s_top4_ng = np.mean([head_scores_val_ng[k] for k in top4_names], axis=0)
        s_top4_g = np.mean([head_scores_val_g[k] for k in top4_names], axis=0)
        
        eer_t4_ng = compute_eer(y_val_ng, s_top4_ng)
        eer_t4_g = compute_eer(y_val_g, s_top4_g)
        eer_t4_avg = (eer_t4_ng + eer_t4_g) / 2.0
        results['Top-4 Ensemble (Average)']['no_gender'].append(eer_t4_ng)
        results['Top-4 Ensemble (Average)']['gender'].append(eer_t4_g)
        results['Top-4 Ensemble (Average)']['overall'].append(eer_t4_avg)
        
        # All-16 Ensemble
        all16_names = [m[1] for m in models_to_test if m[0] == 'single_head' and 'All 4' not in m[1]]
        s_all16_ng = np.mean([head_scores_val_ng[k] for k in all16_names], axis=0)
        s_all16_g = np.mean([head_scores_val_g[k] for k in all16_names], axis=0)
        
        eer_a16_ng = compute_eer(y_val_ng, s_all16_ng)
        eer_a16_g = compute_eer(y_val_g, s_all16_g)
        eer_a16_avg = (eer_a16_ng + eer_a16_g) / 2.0
        results['All-16 Ensemble (Average)']['no_gender'].append(eer_a16_ng)
        results['All-16 Ensemble (Average)']['gender'].append(eer_a16_g)
        results['All-16 Ensemble (Average)']['overall'].append(eer_a16_avg)
        
        # Meta-Learner: Feature matrix from all 16 projection scores
        X_train_meta = np.column_stack([head_scores_train[k] for k in all16_names])
        X_val_ng_meta = np.column_stack([head_scores_val_ng[k] for k in all16_names])
        X_val_g_meta = np.column_stack([head_scores_val_g[k] for k in all16_names])
        y_train = df_train['label'].values
        
        # A. Logistic Regression
        lr = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        lr.fit(X_train_meta, y_train)
        s_lr_ng = lr.predict_proba(X_val_ng_meta)[:, 1]
        s_lr_g = lr.predict_proba(X_val_g_meta)[:, 1]
        
        eer_lr_ng = compute_eer(y_val_ng, s_lr_ng)
        eer_lr_g = compute_eer(y_val_g, s_lr_g)
        eer_lr_avg = (eer_lr_ng + eer_lr_g) / 2.0
        results['Meta-Learner: Logistic Regression']['no_gender'].append(eer_lr_ng)
        results['Meta-Learner: Logistic Regression']['gender'].append(eer_lr_g)
        results['Meta-Learner: Logistic Regression']['overall'].append(eer_lr_avg)
        
        # B. LightGBM
        lgb_clf = lgb.LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
        lgb_clf.fit(X_train_meta, y_train)
        s_lgb_ng = lgb_clf.predict_proba(X_val_ng_meta)[:, 1]
        s_lgb_g = lgb_clf.predict_proba(X_val_g_meta)[:, 1]
        
        eer_lgb_ng = compute_eer(y_val_ng, s_lgb_ng)
        eer_lgb_g = compute_eer(y_val_g, s_lgb_g)
        eer_lgb_avg = (eer_lgb_ng + eer_lgb_g) / 2.0
        results['Meta-Learner: LightGBM GBDT']['no_gender'].append(eer_lgb_ng)
        results['Meta-Learner: LightGBM GBDT']['gender'].append(eer_lgb_g)
        results['Meta-Learner: LightGBM GBDT']['overall'].append(eer_lgb_avg)
        
        print(f"  Fold {fold} Top-4 Ens EER: No-Gen={eer_t4_ng:.2f}% | Gen={eer_t4_g:.2f}% | Overall={eer_t4_avg:.2f}%")
        print(f"  Fold {fold} All-16 Ens EER: No-Gen={eer_a16_ng:.2f}% | Gen={eer_a16_g:.2f}% | Overall={eer_a16_avg:.2f}%")
        print(f"  Fold {fold} LogReg EER:    No-Gen={eer_lr_ng:.2f}% | Gen={eer_lr_g:.2f}% | Overall={eer_lr_avg:.2f}%")
        print(f"  Fold {fold} LightGBM EER:  No-Gen={eer_lgb_ng:.2f}% | Gen={eer_lgb_g:.2f}% | Overall={eer_lgb_avg:.2f}%")
        
    t1 = time.time()
    print(f"\n[OK] 5-Fold Evaluation finished in {t1 - t0:.2f} seconds.")
    
    # Build summary table
    summary_rows = []
    for model_name, metrics in results.items():
        ng_mean = np.mean(metrics['no_gender'])
        ng_std = np.std(metrics['no_gender'])
        g_mean = np.mean(metrics['gender'])
        g_std = np.std(metrics['gender'])
        ov_mean = np.mean(metrics['overall'])
        ov_std = np.std(metrics['overall'])
        
        summary_rows.append({
            'Model / Architecture': model_name,
            'No-Gender EER (%)': f"{ng_mean:.2f} +/- {ng_std:.2f}",
            'Gender EER (%)': f"{g_mean:.2f} +/- {g_std:.2f}",
            'Overall EER (%)': f"{ov_mean:.2f} +/- {ov_std:.2f}",
            'raw_overall_mean': ov_mean
        })
        
    df_summary = pd.DataFrame(summary_rows).sort_values('raw_overall_mean').reset_index(drop=True)
    df_summary['Rank'] = np.arange(1, len(df_summary) + 1)
    df_summary = df_summary[['Rank', 'Model / Architecture', 'No-Gender EER (%)', 'Gender EER (%)', 'Overall EER (%)']]
    
    print("\n" + "=" * 90)
    print(" 5-FOLD CROSS-VALIDATION SUMMARY REPORT (ALL EMBEDDINGS)")
    print("=" * 90)
    print(df_summary.to_string(index=False))
    
    # Save results to CSV and Markdown in nym_v0_1
    out_dir = REPO_ROOT / "nym_v0_1"
    df_summary.to_csv(out_dir / "cv_benchmark_summary.csv", index=False)
    
    return df_summary, results

if __name__ == "__main__":
    run_5fold_evaluation()
