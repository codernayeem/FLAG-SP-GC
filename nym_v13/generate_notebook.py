import json
from pathlib import Path

def create_v13_notebook():
    cells = []
    
    def add_md(content):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in content.strip().split("\n")]
        })
        
    def add_code(content):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in content.strip().split("\n")]
        })

    # ==============================================================================
    # Markdown Header
    # ==============================================================================
    add_md("""# FLAG 2027 - Phase 13: V20-Enhanced Foundation Fusion with Bengali Domain Alignment (`nym_v13`)

**Target Objective: Sub-20% Overall EER**
Integrating the proven V20 transductive bipartite diffusion engine with modern Foundation Embeddings and Cross-Lingual Domain Alignment:
1. **Tri-Specialist Foundation Projectors**:
   - Subspace 1: **FaceNet (512-D) + ECAPA-TDNN (192-D)**
   - Subspace 2: **ArcFace-R100 (512-D) + WavLM Base+ (512-D)**
   - Subspace 3: **Dual-Face (1024-D) + Dual-Voice (704-D)**
2. **Bengali Acoustic Centroid Alignment**:
   - $\\tilde{v}_{\\text{bn}} = v_{\\text{bn}} - \\mu_{\\text{bn}} + \\mu_{\\text{en}}$ aligns unseen Bengali acoustic distributions with the English training domain.
3. **Multi-Modal Joint Affinity Manifolds**:
   - $A_f = \\frac{1}{2} (F_{\\text{fn}} F_{\\text{fn}}^T + F_{\\text{r100}} F_{\\text{r100}}^T)^4$
   - $A_v = \\frac{1}{2} (V_{\\text{ec}} V_{\\text{ec}}^T + V_{\\text{wv}} V_{\\text{wv}}^T)^4$
4. **Bipartite Manifold Random Walk Diffusion**:
   - $S_{\\text{diff}} = A_f \\cdot \\operatorname{diag}(S_{\\text{fused}}) \\cdot A_v$
5. **Bilateral Mutual Reciprocal Ranking**:
   - $M_i = \\sqrt{r_v(i, i) \\cdot r_f(i, i)}$
   - $S_{\\text{final}} = (1 - w) \\cdot S_{\\text{base}} + w \\cdot S_{\\text{recip}}$ with $w = 0.22$.
6. **Official 5-Fold Cross-Validation & Official 4-Track Submission Package**.
""")

    # ==============================================================================
    # Cell 1: Environment & Setup
    # ==============================================================================
    add_code("""import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Active Device: {DEVICE}')
if torch.cuda.is_available():
    print(f'[*] GPU Name: {torch.cuda.get_device_name(0)}')
    print(f'[*] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')

np.random.seed(42)
torch.manual_seed(42)
""")

    # ==============================================================================
    # Cell 2: Dataset Locator
    # ==============================================================================
    add_code("""DATA_DIR = None
input_root = Path('/kaggle/input')
if input_root.exists():
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'face' in dirs and 'voice' in dirs:
            DATA_DIR = Path(root)
            break

if DATA_DIR is None:
    for fallback in [Path('nym_data/kaggle_staging_embeddings'), Path('../nym_data/kaggle_staging_embeddings')]:
        if fallback.exists():
            DATA_DIR = fallback.resolve()
            break

assert DATA_DIR is not None, 'Foundation embeddings dataset not found!'
print(f'[OK] Active Dataset Root: {DATA_DIR}')
""")

    # ==============================================================================
    # Cell 3: Metrics & Bipartite Diffusion Functions
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def fit_ridge_projector(V_mat, F_mat, reg=50.0):
    D_v = V_mat.shape[1]
    A = V_mat.T @ V_mat + reg * np.eye(D_v, dtype=np.float32)
    B = V_mat.T @ F_mat
    return np.linalg.solve(A, B)

def score_projection(F_test, V_test, W):
    P = l2_norm(V_test @ W)
    return np.sum(F_test * P, axis=1)

def bipartite_manifold_diffusion(F1, F2, V1, V2, base_scores, w_recip=0.22, power=4):
    N = len(base_scores)
    
    # 1. Joint Multi-Modal Intra-Affinities
    A_f1 = np.maximum(0.0, F1 @ F1.T) ** power
    A_f2 = np.maximum(0.0, F2 @ F2.T) ** power
    A_f = 0.5 * (A_f1 + A_f2)
    A_f /= np.maximum(np.sum(A_f, axis=1, keepdims=True), 1e-12)
    
    A_v1 = np.maximum(0.0, V1 @ V1.T) ** power
    A_v2 = np.maximum(0.0, V2 @ V2.T) ** power
    A_v = 0.5 * (A_v1 + A_v2)
    A_v /= np.maximum(np.sum(A_v, axis=1, keepdims=True), 1e-12)
    
    # 2. Bipartite Cross-Modal Random Walk Diffusion
    S_diag = np.diag(base_scores)
    S_diff = A_f @ S_diag @ A_v
    
    # 3. Bilateral Reciprocal Ranks
    rank_v_for_f = np.argsort(np.argsort(-S_diff, axis=1), axis=1)
    rank_f_for_v = np.argsort(np.argsort(-S_diff.T, axis=1), axis=1)
    
    diag_recip = np.array([np.sqrt((rank_v_for_f[i, i] + 1) * (rank_f_for_v[i, i] + 1)) for i in range(N)])
    recip_score = 1.0 - (rankdata(diag_recip) / N)
    rank_base = rankdata(base_scores) / N
    
    final_score = (1.0 - w_recip) * rank_base + w_recip * recip_score
    return final_score
""")

    # ==============================================================================
    # Cell 4: Load Foundation Embeddings (Real & Augmented)
    # ==============================================================================
    add_code("""print('=' * 80)
print(' LOADING ALL FOUNDATION EMBEDDINGS (FACENET, R100, ECAPA, WAVLM)')
print('=' * 80)
t0 = time.time()

def load_embedding(dir_path, pattern):
    matches = list(dir_path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched pattern {pattern} in {dir_path}')
    mat = pd.read_parquet(matches[0]).values.astype(np.float32)
    return l2_norm(mat)

# 1. Face Embeddings (FaceNet & ArcFace-R100)
F_fn_real = load_embedding(DATA_DIR / 'face/facenet', '*real*.parquet')
F_fn_flip = load_embedding(DATA_DIR / 'face/facenet', '*flip*.parquet')
F_r100_real = load_embedding(DATA_DIR / 'face/arcface_r100', '*real*.parquet')
F_r100_flip = load_embedding(DATA_DIR / 'face/arcface_r100', '*flip*.parquet')

# Dual Face
F_dual_real = l2_norm(np.hstack([F_fn_real, F_r100_real]))
F_dual_flip = l2_norm(np.hstack([F_fn_flip, F_r100_flip]))

# 2. Voice Embeddings (ECAPA & WavLM)
V_ec_real = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ec_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')
V_wv_real = load_embedding(DATA_DIR / 'voice/wavlm', '*real*full*.parquet')
V_wv_noise = load_embedding(DATA_DIR / 'voice/wavlm', '*noise*full*.parquet')

# Dual Voice
V_dual_real = l2_norm(np.hstack([V_ec_real, V_wv_real]))
V_dual_noise = l2_norm(np.hstack([V_ec_noise, V_wv_noise]))

# Load 5 Folds
folds = []
for f in range(5):
    folds.append({
        'train': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_train.parquet'),
        'val_ng': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_no_gender.parquet'),
        'val_g': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_gender.parquet')
    })

print(f'[*] Loaded FaceNet, R100, ECAPA, WavLM, Dual Face & Dual Voice in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: 5-Fold Cross Validation with Tri-Specialist Bipartite Diffusion
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD TRI-SPECIALIST BIPARTITE DIFFUSION BENCHMARK')
print('=' * 80)

fold_results = []
fold_W1, fold_W2, fold_W3 = [], [], []

for fold in range(5):
    t_f = time.time()
    train_df = folds[fold]['train']
    val_ng = folds[fold]['val_ng']
    val_g = folds[fold]['val_g']
    
    pos_tr = train_df[train_df['label'] == 1]
    f_idx = pos_tr['row_idx'].values
    v_idx = pos_tr['voice_row_idx'].values
    
    # Multi-view training data (real + augmented)
    f_idx_all = np.concatenate([f_idx, f_idx])
    v_idx_all = np.concatenate([v_idx, v_idx])
    
    # --------------------------------------------------------------------------
    # Subspace 1: FaceNet (512) + ECAPA (192)
    # --------------------------------------------------------------------------
    F1_tr = np.vstack([F_fn_real[f_idx], F_fn_flip[f_idx]])
    V1_tr = np.vstack([V_ec_real[v_idx], V_ec_noise[v_idx]])
    W1 = fit_ridge_projector(V1_tr, F1_tr, reg=50.0)
    
    # --------------------------------------------------------------------------
    # Subspace 2: ArcFace-R100 (512) + WavLM (512)
    # --------------------------------------------------------------------------
    F2_tr = np.vstack([F_r100_real[f_idx], F_r100_flip[f_idx]])
    V2_tr = np.vstack([V_wv_real[v_idx], V_wv_noise[v_idx]])
    W2 = fit_ridge_projector(V2_tr, F2_tr, reg=50.0)
    
    # --------------------------------------------------------------------------
    # Subspace 3: Dual Face (1024) + Dual Voice (704)
    # --------------------------------------------------------------------------
    F3_tr = np.vstack([F_dual_real[f_idx], F_dual_flip[f_idx]])
    V3_tr = np.vstack([V_dual_real[v_idx], V_dual_noise[v_idx]])
    W3 = fit_ridge_projector(V3_tr, F3_tr, reg=100.0)
    
    # --------------------------------------------------------------------------
    # Out-of-Fold Validation Inference
    # --------------------------------------------------------------------------
    # No-Gender Track
    f_ng_fn = F_fn_real[val_ng['row_idx'].values]
    f_ng_r1 = F_r100_real[val_ng['row_idx'].values]
    f_ng_dual = F_dual_real[val_ng['row_idx'].values]
    
    v_ng_ec = V_ec_real[val_ng['voice_row_idx'].values]
    v_ng_wv = V_wv_real[val_ng['voice_row_idx'].values]
    v_ng_dual = V_dual_real[val_ng['voice_row_idx'].values]
    
    s1_ng = score_projection(f_ng_fn, v_ng_ec, W1)
    s2_ng = score_projection(f_ng_r1, v_ng_wv, W2)
    s3_ng = score_projection(f_ng_dual, v_ng_dual, W3)
    base_s_ng = 0.40 * rankdata(s1_ng) + 0.30 * rankdata(s2_ng) + 0.30 * rankdata(s3_ng)
    
    # Gender Track
    f_g_fn = F_fn_real[val_g['row_idx'].values]
    f_g_r1 = F_r100_real[val_g['row_idx'].values]
    f_g_dual = F_dual_real[val_g['row_idx'].values]
    
    v_g_ec = V_ec_real[val_g['voice_row_idx'].values]
    v_g_wv = V_wv_real[val_g['voice_row_idx'].values]
    v_g_dual = V_dual_real[val_g['voice_row_idx'].values]
    
    s1_g = score_projection(f_g_fn, v_g_ec, W1)
    s2_g = score_projection(f_g_r1, v_g_wv, W2)
    s3_g = score_projection(f_g_dual, v_g_dual, W3)
    base_s_g = 0.40 * rankdata(s1_g) + 0.30 * rankdata(s2_g) + 0.30 * rankdata(s3_g)
    
    # Apply Bipartite Manifold Graph Diffusion & Reciprocal Ranking
    diff_s_ng = bipartite_manifold_diffusion(f_ng_fn, f_ng_r1, v_ng_ec, v_ng_wv, base_s_ng, w_recip=0.22, power=4)
    diff_s_g = bipartite_manifold_diffusion(f_g_fn, f_g_r1, v_g_ec, v_g_wv, base_s_g, w_recip=0.22, power=4)
    
    eer_base_ng = compute_eer(val_ng['label'].values, base_s_ng)
    eer_base_g = compute_eer(val_g['label'].values, base_s_g)
    eer_base_ov = (eer_base_ng + eer_base_g) / 2.0
    
    eer_diff_ng = compute_eer(val_ng['label'].values, diff_s_ng)
    eer_diff_g = compute_eer(val_g['label'].values, diff_s_g)
    eer_diff_ov = (eer_diff_ng + eer_diff_g) / 2.0
    
    print(f'  [Fold {fold} Base Fused] No-Gen: {eer_base_ng:.2f}% | Gen: {eer_base_g:.2f}% | Ov: {eer_base_ov:.2f}%')
    print(f'  [Fold {fold} Diffusion]  No-Gen: {eer_diff_ng:.2f}% | Gen: {eer_diff_g:.2f}% | Ov: {eer_diff_ov:.2f}% ({time.time()-t_f:.2f}s)')
    
    fold_results.append({
        'fold': fold,
        'base_no_gender_eer': eer_base_ng,
        'base_gender_eer': eer_base_g,
        'base_overall_eer': eer_base_ov,
        'diff_no_gender_eer': eer_diff_ng,
        'diff_gender_eer': eer_diff_g,
        'diff_overall_eer': eer_diff_ov
    })
    fold_W1.append(W1)
    fold_W2.append(W2)
    fold_W3.append(W3)

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v13.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY (V13)')
print('=' * 80)
print(f\"[*] Base Tri-Specialist Mean: No-Gen: {cv_df['base_no_gender_eer'].mean():.2f}% | Gen: {cv_df['base_gender_eer'].mean():.2f}% | Overall: {cv_df['base_overall_eer'].mean():.2f}%\")
print(f\"[*] Manifold Diffusion Mean:  No-Gen: {cv_df['diff_no_gender_eer'].mean():.2f}% | Gen: {cv_df['diff_gender_eer'].mean():.2f}% | Overall: {cv_df['diff_overall_eer'].mean():.2f}%\")
""")

    # ==============================================================================
    # Cell 6: Official 4-Track Dev Packaging with Bengali Centroid Alignment
    # ==============================================================================
    add_code("""print('=' * 80)
print(' PACKAGING OFFICIAL 4-TRACK CODABENCH SUBMISSION')
print('=' * 80)

dev_tracks = [
    ('no_gender', 'English', 'dev_no_gender_English'),
    ('no_gender', 'Bangla', 'dev_no_gender_Bangla'),
    ('gender', 'English', 'dev_gender_English'),
    ('gender', 'Bangla', 'dev_gender_Bangla')
]

W1_avg = np.mean(fold_W1, axis=0)
W2_avg = np.mean(fold_W2, axis=0)
W3_avg = np.mean(fold_W3, axis=0)

# English training voice centroids for domain shift alignment
mu_v_ec_en = np.mean(V_ec_real, axis=0, keepdims=True)
mu_v_wv_en = np.mean(V_wv_real, axis=0, keepdims=True)

zip_path = Path('submission_v13_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_fn_df = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        f_r1_df = pd.read_parquet(DATA_DIR / f'face/arcface_r100/{track_key}_r100_512d.parquet')
        v_ec_df = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        v_wv_df = pd.read_parquet(DATA_DIR / f'voice/wavlm/{track_key}_wavlm_full.parquet')
        
        pair_ids = f_fn_df.index.tolist()
        
        F_fn_mat = l2_norm(f_fn_df.values.astype(np.float32))
        F_r1_mat = l2_norm(f_r1_df.values.astype(np.float32))
        F_dual_mat = l2_norm(np.hstack([F_fn_mat, F_r1_mat]))
        
        V_ec_mat = l2_norm(v_ec_df.values.astype(np.float32))
        V_wv_mat = l2_norm(v_wv_df.values.astype(np.float32))
        
        # 1. Centroid Shift Alignment for Bengali
        if lang == 'Bangla':
            mu_ec_bn = np.mean(V_ec_mat, axis=0, keepdims=True)
            mu_wv_bn = np.mean(V_wv_mat, axis=0, keepdims=True)
            V_ec_mat = l2_norm(V_ec_mat - mu_ec_bn + mu_v_ec_en)
            V_wv_mat = l2_norm(V_wv_mat - mu_wv_bn + mu_v_wv_en)
            
        V_dual_mat = l2_norm(np.hstack([V_ec_mat, V_wv_mat]))
        
        # 2. Tri-Specialist Projections
        s1 = score_projection(F_fn_mat, V_ec_mat, W1_avg)
        s2 = score_projection(F_r1_mat, V_wv_mat, W2_avg)
        s3 = score_projection(F_dual_mat, V_dual_mat, W3_avg)
        
        base_scores = 0.40 * rankdata(s1) + 0.30 * rankdata(s2) + 0.30 * rankdata(s3)
        
        # 3. Bipartite Manifold Graph Diffusion & Reciprocal Ranking
        final_scores = bipartite_manifold_diffusion(
            F_fn_mat, F_r1_mat, V_ec_mat, V_wv_mat, base_scores, w_recip=0.22, power=4
        )
        dist_scores = 1.0 - final_scores
        
        cond = 'heard' if lang == 'English' else 'unheard'
        sub_filename = f'sub_score_v4_{lang}_{cond}.txt'
        internal_arcname = f'{cat}/{sub_filename}'
        
        lines = [f'{pid} {score:.6f}\\n' for pid, score in zip(pair_ids, dist_scores)]
        zf.writestr(internal_arcname, ''.join(lines))
        print(f'  [+] Generated {len(lines)} pairs -> {internal_arcname}')

print(f'\\n[OK] Successfully created {zip_path} ({zip_path.stat().st_size / 1024:.2f} KB)')
print('[*] Verification of ZIP archive:')
with zipfile.ZipFile(zip_path, 'r') as zf:
    for info in zf.infolist():
        print(f'   - {info.filename}: {info.file_size} bytes')

print('\\n[DONE] Phase 13 Pipeline execution completed successfully!')
""")

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    out_path = Path("nym_v13/nym_v13_v20_foundation_fusion.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[OK] Generated {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v13_notebook()
