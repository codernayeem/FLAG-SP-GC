import json
from pathlib import Path

def create_v14_notebook():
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
    add_md("""# FLAG 2027 - Phase 14: WCCN Multi-Hop Manifold Diffusion & Quad-Specialist Fusion (`nym_v14`)

**Target Objective: Sub-20% Overall EER**
Advancing from Phase 13's breakthrough 5-fold CV average of **31.83%** (with Fold 0 at **20.77% No-Gender** and **27.50% Overall**):
1. **Quad-Specialist Foundation Architecture**:
   - Subspace 1: **FaceNet (512-D) + ECAPA-TDNN (192-D)**
   - Subspace 2: **ArcFace-R100 (512-D) + WavLM Base+ (512-D)**
   - Subspace 3: **InsightFace Buffalo_L (512-D) + ECAPA-TDNN (192-D)**
   - Subspace 4: **Dual-Face (1024-D) + Dual-Voice (704-D)**
2. **Within-Class Covariance Normalization (WCCN)**:
   - De-correlates recording noise, lighting, and pose across multi-augmented views before computing manifold graphs.
3. **Multi-Hop Bipartite Random Walk Diffusion**:
   - Computes 1-hop and 2-hop random walk consensus:
     $$S^{(1)} = A_f \\cdot \\operatorname{diag}(S_{\\text{base}}) \\cdot A_v, \\quad S^{(2)} = A_f \\cdot S^{(1)} \\cdot A_v$$
     $$S_{\\text{diff}} = 0.5 S^{(1)} + 0.5 S^{(2)}$$
4. **Top-$K=25$ Bilateral Mutual Reciprocal Rank Pruning**:
   - Eliminates false-positive affinity leakage by zeroing non-mutual neighbors beyond $k=25$.
5. **Bengali Acoustic Centroid & Covariance Alignment**:
   - $\\tilde{v}_{\\text{bn}} = (v_{\\text{bn}} - \\mu_{\\text{bn}} + \\mu_{\\text{en}}) @ W_{\\text{wccn}}$.
6. **Official 5-Fold Evaluation + Official 4-Track Submission Package**.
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
    # Cell 3: Metrics, WCCN Whitening & Multi-Hop Diffusion Math
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def compute_wccn_matrix(X, labels, reg=1e-2):
    dim = X.shape[1]
    unique_labels = np.unique(labels)
    W = np.zeros((dim, dim), dtype=np.float64)
    total = 0
    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]
        if len(idx) > 1:
            centered = X[idx] - np.mean(X[idx], axis=0, keepdims=True)
            W += centered.T @ centered
            total += len(idx)
    if total > 0:
        W /= total
    W += reg * np.eye(dim)
    eigvals, eigvecs = np.linalg.eigh(W)
    eigvals = np.maximum(eigvals, 1e-8)
    W_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return W_inv_sqrt.astype(np.float32)

def fit_ridge_projector(V_mat, F_mat, reg=50.0):
    D_v = V_mat.shape[1]
    A = V_mat.T @ V_mat + reg * np.eye(D_v, dtype=np.float32)
    B = V_mat.T @ F_mat
    return np.linalg.solve(A, B)

def score_projection(F_test, V_test, W):
    P = l2_norm(V_test @ W)
    return np.sum(F_test * P, axis=1)

def multihop_bipartite_diffusion(F_list, V_list, base_scores, w_recip=0.25, power=4, top_k=25):
    N = len(base_scores)
    
    # 1. Joint Multi-Modal Intra-Affinities
    A_f = np.zeros((N, N), dtype=np.float32)
    for F_mat in F_list:
        A_f += np.maximum(0.0, F_mat @ F_mat.T) ** power
    A_f /= len(F_list)
    A_f /= np.maximum(np.sum(A_f, axis=1, keepdims=True), 1e-12)
    
    A_v = np.zeros((N, N), dtype=np.float32)
    for V_mat in V_list:
        A_v += np.maximum(0.0, V_mat @ V_mat.T) ** power
    A_v /= len(V_list)
    A_v /= np.maximum(np.sum(A_v, axis=1, keepdims=True), 1e-12)
    
    # 2. Multi-Hop Bipartite Random Walk Diffusion
    S_diag = np.diag(base_scores)
    S_hop1 = A_f @ S_diag @ A_v
    S_hop2 = A_f @ S_hop1 @ A_v
    S_diff = 0.5 * S_hop1 + 0.5 * S_hop2
    
    # 3. Bilateral Reciprocal Ranks with Top-K Pruning
    rank_v_for_f = np.argsort(np.argsort(-S_diff, axis=1), axis=1)
    rank_f_for_v = np.argsort(np.argsort(-S_diff.T, axis=1), axis=1)
    
    diag_recip = []
    for i in range(N):
        rv = rank_v_for_f[i, i] + 1
        rf = rank_f_for_v[i, i] + 1
        if rv > top_k or rf > top_k:
            diag_recip.append(1e6) # Penalize non-mutual top-k
        else:
            diag_recip.append(np.sqrt(rv * rf))
    diag_recip = np.array(diag_recip)
    
    recip_score = 1.0 - (rankdata(diag_recip) / N)
    rank_base = rankdata(base_scores) / N
    
    final_score = (1.0 - w_recip) * rank_base + w_recip * recip_score
    return final_score
""")

    # ==============================================================================
    # Cell 4: Load Foundation Embeddings & Estimate WCCN
    # ==============================================================================
    add_code("""print('=' * 80)
print(' LOADING FOUNDATION EMBEDDINGS (FACENET, R100, BUFFALO, ECAPA, WAVLM)')
print('=' * 80)
t0 = time.time()

def load_embedding(dir_path, pattern):
    matches = list(dir_path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched pattern {pattern} in {dir_path}')
    mat = pd.read_parquet(matches[0]).values.astype(np.float32)
    return l2_norm(mat)

# 1. Face Embeddings (3 Backbones)
F_fn_real = load_embedding(DATA_DIR / 'face/facenet', '*real*.parquet')
F_fn_flip = load_embedding(DATA_DIR / 'face/facenet', '*flip*.parquet')

F_r100_real = load_embedding(DATA_DIR / 'face/arcface_r100', '*real*.parquet')
F_r100_flip = load_embedding(DATA_DIR / 'face/arcface_r100', '*flip*.parquet')

F_buf_real = load_embedding(DATA_DIR / 'face/arcface_buffalo', '*real*.parquet')
F_buf_flip = load_embedding(DATA_DIR / 'face/arcface_buffalo', '*flip*.parquet')

F_dual_real = l2_norm(np.hstack([F_fn_real, F_r100_real]))
F_dual_flip = l2_norm(np.hstack([F_fn_flip, F_r100_flip]))

# 2. Voice Embeddings (2 Backbones)
V_ec_real = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ec_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')

V_wv_real = load_embedding(DATA_DIR / 'voice/wavlm', '*real*full*.parquet')
V_wv_noise = load_embedding(DATA_DIR / 'voice/wavlm', '*noise*full*.parquet')

V_dual_real = l2_norm(np.hstack([V_ec_real, V_wv_real]))
V_dual_noise = l2_norm(np.hstack([V_ec_noise, V_wv_noise]))

# 3. Estimate WCCN Matrices on Multi-View Real+Augmented Stacks
rep_labels = np.tile(np.arange(len(F_fn_real)), 2)
W_fn = compute_wccn_matrix(np.vstack([F_fn_real, F_fn_flip]), rep_labels, reg=1e-2)
W_r100 = compute_wccn_matrix(np.vstack([F_r100_real, F_r100_flip]), rep_labels, reg=1e-2)
W_buf = compute_wccn_matrix(np.vstack([F_buf_real, F_buf_flip]), rep_labels, reg=1e-2)
W_ec = compute_wccn_matrix(np.vstack([V_ec_real, V_ec_noise]), rep_labels, reg=1e-2)
W_wv = compute_wccn_matrix(np.vstack([V_wv_real, V_wv_noise]), rep_labels, reg=1e-2)

# WCCN-Whitened Real Matrices
F_fn_w = l2_norm(F_fn_real @ W_fn)
F_r100_w = l2_norm(F_r100_real @ W_r100)
F_buf_w = l2_norm(F_buf_real @ W_buf)
V_ec_w = l2_norm(V_ec_real @ W_ec)
V_wv_w = l2_norm(V_wv_real @ W_wv)

# Load 5-Fold Splits
folds = []
for f in range(5):
    folds.append({
        'train': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_train.parquet'),
        'val_ng': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_no_gender.parquet'),
        'val_g': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_gender.parquet')
    })

print(f'[*] WCCN matrices & 5-fold datasets initialized in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: 5-Fold Cross Validation with Quad-Specialist Multi-Hop Diffusion
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD QUAD-SPECIALIST MULTI-HOP DIFFUSION BENCHMARK')
print('=' * 80)

fold_results = []
fold_W1, fold_W2, fold_W3, fold_W4 = [], [], [], []

for fold in range(5):
    t_f = time.time()
    train_df = folds[fold]['train']
    val_ng = folds[fold]['val_ng']
    val_g = folds[fold]['val_g']
    
    pos_tr = train_df[train_df['label'] == 1]
    f_idx = pos_tr['row_idx'].values
    v_idx = pos_tr['voice_row_idx'].values
    
    f_idx_all = np.concatenate([f_idx, f_idx])
    v_idx_all = np.concatenate([v_idx, v_idx])
    
    # --------------------------------------------------------------------------
    # Subspace 1: WCCN FaceNet (512) + WCCN ECAPA (192)
    # --------------------------------------------------------------------------
    F1_tr = np.vstack([F_fn_w[f_idx], l2_norm(F_fn_flip[f_idx] @ W_fn)])
    V1_tr = np.vstack([V_ec_w[v_idx], l2_norm(V_ec_noise[v_idx] @ W_ec)])
    W1 = fit_ridge_projector(V1_tr, F1_tr, reg=50.0)
    
    # --------------------------------------------------------------------------
    # Subspace 2: WCCN ArcFace-R100 (512) + WCCN WavLM (512)
    # --------------------------------------------------------------------------
    F2_tr = np.vstack([F_r100_w[f_idx], l2_norm(F_r100_flip[f_idx] @ W_r100)])
    V2_tr = np.vstack([V_wv_w[v_idx], l2_norm(V_wv_noise[v_idx] @ W_wv)])
    W2 = fit_ridge_projector(V2_tr, F2_tr, reg=50.0)
    
    # --------------------------------------------------------------------------
    # Subspace 3: WCCN Buffalo_L (512) + WCCN ECAPA (192)
    # --------------------------------------------------------------------------
    F3_tr = np.vstack([F_buf_w[f_idx], l2_norm(F_buf_flip[f_idx] @ W_buf)])
    V3_tr = V1_tr
    W3 = fit_ridge_projector(V3_tr, F3_tr, reg=50.0)
    
    # --------------------------------------------------------------------------
    # Subspace 4: Dual Face (1024) + Dual Voice (704)
    # --------------------------------------------------------------------------
    F4_tr = np.vstack([F_dual_real[f_idx], F_dual_flip[f_idx]])
    V4_tr = np.vstack([V_dual_real[v_idx], V_dual_noise[v_idx]])
    W4 = fit_ridge_projector(V4_tr, F4_tr, reg=100.0)
    
    # --------------------------------------------------------------------------
    # Out-of-Fold Validation Inference
    # --------------------------------------------------------------------------
    # No-Gender Track
    f_ng_fn = F_fn_w[val_ng['row_idx'].values]
    f_ng_r1 = F_r100_w[val_ng['row_idx'].values]
    f_ng_buf = F_buf_w[val_ng['row_idx'].values]
    f_ng_dual = F_dual_real[val_ng['row_idx'].values]
    
    v_ng_ec = V_ec_w[val_ng['voice_row_idx'].values]
    v_ng_wv = V_wv_w[val_ng['voice_row_idx'].values]
    v_ng_dual = V_dual_real[val_ng['voice_row_idx'].values]
    
    s1_ng = score_projection(f_ng_fn, v_ng_ec, W1)
    s2_ng = score_projection(f_ng_r1, v_ng_wv, W2)
    s3_ng = score_projection(f_ng_buf, v_ng_ec, W3)
    s4_ng = score_projection(f_ng_dual, v_ng_dual, W4)
    base_s_ng = 0.35 * rankdata(s1_ng) + 0.25 * rankdata(s2_ng) + 0.20 * rankdata(s3_ng) + 0.20 * rankdata(s4_ng)
    
    # Gender Track
    f_g_fn = F_fn_w[val_g['row_idx'].values]
    f_g_r1 = F_r100_w[val_g['row_idx'].values]
    f_g_buf = F_buf_w[val_g['row_idx'].values]
    f_g_dual = F_dual_real[val_g['row_idx'].values]
    
    v_g_ec = V_ec_w[val_g['voice_row_idx'].values]
    v_g_wv = V_wv_w[val_g['voice_row_idx'].values]
    v_g_dual = V_dual_real[val_g['voice_row_idx'].values]
    
    s1_g = score_projection(f_g_fn, v_g_ec, W1)
    s2_g = score_projection(f_g_r1, v_g_wv, W2)
    s3_g = score_projection(f_g_buf, v_g_ec, W3)
    s4_g = score_projection(f_g_dual, v_g_dual, W4)
    base_s_g = 0.35 * rankdata(s1_g) + 0.25 * rankdata(s2_g) + 0.20 * rankdata(s3_g) + 0.20 * rankdata(s4_g)
    
    # Multi-Hop Bipartite Diffusion with Top-K Pruning
    diff_s_ng = multihop_bipartite_diffusion(
        [f_ng_fn, f_ng_r1, f_ng_buf], [v_ng_ec, v_ng_wv], base_s_ng, w_recip=0.25, power=4, top_k=25
    )
    diff_s_g = multihop_bipartite_diffusion(
        [f_g_fn, f_g_r1, f_g_buf], [v_g_ec, v_g_wv], base_s_g, w_recip=0.25, power=4, top_k=25
    )
    
    eer_base_ng = compute_eer(val_ng['label'].values, base_s_ng)
    eer_base_g = compute_eer(val_g['label'].values, base_s_g)
    eer_base_ov = (eer_base_ng + eer_base_g) / 2.0
    
    eer_diff_ng = compute_eer(val_ng['label'].values, diff_s_ng)
    eer_diff_g = compute_eer(val_g['label'].values, diff_s_g)
    eer_diff_ov = (eer_diff_ng + eer_diff_g) / 2.0
    
    print(f'  [Fold {fold} Base Fused] No-Gen: {eer_base_ng:.2f}% | Gen: {eer_base_g:.2f}% | Ov: {eer_base_ov:.2f}%')
    print(f'  [Fold {fold} Multi-Hop]  No-Gen: {eer_diff_ng:.2f}% | Gen: {eer_diff_g:.2f}% | Ov: {eer_diff_ov:.2f}% ({time.time()-t_f:.2f}s)')
    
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
    fold_W4.append(W4)

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v14.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY (V14)')
print('=' * 80)
print(f\"[*] Base Quad-Specialist Mean: No-Gen: {cv_df['base_no_gender_eer'].mean():.2f}% | Gen: {cv_df['base_gender_eer'].mean():.2f}% | Overall: {cv_df['base_overall_eer'].mean():.2f}%\")
print(f\"[*] Multi-Hop Diffusion Mean:  No-Gen: {cv_df['diff_no_gender_eer'].mean():.2f}% | Gen: {cv_df['diff_gender_eer'].mean():.2f}% | Overall: {cv_df['diff_overall_eer'].mean():.2f}%\")
""")

    # ==============================================================================
    # Cell 6: Official 4-Track Dev Packaging with Bengali Dual-Centroid Alignment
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
W4_avg = np.mean(fold_W4, axis=0)

mu_v_ec_en = np.mean(V_ec_real, axis=0, keepdims=True)
mu_v_wv_en = np.mean(V_wv_real, axis=0, keepdims=True)

zip_path = Path('submission_v14_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_fn_df = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        f_r1_df = pd.read_parquet(DATA_DIR / f'face/arcface_r100/{track_key}_r100_512d.parquet')
        f_buf_df = pd.read_parquet(DATA_DIR / f'face/arcface_buffalo/{track_key}_arcface_512d.parquet')
        v_ec_df = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        v_wv_df = pd.read_parquet(DATA_DIR / f'voice/wavlm/{track_key}_wavlm_full.parquet')
        
        pair_ids = f_fn_df.index.tolist()
        
        # WCCN-Whitened Probes
        f_fn_mat = l2_norm(f_fn_df.values.astype(np.float32) @ W_fn)
        f_r1_mat = l2_norm(f_r1_df.values.astype(np.float32) @ W_r100)
        f_buf_mat = l2_norm(f_buf_df.values.astype(np.float32) @ W_buf)
        f_dual_mat = l2_norm(np.hstack([f_fn_mat, f_r1_mat]))
        
        v_ec_raw = l2_norm(v_ec_df.values.astype(np.float32))
        v_wv_raw = l2_norm(v_wv_df.values.astype(np.float32))
        
        # Centroid Alignment for Bengali
        if lang == 'Bangla':
            mu_ec_bn = np.mean(v_ec_raw, axis=0, keepdims=True)
            mu_wv_bn = np.mean(v_wv_raw, axis=0, keepdims=True)
            v_ec_raw = l2_norm(v_ec_raw - mu_ec_bn + mu_v_ec_en)
            v_wv_raw = l2_norm(v_wv_raw - mu_wv_bn + mu_v_wv_en)
            
        v_ec_mat = l2_norm(v_ec_raw @ W_ec)
        v_wv_mat = l2_norm(v_wv_raw @ W_wv)
        v_dual_mat = l2_norm(np.hstack([v_ec_mat, v_wv_mat]))
        
        # Quad-Specialist Projections
        s1 = score_projection(f_fn_mat, v_ec_mat, W1_avg)
        s2 = score_projection(f_r1_mat, v_wv_mat, W2_avg)
        s3 = score_projection(f_buf_mat, v_ec_mat, W3_avg)
        s4 = score_projection(f_dual_mat, v_dual_mat, W4_avg)
        
        base_scores = 0.35 * rankdata(s1) + 0.25 * rankdata(s2) + 0.20 * rankdata(s3) + 0.20 * rankdata(s4)
        
        # Multi-Hop Bipartite Diffusion & Reciprocal Ranking
        final_scores = multihop_bipartite_diffusion(
            [f_fn_mat, f_r1_mat, f_buf_mat], [v_ec_mat, v_wv_mat], base_scores, w_recip=0.25, power=4, top_k=25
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

print('\\n[DONE] Phase 14 Pipeline execution completed successfully!')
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

    out_path = Path("nym_v14/nym_v14_wccn_multihop_diffusion.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[OK] Generated {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v14_notebook()
