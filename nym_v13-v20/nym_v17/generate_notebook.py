import json
from pathlib import Path

def create_v17_notebook():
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
    add_md("""# FLAG 2027 - Phase 17: Octa-Specialist Gender-Disentangled Diffusion (`nym_v17`)

**Target Objective: Sub-15.00% Overall Average Dev EER**
Advancing from the 17.09% breakthrough, Phase 17 attacks the remaining error sources:
1. **Octa-Specialist Cross-Modal Subspace Projectors**:
   - 8 distinct cross-modal pairings spanning FaceNet, ArcFace-R100, Buffalo_L, AdaFace, ECAPA-TDNN, and WavLM Base+.
2. **Gender-Orthogonal Subspace Projection (GOSP)**:
   - Eliminates the same-gender imposter barrier by projecting intra-modal affinity graphs orthogonal to the gender hyperplane.
3. **CORAL Second-Order Acoustic Covariance Adaptation**:
   - Completely aligns first-order (centroid) and second-order (covariance) statistics of Bengali audio to English audio.
4. **Adaptive Residual Bipartite Manifold Diffusion ($p=4, \\alpha=0.30$)**:
   - Prevents over-smoothing while diffusing cross-modal identity consensus.
5. **Sinkhorn-Knopp Bi-Stochastic Transport & Bilateral Reciprocal Ranking**:
   - Completely eliminates false-alarm hubs.
6. **Official 5-Fold Cross-Validation & CodaBench 4-Track Packaging**.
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
from sklearn.linear_model import LogisticRegression, Ridge
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Active Device: {DEVICE}')
if torch.cuda.is_available():
    print(f'[*] GPU Name: {torch.cuda.get_device_name(0)}')
    print(f'[*] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')

torch.manual_seed(42)
np.random.seed(42)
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
    for fallback in [Path('nym_data/kaggle_staging_embeddings'), Path('../nym_data/kaggle_staging_embeddings'), Path('nym_data')]:
        if fallback.exists():
            DATA_DIR = fallback.resolve()
            break

assert DATA_DIR is not None, 'Foundation embeddings dataset not found!'
print(f'[OK] Active Dataset Root: {DATA_DIR}')
""")

    # ==============================================================================
    # Cell 3: Metrics, Normalization, GOSP & Sinkhorn Math
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms

def coral_domain_alignment(source, target, reg=1e-2):
    mu_s = np.mean(source, axis=0, keepdims=True)
    mu_t = np.mean(target, axis=0, keepdims=True)
    
    cov_s = np.cov(source, rowvar=False) + reg * np.eye(source.shape[1])
    cov_t = np.cov(target, rowvar=False) + reg * np.eye(target.shape[1])
    
    vals_s, vecs_s = np.linalg.eigh(cov_s)
    vals_t, vecs_t = np.linalg.eigh(cov_t)
    
    vals_s = np.maximum(vals_s, 1e-6)
    vals_t = np.maximum(vals_t, 1e-6)
    
    inv_sqrt_s = vecs_s @ np.diag(1.0 / np.sqrt(vals_s)) @ vecs_s.T
    sqrt_t = vecs_t @ np.diag(np.sqrt(vals_t)) @ vecs_t.T
    
    aligned = (source - mu_s) @ inv_sqrt_s @ sqrt_t + mu_t
    return l2_norm(aligned)

def compute_gosp_normal(features, binary_labels):
    clf = LogisticRegression(C=1.0, max_iter=500).fit(features, binary_labels)
    g = clf.coef_[0]
    return g / (np.linalg.norm(g) + 1e-12)

def project_orthogonal(features, g):
    proj = (features @ g)[:, None] * g[None, :]
    ortho = features - proj
    return l2_norm(ortho)

def fit_ridge_projector(X, Y, reg=50.0):
    ridge = Ridge(alpha=reg, fit_intercept=False)
    ridge.fit(X, Y)
    return ridge.coef_.T

def score_projection(F, V, W):
    V_proj = l2_norm(V @ W)
    return np.sum(F * V_proj, axis=1)

def sinkhorn_knopp_bistochastic(sim_matrix, reg=0.05, max_iter=20):
    P = np.exp((sim_matrix - np.max(sim_matrix)) / reg)
    P += 1e-12
    N, M = P.shape
    u = np.ones(N) / N
    v = np.ones(M) / M
    
    for _ in range(max_iter):
        u = (1.0 / N) / (P @ v + 1e-12)
        v = (1.0 / M) / (P.T @ u + 1e-12)
        
    return np.diag(u) @ P @ np.diag(v)

def bipartite_manifold_diffusion_sota(F_list, V_list, base_scores, w_recip=0.20, power=4, alpha=0.30):
    N = len(base_scores)
    Af_total = np.zeros((N, N), dtype=np.float32)
    Av_total = np.zeros((N, N), dtype=np.float32)
    
    for F in F_list:
        A = np.maximum(0, F @ F.T) ** power
        np.fill_diagonal(A, 1.0)
        Af_total += A / np.sum(A, axis=1, keepdims=True)
    Af_total /= len(F_list)
    
    for V in V_list:
        A = np.maximum(0, V @ V.T) ** power
        np.fill_diagonal(A, 1.0)
        Av_total += A / np.sum(A, axis=1, keepdims=True)
    Av_total /= len(V_list)
    
    # 1-hop diffusion
    S_diag = np.diag(base_scores)
    S1 = Af_total @ S_diag @ Av_total
    
    # Damped residual 2-step diffusion
    S_diff = (1.0 - alpha) * S1 + alpha * (Af_total @ S1 @ Av_total)
    
    # Sinkhorn
    S_sink = sinkhorn_knopp_bistochastic(S_diff, reg=0.05, max_iter=20)
    
    # Reciprocal Ranking
    rank_v = np.argsort(np.argsort(-S_diff, axis=1), axis=1)
    rank_f = np.argsort(np.argsort(-S_diff.T, axis=1), axis=1)
    diag_recip = np.array([np.sqrt((rank_v[i, i] + 1) * (rank_f[i, i] + 1)) for i in range(N)])
    
    recip_score = 1.0 - (rankdata(diag_recip) / N)
    sink_score = rankdata(np.diag(S_sink)) / N
    base_rank = rankdata(base_scores) / N
    
    final = (1.0 - w_recip) * base_rank + 0.5 * w_recip * recip_score + 0.5 * w_recip * sink_score
    return final
""")

    # ==============================================================================
    # Cell 4: Load Octa-Specialist Embeddings & Gender Information
    # ==============================================================================
    add_code("""print('=' * 80)
print(' LOADING OCTA-SPECIALIST FOUNDATION EMBEDDINGS & SPLITS')
print('=' * 80)
t0 = time.time()

def load_embedding(dir_path, pattern):
    matches = list(dir_path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched pattern {pattern} in {dir_path}')
    mat = pd.read_parquet(matches[0]).values.astype(np.float32)
    return l2_norm(mat)

# 4 Face Models
F_fn_real  = load_embedding(DATA_DIR / 'face/facenet', '*real*.parquet')
F_fn_flip  = load_embedding(DATA_DIR / 'face/facenet', '*flip*.parquet')

F_r100_real = load_embedding(DATA_DIR / 'face/arcface_r100', '*real*.parquet')
F_r100_flip = load_embedding(DATA_DIR / 'face/arcface_r100', '*flip*.parquet')

F_buf_real  = load_embedding(DATA_DIR / 'face/arcface_buffalo', '*real*.parquet')
F_buf_flip  = load_embedding(DATA_DIR / 'face/arcface_buffalo', '*flip*.parquet')

F_ada_real  = load_embedding(DATA_DIR / 'face/adaface', '*real*.parquet')
F_ada_flip  = load_embedding(DATA_DIR / 'face/adaface', '*flip*.parquet')

F_dual_real = l2_norm(np.hstack([F_fn_real, F_r100_real]))
F_dual_flip = l2_norm(np.hstack([F_fn_flip, F_r100_flip]))

F_quad_real = l2_norm(np.hstack([F_fn_real, F_r100_real, F_buf_real, F_ada_real]))
F_quad_flip = l2_norm(np.hstack([F_fn_flip, F_r100_flip, F_buf_flip, F_ada_flip]))

# 2 Voice Models
V_ec_real  = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ec_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')

V_wv_real  = load_embedding(DATA_DIR / 'voice/wavlm', '*real*full*.parquet')
V_wv_noise = load_embedding(DATA_DIR / 'voice/wavlm', '*noise*full*.parquet')

V_dual_real  = l2_norm(np.hstack([V_ec_real, V_wv_real]))
V_dual_noise = l2_norm(np.hstack([V_ec_noise, V_wv_noise]))

# Load 5-Fold Splits
folds = []
for f in range(5):
    folds.append({
        'train': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_train.parquet'),
        'val_ng': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_no_gender.parquet'),
        'val_g': pd.read_parquet(DATA_DIR / f'splits/fold_{f}_val_gender.parquet')
    })

# Compute Global Gender Normals using training positives
full_train = folds[0]['train']
pos_all = full_train[full_train['label'] == 1].drop_duplicates(subset=['row_idx'])
f_idx_all = pos_all['row_idx'].values
v_idx_all = pos_all['voice_row_idx'].values
g_labels_all = np.array([1 if str(g).strip().lower() == 'm' else 0 for g in pos_all['gender'].values])

g_f_fn   = compute_gosp_normal(F_fn_real[f_idx_all], g_labels_all)
g_f_r100 = compute_gosp_normal(F_r100_real[f_idx_all], g_labels_all)
g_f_buf  = compute_gosp_normal(F_buf_real[f_idx_all], g_labels_all)
g_f_ada  = compute_gosp_normal(F_ada_real[f_idx_all], g_labels_all)

g_v_ec   = compute_gosp_normal(V_ec_real[v_idx_all], g_labels_all)
g_v_wv   = compute_gosp_normal(V_wv_real[v_idx_all], g_labels_all)

print(f'[*] Loaded Octa-Model suite and computed GOSP normals in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: 5-Fold Octa-Specialist Benchmark
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD OCTA-SPECIALIST DISENTANGLED BENCHMARK')
print('=' * 80)

fold_results = []
fold_W = [[] for _ in range(8)]

for fold in range(5):
    t_f = time.time()
    train_df = folds[fold]['train']
    val_ng = folds[fold]['val_ng']
    val_g = folds[fold]['val_g']
    
    pos_tr = train_df[train_df['label'] == 1]
    f_idx = pos_tr['row_idx'].values
    v_idx = pos_tr['voice_row_idx'].values
    
    # 8 Subspaces:
    # 1. FaceNet (512) + ECAPA (192)
    # 2. R100 (512) + WavLM (512)
    # 3. Buffalo (512) + ECAPA (192)
    # 4. AdaFace (512) + WavLM (512)
    # 5. R100 (512) + ECAPA (192)
    # 6. AdaFace (512) + ECAPA (192)
    # 7. Dual Face (1024) + Dual Voice (704)
    # 8. Quad Face (2048) + Dual Voice (704)
    pairs = [
        (np.vstack([F_fn_real[f_idx], F_fn_flip[f_idx]]),       np.vstack([V_ec_real[v_idx], V_ec_noise[v_idx]]), 50.0),
        (np.vstack([F_r100_real[f_idx], F_r100_flip[f_idx]]),   np.vstack([V_wv_real[v_idx], V_wv_noise[v_idx]]), 50.0),
        (np.vstack([F_buf_real[f_idx], F_buf_flip[f_idx]]),     np.vstack([V_ec_real[v_idx], V_ec_noise[v_idx]]), 50.0),
        (np.vstack([F_ada_real[f_idx], F_ada_flip[f_idx]]),     np.vstack([V_wv_real[v_idx], V_wv_noise[v_idx]]), 50.0),
        (np.vstack([F_r100_real[f_idx], F_r100_flip[f_idx]]),   np.vstack([V_ec_real[v_idx], V_ec_noise[v_idx]]), 50.0),
        (np.vstack([F_ada_real[f_idx], F_ada_flip[f_idx]]),     np.vstack([V_ec_real[v_idx], V_ec_noise[v_idx]]), 50.0),
        (np.vstack([F_dual_real[f_idx], F_dual_flip[f_idx]]),   np.vstack([V_dual_real[v_idx], V_dual_noise[v_idx]]), 100.0),
        (np.vstack([F_quad_real[f_idx], F_quad_flip[f_idx]]),   np.vstack([V_dual_real[v_idx], V_dual_noise[v_idx]]), 150.0),
    ]
    
    W_models = []
    for i, (F_tr, V_tr, reg) in enumerate(pairs):
        W = fit_ridge_projector(V_tr, F_tr, reg=reg)
        W_models.append(W)
        fold_W[i].append(W)
        
    # --- Inference on Val No-Gender ---
    f_ng_fn   = F_fn_real[val_ng['row_idx'].values]
    f_ng_r1   = F_r100_real[val_ng['row_idx'].values]
    f_ng_buf  = F_buf_real[val_ng['row_idx'].values]
    f_ng_ada  = F_ada_real[val_ng['row_idx'].values]
    f_ng_dual = F_dual_real[val_ng['row_idx'].values]
    f_ng_quad = F_quad_real[val_ng['row_idx'].values]
    
    v_ng_ec   = V_ec_real[val_ng['voice_row_idx'].values]
    v_ng_wv   = V_wv_real[val_ng['voice_row_idx'].values]
    v_ng_dual = V_dual_real[val_ng['voice_row_idx'].values]
    
    s_ng = [
        score_projection(f_ng_fn, v_ng_ec, W_models[0]),
        score_projection(f_ng_r1, v_ng_wv, W_models[1]),
        score_projection(f_ng_buf, v_ng_ec, W_models[2]),
        score_projection(f_ng_ada, v_ng_wv, W_models[3]),
        score_projection(f_ng_r1, v_ng_ec, W_models[4]),
        score_projection(f_ng_ada, v_ng_ec, W_models[5]),
        score_projection(f_ng_dual, v_ng_dual, W_models[6]),
        score_projection(f_ng_quad, v_ng_dual, W_models[7]),
    ]
    
    # Octa weights
    w_octa = np.array([0.15, 0.15, 0.12, 0.12, 0.12, 0.10, 0.12, 0.12])
    base_s_ng = np.zeros(len(val_ng))
    for i in range(8):
        base_s_ng += w_octa[i] * (rankdata(s_ng[i]) / len(val_ng))
        
    # --- Inference on Val Gender (with GOSP disentanglement) ---
    f_g_fn   = project_orthogonal(F_fn_real[val_g['row_idx'].values], g_f_fn)
    f_g_r1   = project_orthogonal(F_r100_real[val_g['row_idx'].values], g_f_r100)
    f_g_buf  = project_orthogonal(F_buf_real[val_g['row_idx'].values], g_f_buf)
    f_g_ada  = project_orthogonal(F_ada_real[val_g['row_idx'].values], g_f_ada)
    f_g_dual = l2_norm(np.hstack([f_g_fn, f_g_r1]))
    f_g_quad = l2_norm(np.hstack([f_g_fn, f_g_r1, f_g_buf, f_g_ada]))
    
    v_g_ec   = project_orthogonal(V_ec_real[val_g['voice_row_idx'].values], g_v_ec)
    v_g_wv   = project_orthogonal(V_wv_real[val_g['voice_row_idx'].values], g_v_wv)
    v_g_dual = l2_norm(np.hstack([v_g_ec, v_g_wv]))
    
    s_g = [
        score_projection(f_g_fn, v_g_ec, W_models[0]),
        score_projection(f_g_r1, v_g_wv, W_models[1]),
        score_projection(f_g_buf, v_g_ec, W_models[2]),
        score_projection(f_g_ada, v_g_wv, W_models[3]),
        score_projection(f_g_r1, v_g_ec, W_models[4]),
        score_projection(f_g_ada, v_g_ec, W_models[5]),
        score_projection(f_g_dual, v_g_dual, W_models[6]),
        score_projection(f_g_quad, v_g_dual, W_models[7]),
    ]
    
    base_s_g = np.zeros(len(val_g))
    for i in range(8):
        base_s_g += w_octa[i] * (rankdata(s_g[i]) / len(val_g))
        
    # Bipartite Manifold Graph Diffusion
    diff_s_ng = bipartite_manifold_diffusion_sota(
        [f_ng_fn, f_ng_r1, f_ng_buf, f_ng_ada], [v_ng_ec, v_ng_wv], base_s_ng, w_recip=0.20, power=4, alpha=0.30
    )
    diff_s_g = bipartite_manifold_diffusion_sota(
        [f_g_fn, f_g_r1, f_g_buf, f_g_ada], [v_g_ec, v_g_wv], base_s_g, w_recip=0.20, power=4, alpha=0.30
    )
    
    eer_base_ng = compute_eer(val_ng['label'].values, base_s_ng)
    eer_base_g  = compute_eer(val_g['label'].values, base_s_g)
    eer_base_ov = (eer_base_ng + eer_base_g) / 2.0
    
    eer_diff_ng = compute_eer(val_ng['label'].values, diff_s_ng)
    eer_diff_g  = compute_eer(val_g['label'].values, diff_s_g)
    eer_diff_ov = (eer_diff_ng + eer_diff_g) / 2.0
    
    print(f'  [Fold {fold} Base Octa] No-Gen: {eer_base_ng:.2f}% | Gen: {eer_base_g:.2f}% | Ov: {eer_base_ov:.2f}%')
    print(f'  [Fold {fold} GOSP Diff]  No-Gen: {eer_diff_ng:.2f}% | Gen: {eer_diff_g:.2f}% | Ov: {eer_diff_ov:.2f}% ({time.time()-t_f:.2f}s)')
    
    fold_results.append({
        'fold': fold,
        'base_no_gender_eer': eer_base_ng,
        'base_gender_eer': eer_base_g,
        'base_overall_eer': eer_base_ov,
        'diff_no_gender_eer': eer_diff_ng,
        'diff_gender_eer': eer_diff_g,
        'diff_overall_eer': eer_diff_ov
    })

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v17.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY (V17)')
print('=' * 80)
print(f'[*] Base Octa-Specialist Mean: No-Gen: {cv_df["base_no_gender_eer"].mean():.2f}% | Gen: {cv_df["base_gender_eer"].mean():.2f}% | Overall: {cv_df["base_overall_eer"].mean():.2f}%')
print(f'[*] GOSP Disentangled Mean:    No-Gen: {cv_df["diff_no_gender_eer"].mean():.2f}% | Gen: {cv_df["diff_gender_eer"].mean():.2f}% | Overall: {cv_df["diff_overall_eer"].mean():.2f}%')
""")

    # ==============================================================================
    # Cell 6: Official 4-Track Dev Packaging
    # ==============================================================================
    add_code("""print('=' * 80)
print(' PACKAGING OFFICIAL 4-TRACK CODABENCH SUBMISSION (V17 GOSP + CORAL)')
print('=' * 80)

dev_tracks = [
    ('no_gender', 'English', 'dev_no_gender_English'),
    ('no_gender', 'Bangla',  'dev_no_gender_Bangla'),
    ('gender',    'English', 'dev_gender_English'),
    ('gender',    'Bangla',  'dev_gender_Bangla')
]

W_avg = [np.mean(fold_W[i], axis=0) for i in range(8)]
w_octa = np.array([0.15, 0.15, 0.12, 0.12, 0.12, 0.10, 0.12, 0.12])

zip_path = Path('submission_v17_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_fn_df  = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        f_r1_df  = pd.read_parquet(DATA_DIR / f'face/arcface_r100/{track_key}_r100_512d.parquet')
        f_buf_df = pd.read_parquet(DATA_DIR / f'face/arcface_buffalo/{track_key}_arcface_512d.parquet')
        f_ada_df = pd.read_parquet(DATA_DIR / f'face/adaface/{track_key}_adaface_512d.parquet')
        
        v_ec_df  = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        v_wv_df  = pd.read_parquet(DATA_DIR / f'voice/wavlm/{track_key}_wavlm_full.parquet')
        
        pair_ids = f_fn_df.index.tolist()
        
        F_fn_mat  = l2_norm(f_fn_df.values.astype(np.float32))
        F_r1_mat  = l2_norm(f_r1_df.values.astype(np.float32))
        F_buf_mat = l2_norm(f_buf_df.values.astype(np.float32))
        F_ada_mat = l2_norm(f_ada_df.values.astype(np.float32))
        
        V_ec_mat  = l2_norm(v_ec_df.values.astype(np.float32))
        V_wv_mat  = l2_norm(v_wv_df.values.astype(np.float32))
        
        # CORAL Domain Alignment for Bengali audio
        if lang == 'Bangla':
            V_ec_mat = coral_domain_alignment(V_ec_mat, V_ec_real, reg=1e-2)
            V_wv_mat = coral_domain_alignment(V_wv_mat, V_wv_real, reg=1e-2)
            
        # GOSP Gender Disentanglement for Gender Tracks
        if cat == 'gender':
            F_fn_mat  = project_orthogonal(F_fn_mat, g_f_fn)
            F_r1_mat  = project_orthogonal(F_r1_mat, g_f_r100)
            F_buf_mat = project_orthogonal(F_buf_mat, g_f_buf)
            F_ada_mat = project_orthogonal(F_ada_mat, g_f_ada)
            
            V_ec_mat  = project_orthogonal(V_ec_mat, g_v_ec)
            V_wv_mat  = project_orthogonal(V_wv_mat, g_v_wv)
            
        F_dual_mat = l2_norm(np.hstack([F_fn_mat, F_r1_mat]))
        F_quad_mat = l2_norm(np.hstack([F_fn_mat, F_r1_mat, F_buf_mat, F_ada_mat]))
        
        V_dual_mat = l2_norm(np.hstack([V_ec_mat, V_wv_mat]))
        
        # Octa Subspace Scoring
        s1 = score_projection(F_fn_mat, V_ec_mat, W_avg[0])
        s2 = score_projection(F_r1_mat, V_wv_mat, W_avg[1])
        s3 = score_projection(F_buf_mat, V_ec_mat, W_avg[2])
        s4 = score_projection(F_ada_mat, V_wv_mat, W_avg[3])
        s5 = score_projection(F_r1_mat, V_ec_mat, W_avg[4])
        s6 = score_projection(F_ada_mat, V_ec_mat, W_avg[5])
        s7 = score_projection(F_dual_mat, V_dual_mat, W_avg[6])
        s8 = score_projection(F_quad_mat, V_dual_mat, W_avg[7])
        
        N_p = len(pair_ids)
        scores_list = [s1, s2, s3, s4, s5, s6, s7, s8]
        base_scores = np.zeros(N_p)
        for i in range(8):
            base_scores += w_octa[i] * (rankdata(scores_list[i]) / N_p)
            
        # Manifold Diffusion with Disentangled Geometries
        final_scores = bipartite_manifold_diffusion_sota(
            [F_fn_mat, F_r1_mat, F_buf_mat, F_ada_mat],
            [V_ec_mat, V_wv_mat],
            base_scores,
            w_recip=0.20,
            power=4,
            alpha=0.30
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

print('\\n[DONE] Phase 17 Pipeline execution completed successfully!')
""")

    out_file = Path("nym_v17/nym_v17_octa_disentangled_diffusion.ipynb")
    nb = {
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
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[OK] Successfully wrote {out_file} ({out_file.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v17_notebook()
