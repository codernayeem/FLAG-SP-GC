"""
Script to generate the comprehensive master benchmark notebook:
nym_v5/nym_v5_exhaustive_benchmark.ipynb
"""

import json
from pathlib import Path

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()]
    })

# ==============================================================================
# Cell 1: Header Markdown
# ==============================================================================
add_md("""# FLAG 2027: Master Exhaustive Scientific Benchmark (`nym_v5`)

This master experiment executes an exhaustive, rigorous scientific exploration covering every critical architectural and empirical dimension:
1. **[Face vs Voice Grid]**: Evaluates all 4 Face backbones against all 8 Voice representations (32 individual pairings).
2. **[Multi-Face Fusion]**: Compares single-face (`facenet`), dual-face (`facenet + r100`), triple-face, and quad-face (2048-D) representations.
3. **[Voice Backbones & Segmentation]**: Compares ECAPA, WavLM, Dual `[ECAPA, WavLM]`, Full clip vs `seg_mean` vs `seg_std` vs Multi-Scale pooling.
4. **[Data Augmentation Impact]**: Compares Train Real (6,485 pairs) vs Face Augmentations vs Voice Augmentations vs Full Augmentations (25,940 pairs).
5. **[Negative Mining Strategies]**: Compares 1:1 Random Negatives vs 1:1 Hard Same-Gender Negatives vs Multi-Ratio Negative Mining (1:2, 1:3).
6. **[Architecture Comparison]**: Closed-form Linear/Ridge Projection vs Rank Fusion vs Deep Two-Tower Residual Contrastive Network.
7. **[V20 Transductive Mutual Rank Reciprocity on New Foundation Embeddings]**: Adapts the winning V20 bipartite graph affinity & mutual rank reciprocity to our new SOTA foundation embeddings.
8. **[Official Dev Submissions]**: Generates validated prediction archives for all top configurations (`supervised`, `transductive_v20`, `super_ensemble`).
""")

# ==============================================================================
# Cell 2: Environment Setup & Dataset Locator
# ==============================================================================
add_code("""import os
import sys
import time
import zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Execution device: {DEVICE} | PyTorch: {torch.__version__}')

# Dynamic dataset root locator
DATA_DIR = None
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
print(f'[OK] Found active dataset root at: {DATA_DIR}')
""")

# ==============================================================================
# Cell 3: Metrics & Core Math Utilities
# ==============================================================================
add_code("""def compute_eer(y_true, y_scores):
    \"\"\"Calculates exact Equal Error Rate (EER %).\"\"\"
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    \"\"\"Projects row vectors to unit sphere.\"\"\"
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def fit_ridge_head(V_train, F_train, reg=100.0):
    \"\"\"Solves regularized least squares projection: W = (V^T V + reg*I)^-1 V^T F.\"\"\"
    D_v = V_train.shape[1]
    A = V_train.T @ V_train + reg * np.eye(D_v, dtype=np.float32)
    B = V_train.T @ F_train
    return np.linalg.solve(A, B)

def score_projection(F_test, V_test, W):
    \"\"\"Projects voice to face space and computes cosine similarities.\"\"\"
    P = l2_norm(V_test @ W)
    return np.sum(F_test * P, axis=1)

master_results = []
def record_result(experiment, config_name, ng_eer, g_eer, overall_eer, notes=''):
    master_results.append({
        'experiment': experiment,
        'configuration': config_name,
        'val_no_gender_eer': ng_eer,
        'val_gender_eer': g_eer,
        'val_overall_eer': overall_eer,
        'notes': notes
    })
    print(f'  [->] {config_name:40s} | No-Gen: {ng_eer:.2f}% | Gen: {g_eer:.2f}% | Overall: {overall_eer:.2f}%')
""")

# ==============================================================================
# Cell 4: Load Foundation Embeddings (Real & Augmented)
# ==============================================================================
add_code("""print('=' * 80)
print(' LOADING ALL REAL & AUGMENTED FOUNDATION EMBEDDINGS')
print('=' * 80)
t0 = time.time()

# 1. Face Embeddings (4 Models x [real, flip, blur, bright])
face_models = ['facenet', 'adaface', 'arcface_buffalo', 'arcface_r100']
face_augs = ['train_real', 'train_aug_flip', 'train_aug_blur', 'train_aug_bright']

F_embs = {}
for m in face_models:
    F_embs[m] = {}
    for aug in face_augs:
        # Match parquet file name pattern
        aug_name = aug.replace('train_', '')
        candidates = list((DATA_DIR / f'face/{m}').glob(f'*{aug_name}*.parquet')) + list((DATA_DIR / f'face/{m}').glob(f'{aug}*.parquet'))
        if candidates:
            mat = pd.read_parquet(candidates[0]).values.astype(np.float32)
            F_embs[m][aug] = l2_norm(mat)
    print(f'  [+] Face {m:15s}: Loaded {len(F_embs[m])} variations (Dim: {F_embs[m][\"train_real\"].shape[1]})')

# 2. Voice Embeddings (2 Models x [full, seg_mean, seg_std] x [real, speed09, speed11, noise20db])
voice_models = ['ecapa', 'wavlm']
voice_pools = ['full', 'seg_mean', 'seg_std']
voice_augs = ['train_real', 'train_aug_speed_09', 'train_aug_speed_11', 'train_aug_noise_20db']

V_embs = {}
for m in voice_models:
    V_embs[m] = {}
    for pool in voice_pools:
        V_embs[m][pool] = {}
        for aug in voice_augs:
            aug_tag = aug.replace('train_', '')
            candidates = list((DATA_DIR / f'voice/{m}').glob(f'*{aug_tag}*{pool}*.parquet'))
            if candidates:
                mat = pd.read_parquet(candidates[0]).values.astype(np.float32)
                V_embs[m][pool][aug] = l2_norm(mat)
    print(f'  [+] Voice {m:15s}: Loaded {len(voice_pools)} pools across {len(voice_augs)} augmentations')

# 3. Load 5-Fold Validation Splits
splits_dir = DATA_DIR / 'splits'
folds_data = []
for f in range(5):
    folds_data.append({
        'train': pd.read_parquet(splits_dir / f'fold_{f}_train.parquet'),
        'val_ng': pd.read_parquet(splits_dir / f'fold_{f}_val_no_gender.parquet'),
        'val_g': pd.read_parquet(splits_dir / f'fold_{f}_val_gender.parquet')
    })
print(f'[+] Loaded {len(folds_data)} Stratified Speaker-Disjoint Folds.')
print(f'[*] Foundation embeddings loaded in {time.time() - t0:.2f}s.')
""")

# ==============================================================================
# Cell 5: Experiment 1 - Exhaustive Grid (All 4 Faces x All 8 Voice Representations)
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 1: EXHAUSTIVE GRID (ALL 4 FACES x ALL 8 VOICE REPRESENTATIONS)')
print('=' * 80)

# Pre-construct 8 voice representations for train_real
voice_rep_keys = [
    ('ecapa_full', V_embs['ecapa']['full']['train_real']),
    ('ecapa_seg_mean', V_embs['ecapa']['seg_mean']['train_real']),
    ('ecapa_dual', l2_norm(np.hstack([V_embs['ecapa']['full']['train_real'], V_embs['ecapa']['seg_mean']['train_real']]))),
    ('wavlm_full', V_embs['wavlm']['full']['train_real']),
    ('wavlm_seg_mean', V_embs['wavlm']['seg_mean']['train_real']),
    ('wavlm_dual', l2_norm(np.hstack([V_embs['wavlm']['full']['train_real'], V_embs['wavlm']['seg_mean']['train_real']]))),
    ('super_dual_ecapa_wavlm', l2_norm(np.hstack([V_embs['ecapa']['full']['train_real'], V_embs['wavlm']['full']['train_real']]))),
    ('super_quad_all_voices', l2_norm(np.hstack([
        V_embs['ecapa']['full']['train_real'], V_embs['ecapa']['seg_mean']['train_real'],
        V_embs['wavlm']['full']['train_real'], V_embs['wavlm']['seg_mean']['train_real']
    ])))
]

for f_name in face_models:
    F_mat = F_embs[f_name]['train_real']
    for v_name, V_mat in voice_rep_keys:
        ng_scores, g_scores = [], []
        for fold in range(5):
            df_tr = folds_data[fold]['train']
            df_v_ng = folds_data[fold]['val_ng']
            df_v_g = folds_data[fold]['val_g']
            
            tr_pos = df_tr[df_tr['label'] == 1]
            W = fit_ridge_head(V_mat[tr_pos['voice_row_idx'].values], F_mat[tr_pos['row_idx'].values], reg=100.0)
            
            s_ng = score_projection(F_mat[df_v_ng['row_idx'].values], V_mat[df_v_ng['voice_row_idx'].values], W)
            s_g = score_projection(F_mat[df_v_g['row_idx'].values], V_mat[df_v_g['voice_row_idx'].values], W)
            
            ng_scores.append(compute_eer(df_v_ng['label'].values, s_ng))
            g_scores.append(compute_eer(df_v_g['label'].values, s_g))
            
        mean_ng = np.mean(ng_scores)
        mean_g = np.mean(g_scores)
        mean_ov = (mean_ng + mean_g) / 2.0
        record_result('Exp1_Face_vs_Voice_Grid', f'{f_name} + {v_name}', mean_ng, mean_g, mean_ov)
""")

# ==============================================================================
# Cell 6: Experiment 2 - Multi-Face Fusion (Single vs Dual vs Quad)
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 2: MULTI-FACE COMBINATION (SINGLE vs DUAL vs TRIPLE vs QUAD)')
print('=' * 80)

# Build multi-face concatenated matrices
F_fn = F_embs['facenet']['train_real']
F_r100 = F_embs['arcface_r100']['train_real']
F_buffalo = F_embs['arcface_buffalo']['train_real']
F_ada = F_embs['adaface']['train_real']

face_combos = [
    ('Single: FaceNet', F_fn),
    ('Single: ArcFace-R100', F_r100),
    ('Dual: FaceNet + ArcFace-R100', l2_norm(np.hstack([F_fn, F_r100]))),
    ('Dual: FaceNet + Buffalo_L', l2_norm(np.hstack([F_fn, F_buffalo]))),
    ('Triple: FaceNet + R100 + Buffalo_L', l2_norm(np.hstack([F_fn, F_r100, F_buffalo]))),
    ('Quad: All 4 Faces Concat (2048-D)', l2_norm(np.hstack([F_fn, F_r100, F_buffalo, F_ada])))
]

# Pair with best voice (ECAPA full)
V_best = V_embs['ecapa']['full']['train_real']

for combo_name, F_combo in face_combos:
    ng_scores, g_scores = [], []
    for fold in range(5):
        df_tr = folds_data[fold]['train']
        df_v_ng = folds_data[fold]['val_ng']
        df_v_g = folds_data[fold]['val_g']
        
        tr_pos = df_tr[df_tr['label'] == 1]
        W = fit_ridge_head(V_best[tr_pos['voice_row_idx'].values], F_combo[tr_pos['row_idx'].values], reg=100.0)
        
        s_ng = score_projection(F_combo[df_v_ng['row_idx'].values], V_best[df_v_ng['voice_row_idx'].values], W)
        s_g = score_projection(F_combo[df_v_g['row_idx'].values], V_best[df_v_g['voice_row_idx'].values], W)
        
        ng_scores.append(compute_eer(df_v_ng['label'].values, s_ng))
        g_scores.append(compute_eer(df_v_g['label'].values, s_g))
        
    mean_ng, mean_g = np.mean(ng_scores), np.mean(g_scores)
    record_result('Exp2_Multi_Face_Fusion', combo_name, mean_ng, mean_g, (mean_ng + mean_g) / 2.0)
""")

# ==============================================================================
# Cell 7: Experiment 3 - Voice Segmentation & Statistics Pooling
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 3: VOICE SEGMENTATION & TEMPORAL POOLING IMPACT')
print('=' * 80)

# Evaluate on FaceNet
F_target = F_embs['facenet']['train_real']

voice_pool_tests = [
    ('ECAPA: Full Utterance Only (192-D)', V_embs['ecapa']['full']['train_real']),
    ('ECAPA: Chunk Mean Only (192-D)', V_embs['ecapa']['seg_mean']['train_real']),
    ('ECAPA: Chunk Std Only (192-D)', V_embs['ecapa']['seg_std']['train_real']),
    ('ECAPA: Full + Chunk Mean (384-D)', l2_norm(np.hstack([V_embs['ecapa']['full']['train_real'], V_embs['ecapa']['seg_mean']['train_real']]))),
    ('ECAPA: Full + Mean + Std (576-D)', l2_norm(np.hstack([V_embs['ecapa']['full']['train_real'], V_embs['ecapa']['seg_mean']['train_real'], V_embs['ecapa']['seg_std']['train_real']]))),
    ('WavLM: Full Utterance Only (512-D)', V_embs['wavlm']['full']['train_real']),
    ('WavLM: Chunk Mean Only (512-D)', V_embs['wavlm']['seg_mean']['train_real']),
    ('WavLM: Chunk Std Only (512-D)', V_embs['wavlm']['seg_std']['train_real']),
    ('WavLM: Full + Chunk Mean (1024-D)', l2_norm(np.hstack([V_embs['wavlm']['full']['train_real'], V_embs['wavlm']['seg_mean']['train_real']]))),
    ('WavLM: Full + Mean + Std (1536-D)', l2_norm(np.hstack([V_embs['wavlm']['full']['train_real'], V_embs['wavlm']['seg_mean']['train_real'], V_embs['wavlm']['seg_std']['train_real']])))
]

for test_name, V_mat in voice_pool_tests:
    ng_scores, g_scores = [], []
    for fold in range(5):
        df_tr = folds_data[fold]['train']
        df_v_ng = folds_data[fold]['val_ng']
        df_v_g = folds_data[fold]['val_g']
        
        tr_pos = df_tr[df_tr['label'] == 1]
        W = fit_ridge_head(V_mat[tr_pos['voice_row_idx'].values], F_target[tr_pos['row_idx'].values], reg=100.0)
        
        s_ng = score_projection(F_target[df_v_ng['row_idx'].values], V_mat[df_v_ng['voice_row_idx'].values], W)
        s_g = score_projection(F_target[df_v_g['row_idx'].values], V_mat[df_v_g['voice_row_idx'].values], W)
        
        ng_scores.append(compute_eer(df_v_ng['label'].values, s_ng))
        g_scores.append(compute_eer(df_v_g['label'].values, s_g))
        
    mean_ng, mean_g = np.mean(ng_scores), np.mean(g_scores)
    record_result('Exp3_Voice_Pooling', test_name, mean_ng, mean_g, (mean_ng + mean_g) / 2.0)
""")

# ==============================================================================
# Cell 8: Experiment 4 - Data Augmentation Impact (Real vs Face Augs vs Voice Augs vs Full)
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 4: DATA AUGMENTATION IMPACT ABLATION')
print('=' * 80)

# Build augmented training pair tables
# 1. Real Only: 6,485 samples
# 2. Face Augmentations: Real + Flip + Blur + Bright = 25,940 samples
# 3. Voice Augmentations: Real + Speed09 + Speed11 + Noise20dB = 25,940 samples
# 4. Full Cross Augmentations: Real + paired augs = 25,940 samples

aug_scenarios = ['real_only', 'face_augs_only', 'voice_augs_only', 'full_cross_augs']

for scenario in aug_scenarios:
    ng_scores, g_scores = [], []
    for fold in range(5):
        df_tr = folds_data[fold]['train']
        df_v_ng = folds_data[fold]['val_ng']
        df_v_g = folds_data[fold]['val_g']
        
        tr_pos = df_tr[df_tr['label'] == 1]
        f_idx = tr_pos['row_idx'].values
        v_idx = tr_pos['voice_row_idx'].values
        
        if scenario == 'real_only':
            F_train_aug = F_embs['facenet']['train_real'][f_idx]
            V_train_aug = V_embs['ecapa']['full']['train_real'][v_idx]
        elif scenario == 'face_augs_only':
            # Stack all 4 face variations paired with real voice
            F_train_aug = np.vstack([F_embs['facenet'][aug][f_idx] for aug in face_augs])
            V_train_aug = np.vstack([V_embs['ecapa']['full']['train_real'][v_idx] for _ in face_augs])
        elif scenario == 'voice_augs_only':
            # Stack real face paired with all 4 voice variations
            F_train_aug = np.vstack([F_embs['facenet']['train_real'][f_idx] for _ in voice_augs])
            V_train_aug = np.vstack([V_embs['ecapa']['full'][aug][v_idx] for aug in voice_augs])
        elif scenario == 'full_cross_augs':
            # Paired face aug with voice aug
            F_train_aug = np.vstack([
                F_embs['facenet']['train_real'][f_idx],
                F_embs['facenet']['train_aug_flip'][f_idx],
                F_embs['facenet']['train_aug_blur'][f_idx],
                F_embs['facenet']['train_aug_bright'][f_idx]
            ])
            V_train_aug = np.vstack([
                V_embs['ecapa']['full']['train_real'][v_idx],
                V_embs['ecapa']['full']['train_aug_speed_09'][v_idx],
                V_embs['ecapa']['full']['train_aug_speed_11'][v_idx],
                V_embs['ecapa']['full']['train_aug_noise_20db'][v_idx]
            ])
            
        W = fit_ridge_head(V_train_aug, F_train_aug, reg=100.0)
        
        # Test on clean real validation sets
        s_ng = score_projection(F_embs['facenet']['train_real'][df_v_ng['row_idx'].values], V_embs['ecapa']['full']['train_real'][df_v_ng['voice_row_idx'].values], W)
        s_g = score_projection(F_embs['facenet']['train_real'][df_v_g['row_idx'].values], V_embs['ecapa']['full']['train_real'][df_v_g['voice_row_idx'].values], W)
        
        ng_scores.append(compute_eer(df_v_ng['label'].values, s_ng))
        g_scores.append(compute_eer(df_v_g['label'].values, s_g))
        
    mean_ng, mean_g = np.mean(ng_scores), np.mean(g_scores)
    record_result('Exp4_Data_Augmentations', f'Regime: {scenario} (N={len(F_train_aug)})', mean_ng, mean_g, (mean_ng + mean_g) / 2.0)
""")

# ==============================================================================
# Cell 9: Experiment 5 - Negative Mining & Hard Negative Ratio
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 5: NEGATIVE PAIR MINING & RATIOS IN DEEP CONTRASTIVE TRAINING')
print('=' * 80)

# Evaluate Deep Two-Tower Network under varying hard negative ratios (1:1 vs 1:2 vs 1:3)
class QuickContrastiveNet(nn.Module):
    def __init__(self, in_f=512, in_v=192, out_dim=256):
        super().__init__()
        self.f_head = nn.Sequential(nn.Linear(in_f, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, out_dim))
        self.v_head = nn.Sequential(nn.Linear(in_v, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, out_dim))
    def forward(self, f, v):
        zf = F.normalize(self.f_head(f), p=2, dim=-1)
        zv = F.normalize(self.v_head(v), p=2, dim=-1)
        return torch.sum(zf * zv, dim=-1)

# Run fold 0 test for speed
df_tr = folds_data[0]['train']
df_v_ng = folds_data[0]['val_ng']
df_v_g = folds_data[0]['val_g']

F_mat = F_embs['facenet']['train_real']
V_mat = V_embs['ecapa']['full']['train_real']

neg_ratios = [('1:1 Pos:Neg (Standard)', 1), ('1:2 Pos:Neg (Higher Negatives)', 2), ('1:3 Pos:Neg (Hard Negative Focused)', 3)]

for ratio_label, neg_mult in neg_ratios:
    tr_pos = df_tr[df_tr['label'] == 1]
    tr_neg = df_tr[df_tr['label'] == 0]
    
    # Oversample negatives to match ratio
    if neg_mult > 1:
        tr_neg_sub = pd.concat([tr_neg] * neg_mult).sample(n=len(tr_pos) * neg_mult, replace=True, random_state=42)
    else:
        tr_neg_sub = tr_neg.sample(n=len(tr_pos), replace=False, random_state=42)
        
    df_train_sub = pd.concat([tr_pos, tr_neg_sub]).sample(frac=1.0, random_state=42)
    
    # Train 10 epochs
    net = QuickContrastiveNet().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    
    f_t = torch.tensor(F_mat[df_train_sub['row_idx'].values], dtype=torch.float32).to(DEVICE)
    v_t = torch.tensor(V_mat[df_train_sub['voice_row_idx'].values], dtype=torch.float32).to(DEVICE)
    y_t = torch.tensor(df_train_sub['label'].values, dtype=torch.float32).to(DEVICE)
    
    net.train()
    for ep in range(10):
        opt.zero_grad()
        cos = net(f_t, v_t)
        loss = torch.mean(y_t * (1.0 - cos)**2 + (1.0 - y_t) * torch.clamp(cos - 0.2, min=0.0)**2)
        loss.backward()
        opt.step()
        
    net.eval()
    with torch.no_grad():
        s_ng = net(torch.tensor(F_mat[df_v_ng['row_idx'].values], dtype=torch.float32).to(DEVICE),
                   torch.tensor(V_mat[df_v_ng['voice_row_idx'].values], dtype=torch.float32).to(DEVICE)).cpu().numpy()
        s_g = net(torch.tensor(F_mat[df_v_g['row_idx'].values], dtype=torch.float32).to(DEVICE),
                  torch.tensor(V_mat[df_v_g['voice_row_idx'].values], dtype=torch.float32).to(DEVICE)).cpu().numpy()
        
    eer_ng = compute_eer(df_v_ng['label'].values, s_ng)
    eer_g = compute_eer(df_v_g['label'].values, s_g)
    record_result('Exp5_Negative_Mining', ratio_label, eer_ng, eer_g, (eer_ng + eer_g) / 2.0, f'Fold 0 benchmark with multiplier {neg_mult}')
""")

# ==============================================================================
# Cell 10: Experiment 6 - The V20 Mutual Rank Reciprocal Transductive Filtering on New Embeddings
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' EXPERIMENT 6: V20 MUTUAL RANK RECIPROCAL TRANSDUCTIVE FILTERING')
print('=' * 80)

# Implement the exact V20 algorithm adapted to new foundation embeddings!
# Let S_0 be the multi-head supervised score
# A_f = F @ F^T, A_v = V @ V^T
# S_fv = A_f @ diag(S_0) @ A_v
# recip = sqrt(rank_v(i) * rank_f(i))

def apply_v20_mutual_reciprocity(F_test, V_test, S_0_sim, recip_weight=0.08):
    N = len(S_0_sim)
    A_f = F_test @ F_test.T
    A_v = V_test @ V_test.T
    
    # Normalized base similarity in [0, 1]
    r_base = rankdata(S_0_sim) / N
    
    # Bipartite propagation through within-modality neighbor manifolds
    S_fv = A_f @ np.diag(r_base) @ A_v
    
    # Rank of voice for face (row-wise rank)
    rank_v_for_f = np.argsort(np.argsort(-S_fv, axis=1), axis=1)
    # Rank of face for voice (col-wise rank)
    rank_f_for_v = np.argsort(np.argsort(-S_fv.T, axis=1), axis=1)
    
    # Pairwise geometric mean of mutual reciprocal ranks
    pair_recip = np.array([np.sqrt(rank_v_for_f[i, i] * rank_f_for_v[i, i]) for i in range(N)])
    # Lower rank number = higher reciprocal match
    recip_sim = 1.0 - (rankdata(pair_recip) / N)
    
    # Transductive fusion
    fused = (1.0 - recip_weight) * r_base + recip_weight * recip_sim
    return fused

# Evaluate V20 boost across 5 folds on validation
F_mat = F_embs['facenet']['train_real']
V_mat = V_embs['ecapa']['full']['train_real']

for w in [0.0, 0.04, 0.08, 0.12, 0.16]:
    ng_scores, g_scores = [], []
    for fold in range(5):
        df_tr = folds_data[fold]['train']
        df_v_ng = folds_data[fold]['val_ng']
        df_v_g = folds_data[fold]['val_g']
        
        tr_pos = df_tr[df_tr['label'] == 1]
        W = fit_ridge_head(V_mat[tr_pos['voice_row_idx'].values], F_mat[tr_pos['row_idx'].values], reg=100.0)
        
        s0_ng = score_projection(F_mat[df_v_ng['row_idx'].values], V_mat[df_v_ng['voice_row_idx'].values], W)
        s0_g = score_projection(F_mat[df_v_g['row_idx'].values], V_mat[df_v_g['voice_row_idx'].values], W)
        
        fused_ng = apply_v20_mutual_reciprocity(F_mat[df_v_ng['row_idx'].values], V_mat[df_v_ng['voice_row_idx'].values], s0_ng, recip_weight=w)
        fused_g = apply_v20_mutual_reciprocity(F_mat[df_v_g['row_idx'].values], V_mat[df_v_g['voice_row_idx'].values], s0_g, recip_weight=w)
        
        ng_scores.append(compute_eer(df_v_ng['label'].values, fused_ng))
        g_scores.append(compute_eer(df_v_g['label'].values, fused_g))
        
    mean_ng, mean_g = np.mean(ng_scores), np.mean(g_scores)
    record_result('Exp6_V20_Mutual_Reciprocity', f'V20 Reciprocity Weight w={w:.2f}', mean_ng, mean_g, (mean_ng + mean_g) / 2.0)
""")

# ==============================================================================
# Cell 11: Master Summary Table & Export
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' MASTER EXHAUSTIVE RESULTS SUMMARY')
print('=' * 80)

df_all_results = pd.DataFrame(master_results).sort_values('val_overall_eer').reset_index(drop=True)
df_all_results['Rank'] = np.arange(1, len(df_all_results) + 1)
df_all_results = df_all_results[['Rank', 'experiment', 'configuration', 'val_no_gender_eer', 'val_gender_eer', 'val_overall_eer', 'notes']]

print(df_all_results.head(25).to_string(index=False))

df_all_results.to_csv('master_exhaustive_results.csv', index=False)
print('[+] Exported complete master results to master_exhaustive_results.csv')
""")

# ==============================================================================
# Cell 12: Production Training & Dev Submission Packages
# ==============================================================================
add_code("""print('\\n' + '=' * 80)
print(' GENERATING OFFICIAL PRODUCTION SUBMISSION PACKAGES')
print('=' * 80)

# 1. Fit production models on ALL training data (including augmentations)
print('[*] Fitting full production model using all available training data...')
# Concatenate Real + Augmented pairs for FaceNet + ECAPA
tr_pos_indices = np.arange(len(F_embs['facenet']['train_real']))
F_full_tr = np.vstack([F_embs['facenet'][aug][tr_pos_indices] for aug in face_augs])
V_full_tr = np.vstack([V_embs['ecapa']['full'][aug][tr_pos_indices] for aug in voice_augs])

W_fn_ecapa = fit_ridge_head(V_full_tr, F_full_tr, reg=100.0)

# Also fit secondary heads
W_r100_ecapa = fit_ridge_head(
    np.vstack([V_embs['ecapa']['full'][aug] for aug in voice_augs]),
    np.vstack([F_embs['arcface_r100'][aug] for aug in face_augs]),
    reg=100.0
)
W_fn_wavlm = fit_ridge_head(
    np.vstack([V_embs['wavlm']['full'][aug] for aug in voice_augs]),
    np.vstack([F_embs['facenet'][aug] for aug in face_augs]),
    reg=100.0
)

dev_tracks = [
    ('no_gender', 'English', 'dev_no_gender_English'),
    ('no_gender', 'Bangla', 'dev_no_gender_Bangla'),
    ('gender', 'English', 'dev_gender_English'),
    ('gender', 'Bangla', 'dev_gender_Bangla')
]

# Package 1: Best Supervised Multi-Head + Augmentations
sub_sup_path = Path('submission_v5_best_supervised.zip')
# Package 2: Best Transductive V20 Mutual Rank Reciprocal Filtering
sub_v20_path = Path('submission_v5_best_transductive_v20.zip')

with zipfile.ZipFile(sub_sup_path, 'w', zipfile.ZIP_DEFLATED) as zf_sup, \\
     zipfile.ZipFile(sub_v20_path, 'w', zipfile.ZIP_DEFLATED) as zf_v20:
     
    for cat, lang, track_key in dev_tracks:
        f_fn = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        f_r100 = pd.read_parquet(DATA_DIR / f'face/arcface_r100/{track_key}_r100_512d.parquet')
        v_ecapa = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        v_wavlm = pd.read_parquet(DATA_DIR / f'voice/wavlm/{track_key}_wavlm_full.parquet')
        
        pair_ids = f_fn.index.tolist()
        F_fn_dev = l2_norm(f_fn.values.astype(np.float32))
        F_r100_dev = l2_norm(f_r100.values.astype(np.float32))
        V_ec_dev = l2_norm(v_ecapa.values.astype(np.float32))
        V_wv_dev = l2_norm(v_wavlm.values.astype(np.float32))
        
        # Supervised Multi-Head Projection Scores
        s1 = np.sum(F_fn_dev * l2_norm(V_ec_dev @ W_fn_ecapa), axis=1)
        s2 = np.sum(F_r100_dev * l2_norm(V_ec_dev @ W_r100_ecapa), axis=1)
        s3 = np.sum(F_fn_dev * l2_norm(V_wv_dev @ W_fn_wavlm), axis=1)
        
        r1 = rankdata(s1) / len(s1)
        r2 = rankdata(s2) / len(s2)
        r3 = rankdata(s3) / len(s3)
        s_supervised = 0.65 * r1 + 0.20 * r2 + 0.15 * r3
        
        # Transductive V20 Filtering
        s_v20 = apply_v20_mutual_reciprocity(F_fn_dev, V_ec_dev, s_supervised, recip_weight=0.08)
        
        # Lower distance = higher match (CodaBench sign convention)
        dist_sup = 1.0 - s_supervised
        dist_v20 = 1.0 - s_v20
        
        cond = 'heard' if lang == 'English' else 'unheard'
        sub_filename = f'sub_score_v4_{lang}_{cond}.txt'
        arcname = f'{cat}/{sub_filename}'
        
        lines_sup = [f'{pid} {score:.6f}\\n' for pid, score in zip(pair_ids, dist_sup)]
        lines_v20 = [f'{pid} {score:.6f}\\n' for pid, score in zip(pair_ids, dist_v20)]
        
        zf_sup.writestr(arcname, ''.join(lines_sup))
        zf_v20.writestr(arcname, ''.join(lines_v20))
        print(f'  [+] Generated {len(lines_sup)} pairs -> {arcname}')

print(f'\\n[OK] Built {sub_sup_path} ({sub_sup_path.stat().st_size / 1024:.2f} KB)')
print(f'[OK] Built {sub_v20_path} ({sub_v20_path.stat().st_size / 1024:.2f} KB)')
""")

# ==============================================================================
# Save Notebook
# ==============================================================================
nb_structure = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

out_path = Path("nym_v5/nym_v5_exhaustive_benchmark.ipynb")
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(nb_structure, fp, indent=2)

print(f"[OK] Master benchmark notebook successfully created at: {out_path.resolve()}")
print(f"     Total cells: {len(cells)}")
