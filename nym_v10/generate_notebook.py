import json
from pathlib import Path

def create_v10_notebook():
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
    add_md("""# FLAG 2027 - Phase 10: Deep Contrastive Manifold Graph Diffusion & Reciprocal Ranking (`nym_v10`)

**Target Objective: Drive Overall EER Toward < 20%**
Synthesizing the core mathematical engine from the winning V20 solution with modern Foundation Embeddings (`nym_v2` Two-Tower):
1. **Two-Tower Deep Metric Learning Head**: Projects FaceNet (512-D) and ECAPA-TDNN (192-D) into a unified unit hypersphere $\\mathbb{R}^{256}$ using Cosine Margin Loss.
2. **Bipartite Manifold Graph Diffusion**:
   - $A_f = \\max(0, F \\cdot F^T)^3$ (Face intra-modal manifold affinity)
   - $A_v = \\max(0, V \\cdot V^T)^3$ (Voice intra-modal manifold affinity)
   - $S_{\\text{diff}} = A_f \\cdot \\text{diag}(S_0) \\cdot A_v$ (2-step random walk cross-modal diffusion across bipartite manifolds)
3. **Bilateral Mutual Reciprocal Ranking**:
   - $r_v(i, i)$: rank of voice $i$ among all voices for face $i$.
   - $r_f(i, i)$: rank of face $i$ among all faces for voice $i$.
   - $M_i = \\sqrt{r_v(i, i) \\cdot r_f(i, i)}$ (geometric mean reciprocal rank).
4. **5-Fold Stratified Speaker-Disjoint Evaluation** + Official 4-Track Dev Packaging.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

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
    for fallback in [Path('nym_data/kaggle_staging_embeddings'), Path('../nym_data/kaggle_staging_embeddings')]:
        if fallback.exists():
            DATA_DIR = fallback.resolve()
            break

assert DATA_DIR is not None, 'Foundation embeddings dataset not found!'
print(f'[OK] Active Dataset Root: {DATA_DIR}')
""")

    # ==============================================================================
    # Cell 3: Metrics & Bipartite Graph Diffusion Math
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def bipartite_manifold_diffusion(F_mat, V_mat, raw_scores, w_recip=0.15, power=3):
    \"\"\"Performs 2-step random walk graph diffusion and computes bilateral mutual reciprocity.\"\"\"
    N = len(raw_scores)
    # 1. Intra-modal affinities
    A_f = np.maximum(0.0, F_mat @ F_mat.T) ** power
    A_v = np.maximum(0.0, V_mat @ V_mat.T) ** power
    
    # Normalize affinity graphs
    A_f /= np.maximum(np.sum(A_f, axis=1, keepdims=True), 1e-12)
    A_v /= np.maximum(np.sum(A_v, axis=1, keepdims=True), 1e-12)
    
    # 2. Bipartite Cross-Modal Diffusion
    S_diag = np.diag(raw_scores)
    S_diff = A_f @ S_diag @ A_v
    
    # 3. Bilateral Reciprocal Ranks
    rank_v_for_f = np.argsort(np.argsort(-S_diff, axis=1), axis=1)
    rank_f_for_v = np.argsort(np.argsort(-S_diff.T, axis=1), axis=1)
    
    diag_recip = np.array([np.sqrt((rank_v_for_f[i, i] + 1) * (rank_f_for_v[i, i] + 1)) for i in range(N)])
    
    # Lower rank number = higher confidence match
    recip_score = 1.0 - (rankdata(diag_recip) / N)
    base_rank = rankdata(raw_scores) / N
    
    # 4. Transductive Consensus
    final_score = (1.0 - w_recip) * base_rank + w_recip * recip_score
    return final_score
""")

    # ==============================================================================
    # Cell 4: Load Foundation Embeddings
    # ==============================================================================
    add_code("""print('=' * 80)
print(' LOADING FOUNDATION EMBEDDINGS (FACENET & ECAPA)')
print('=' * 80)
t0 = time.time()

def load_embedding(dir_path, pattern):
    matches = list(dir_path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched pattern {pattern} in {dir_path}')
    mat = pd.read_parquet(matches[0]).values.astype(np.float32)
    return l2_norm(mat)

F_fn_real = load_embedding(DATA_DIR / 'face/facenet', '*real*.parquet')
F_fn_flip = load_embedding(DATA_DIR / 'face/facenet', '*flip*.parquet')
F_fn_blur = load_embedding(DATA_DIR / 'face/facenet', '*blur*.parquet')

V_ecapa_real = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ecapa_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')
V_ecapa_speed = load_embedding(DATA_DIR / 'voice/ecapa', '*speed_09*full*.parquet')

print(f'[*] Loaded FaceNet {F_fn_real.shape} and ECAPA {V_ecapa_real.shape} in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: Two-Tower Contrastive Architecture
    # ==============================================================================
    add_code("""class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, out_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)

class TwoTowerContrastiveNetwork(nn.Module):
    def __init__(self, face_dim=512, voice_dim=192, out_dim=256):
        super().__init__()
        self.face_tower = ProjectionHead(face_dim, hidden_dim=512, out_dim=out_dim)
        self.voice_tower = ProjectionHead(voice_dim, hidden_dim=512, out_dim=out_dim)
        
    def forward(self, face_feat, voice_feat):
        z_f = self.face_tower(face_feat)
        z_v = self.voice_tower(voice_feat)
        cos_sim = torch.sum(z_f * z_v, dim=-1)
        return cos_sim, z_f, z_v

class ContrastiveMarginLoss(nn.Module):
    def __init__(self, margin=0.20):
        super().__init__()
        self.margin = margin
    def forward(self, cos_sim, labels):
        pos_loss = labels * torch.pow(1.0 - cos_sim, 2)
        neg_loss = (1.0 - labels) * torch.pow(torch.clamp(cos_sim - self.margin, min=0.0), 2)
        return torch.mean(pos_loss + neg_loss)

class PairDataset(Dataset):
    def __init__(self, F_matrix, V_matrix, f_indices, v_indices, labels):
        self.F = torch.tensor(F_matrix, dtype=torch.float32)
        self.V = torch.tensor(V_matrix, dtype=torch.float32)
        self.f_idx = torch.tensor(f_indices, dtype=torch.long)
        self.v_idx = torch.tensor(v_indices, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)
    def __len__(self):
        return len(self.f_idx)
    def __getitem__(self, idx):
        return self.F[self.f_idx[idx]], self.V[self.v_idx[idx]], self.labels[idx]
""")

    # ==============================================================================
    # Cell 6: 5-Fold Training with Bipartite Diffusion & Reciprocal Ranking
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD DEEP CONTRASTIVE + BIPARTITE MANIFOLD BENCHMARK')
print('=' * 80)

fold_results = []
trained_models = []

for fold in range(5):
    t_f = time.time()
    train_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_train.parquet')
    val_ng_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_no_gender.parquet')
    val_g_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_gender.parquet')
    
    # Train Pair Dataset
    train_ds = PairDataset(
        F_fn_real, V_ecapa_real,
        train_df['row_idx'].values, train_df['voice_row_idx'].values, train_df['label'].values
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    
    model = TwoTowerContrastiveNetwork(face_dim=512, voice_dim=192, out_dim=256).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    criterion = ContrastiveMarginLoss(margin=0.20)
    
    model.train()
    for epoch in range(10):
        for f_b, v_b, l_b in train_loader:
            f_b, v_b, l_b = f_b.to(DEVICE), v_b.to(DEVICE), l_b.to(DEVICE)
            optimizer.zero_grad()
            cos_sim, _, _ = model(f_b, v_b)
            loss = criterion(cos_sim, l_b)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
    model.eval()
    trained_models.append(model)
    
    # Out-of-fold validation inference
    with torch.no_grad():
        # No-Gender Track
        f_ng = F_fn_real[val_ng_df['row_idx'].values]
        v_ng = V_ecapa_real[val_ng_df['voice_row_idx'].values]
        raw_s_ng = model(torch.tensor(f_ng).to(DEVICE), torch.tensor(v_ng).to(DEVICE))[0].cpu().numpy()
        
        # Gender Track
        f_g = F_fn_real[val_g_df['row_idx'].values]
        v_g = V_ecapa_real[val_g_df['voice_row_idx'].values]
        raw_s_g = model(torch.tensor(f_g).to(DEVICE), torch.tensor(v_g).to(DEVICE))[0].cpu().numpy()
        
        # Apply Bipartite Manifold Graph Diffusion & Reciprocal Ranking
        diff_s_ng = bipartite_manifold_diffusion(f_ng, v_ng, raw_s_ng, w_recip=0.15, power=3)
        diff_s_g = bipartite_manifold_diffusion(f_g, v_g, raw_s_g, w_recip=0.15, power=3)
        
        eer_raw_ng = compute_eer(val_ng_df['label'].values, raw_s_ng)
        eer_raw_g = compute_eer(val_g_df['label'].values, raw_s_g)
        eer_raw_ov = (eer_raw_ng + eer_raw_g) / 2.0
        
        eer_diff_ng = compute_eer(val_ng_df['label'].values, diff_s_ng)
        eer_diff_g = compute_eer(val_g_df['label'].values, diff_s_g)
        eer_diff_ov = (eer_diff_ng + eer_diff_g) / 2.0
        
    print(f'  [Fold {fold} Deep Raw]   No-Gen: {eer_raw_ng:.2f}% | Gen: {eer_raw_g:.2f}% | Ov: {eer_raw_ov:.2f}%')
    print(f'  [Fold {fold} Diffusion]  No-Gen: {eer_diff_ng:.2f}% | Gen: {eer_diff_g:.2f}% | Ov: {eer_diff_ov:.2f}% ({time.time()-t_f:.2f}s)')
    
    fold_results.append({
        'fold': fold,
        'raw_no_gender_eer': eer_raw_ng,
        'raw_gender_eer': eer_raw_g,
        'raw_overall_eer': eer_raw_ov,
        'diff_no_gender_eer': eer_diff_ng,
        'diff_gender_eer': eer_diff_g,
        'diff_overall_eer': eer_diff_ov
    })

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v10.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY')
print('=' * 80)
print(f\"[*] Deep Raw Mean:   No-Gen: {cv_df['raw_no_gender_eer'].mean():.2f}% | Gen: {cv_df['raw_gender_eer'].mean():.2f}% | Overall: {cv_df['raw_overall_eer'].mean():.2f}%\")
print(f\"[*] Diffusion Mean:  No-Gen: {cv_df['diff_no_gender_eer'].mean():.2f}% | Gen: {cv_df['diff_gender_eer'].mean():.2f}% | Overall: {cv_df['diff_overall_eer'].mean():.2f}%\")
""")

    # ==============================================================================
    # Cell 7: Official 4-Track Dev Packaging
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

zip_path = Path('submission_v10_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_df = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        v_df = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        
        pair_ids = f_df.index.tolist()
        F_mat = l2_norm(f_df.values.astype(np.float32))
        V_mat = l2_norm(v_df.values.astype(np.float32))
        
        # Average predictions from 5 fold models
        scores_all = []
        with torch.no_grad():
            f_tensor = torch.tensor(F_mat, dtype=torch.float32).to(DEVICE)
            v_tensor = torch.tensor(V_mat, dtype=torch.float32).to(DEVICE)
            for m in trained_models:
                sim, _, _ = m(f_tensor, v_tensor)
                scores_all.append(sim.cpu().numpy())
                
        raw_avg = np.mean(scores_all, axis=0)
        
        # Bipartite Manifold Graph Diffusion & Reciprocal Ranking
        final_score = bipartite_manifold_diffusion(F_mat, V_mat, raw_avg, w_recip=0.15, power=3)
        dist_scores = 1.0 - final_score
        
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

print('\\n[DONE] Phase 10 Pipeline execution completed successfully!')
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

    out_path = Path("nym_v10/nym_v10_deep_diffusion.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[OK] Generated {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v10_notebook()
