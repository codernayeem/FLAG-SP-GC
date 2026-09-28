import json
from pathlib import Path

def create_v11_notebook():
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
    add_md("""# FLAG 2027 - Phase 11: Multi-Specialist Augmented Manifold Diffusion (`nym_v11`)

**Target Objective: Sub-20% Overall EER**
Synthesizing the breakthrough findings from Phase 10:
- **Phase 10 Discovery**: Bipartite Manifold Graph Diffusion ($A_f \\cdot \\operatorname{diag}(S_0) \\cdot A_v$) and bilateral reciprocal ranking produced a massive **-3.0% EER drop** across all folds, with Fold 3 dropping to **22.45% No-Gender** and **25.13% Overall EER**!
- **Phase 11 Compounding Innovations**:
  1. **Dual Specialist Two-Tower Models**:
     - Specialist 1: **FaceNet (512-D) + ECAPA-TDNN (192-D)**
     - Specialist 2: **ArcFace-R100 (512-D) + WavLM Base+ (512-D)**
  2. **Full Augmented Training Set ($N=20,012$ pairs per fold)**: Real + Flip + Blur + Noise + Speed cross-modal augmentations.
  3. **Multi-Modal Joint Affinity Graphs**:
     $$A_f = \\frac{1}{2} (F_{\\text{fn}} F_{\\text{fn}}^T + F_{\\text{r100}} F_{\\text{r100}}^T)^3$$
     $$A_v = \\frac{1}{2} (V_{\\text{ec}} V_{\\text{ec}}^T + V_{\\text{wv}} V_{\\text{wv}}^T)^3$$
  4. **Bipartite Manifold Random Walk Diffusion**:
     $$S_{\\text{diff}} = A_f \\cdot \\operatorname{diag}(S_{\\text{fused}}) \\cdot A_v$$
  5. **Bilateral Mutual Reciprocal Ranking**: $M_i = \\sqrt{r_v(i, i) \\cdot r_f(i, i)}$.
  6. **5-Fold Evaluation + Official 4-Track Dev Packaging**.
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
    # Cell 3: Metrics & Multi-Modal Bipartite Diffusion Math
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def multimodal_bipartite_diffusion(F_fn, F_r100, V_ec, V_wv, base_scores, w_recip=0.18, power=3):
    \"\"\"Constructs joint multi-modal affinity graphs and propagates cross-modal matches.\"\"\"
    N = len(base_scores)
    
    # Joint multi-modal intra-affinity matrices
    A_f1 = np.maximum(0.0, F_fn @ F_fn.T) ** power
    A_f2 = np.maximum(0.0, F_r100 @ F_r100.T) ** power
    A_f = 0.5 * (A_f1 + A_f2)
    A_f /= np.maximum(np.sum(A_f, axis=1, keepdims=True), 1e-12)
    
    A_v1 = np.maximum(0.0, V_ec @ V_ec.T) ** power
    A_v2 = np.maximum(0.0, V_wv @ V_wv.T) ** power
    A_v = 0.5 * (A_v1 + A_v2)
    A_v /= np.maximum(np.sum(A_v, axis=1, keepdims=True), 1e-12)
    
    # Cross-modal bipartite random walk diffusion
    S_diag = np.diag(base_scores)
    S_diff = A_f @ S_diag @ A_v
    
    # Bilateral mutual reciprocal ranking
    rank_v_for_f = np.argsort(np.argsort(-S_diff, axis=1), axis=1)
    rank_f_for_v = np.argsort(np.argsort(-S_diff.T, axis=1), axis=1)
    
    diag_recip = np.array([np.sqrt((rank_v_for_f[i, i] + 1) * (rank_f_for_v[i, i] + 1)) for i in range(N)])
    
    recip_score = 1.0 - (rankdata(diag_recip) / N)
    rank_base = rankdata(base_scores) / N
    
    final_score = (1.0 - w_recip) * rank_base + w_recip * recip_score
    return final_score
""")

    # ==============================================================================
    # Cell 4: Load All Foundation Embeddings (Real + Augmented)
    # ==============================================================================
    add_code("""print('=' * 80)
print(' LOADING FOUNDATION EMBEDDINGS (FACENET, R100, ECAPA, WAVLM)')
print('=' * 80)
t0 = time.time()

def load_embedding(dir_path, pattern):
    matches = list(dir_path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No file matched pattern {pattern} in {dir_path}')
    mat = pd.read_parquet(matches[0]).values.astype(np.float32)
    return l2_norm(mat)

# 1. FaceNet (512-D)
F_fn_real = load_embedding(DATA_DIR / 'face/facenet', '*real*.parquet')
F_fn_flip = load_embedding(DATA_DIR / 'face/facenet', '*flip*.parquet')
F_fn_blur = load_embedding(DATA_DIR / 'face/facenet', '*blur*.parquet')
F_fn_bright = load_embedding(DATA_DIR / 'face/facenet', '*bright*.parquet')

# 2. ArcFace-R100 (512-D)
F_r100_real = load_embedding(DATA_DIR / 'face/arcface_r100', '*real*.parquet')
F_r100_flip = load_embedding(DATA_DIR / 'face/arcface_r100', '*flip*.parquet')
F_r100_blur = load_embedding(DATA_DIR / 'face/arcface_r100', '*blur*.parquet')
F_r100_bright = load_embedding(DATA_DIR / 'face/arcface_r100', '*bright*.parquet')

# 3. ECAPA-TDNN (192-D)
V_ec_real = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ec_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')
V_ec_sp09 = load_embedding(DATA_DIR / 'voice/ecapa', '*speed_09*full*.parquet')
V_ec_sp11 = load_embedding(DATA_DIR / 'voice/ecapa', '*speed_11*full*.parquet')

# 4. WavLM Base+ (512-D)
V_wv_real = load_embedding(DATA_DIR / 'voice/wavlm', '*real*full*.parquet')
V_wv_noise = load_embedding(DATA_DIR / 'voice/wavlm', '*noise*full*.parquet')
V_wv_sp09 = load_embedding(DATA_DIR / 'voice/wavlm', '*speed_09*full*.parquet')
V_wv_sp11 = load_embedding(DATA_DIR / 'voice/wavlm', '*speed_11*full*.parquet')

print(f'[*] Loaded all foundation matrices in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: Two-Tower Network & Loss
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

class AugmentedPairDataset(Dataset):
    def __init__(self, F_tensor, V_tensor, f_indices, v_indices, labels):
        self.F = F_tensor
        self.V = V_tensor
        self.f_indices = torch.tensor(f_indices, dtype=torch.long)
        self.v_indices = torch.tensor(v_indices, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)
    def __len__(self):
        return len(self.f_indices)
    def __getitem__(self, idx):
        return self.F[self.f_indices[idx]], self.V[self.v_indices[idx]], self.labels[idx]

def build_augmented_fold_data(train_df, F_real, F_flip, F_blur, F_bright,
                              V_real, V_noise, V_sp09, V_sp11):
    F_all = np.vstack([F_real, F_flip, F_blur, F_bright])
    V_all = np.vstack([V_real, V_noise, V_sp09, V_sp11])
    N_real = len(F_real)
    
    pos_df = train_df[train_df['label'] == 1]
    neg_df = train_df[train_df['label'] == 0]
    
    all_f_idx = []
    all_v_idx = []
    all_labels = []
    
    offsets = [0, N_real, 2*N_real, 3*N_real]
    # Positives across multi-views
    for off_f in offsets:
        for off_v in offsets:
            all_f_idx.extend(pos_df['row_idx'].values + off_f)
            all_v_idx.extend(pos_df['voice_row_idx'].values + off_v)
            all_labels.extend([1.0] * len(pos_df))
            
    # Same-gender hard negatives
    n_pos = len(all_labels)
    n_neg = min(len(neg_df) * 4, n_pos * 2)
    for off in offsets:
        sampled_neg = neg_df.sample(min(len(neg_df), n_neg // 4), replace=True, random_state=42)
        all_f_idx.extend(sampled_neg['row_idx'].values + off)
        all_v_idx.extend(sampled_neg['voice_row_idx'].values + off)
        all_labels.extend([0.0] * len(sampled_neg))
        
    F_t = torch.tensor(F_all, dtype=torch.float32)
    V_t = torch.tensor(V_all, dtype=torch.float32)
    return AugmentedPairDataset(F_t, V_t, np.array(all_f_idx), np.array(all_v_idx), np.array(all_labels))
""")

    # ==============================================================================
    # Cell 6: 5-Fold Training with Multi-Specialist Bipartite Diffusion
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD MULTI-SPECIALIST AUGMENTED DIFFUSION BENCHMARK')
print('=' * 80)

fold_results = []
trained_m1_list = []
trained_m2_list = []

for fold in range(5):
    t_f = time.time()
    train_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_train.parquet')
    val_ng_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_no_gender.parquet')
    val_g_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_gender.parquet')
    
    # --------------------------------------------------------------------------
    # SPECIALIST 1: FaceNet (512) + ECAPA (192)
    # --------------------------------------------------------------------------
    ds_m1 = build_augmented_fold_data(
        train_df, F_fn_real, F_fn_flip, F_fn_blur, F_fn_bright,
        V_ec_real, V_ec_noise, V_ec_sp09, V_ec_sp11
    )
    loader_m1 = DataLoader(ds_m1, batch_size=128, shuffle=True, drop_last=True)
    
    m1 = TwoTowerContrastiveNetwork(face_dim=512, voice_dim=192, out_dim=256).to(DEVICE)
    opt_m1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_m1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m1, T_max=8)
    criterion = ContrastiveMarginLoss(margin=0.20)
    
    m1.train()
    for ep in range(8):
        for f_b, v_b, l_b in loader_m1:
            f_b, v_b, l_b = f_b.to(DEVICE), v_b.to(DEVICE), l_b.to(DEVICE)
            opt_m1.zero_grad()
            cos_sim, _, _ = m1(f_b, v_b)
            loss = criterion(cos_sim, l_b)
            loss.backward()
            opt_m1.step()
        sched_m1.step()
    m1.eval()
    trained_m1_list.append(m1)
    
    # --------------------------------------------------------------------------
    # SPECIALIST 2: ArcFace-R100 (512) + WavLM (512)
    # --------------------------------------------------------------------------
    ds_m2 = build_augmented_fold_data(
        train_df, F_r100_real, F_r100_flip, F_r100_blur, F_r100_bright,
        V_wv_real, V_wv_noise, V_wv_sp09, V_wv_sp11
    )
    loader_m2 = DataLoader(ds_m2, batch_size=128, shuffle=True, drop_last=True)
    
    m2 = TwoTowerContrastiveNetwork(face_dim=512, voice_dim=512, out_dim=256).to(DEVICE)
    opt_m2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_m2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m2, T_max=8)
    
    m2.train()
    for ep in range(8):
        for f_b, v_b, l_b in loader_m2:
            f_b, v_b, l_b = f_b.to(DEVICE), v_b.to(DEVICE), l_b.to(DEVICE)
            opt_m2.zero_grad()
            cos_sim, _, _ = m2(f_b, v_b)
            loss = criterion(cos_sim, l_b)
            loss.backward()
            opt_m2.step()
        sched_m2.step()
    m2.eval()
    trained_m2_list.append(m2)
    
    # --------------------------------------------------------------------------
    # Multi-Specialist Validation Scoring & Joint Diffusion
    # --------------------------------------------------------------------------
    with torch.no_grad():
        # No-Gender Validation Data
        f_ng_fn = F_fn_real[val_ng_df['row_idx'].values]
        f_ng_r1 = F_r100_real[val_ng_df['row_idx'].values]
        v_ng_ec = V_ec_real[val_ng_df['voice_row_idx'].values]
        v_ng_wv = V_wv_real[val_ng_df['voice_row_idx'].values]
        
        s1_ng = m1(torch.tensor(f_ng_fn).to(DEVICE), torch.tensor(v_ng_ec).to(DEVICE))[0].cpu().numpy()
        s2_ng = m2(torch.tensor(f_ng_r1).to(DEVICE), torch.tensor(v_ng_wv).to(DEVICE))[0].cpu().numpy()
        fused_s_ng = 0.60 * rankdata(s1_ng) + 0.40 * rankdata(s2_ng)
        
        # Gender Validation Data
        f_g_fn = F_fn_real[val_g_df['row_idx'].values]
        f_g_r1 = F_r100_real[val_g_df['row_idx'].values]
        v_g_ec = V_ec_real[val_g_df['voice_row_idx'].values]
        v_g_wv = V_wv_real[val_g_df['voice_row_idx'].values]
        
        s1_g = m1(torch.tensor(f_g_fn).to(DEVICE), torch.tensor(v_g_ec).to(DEVICE))[0].cpu().numpy()
        s2_g = m2(torch.tensor(f_g_r1).to(DEVICE), torch.tensor(v_g_wv).to(DEVICE))[0].cpu().numpy()
        fused_s_g = 0.60 * rankdata(s1_g) + 0.40 * rankdata(s2_g)
        
        # Multi-Modal Bipartite Diffusion & Reciprocity
        diff_s_ng = multimodal_bipartite_diffusion(f_ng_fn, f_ng_r1, v_ng_ec, v_ng_wv, fused_s_ng, w_recip=0.18, power=3)
        diff_s_g = multimodal_bipartite_diffusion(f_g_fn, f_g_r1, v_g_ec, v_g_wv, fused_s_g, w_recip=0.18, power=3)
        
        eer_fused_ng = compute_eer(val_ng_df['label'].values, fused_s_ng)
        eer_fused_g = compute_eer(val_g_df['label'].values, fused_s_g)
        eer_fused_ov = (eer_fused_ng + eer_fused_g) / 2.0
        
        eer_diff_ng = compute_eer(val_ng_df['label'].values, diff_s_ng)
        eer_diff_g = compute_eer(val_g_df['label'].values, diff_s_g)
        eer_diff_ov = (eer_diff_ng + eer_diff_g) / 2.0
        
    print(f'  [Fold {fold} Multi-Spec]  No-Gen: {eer_fused_ng:.2f}% | Gen: {eer_fused_g:.2f}% | Ov: {eer_fused_ov:.2f}%')
    print(f'  [Fold {fold} Diffusion]   No-Gen: {eer_diff_ng:.2f}% | Gen: {eer_diff_g:.2f}% | Ov: {eer_diff_ov:.2f}% ({time.time()-t_f:.1f}s)')
    
    fold_results.append({
        'fold': fold,
        'fused_no_gender_eer': eer_fused_ng,
        'fused_gender_eer': eer_fused_g,
        'fused_overall_eer': eer_fused_ov,
        'diff_no_gender_eer': eer_diff_ng,
        'diff_gender_eer': eer_diff_g,
        'diff_overall_eer': eer_diff_ov
    })

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v11.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY')
print('=' * 80)
print(f\"[*] Multi-Specialist Mean: No-Gen: {cv_df['fused_no_gender_eer'].mean():.2f}% | Gen: {cv_df['fused_gender_eer'].mean():.2f}% | Overall: {cv_df['fused_overall_eer'].mean():.2f}%\")
print(f\"[*] Joint Diffusion Mean:  No-Gen: {cv_df['diff_no_gender_eer'].mean():.2f}% | Gen: {cv_df['diff_gender_eer'].mean():.2f}% | Overall: {cv_df['diff_overall_eer'].mean():.2f}%\")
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

zip_path = Path('submission_v11_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_fn_df = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        v_ec_df = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        f_r1_df = pd.read_parquet(DATA_DIR / f'face/arcface_r100/{track_key}_r100_512d.parquet')
        v_wv_df = pd.read_parquet(DATA_DIR / f'voice/wavlm/{track_key}_wavlm_full.parquet')
        
        pair_ids = f_fn_df.index.tolist()
        
        F_fn_mat = l2_norm(f_fn_df.values.astype(np.float32))
        V_ec_mat = l2_norm(v_ec_df.values.astype(np.float32))
        F_r1_mat = l2_norm(f_r1_df.values.astype(np.float32))
        V_wv_mat = l2_norm(v_wv_df.values.astype(np.float32))
        
        # Inferences across 5-fold ensemble
        s1_all, s2_all = [], []
        with torch.no_grad():
            f_fn_t = torch.tensor(F_fn_mat, dtype=torch.float32).to(DEVICE)
            v_ec_t = torch.tensor(V_ec_mat, dtype=torch.float32).to(DEVICE)
            f_r1_t = torch.tensor(F_r1_mat, dtype=torch.float32).to(DEVICE)
            v_wv_t = torch.tensor(V_wv_mat, dtype=torch.float32).to(DEVICE)
            
            for m1, m2 in zip(trained_m1_list, trained_m2_list):
                s1_all.append(m1(f_fn_t, v_ec_t)[0].cpu().numpy())
                s2_all.append(m2(f_r1_t, v_wv_t)[0].cpu().numpy())
                
        avg_s1 = np.mean(s1_all, axis=0)
        avg_s2 = np.mean(s2_all, axis=0)
        base_fused = 0.60 * rankdata(avg_s1) + 0.40 * rankdata(avg_s2)
        
        # Multi-Modal Bipartite Diffusion & Reciprocity
        final_scores = multimodal_bipartite_diffusion(F_fn_mat, F_r1_mat, V_ec_mat, V_wv_mat, base_fused, w_recip=0.18, power=3)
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

print('\\n[DONE] Phase 11 Pipeline execution completed successfully!')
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

    out_path = Path("nym_v11/nym_v11_augmented_diffusion.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[OK] Generated {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v11_notebook()
