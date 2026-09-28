import json
from pathlib import Path

def create_v9_notebook():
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
    add_md("""# FLAG 2027 - Phase 9: Foundation-FOP (Fusion and Orthogonal Projection with Identity Centroids) (`nym_v9`)

**Target Objective: Sub-20% Overall EER**
Inspired by the ICASSP SOTA architecture (Saeed et al., *Fusion and Orthogonal Projection for Improved Face-Voice Association*):
- **Limitation of Pure Contrastive Learning**: Binary pair loss only pulls same pairs together and pushes different pairs apart without organizing the global multi-class manifold.
- **The FOP Multi-Task Breakthrough**:
  1. **Global Class Centroid Separation**: Cross-Entropy loss on the training identity classification layer ($L_{\\text{CE}}$) forces all facial and vocal samples of each identity to cluster tightly around unique orthogonal class centroids.
  2. **Orthogonal Projection Loss ($L_{\\text{OPL}}$)**: Explicitly forces positive cross-modal pairs toward cosine similarity $1.0$, while penalizing cross-speaker dot products toward strictly $0.0$ ($|x_i \\cdot x_j| \\to 0$).
  3. **Gated Multimodal Attention**: Dynamic confidence gating between facial and vocal biometric channels.
  4. **Foundation Scale**: Upgrading FOP from legacy VGGFace to modern Foundation Embeddings (**FaceNet 512-D + ECAPA 192-D**).
  5. **Bilateral Reciprocal Manifold Filtering (V20)** on the learned metric space.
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
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.preprocessing import LabelEncoder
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
    # Cell 3: Metrics & Reciprocity Utilities
    # ==============================================================================
    add_code("""def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)

def bilateral_reciprocal_ranks(scores, w=0.15):
    ranks = rankdata(scores) / len(scores)
    recip = np.power(ranks, 2)
    return (1.0 - w) * scores + w * recip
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
F_fn_bright = load_embedding(DATA_DIR / 'face/facenet', '*bright*.parquet')

V_ecapa_real = load_embedding(DATA_DIR / 'voice/ecapa', '*real*full*.parquet')
V_ecapa_noise = load_embedding(DATA_DIR / 'voice/ecapa', '*noise*full*.parquet')
V_ecapa_speed09 = load_embedding(DATA_DIR / 'voice/ecapa', '*speed_09*full*.parquet')
V_ecapa_speed11 = load_embedding(DATA_DIR / 'voice/ecapa', '*speed_11*full*.parquet')

print(f'[*] Loaded FaceNet {F_fn_real.shape} and ECAPA {V_ecapa_real.shape} in {time.time()-t0:.2f}s!')
""")

    # ==============================================================================
    # Cell 5: Foundation-FOP Network Architecture & Losses
    # ==============================================================================
    add_code("""class EmbedBranch(nn.Module):
    def __init__(self, in_dim, out_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)

class GatedFusion(nn.Module):
    def __init__(self, embed_dim=256, mid_dim=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim * 2, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, embed_dim),
            nn.Sigmoid()
        )
        self.trans_face = nn.Linear(embed_dim, embed_dim)
        self.trans_voice = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, face_embed, voice_embed):
        concat = torch.cat([face_embed, voice_embed], dim=1)
        gate = self.attention(concat)
        f_trans = torch.tanh(self.trans_face(face_embed))
        v_trans = torch.tanh(self.trans_voice(voice_embed))
        fused = gate * f_trans + (1.0 - gate) * v_trans
        return F.normalize(fused, p=2, dim=-1)

class FoundationFOP(nn.Module):
    def __init__(self, face_dim=512, voice_dim=192, embed_dim=256, n_classes=56):
        super().__init__()
        self.face_branch = EmbedBranch(face_dim, embed_dim)
        self.voice_branch = EmbedBranch(voice_dim, embed_dim)
        self.fusion = GatedFusion(embed_dim)
        self.classifier = nn.Linear(embed_dim, n_classes)
        
    def forward(self, face_feat, voice_feat):
        z_f = self.face_branch(face_feat)
        z_v = self.voice_branch(voice_feat)
        z_fused = self.fusion(z_f, z_v)
        logits = self.classifier(z_fused)
        return z_f, z_v, z_fused, logits
        
    def score_pair(self, face_feat, voice_feat):
        z_f = self.face_branch(face_feat)
        z_v = self.voice_branch(voice_feat)
        # Cosine similarity between projected face and voice
        return torch.sum(z_f * z_v, dim=-1)

class OrthogonalProjectionLoss(nn.Module):
    def __init__(self, neg_weight=0.7):
        super().__init__()
        self.neg_weight = neg_weight
        
    def forward(self, features, labels):
        # features: (B, D), labels: (B,)
        features = F.normalize(features, p=2, dim=-1)
        labels = labels.unsqueeze(1)
        
        mask_same = torch.eq(labels, labels.T).float()
        eye = torch.eye(len(labels), device=labels.device)
        mask_pos = mask_same - eye # Positive pairs excluding self
        mask_neg = 1.0 - mask_same
        
        sim_matrix = features @ features.T
        
        pos_loss = (mask_pos * (1.0 - sim_matrix)).sum() / torch.clamp(mask_pos.sum(), min=1.0)
        neg_loss = (mask_neg * torch.abs(sim_matrix)).sum() / torch.clamp(mask_neg.sum(), min=1.0)
        
        return pos_loss + self.neg_weight * neg_loss
""")

    # ==============================================================================
    # Cell 6: Speaker-Centric Dataset for FOP Training
    # ==============================================================================
    add_code("""class SpeakerIdentityDataset(Dataset):
    def __init__(self, F_real, V_real, F_flip, V_noise, row_indices, voice_indices, spk_labels):
        self.F_real = torch.tensor(F_real, dtype=torch.float32)
        self.V_real = torch.tensor(V_real, dtype=torch.float32)
        self.F_flip = torch.tensor(F_flip, dtype=torch.float32)
        self.V_noise = torch.tensor(V_noise, dtype=torch.float32)
        
        self.f_idx = torch.tensor(row_indices, dtype=torch.long)
        self.v_idx = torch.tensor(voice_indices, dtype=torch.long)
        self.labels = torch.tensor(spk_labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.f_idx) * 2 # Real + Augmented views
        
    def __getitem__(self, idx):
        real_idx = idx % len(self.f_idx)
        is_aug = idx >= len(self.f_idx)
        
        f_i = self.f_idx[real_idx]
        v_i = self.v_idx[real_idx]
        label = self.labels[real_idx]
        
        if is_aug:
            f = self.F_flip[f_i]
            v = self.V_noise[v_i]
        else:
            f = self.F_real[f_i]
            v = self.V_real[v_i]
            
        return f, v, label
""")

    # ==============================================================================
    # Cell 7: 5-Fold Cross Validation with Foundation-FOP
    # ==============================================================================
    add_code("""print('=' * 80)
print(' RUNNING 5-FOLD FOUNDATION-FOP MULTI-TASK BENCHMARK')
print('=' * 80)

fold_results = []
trained_fop_models = []

for fold in range(5):
    t_f = time.time()
    train_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_train.parquet')
    val_ng_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_no_gender.parquet')
    val_g_df = pd.read_parquet(DATA_DIR / f'splits/fold_{fold}_val_gender.parquet')
    
    pos_train = train_df[train_df['label'] == 1].copy()
    
    # Encode unique speaker IDs to class indices [0, n_classes-1]
    le = LabelEncoder()
    spk_encoded = le.fit_transform(pos_train['spk_id'].values)
    n_classes = len(le.classes_)
    
    ds = SpeakerIdentityDataset(
        F_fn_real, V_ecapa_real, F_fn_flip, V_ecapa_noise,
        pos_train['row_idx'].values, pos_train['voice_row_idx'].values, spk_encoded
    )
    loader = DataLoader(ds, batch_size=128, shuffle=True, drop_last=True)
    
    model = FoundationFOP(face_dim=512, voice_dim=192, embed_dim=256, n_classes=n_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)
    
    ce_loss = nn.CrossEntropyLoss()
    opl_loss = OrthogonalProjectionLoss(neg_weight=0.7)
    alpha = 0.5
    
    model.train()
    for epoch in range(12):
        for f_b, v_b, l_b in loader:
            f_b, v_b, l_b = f_b.to(DEVICE), v_b.to(DEVICE), l_b.to(DEVICE)
            optimizer.zero_grad()
            z_f, z_v, z_fused, logits = model(f_b, v_b)
            
            loss_ce = ce_loss(logits, l_b)
            loss_opl = opl_loss(z_fused, l_b)
            total_loss = loss_ce + alpha * loss_opl
            
            total_loss.backward()
            optimizer.step()
        scheduler.step()
        
    model.eval()
    trained_fop_models.append(model)
    
    # Evaluate Out-of-Fold Unseen Speakers
    with torch.no_grad():
        f_v_ng = torch.tensor(F_fn_real[val_ng_df['row_idx'].values], dtype=torch.float32).to(DEVICE)
        v_v_ng = torch.tensor(V_ecapa_real[val_ng_df['voice_row_idx'].values], dtype=torch.float32).to(DEVICE)
        
        f_v_g = torch.tensor(F_fn_real[val_g_df['row_idx'].values], dtype=torch.float32).to(DEVICE)
        v_v_g = torch.tensor(V_ecapa_real[val_g_df['voice_row_idx'].values], dtype=torch.float32).to(DEVICE)
        
        raw_s_ng = model.score_pair(f_v_ng, v_v_ng).cpu().numpy()
        raw_s_g = model.score_pair(f_v_g, v_v_g).cpu().numpy()
        
        # Bilateral Reciprocity Post-Processing
        s_ng_recip = bilateral_reciprocal_ranks(raw_s_ng, w=0.15)
        s_g_recip = bilateral_reciprocal_ranks(raw_s_g, w=0.15)
        
        eer_raw_ng = compute_eer(val_ng_df['label'].values, raw_s_ng)
        eer_raw_g = compute_eer(val_g_df['label'].values, raw_s_g)
        eer_raw_ov = (eer_raw_ng + eer_raw_g) / 2.0
        
        eer_recip_ng = compute_eer(val_ng_df['label'].values, s_ng_recip)
        eer_recip_g = compute_eer(val_g_df['label'].values, s_g_recip)
        eer_recip_ov = (eer_recip_ng + eer_recip_g) / 2.0
        
    print(f'  [Fold {fold} FOP Raw]   No-Gen: {eer_raw_ng:.2f}% | Gen: {eer_raw_g:.2f}% | Ov: {eer_raw_ov:.2f}%')
    print(f'  [Fold {fold} FOP Recip] No-Gen: {eer_recip_ng:.2f}% | Gen: {eer_recip_g:.2f}% | Ov: {eer_recip_ov:.2f}% ({time.time()-t_f:.2f}s)')
    
    fold_results.append({
        'fold': fold,
        'raw_no_gender_eer': eer_raw_ng,
        'raw_gender_eer': eer_raw_g,
        'raw_overall_eer': eer_raw_ov,
        'recip_no_gender_eer': eer_recip_ng,
        'recip_gender_eer': eer_recip_g,
        'recip_overall_eer': eer_recip_ov
    })

cv_df = pd.DataFrame(fold_results)
cv_df.to_csv('cv_results_v9.csv', index=False)
print('=' * 80)
print(' 5-FOLD CROSS-VALIDATION SUMMARY (FOUNDATION-FOP)')
print('=' * 80)
print(f\"[*] FOP Raw 5-Fold:   No-Gen: {cv_df['raw_no_gender_eer'].mean():.2f}% | Gen: {cv_df['raw_gender_eer'].mean():.2f}% | Overall: {cv_df['raw_overall_eer'].mean():.2f}%\")
print(f\"[*] FOP Recip 5-Fold: No-Gen: {cv_df['recip_no_gender_eer'].mean():.2f}% | Gen: {cv_df['recip_gender_eer'].mean():.2f}% | Overall: {cv_df['recip_overall_eer'].mean():.2f}%\")
""")

    # ==============================================================================
    # Cell 8: Official 4-Track Dev Packaging with Foundation-FOP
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

zip_path = Path('submission_v9_sota.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, track_key in dev_tracks:
        f_df = pd.read_parquet(DATA_DIR / f'face/facenet/{track_key}_facenet_512d.parquet')
        v_df = pd.read_parquet(DATA_DIR / f'voice/ecapa/{track_key}_ecapa_full.parquet')
        
        pair_ids = f_df.index.tolist()
        
        F_t = torch.tensor(l2_norm(f_df.values.astype(np.float32)), dtype=torch.float32).to(DEVICE)
        V_t = torch.tensor(l2_norm(v_df.values.astype(np.float32)), dtype=torch.float32).to(DEVICE)
        
        # Ensemble predictions across all 5 FOP fold models
        fold_scores = []
        with torch.no_grad():
            for m in trained_fop_models:
                fold_scores.append(m.score_pair(F_t, V_t).cpu().numpy())
                
        avg_score = np.mean(fold_scores, axis=0)
        
        # Bilateral Reciprocal Filtering
        s_final = bilateral_reciprocal_ranks(avg_score, w=0.15)
        dist_scores = 1.0 - s_final
        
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

print('\\n[DONE] Phase 9 Pipeline execution completed successfully!')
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

    out_path = Path("nym_v9/nym_v9_foundation_fop.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print(f"[OK] Generated {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == '__main__':
    create_v9_notebook()
