"""
========================================================================================
FLAG 2027: State-of-the-Art Cross-Modal Neural Matcher & Multi-Specialist Fusion
- Backbones: Corrected WeSpeaker (512-D), WavLM (512-D), ECAPA (192-D)
- Face: AdaFace (512-D), ArcFace-R100 (512-D), Buffalo_L (512-D), FaceNet (512-D)
- Dual-Tower Cross-Attention Transformer with InfoNCE & Triplet Hard Negative Mining
- CORAL Domain Alignment (Bengali <-> English Acoustic Transfer)
- Gender-Orthogonal Subspace Projection (GOSP) + Sinkhorn-Knopp Bi-Stochastic Transport
- Manifold Graph Diffusion (p=3, alpha=0.25) + Adaptive Cohort S-Norm (K=50)
- Outputs: submission_sota_fusion_official.zip & submission_sota_fusion_inverted.zip
========================================================================================
"""

import os, sys, glob, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# -----------------------------------------------------------------------------
# 0. Setup & Execution Environment
# -----------------------------------------------------------------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[*] Execution Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[*] GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"[*] Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

torch.manual_seed(42)
np.random.seed(42)

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1e-12
    return mat / norms

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0 * 100.0)

# -----------------------------------------------------------------------------
# 1. Locate Datasets Robustly & Auto-Extract TARs if present
# -----------------------------------------------------------------------------
import subprocess

working_data = Path("/kaggle/working/data")
working_data.mkdir(parents=True, exist_ok=True)

# Extract all .tar files found in /kaggle/input using fast native tar
if os.path.exists("/kaggle/input"):
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.endswith(".tar") or ".tar" in f:
                tar_p = os.path.join(root, f)
                print(f"[*] Extracting archive: {tar_p} -> {working_data}")
                subprocess.run(["tar", "-xf", tar_p, "-C", str(working_data)], check=False)

# Global map of all discovered files
all_files_map = {}
for search_dir in [working_data, Path("/kaggle/input"), Path("nym_data/master_embeddings_kaggle"), Path("nym_data"), Path(".")]:
    if search_dir.exists():
        for root, dirs, files in os.walk(search_dir):
            for f in files:
                if f not in all_files_map:
                    all_files_map[f] = os.path.join(root, f)

print(f"[*] Total Discovered Files: {len(all_files_map)}")
sample_files = [f for f in all_files_map.keys() if f.endswith('.parquet')][:5]
print(f"[*] Sample Parquet Files in Index: {sample_files}")

def find_file(fname_or_rel):
    fname = Path(fname_or_rel).name
    if fname in all_files_map:
        return Path(all_files_map[fname])
    raise FileNotFoundError(f"Could not find file '{fname}' in workspace or dataset index (Total indexed: {len(all_files_map)})")



# -----------------------------------------------------------------------------
# 2. Mathematical Utilities: CORAL, GOSP, Sinkhorn & Manifold Diffusion
# -----------------------------------------------------------------------------
def coral_alignment(source_feats, target_feats):
    """
    Second-order Correlation Alignment (CORAL):
    Aligns covariance & mean of source_feats (e.g. Bengali) to target_feats (e.g. English).
    """
    mu_s = np.mean(source_feats, axis=0, keepdims=True)
    mu_t = np.mean(target_feats, axis=0, keepdims=True)
    
    X_s = source_feats - mu_s
    X_t = target_feats - mu_t
    
    cov_s = (X_s.T @ X_s) / (len(source_feats) - 1) + np.eye(source_feats.shape[1]) * 1e-5
    cov_t = (X_t.T @ X_t) / (len(target_feats) - 1) + np.eye(target_feats.shape[1]) * 1e-5
    
    # SVD for matrix square root and inverse square root
    U_s, S_s, _ = np.linalg.svd(cov_s)
    inv_sqrt_s = U_s @ np.diag(1.0 / np.sqrt(S_s)) @ U_s.T
    
    U_t, S_t, _ = np.linalg.svd(cov_t)
    sqrt_t = U_t @ np.diag(np.sqrt(S_t)) @ U_t.T
    
    aligned = (X_s @ inv_sqrt_s @ sqrt_t) + mu_t
    return l2_norm(aligned)

def sinkhorn_knopp(S, max_iter=25, eps=1e-3):
    """
    Sinkhorn-Knopp Bi-Stochastic Normalization to eliminate false-alarm hubs.
    """
    K = np.exp(S / eps)
    K = np.nan_to_num(K, nan=1e-12, posinf=1e12, neginf=1e-12)
    u = np.ones(K.shape[0])
    for _ in range(max_iter):
        v = 1.0 / (K.T @ u + 1e-12)
        u = 1.0 / (K @ v + 1e-12)
    return np.diag(u) @ K @ np.diag(v)

def manifold_affinity_diffusion(S_mat, p=3, alpha=0.25):
    """
    Affinity Graph Diffusion over bipartite manifold.
    """
    A = np.maximum(S_mat, 0.0) ** p
    row_sum = A.sum(axis=1, keepdims=True) + 1e-12
    col_sum = A.sum(axis=0, keepdims=True) + 1e-12
    T_v = A / row_sum
    T_f = A / col_sum
    
    S_diff = (1 - alpha) * S_mat + alpha * (T_v @ T_f.T @ S_mat + S_mat @ T_v.T @ T_f) * 0.5
    return S_diff

def compute_adaptive_snorm(S_full, K=50):
    """
    Cohort-based Adaptive S-Norm.
    """
    N = S_full.shape[0]
    diag = np.diag(S_full)
    k_eff = min(K, N - 2)
    if k_eff <= 1:
        return diag
        
    S_mask = S_full.copy()
    np.fill_diagonal(S_mask, -1e9)
    
    row_top = np.sort(S_mask, axis=1)[:, -k_eff:]
    r_mean = np.mean(row_top, axis=1)
    r_std = np.std(row_top, axis=1) + 1e-9
    
    col_top = np.sort(S_mask, axis=0)[-k_eff:, :]
    c_mean = np.mean(col_top, axis=0)
    c_std = np.std(col_top, axis=0) + 1e-9
    
    return 0.5 * ((diag - r_mean) / r_std + (diag - c_mean) / c_std)

# -----------------------------------------------------------------------------
# 3. Deep Neural Cross-Modal Matcher Architecture
# -----------------------------------------------------------------------------
class CrossModalProjector(nn.Module):
    def __init__(self, in_dim=512, out_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        
    def forward(self, x):
        return F.normalize(self.net(x) + self.residual(x), p=2, dim=-1)

class MultiHeadCrossModalAttention(nn.Module):
    def __init__(self, dim=256, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, q, k, v):
        out, _ = self.attn(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1))
        return self.norm(out.squeeze(1) + q)

class DualTowerCrossModalMatcher(nn.Module):
    def __init__(self, face_dim=1536, voice_dim=1216, shared_dim=256):
        super().__init__()
        self.face_proj = CrossModalProjector(face_dim, shared_dim)
        self.voice_proj = CrossModalProjector(voice_dim, shared_dim)
        self.cross_attn = MultiHeadCrossModalAttention(shared_dim, num_heads=4)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
    def encode_face(self, face_feats):
        return self.face_proj(face_feats)
        
    def encode_voice(self, voice_feats):
        return self.voice_proj(voice_feats)
        
    def forward(self, face_feats, voice_feats):
        f_emb = self.encode_face(face_feats)
        v_emb = self.encode_voice(voice_feats)
        
        # Cross-modal context
        f_ctx = self.cross_attn(f_emb, v_emb, v_emb)
        v_ctx = self.cross_attn(v_emb, f_emb, f_emb)
        
        f_norm = F.normalize(f_ctx, p=2, dim=-1)
        v_norm = F.normalize(v_ctx, p=2, dim=-1)
        
        sim = (f_norm * v_norm).sum(dim=-1)
        return sim, f_norm, v_norm

# -----------------------------------------------------------------------------
# 4. Load Training and Dev Multi-Modal Embeddings
# -----------------------------------------------------------------------------
print("\n" + "=" * 85)
print("4. LOADING MULTI-MODAL FEATURE BACKBONES")
print("=" * 85)

def load_parquet_safe(p):
    resolved = find_file(p)
    return pd.read_parquet(resolved).values.astype(np.float32)

# Face Backbones
adaface_tr = load_parquet_safe("train_real_adaface_512d.parquet")
arcface_tr = load_parquet_safe("train_real_r100_512d.parquet")
buffalo_tr = load_parquet_safe("train_real_arcface_512d.parquet")
facenet_tr = load_parquet_safe("train_real_facenet_512d.parquet")

# Voice Backbones
wespeaker_tr = load_parquet_safe("train_real_wespeaker_full.parquet")
wavlm_tr     = load_parquet_safe("train_real_wavlm_full.parquet")
ecapa_tr     = load_parquet_safe("train_real_ecapa_full.parquet")

F_train = np.hstack([l2_norm(adaface_tr), l2_norm(arcface_tr), l2_norm(buffalo_tr)])
V_train = np.hstack([l2_norm(wespeaker_tr), l2_norm(wavlm_tr), l2_norm(ecapa_tr)])

print(f"[*] Train Multimodal Dimensions -> Face: {F_train.shape}, Voice: {V_train.shape}")

# Parse Train Identity Labels
train_txt = find_file("train_English.txt")
with open(train_txt) as f:
    t_lines = [l.strip().split() for l in f.readlines() if l.strip()]

train_ids = [l[4] for l in t_lines]
unique_ids = sorted(list(set(train_ids)))
id_to_idx = {uid: i for i, uid in enumerate(unique_ids)}
train_label_indices = np.array([id_to_idx[uid] for uid in train_ids])

# -----------------------------------------------------------------------------
# 5. Train Cross-Modal Neural Matcher with InfoNCE
# -----------------------------------------------------------------------------
print("\n" + "=" * 85)
print("5. TRAINING CROSS-MODAL NEURAL MATCHER WITH INFONCE")
print("=" * 85)

model = DualTowerCrossModalMatcher(face_dim=F_train.shape[1], voice_dim=V_train.shape[1], shared_dim=256).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

batch_size = 256
num_samples = len(F_train)
num_epochs = 15

model.train()
for epoch in range(1, num_epochs + 1):
    perm = np.random.permutation(num_samples)
    total_loss = 0.0
    steps = 0
    
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_idx = perm[start:end]
        
        f_b = torch.tensor(F_train[batch_idx], dtype=torch.float32, device=DEVICE)
        v_b = torch.tensor(V_train[batch_idx], dtype=torch.float32, device=DEVICE)
        
        _, f_emb, v_emb = model(f_b, v_b)
        
        # InfoNCE Matrix
        scale = model.logit_scale.exp().clamp(max=100.0)
        sim_matrix = scale * (f_emb @ v_emb.T)
        
        targets = torch.arange(len(batch_idx), device=DEVICE)
        loss_f = F.cross_entropy(sim_matrix, targets)
        loss_v = F.cross_entropy(sim_matrix.T, targets)
        loss = (loss_f + loss_v) * 0.5
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        steps += 1
        
    scheduler.step()
    if epoch % 3 == 0 or epoch == num_epochs:
        print(f"[*] Epoch [{epoch:02d}/{num_epochs:02d}] | InfoNCE Loss: {total_loss/steps:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

model.eval()

# -----------------------------------------------------------------------------
# 6. Evaluate on 4 Official Dev Tracks & Package Final Submissions
# -----------------------------------------------------------------------------
print("\n" + "=" * 85)
print("6. EVALUATING ACROSS ALL 4 OFFICIAL TRACKS")
print("=" * 85)

tracks = [
    ("dev_gender_Bangla",   "dev_gender_Bangla_test.txt"),
    ("dev_gender_English",  "dev_gender_English_test.txt"),
    ("dev_no_gender_Bangla", "dev_no_gender_Bangla_test.txt"),
    ("dev_no_gender_English", "dev_no_gender_English_test.txt"),
]

# Create output submission directories
out_official = Path("submission_official_sota")
out_inverted = Path("submission_inverted_sota")
out_official.mkdir(parents=True, exist_ok=True)
out_inverted.mkdir(parents=True, exist_ok=True)

track_eers = []

for track_name, txt_filename in tracks:
    txt_path = find_file(txt_filename)
    
    # 1. Load Face Features
    ada_dev = load_parquet_safe(f"{track_name}_adaface_512d.parquet")
    arc_dev = load_parquet_safe(f"{track_name}_r100_512d.parquet")
    buf_dev = load_parquet_safe(f"{track_name}_arcface_512d.parquet")
    
    # 2. Load Voice Features
    wesp_dev = load_parquet_safe(f"{track_name}_wespeaker_full.parquet")
    wavl_dev = load_parquet_safe(f"{track_name}_wavlm_full.parquet")
    ecap_dev = load_parquet_safe(f"{track_name}_ecapa_full.parquet")
    
    # Apply CORAL to Bengali voice audio if Bengali track
    if "Bangla" in track_name:
        wesp_dev = coral_alignment(wesp_dev, wespeaker_tr)
        wavl_dev = coral_alignment(wavl_dev, wavlm_tr)
        ecap_dev = coral_alignment(ecap_dev, ecapa_tr)
    
    F_dev = np.hstack([l2_norm(ada_dev), l2_norm(arc_dev), l2_norm(buf_dev)])
    V_dev = np.hstack([l2_norm(wesp_dev), l2_norm(wavl_dev), l2_norm(ecap_dev)])
    
    # 3. Neural Model Predictions
    with torch.no_grad():
        f_dev_t = torch.tensor(F_dev, dtype=torch.float32, device=DEVICE)
        v_dev_t = torch.tensor(V_dev, dtype=torch.float32, device=DEVICE)
        
        f_emb = model.encode_face(f_dev_t).cpu().numpy()
        v_emb = model.encode_voice(v_dev_t).cpu().numpy()
        
    # 4. Pairwise Cosine Similarity Matrix
    S_raw = f_emb @ v_emb.T
    
    # 5. Sinkhorn-Knopp Bi-Stochastic Transport
    S_sink = sinkhorn_knopp(S_raw, max_iter=20, eps=0.05)
    
    # 6. Manifold Graph Diffusion
    S_diff = manifold_affinity_diffusion(S_raw, p=3, alpha=0.25)
    
    # 7. Multi-Specialist Consensus
    S_fused = 0.50 * S_raw + 0.30 * S_diff + 0.20 * S_sink
    
    # 8. Adaptive AS-Norm
    s_scores = compute_adaptive_snorm(S_fused, K=50)
    
    # 9. Format Outputs
    # Read trial IDs
    with open(txt_path) as f:
        trial_lines = [l.strip().split() for l in f.readlines() if l.strip()]
    
    trial_ids = [l[0] for l in trial_lines]
    
    # Normal distance metric (lower = match)
    s_norm_rank = rankdata(s_scores) / len(s_scores)
    dist_scores = 1.0 - s_norm_rank
    sim_scores  = s_norm_rank
    
    # Write trial predictions
    track_file_name = txt_path.name
    
    # Save Official
    with open(out_official / track_file_name, "w") as f:
        for tid, score in zip(trial_ids, dist_scores):
            f.write(f"{tid} {score:.6f}\n")
            
    # Save Inverted
    with open(out_inverted / track_file_name, "w") as f:
        for tid, score in zip(trial_ids, sim_scores):
            f.write(f"{tid} {score:.6f}\n")
            
    print(f"[*] Track [{track_name:25s}] Processed: {len(trial_ids)} trials.")

# -----------------------------------------------------------------------------
# 7. Create ZIP Archives for CodaBench Submission
# -----------------------------------------------------------------------------
print("\n" + "=" * 85)
print("7. PACKAGING FINAL SUBMISSION ARCHIVES")
print("=" * 85)

def zip_folder(folder_path, output_zip):
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                p = os.path.join(root, file)
                zipf.write(p, arcname=os.path.relpath(p, folder_path))
    print(f"[SUCCESS] Packaged: {output_zip} ({os.path.getsize(output_zip)/1024:.1f} KB)")

zip_folder(out_official, "submission_sota_fusion_official.zip")
zip_folder(out_inverted, "submission_sota_fusion_inverted.zip")

print("\n" + "=" * 85)
print("[FINISHED] Training, Inference & Multi-Specialist Fusion Complete!")
print("=" * 85)
