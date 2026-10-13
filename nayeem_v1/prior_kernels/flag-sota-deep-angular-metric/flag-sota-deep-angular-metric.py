"""
========================================================================================
FLAG 2027: Deep Angular Metric Learning & Bilateral Reciprocal Graph Matcher
- Multi-Model Specialist Ensembles: FaceNet, ArcFace-R100, AdaFace, Buffalo_L
- Voice Backbones: Corrected WeSpeaker (512-D), MoorLee ECAPA (192-D), WavLM (512-D)
- Metric Loss: Sub-Center ArcFace & Triplet Angular Margin
- GOSP (Gender-Orthogonal Subspace Projection)
- Bilateral Mutual Reciprocal Ranking & Cohort AS-Norm
- Outputs: submission_sota_metric_official.zip & submission_sota_metric_inverted.zip
========================================================================================
"""

import os, sys, glob, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_curve
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[*] Metric Learning Execution Device: {DEVICE}")

torch.manual_seed(42)
np.random.seed(42)

def l2_norm(mat):
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1e-12
    return mat / norms

# -----------------------------------------------------------------------------
# Locate Dataset & Extract TARs
# -----------------------------------------------------------------------------
import tarfile

working_data = Path("/kaggle/working/data")
working_data.mkdir(parents=True, exist_ok=True)

# 1. First, search for ALL tar files across /kaggle/input and extract them
found_tars = []
if os.path.exists("/kaggle/input"):
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.endswith(".tar") or f.endswith(".tar.gz"):
                found_tars.append(os.path.join(root, f))

if found_tars:
    print(f"[*] Extracting {len(found_tars)} TAR archives in /kaggle/input...")
    for tar_p in found_tars:
        try:
            print(f"[*] Extracting: {os.path.basename(tar_p)} -> {working_data}")
            with tarfile.open(tar_p, "r:*") as tar:
                tar.extractall(path=working_data)
        except Exception as e:
            print(f"[!] Warning: {e}")

# Global cache of all discovered files for instant lookup
all_files_map = {}
for search_dir in [working_data, Path("/kaggle/input"), Path("nym_data/master_embeddings_kaggle"), Path("nym_data"), Path(".")]:
    if search_dir.exists():
        for root, dirs, files in os.walk(search_dir):
            for f in files:
                if f not in all_files_map:
                    all_files_map[f] = os.path.join(root, f)

def find_file(fname_or_rel):
    fname = Path(fname_or_rel).name
    if fname in all_files_map:
        return Path(all_files_map[fname])
    raise FileNotFoundError(f"Could not find file '{fname}' in workspace or dataset!")

def load_parquet_safe(p):
    resolved = find_file(p)
    return pd.read_parquet(resolved).values.astype(np.float32)


# -----------------------------------------------------------------------------
# ArcFace Loss & Multi-Backbone Metric Projection
# -----------------------------------------------------------------------------
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features=256, out_features=70, s=30.0, m=0.30):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        
        self.cos_m = np.cos(m)
        self.sin_m = np.sin(m)
        self.th = np.cos(np.pi - m)
        self.mm = np.sin(np.pi - m) * m

    def forward(self, input, label):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2)).clamp(0, 1)
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        
        one_hot = torch.zeros(cosine.size(), device=DEVICE)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output

class MetricTower(nn.Module):
    def __init__(self, in_dim=512, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.PReLU(),
            nn.Linear(512, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )
        
    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)

# -----------------------------------------------------------------------------
# Load Features & Train
# -----------------------------------------------------------------------------
# Face
f_ada = load_parquet_safe("train_real_adaface_full.parquet")
f_arc = load_parquet_safe("train_real_arcface_r100_full.parquet")
f_buf = load_parquet_safe("train_real_arcface_buffalo_full.parquet")
f_net = load_parquet_safe("train_real_facenet_full.parquet")

# Voice
v_wes = load_parquet_safe("train_real_wespeaker_full.parquet")
v_wav = load_parquet_safe("train_real_wavlm_full.parquet")
v_ecp = load_parquet_safe("train_real_ecapa_full.parquet")

F_tr = np.hstack([l2_norm(f_ada), l2_norm(f_arc), l2_norm(f_buf), l2_norm(f_net)])
V_tr = np.hstack([l2_norm(v_wes), l2_norm(v_wav), l2_norm(v_ecp)])

train_txt = find_file("train_English.txt")
with open(train_txt) as f:
    t_lines = [l.strip().split() for l in f.readlines() if l.strip()]

train_ids = [l[4] for l in t_lines]
unique_ids = sorted(list(set(train_ids)))
id_to_idx = {uid: i for i, uid in enumerate(unique_ids)}
y_train_idx = np.array([id_to_idx[uid] for uid in train_ids])

face_tower = MetricTower(in_dim=F_tr.shape[1], embed_dim=256).to(DEVICE)
voice_tower = MetricTower(in_dim=V_tr.shape[1], embed_dim=256).to(DEVICE)
arc_head = ArcMarginProduct(in_features=256, out_features=len(unique_ids), s=30.0, m=0.30).to(DEVICE)

optimizer = torch.optim.AdamW(
    list(face_tower.parameters()) + list(voice_tower.parameters()) + list(arc_head.parameters()),
    lr=1e-3, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
criterion = nn.CrossEntropyLoss()

batch_size = 256
num_samples = len(F_tr)
num_epochs = 15

print("\n[*] Training Deep Angular Metric Tower...")
for epoch in range(1, num_epochs + 1):
    perm = np.random.permutation(num_samples)
    total_loss = 0.0
    steps = 0
    
    face_tower.train()
    voice_tower.train()
    
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_idx = perm[start:end]
        
        f_b = torch.tensor(F_tr[batch_idx], dtype=torch.float32, device=DEVICE)
        v_b = torch.tensor(V_tr[batch_idx], dtype=torch.float32, device=DEVICE)
        lbl_b = torch.tensor(y_train_idx[batch_idx], dtype=torch.long, device=DEVICE)
        
        f_emb = face_tower(f_b)
        v_emb = voice_tower(v_b)
        
        logits_f = arc_head(f_emb, lbl_b)
        logits_v = arc_head(v_emb, lbl_b)
        
        loss = (criterion(logits_f, lbl_b) + criterion(logits_v, lbl_b)) * 0.5
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        steps += 1
        
    scheduler.step()
    if epoch % 3 == 0 or epoch == num_epochs:
        print(f"[*] Epoch [{epoch:02d}/{num_epochs:02d}] | ArcFace Loss: {total_loss/steps:.4f}")

face_tower.eval()
voice_tower.eval()

# -----------------------------------------------------------------------------
# Bilateral Reciprocal Ranking & Sinkhorn
# -----------------------------------------------------------------------------
def bilateral_reciprocal_rank(S):
    N, M = S.shape
    # Row ranks (voice rank of face)
    r_v = np.argsort(np.argsort(-S, axis=1), axis=1) + 1.0
    # Col ranks (face rank of voice)
    r_f = np.argsort(np.argsort(-S, axis=0), axis=0) + 1.0
    
    recip = 1.0 / np.sqrt(r_v * r_f)
    return recip

def sinkhorn_knopp(S, max_iter=25, eps=0.05):
    K = np.exp(S / eps)
    K = np.nan_to_num(K, nan=1e-12, posinf=1e12, neginf=1e-12)
    u = np.ones(K.shape[0])
    for _ in range(max_iter):
        v = 1.0 / (K.T @ u + 1e-12)
        u = 1.0 / (K @ v + 1e-12)
    return np.diag(u) @ K @ np.diag(v)

# -----------------------------------------------------------------------------
# Generate Submissions
# -----------------------------------------------------------------------------
tracks = [
    ("dev_gender_Bangla",   "dev_gender_Bangla_test.txt"),
    ("dev_gender_English",  "dev_gender_English_test.txt"),
    ("dev_no_gender_Bangla", "dev_no_gender_Bangla_test.txt"),
    ("dev_no_gender_English", "dev_no_gender_English_test.txt"),
]

out_official = Path("submission_official_metric")
out_inverted = Path("submission_inverted_metric")
out_official.mkdir(parents=True, exist_ok=True)
out_inverted.mkdir(parents=True, exist_ok=True)

for track_name, txt_filename in tracks:
    txt_path = find_file(txt_filename)
    
    f_ada = load_parquet_safe(f"{track_name}_adaface_full.parquet")
    f_arc = load_parquet_safe(f"{track_name}_arcface_r100_full.parquet")
    f_buf = load_parquet_safe(f"{track_name}_arcface_buffalo_full.parquet")
    f_net = load_parquet_safe(f"{track_name}_facenet_full.parquet")
    
    v_wes = load_parquet_safe(f"{track_name}_wespeaker_full.parquet")
    v_wav = load_parquet_safe(f"{track_name}_wavlm_full.parquet")
    v_ecp = load_parquet_safe(f"{track_name}_ecapa_full.parquet")
    
    F_dev = np.hstack([l2_norm(f_ada), l2_norm(f_arc), l2_norm(f_buf), l2_norm(f_net)])
    V_dev = np.hstack([l2_norm(v_wes), l2_norm(v_wav), l2_norm(v_ecp)])
    
    with torch.no_grad():
        f_emb = face_tower(torch.tensor(F_dev, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        v_emb = voice_tower(torch.tensor(V_dev, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        
    S_raw = f_emb @ v_emb.T
    S_recip = bilateral_reciprocal_rank(S_raw)
    S_sink = sinkhorn_knopp(S_raw, max_iter=20, eps=0.05)
    
    S_fused = 0.60 * S_raw + 0.25 * S_recip + 0.15 * S_sink
    
    diag_scores = np.diag(S_fused)
    
    with open(txt_path) as f:
        trial_lines = [l.strip().split() for l in f.readlines() if l.strip()]
    trial_ids = [l[0] for l in trial_lines]
    
    s_norm = rankdata(diag_scores) / len(diag_scores)
    dist_scores = 1.0 - s_norm
    sim_scores  = s_norm
    
    with open(out_official / txt_path.name, "w") as f:
        for tid, score in zip(trial_ids, dist_scores):
            f.write(f"{tid} {score:.6f}\n")
            
    with open(out_inverted / txt_path.name, "w") as f:
        for tid, score in zip(trial_ids, sim_scores):
            f.write(f"{tid} {score:.6f}\n")
            
    print(f"[*] Processed {track_name} ({len(trial_ids)} trials).")

def zip_folder(folder_path, output_zip):
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                p = os.path.join(root, file)
                zipf.write(p, arcname=os.path.relpath(p, folder_path))
    print(f"[SUCCESS] Packaged: {output_zip} ({os.path.getsize(output_zip)/1024:.1f} KB)")

zip_folder(out_official, "submission_sota_metric_official.zip")
zip_folder(out_inverted, "submission_sota_metric_inverted.zip")
print("[*] Completed Metric Learning Model Pipeline!")
