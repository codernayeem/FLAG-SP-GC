import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Active device:', device)

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def l2_norm_np(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

# Load Challenge Data
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
f0_tr = pd.read_parquet(splits_dir / 'fold_0_train.parquet')
f0_v_ng = pd.read_parquet(splits_dir / 'fold_0_val_no_gender.parquet')
f0_v_g = pd.read_parquet(splits_dir / 'fold_0_val_gender.parquet')

# Face
fn_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_buffalo/train_real_arcface_512d.parquet').values

# Voice
ec_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

# External Datasets
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

# Multi-scale features
face_chal = np.hstack([l2_norm_np(arc_chal), l2_norm_np(fn_chal)])
voice_chal = np.hstack([l2_norm_np(wav_chal), l2_norm_np(ec_chal)])

face_ext = np.hstack([l2_norm_np(arc_ext), l2_norm_np(fn_ext)])
voice_ext = np.hstack([l2_norm_np(wav_ext), l2_norm_np(ec_ext)])

# Positive pairs
f0_pos = f0_tr[f0_tr['label'] == 1]
f_train_all = np.vstack([face_chal[f0_pos['row_idx'].values], face_ext]).astype(np.float32)
v_train_all = np.vstack([voice_chal[f0_pos['voice_row_idx'].values], voice_ext]).astype(np.float32)

# Build identity labels (0 to 413)
ids_chal = f0_pos['spk_id'].values
m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')['identity'].values
m2 = pd.read_parquet(p2 / 'ext_mavv1_metadata.parquet')['identity'].values
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')['identity'].values
ids_all = np.concatenate([ids_chal, m1, m2, m3])

unique_id_map = {id_str: idx for idx, id_str in enumerate(np.unique(ids_all))}
labels_all = np.array([unique_id_map[s] for s in ids_all], dtype=np.int64)

num_classes = len(unique_id_map)
print(f'Total training pairs: {len(f_train_all)} across {num_classes} unique classes!')

# Define Deep Two-Tower Residual Projection Network
class DeepProjector(nn.Module):
    def __init__(self, in_dim, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.PReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.res = nn.Linear(in_dim, out_dim, bias=False)
        
    def forward(self, x):
        h = self.net(x) + self.res(x)
        return nn.functional.normalize(h, p=2, dim=1)

class TwoTowerSystem(nn.Module):
    def __init__(self, f_dim=1024, v_dim=704, emb_dim=256, num_cls=num_classes):
        super().__init__()
        self.f_proj = DeepProjector(f_dim, emb_dim)
        self.v_proj = DeepProjector(v_dim, emb_dim)
        # Shared ArcFace classification head
        self.weight = nn.Parameter(torch.empty(num_cls, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        
    def forward_face(self, f):
        return self.f_proj(f)
        
    def forward_voice(self, v):
        return self.v_proj(v)

model = TwoTowerSystem(1024, 704, 256, num_classes).to(device)
criterion_cos = nn.CosineEmbeddingLoss(margin=0.2)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Create DataLoader
dataset = TensorDataset(torch.from_numpy(f_train_all), torch.from_numpy(v_train_all), torch.from_numpy(labels_all))
loader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)

print('[*] Training Deep ResNet Two-Tower Projector on 414 identities...')
model.train()
for epoch in range(1, 16):
    total_loss = 0.0
    for f_b, v_b, y_b in loader:
        f_b, v_b = f_b.to(device), v_b.to(device)
        optimizer.zero_grad()
        
        z_f = model.forward_face(f_b)
        z_v = model.forward_voice(v_b)
        
        # 1. Cross-modal positive alignment
        target_pos = torch.ones(len(f_b), device=device)
        loss_pos = criterion_cos(z_f, z_v, target_pos)
        
        # 2. In-batch negative contrastive loss
        sim_matrix = torch.matmul(z_f, z_v.T) # (B, B)
        diag = torch.diag(sim_matrix)
        # InfoNCE loss across in-batch negatives
        logits = sim_matrix / 0.07
        labels_nce = torch.arange(len(f_b), device=device)
        loss_nce = nn.functional.cross_entropy(logits, labels_nce)
        
        loss = loss_pos + 0.5 * loss_nce
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    if epoch % 5 == 0 or epoch == 1:
        print(f'Epoch {epoch:2d}/15 - Loss: {total_loss / len(loader):.4f}')

# Evaluate on Fold 0
model.eval()
with torch.no_grad():
    for val_name, df_val in [('No-Gender (Fold 0)', f0_v_ng), ('Gender (Fold 0)', f0_v_g)]:
        f_val = torch.from_numpy(face_chal[df_val['row_idx'].values].astype(np.float32)).to(device)
        v_val = torch.from_numpy(voice_chal[df_val['voice_row_idx'].values].astype(np.float32)).to(device)
        y_val = df_val['label'].values
        
        z_f_val = model.forward_face(f_val)
        z_v_val = model.forward_voice(v_val)
        
        scores_deep = (z_f_val * z_v_val).sum(dim=1).cpu().numpy()
        eer_deep = compute_eer(y_val, scores_deep)
        print(f'{val_name} Deep Projector EER: {eer_deep:.2f}%')
