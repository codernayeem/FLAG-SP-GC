import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import preprocessing, metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent.parent / "nayeem_v1"))
from dataset import find_dataset_dir, load_train_features
from unseen_validation import create_unseen_speaker_split
from loss import OrthogonalProjectionLoss, FOPLoss


def get_eer(gt, scores):
    fpr, tpr, _ = metrics.roc_curve(gt, scores)
    fnr = 1.0 - tpr
    try:
        f = interp1d(fpr, tpr)
        return brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        min_idx = np.argmin(np.abs(fnr - fpr))
        return (fpr[min_idx] + fnr[min_idx]) / 2.0


def evaluate_unseen(ef, ev, val_labels, spk_gender, k=2, a=0.15):
    # Per-list mean centering
    mf, mv = np.mean(ef, axis=0, keepdims=True), np.mean(ev, axis=0, keepdims=True)
    fc = (ef - mf) / (np.linalg.norm(ef - mf, axis=1, keepdims=True) + 1e-8)
    vc = (ev - mv) / (np.linalg.norm(ev - mv, axis=1, keepdims=True) + 1e-8)

    # Transductive smoothing
    if k > 0 and a > 0:
        aff_f = np.dot(fc, fc.T)
        aff_v = np.dot(vc, vc.T)
        k_eff = min(k, len(fc) - 1)
        idx_f = np.argsort(-aff_f, axis=1)[:, 1 : k_eff + 1]
        idx_v = np.argsort(-aff_v, axis=1)[:, 1 : k_eff + 1]
        fc = fc + a * np.mean(fc[idx_f], axis=1)
        vc = vc + a * np.mean(vc[idx_v], axis=1)
        fc = fc / (np.linalg.norm(fc, axis=1, keepdims=True) + 1e-8)
        vc = vc / (np.linalg.norm(vc, axis=1, keepdims=True) + 1e-8)

    # S-Norm
    S = np.dot(fc, vc.T)
    mu_f = np.mean(S, axis=1, keepdims=True)
    std_f = np.std(S, axis=1, keepdims=True) + 1e-6
    mu_v = np.mean(S, axis=0, keepdims=True)
    std_v = np.std(S, axis=0, keepdims=True) + 1e-6
    S_norm = 0.5 * ((S - mu_f) / std_f + (S - mu_v) / std_v)

    np.random.seed(42)
    perm_neg = np.random.permutation(len(val_labels))
    diff_id = val_labels != val_labels[perm_neg]
    val_g = np.array([spk_gender.get(l) for l in val_labels])
    same_g_diff_id = diff_id & (val_g == val_g[perm_neg])

    pos = np.diag(S_norm)
    neg_std = S_norm[np.arange(len(val_labels)), perm_neg][diff_id]
    neg_gen = S_norm[np.arange(len(val_labels)), perm_neg][same_g_diff_id]

    gt_std = np.concatenate([np.ones(len(pos)), np.zeros(len(neg_std))])
    e_std = get_eer(gt_std, np.concatenate([pos, neg_std]))
    gt_gen = np.concatenate([np.ones(len(pos)), np.zeros(len(neg_gen))])
    e_gen = get_eer(gt_gen, np.concatenate([pos, neg_gen]))
    return e_std, e_gen


# =====================================================================
# 15 ARCHITECTURES
# =====================================================================

# M01: Baseline FOP (128-D)
class M01_BaselineFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=128, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(0.5))
        self.vb = nn.Sequential(nn.Linear(v_in, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(0.5))
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        zv = F.normalize(self.vb(v), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M02: Scaled FOP (256-D, LayerNorm, GELU)
class M02_ScaledFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.vb = nn.Sequential(nn.Linear(v_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        zv = F.normalize(self.vb(v), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M03: Deep ResNet FOP (Residual Skip Connections)
class M03_DeepResFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.f_in = nn.Linear(f_in, d)
        self.f_res = nn.Sequential(nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.3), nn.Linear(d, d), nn.LayerNorm(d))
        self.v_in = nn.Linear(v_in, d)
        self.v_res = nn.Sequential(nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.3), nn.Linear(d, d), nn.LayerNorm(d))
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf0 = self.f_in(f)
        zf = F.normalize(zf0 + self.f_res(zf0), p=2, dim=1)
        zv0 = self.v_in(v)
        zv = F.normalize(zv0 + self.v_res(zv0), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M04: Multi-Scale Pyramid FOP
class M04_PyramidFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, n_class=56):
        super().__init__()
        self.f_128 = nn.Linear(f_in, 128)
        self.f_256 = nn.Linear(f_in, 256)
        self.v_128 = nn.Linear(v_in, 128)
        self.v_256 = nn.Linear(v_in, 256)
        self.proj_f = nn.Linear(128 + 256, 256)
        self.proj_v = nn.Linear(128 + 256, 256)
        self.gate = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid())
        self.cls = nn.Linear(256, n_class)

    def forward(self, f, v):
        f_cat = torch.cat([F.gelu(self.f_128(f)), F.gelu(self.f_256(f))], dim=1)
        v_cat = torch.cat([F.gelu(self.v_128(v)), F.gelu(self.v_256(v))], dim=1)
        zf = F.normalize(self.proj_f(f_cat), p=2, dim=1)
        zv = F.normalize(self.proj_v(v_cat), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M05: Cross-Modal Cross-Attention Network (CM-CrossAttn)
class M05_CrossAttnFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.proj_f = nn.Linear(f_in, d)
        self.proj_v = nn.Linear(v_in, d)
        self.attn_a2f = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.attn_f2a = nn.MultiheadAttention(embed_dim=d, num_heads=4, batch_first=True)
        self.ln_f = nn.LayerNorm(d)
        self.ln_v = nn.LayerNorm(d)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf0 = self.proj_f(f).unsqueeze(1)
        zv0 = self.proj_v(v).unsqueeze(1)
        # Audio queries visual
        zv_att, _ = self.attn_a2f(zv0, zf0, zf0)
        # Visual queries audio
        zf_att, _ = self.attn_f2a(zf0, zv0, zv0)
        zf = F.normalize(self.ln_f(zf0 + zf_att).squeeze(1), p=2, dim=1)
        zv = F.normalize(self.ln_v(zv0 + zv_att).squeeze(1), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M06: Bi-Directional Transformer Block
class M06_BiTransformer(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.proj_f = nn.Linear(f_in, d)
        self.proj_v = nn.Linear(v_in, d)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=512, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf0 = self.proj_f(f).unsqueeze(1)
        zv0 = self.proj_v(v).unsqueeze(1)
        tokens = torch.cat([zf0, zv0], dim=1)  # (B, 2, d)
        out = self.transformer(tokens)
        zf = F.normalize(out[:, 0, :], p=2, dim=1)
        zv = F.normalize(out[:, 1, :], p=2, dim=1)
        fused = F.normalize(0.5 * (zf + zv), p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M07: Low-Rank Bilinear Multimodal Fusion (LMF)
class M07_LowRankBilinear(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, rank=8, n_class=56):
        super().__init__()
        self.proj_f = nn.Sequential(nn.Linear(f_in, d), nn.LayerNorm(d))
        self.proj_v = nn.Sequential(nn.Linear(v_in, d), nn.LayerNorm(d))
        self.f_factor = nn.Parameter(torch.Tensor(rank, d + 1, d))
        self.v_factor = nn.Parameter(torch.Tensor(rank, d + 1, d))
        self.fusion_weights = nn.Parameter(torch.Tensor(1, rank))
        self.fusion_bias = nn.Parameter(torch.Tensor(1, d))
        nn.init.xavier_normal_(self.f_factor)
        nn.init.xavier_normal_(self.v_factor)
        nn.init.xavier_normal_(self.fusion_weights)
        nn.init.constant_(self.fusion_bias, 0)
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf = self.proj_f(f)
        zv = self.proj_v(v)
        b = zf.shape[0]
        # Append 1 for bias
        _zf = torch.cat([torch.ones(b, 1, device=f.device), zf], dim=1)
        _zv = torch.cat([torch.ones(b, 1, device=v.device), zv], dim=1)
        f_fus = torch.matmul(_zf, self.f_factor)
        v_fus = torch.matmul(_zv, self.v_factor)
        fusion = f_fus * v_fus
        fused = torch.matmul(self.fusion_weights, fusion.permute(1, 0, 2)).squeeze(0) + self.fusion_bias
        zf_norm = F.normalize(zf, p=2, dim=1)
        zv_norm = F.normalize(zv, p=2, dim=1)
        fused_norm = F.normalize(fused, p=2, dim=1)
        return fused_norm, self.cls(fused_norm), zf_norm, zv_norm


# M08: Disentangled Identity-Attribute Subspace Splitter
class M08_DisentangleNet(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d_id=192, d_attr=64, n_class=56):
        super().__init__()
        self.d_id = d_id
        d_tot = d_id + d_attr
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d_tot))
        self.vb = nn.Sequential(nn.Linear(v_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d_tot))
        self.cls_id = nn.Linear(d_id, n_class)
        self.cls_attr = nn.Linear(d_attr, 2)  # Gender

    def forward(self, f, v):
        zf_tot = self.fb(f)
        zv_tot = self.vb(v)
        zf_id = F.normalize(zf_tot[:, :self.d_id], p=2, dim=1)
        zv_id = F.normalize(zv_tot[:, :self.d_id], p=2, dim=1)
        zf_attr = zf_tot[:, self.d_id:]
        zv_attr = zv_tot[:, self.d_id:]
        fused_id = F.normalize(0.5 * (zf_id + zv_id), p=2, dim=1)
        logits_id = self.cls_id(fused_id)
        return fused_id, logits_id, zf_id, zv_id, zf_attr, zv_attr


# M09: Kernel RKHS Alignment Network
class M09_KernelFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.proj_f = nn.Linear(f_in, 512)
        self.proj_v = nn.Linear(v_in, 512)
        self.rbf_gamma = nn.Parameter(torch.tensor(0.5))
        self.out_f = nn.Linear(512, d)
        self.out_v = nn.Linear(512, d)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        hf = F.normalize(self.proj_f(f), p=2, dim=1)
        hv = F.normalize(self.proj_v(v), p=2, dim=1)
        # RBF activation
        rbf_f = torch.exp(-self.rbf_gamma.abs() * (hf ** 2))
        rbf_v = torch.exp(-self.rbf_gamma.abs() * (hv ** 2))
        zf = F.normalize(self.out_f(rbf_f), p=2, dim=1)
        zv = F.normalize(self.out_v(rbf_v), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M10: Cross-Modal SE Gating
class M10_SECrossFusion(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, d), nn.LayerNorm(d))
        self.vb = nn.Sequential(nn.Linear(v_in, d), nn.LayerNorm(d))
        self.se_v2f = nn.Sequential(nn.Linear(d, d // 4), nn.ReLU(), nn.Linear(d // 4, d), nn.Sigmoid())
        self.se_f2v = nn.Sequential(nn.Linear(d, d // 4), nn.ReLU(), nn.Linear(d // 4, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf0 = self.fb(f)
        zv0 = self.vb(v)
        zf = F.normalize(zf0 * self.se_v2f(zv0), p=2, dim=1)
        zv = F.normalize(zv0 * self.se_f2v(zf0), p=2, dim=1)
        fused = F.normalize(0.5 * (zf + zv), p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M11: Audio-Guided Highway Network
class M11_HighwayFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.f_in = nn.Linear(f_in, d)
        self.v_in = nn.Linear(v_in, d)
        self.h_f = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.t_f = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())  # Transform gate conditioned on [f; v]
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf0 = self.f_in(f)
        zv0 = self.v_in(v)
        t = self.t_f(torch.cat([zf0, zv0], dim=1))
        zf = F.normalize(t * self.h_f(zf0) + (1 - t) * zf0, p=2, dim=1)
        zv = F.normalize(zv0, p=2, dim=1)
        fused = F.normalize(0.5 * (zf + zv), p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M12: Pure Metric InfoNCE Network
class M12_MetricInfoNCE(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.vb = nn.Sequential(nn.Linear(v_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, f, v):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        zv = F.normalize(self.vb(v), p=2, dim=1)
        return zf, zv


# M13: Circle Loss Angular Metric Network
class M13_CircleFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=512, d=256, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d))
        self.vb = nn.Sequential(nn.Linear(v_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d))
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        zv = F.normalize(self.vb(v), p=2, dim=1)
        fused = F.normalize(0.5 * (zf + zv), p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M14: DualAudio Cross-Gated Network (ECAPA-192 + WavLM-512)
class M14_DualAudioFOP(nn.Module):
    def __init__(self, f_in=4096, v_ecapa=192, v_wavlm=512, d=256, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, d))
        self.vb_ecapa = nn.Sequential(nn.Linear(v_ecapa, 256), nn.LayerNorm(256), nn.GELU())
        self.vb_wavlm = nn.Sequential(nn.Linear(v_wavlm, 256), nn.LayerNorm(256), nn.GELU())
        self.audio_gate = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid())
        self.audio_proj = nn.Linear(256, d)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v_ecapa, v_wavlm):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        he = self.vb_ecapa(v_ecapa)
        hw = self.vb_wavlm(v_wavlm)
        g_a = self.audio_gate(torch.cat([he, hw], dim=1))
        fused_audio = g_a * he + (1 - g_a) * hw
        zv = F.normalize(self.audio_proj(fused_audio), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# M15: Early Concat 704-D FOP ([ECAPA || WavLM])
class M15_EarlyConcatFOP(nn.Module):
    def __init__(self, f_in=4096, v_in=704, d=256, n_class=56):
        super().__init__()
        self.fb = nn.Sequential(nn.Linear(f_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.vb = nn.Sequential(nn.Linear(v_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, d), nn.LayerNorm(d))
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.cls = nn.Linear(d, n_class)

    def forward(self, f, v):
        zf = F.normalize(self.fb(f), p=2, dim=1)
        zv = F.normalize(self.vb(v), p=2, dim=1)
        g = self.gate(torch.cat([zf, zv], dim=1))
        fused = F.normalize(g * zf + (1 - g) * zv, p=2, dim=1)
        return fused, self.cls(fused), zf, zv


# =====================================================================
# UNIFIED BENCHMARK RUNNER
# =====================================================================
def run_benchmark():
    dataset_dir = find_dataset_dir()
    face_feats, ecapa_feats, orig_labels, _ = load_train_features(dataset_dir)
    wavlm_path = Path(__file__).parent / "embeddings" / "train_English_voices_wavlm_512.csv"
    if not wavlm_path.exists():
        wavlm_path = Path("f:/FLAG-SP-GC/dataset/train_set/features/voices/train_English_voices_wavlm_512.csv")
    wavlm_df = pd.read_csv(wavlm_path, header=None)
    wavlm_feats = wavlm_df.iloc[:, :-1].to_numpy(dtype=np.float32)

    concat_feats = np.concatenate([ecapa_feats, wavlm_feats], axis=1)  # 704-D

    split_data = create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=42)
    spk_gender = split_data["spk_gender"]
    val_spks = set(split_data["unseen_val"]["labels"])
    train_mask = ~np.isin(orig_labels, list(val_spks))
    val_mask = np.isin(orig_labels, list(val_spks))

    val_labels = orig_labels[val_mask]
    n_classes = len(np.unique(orig_labels[train_mask]))
    le = preprocessing.LabelEncoder()
    tr_y = le.fit_transform(orig_labels[train_mask])

    device = torch.device("cpu")
    print(f"========================================================================")
    print(f" EXHAUSTIVE 15-ARCHITECTURE BENCHMARK ON 14-SPEAKER UNSEEN SPLIT")
    print(f" Train: {train_mask.sum()} samples ({n_classes} IDs) | Val: {val_mask.sum()} samples (14 IDs)")
    print(f"========================================================================")

    results = []

    def train_standard_loop(model, v_type="wavlm", epochs=30, is_infonce=False, is_disentangle=False, is_dual=False):
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
        opl = OrthogonalProjectionLoss().to(device)
        ce = nn.CrossEntropyLoss().to(device)
        n_batches = train_mask.sum() // 128

        for ep in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(train_mask.sum())
            for b in range(n_batches):
                b_idx = perm[b*128:(b+1)*128]
                f = torch.tensor(face_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                y = torch.tensor(tr_y[b_idx], dtype=torch.long).to(device)

                if is_dual:
                    ve = torch.tensor(ecapa_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    vw = torch.tensor(wavlm_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    optimizer.zero_grad()
                    fused, logits, zf, zv = model(f, ve, vw)
                    loss = ce(logits, y) + 2.0 * opl(fused, y)[0]
                elif is_infonce:
                    v = torch.tensor(wavlm_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    optimizer.zero_grad()
                    zf, zv = model(f, v)
                    t = model.temp.exp().clamp(max=100.0)
                    sim = torch.matmul(zf, zv.T) * t
                    labels_diag = torch.arange(len(zf), device=device)
                    loss = 0.5 * (F.cross_entropy(sim, labels_diag) + F.cross_entropy(sim.T, labels_diag))
                elif is_disentangle:
                    v = torch.tensor(wavlm_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    optimizer.zero_grad()
                    fused_id, logits_id, zf_id, zv_id, zf_attr, zv_attr = model(f, v)
                    loss = ce(logits_id, y) + 2.0 * opl(fused_id, y)[0] + 0.1 * (torch.sum(zf_id * zf_attr, dim=1)**2).mean()
                else:
                    if v_type == "wavlm":
                        v = torch.tensor(wavlm_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    elif v_type == "concat":
                        v = torch.tensor(concat_feats[train_mask][b_idx], dtype=torch.float32).to(device)
                    optimizer.zero_grad()
                    fused, logits, zf, zv = model(f, v)
                    loss = ce(logits, y) + 2.0 * opl(fused, y)[0]

                loss.backward()
                optimizer.step()

        # Inference on Unseen
        model.eval()
        with torch.no_grad():
            f_val = torch.tensor(face_feats[val_mask], dtype=torch.float32).to(device)
            if is_dual:
                ve_val = torch.tensor(ecapa_feats[val_mask], dtype=torch.float32).to(device)
                vw_val = torch.tensor(wavlm_feats[val_mask], dtype=torch.float32).to(device)
                _, _, ef, ev = model(f_val, ve_val, vw_val)
            elif is_infonce:
                v_val = torch.tensor(wavlm_feats[val_mask], dtype=torch.float32).to(device)
                ef, ev = model(f_val, v_val)
            elif is_disentangle:
                v_val = torch.tensor(wavlm_feats[val_mask], dtype=torch.float32).to(device)
                _, _, ef, ev, _, _ = model(f_val, v_val)
            else:
                if v_type == "wavlm":
                    v_val = torch.tensor(wavlm_feats[val_mask], dtype=torch.float32).to(device)
                elif v_type == "concat":
                    v_val = torch.tensor(concat_feats[val_mask], dtype=torch.float32).to(device)
                _, _, ef, ev = model(f_val, v_val)

        return ef.cpu().numpy(), ev.cpu().numpy()

    # 15 Architecture Benchmark List
    models_to_test = [
        ("M01: Baseline FOP (128-D)", lambda: M01_BaselineFOP(4096, 512, 128, n_classes), "wavlm", False, False, False),
        ("M02: Scaled FOP (256-D LN)", lambda: M02_ScaledFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M03: Deep ResNet FOP", lambda: M03_DeepResFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M04: Pyramid FOP (Multi-Scale)", lambda: M04_PyramidFOP(4096, 512, n_classes), "wavlm", False, False, False),
        ("M05: Cross-Modal Cross-Attention", lambda: M05_CrossAttnFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M06: Bi-Directional Transformer", lambda: M06_BiTransformer(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M07: Low-Rank Bilinear (LMF)", lambda: M07_LowRankBilinear(4096, 512, 256, 8, n_classes), "wavlm", False, False, False),
        ("M08: Disentangled Subspace Split", lambda: M08_DisentangleNet(4096, 512, 192, 64, n_classes), "wavlm", False, True, False),
        ("M09: Kernel RKHS Alignment", lambda: M09_KernelFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M10: SE-CrossChannel Gating", lambda: M10_SECrossFusion(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M11: Audio-Guided Highway Net", lambda: M11_HighwayFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M12: Pure Metric InfoNCE", lambda: M12_MetricInfoNCE(4096, 512, 256), "wavlm", True, False, False),
        ("M13: Circle Loss Angular Metric", lambda: M13_CircleFOP(4096, 512, 256, n_classes), "wavlm", False, False, False),
        ("M14: DualAudio Cross-Gated", lambda: M14_DualAudioFOP(4096, 192, 512, 256, n_classes), "dual", False, False, True),
        ("M15: Early Concat 704-D FOP", lambda: M15_EarlyConcatFOP(4096, 704, 256, n_classes), "concat", False, False, False),
    ]

    for name, init_fn, v_type, is_info, is_disent, is_dual in models_to_test:
        t0 = time.time()
        m = init_fn().to(device)
        ef, ev = train_standard_loop(m, v_type=v_type, epochs=30, is_infonce=is_info, is_disentangle=is_disent, is_dual=is_dual)
        std_e, gen_e = evaluate_unseen(ef, ev, val_labels, spk_gender, k=2, a=0.15)
        mean_e = (std_e + gen_e) / 2.0
        elapsed = time.time() - t0
        print(f"| {name:<32} | Std: {std_e*100:5.2f}% | Gen: {gen_e*100:5.2f}% | Mean: {mean_e*100:5.2f}% | Time: {elapsed:4.1f}s |")
        results.append({
            "name": name,
            "std_eer": std_e * 100,
            "gen_eer": gen_e * 100,
            "mean_eer": mean_e * 100,
            "time_sec": elapsed
        })

    df_res = pd.DataFrame(results).sort_values("mean_eer").reset_index(drop=True)
    print("\n========================================================================")
    print(" RANKED RESULTS (LOWEST MEAN EER WINS)")
    print("========================================================================")
    print(df_res.to_string(index=False))

    out_csv = Path(__file__).parent / "benchmark_15_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved benchmark results to {out_csv}")


if __name__ == "__main__":
    run_benchmark()
