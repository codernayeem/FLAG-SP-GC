import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# ==============================================================================
# Helper Functions: Smoothing & S-Norm
# ==============================================================================

def apply_transductive_smoothing(fc, vc, k=2, alpha=0.15):
    aff_f = np.dot(fc, fc.T)
    aff_v = np.dot(vc, vc.T)
    k_eff = min(k, len(fc) - 1)
    if k_eff < 1 or alpha <= 0.0:
        return fc, vc

    idx_f = np.argsort(-aff_f, axis=1)[:, 1 : k_eff + 1]
    idx_v = np.argsort(-aff_v, axis=1)[:, 1 : k_eff + 1]

    fcs = fc + alpha * np.mean(fc[idx_f], axis=1)
    vcs = vc + alpha * np.mean(vc[idx_v], axis=1)

    fcs = fcs / np.linalg.norm(fcs, axis=1, keepdims=True)
    vcs = vcs / np.linalg.norm(vcs, axis=1, keepdims=True)
    return fcs, vcs


def compute_snorm_scores(fcs, vcs):
    S = np.dot(fcs, vcs.T)
    mu_f = np.mean(S, axis=1, keepdims=True)
    std_f = np.std(S, axis=1, keepdims=True) + 1e-6
    mu_v = np.mean(S, axis=0, keepdims=True)
    std_v = np.std(S, axis=0, keepdims=True) + 1e-6
    S_norm = 0.5 * ((S - mu_f) / std_f + (S - mu_v) / std_v)
    snorm_sim = np.diag(S_norm)
    return -snorm_sim  # Distance score: lower means positive match


# ==============================================================================
# Model Architecture: R05 DualAudio Compact Gated (128-D)
# ==============================================================================

class DualAudioCompactGated(nn.Module):
    def __init__(self, d_face=512, d_w=512, d_e=192, d_out=128, num_classes=56):
        super().__init__()
        self.proj_face = nn.Sequential(
            nn.Linear(d_face, d_out), nn.BatchNorm1d(d_out), nn.PReLU(), nn.Dropout(0.4), nn.Linear(d_out, d_out)
        )
        self.proj_wavlm = nn.Sequential(
            nn.Linear(d_w, d_out), nn.BatchNorm1d(d_out), nn.PReLU(), nn.Dropout(0.4), nn.Linear(d_out, d_out)
        )
        self.proj_ecapa = nn.Sequential(
            nn.Linear(d_e, d_out), nn.BatchNorm1d(d_out), nn.PReLU(), nn.Dropout(0.4), nn.Linear(d_out, d_out)
        )
        self.gate = nn.Sequential(nn.Linear(d_out * 2, d_out), nn.Sigmoid())
        self.head = nn.Linear(d_out, num_classes)

    def forward(self, f, w, e):
        f_proj = F.normalize(self.proj_face(f), p=2, dim=1)
        w_proj = F.normalize(self.proj_wavlm(w), p=2, dim=1)
        e_proj = F.normalize(self.proj_ecapa(e), p=2, dim=1)

        alpha = self.gate(torch.cat([w_proj, e_proj], dim=1))
        v_fused = F.normalize(alpha * w_proj + (1.0 - alpha) * e_proj, p=2, dim=1)

        logits_f = self.head(f_proj)
        logits_v = self.head(v_fused)
        return f_proj, v_fused, logits_f, logits_v

    def get_embeddings(self, f, w, e):
        f_proj = F.normalize(self.proj_face(f), p=2, dim=1)
        w_proj = F.normalize(self.proj_wavlm(w), p=2, dim=1)
        e_proj = F.normalize(self.proj_ecapa(e), p=2, dim=1)
        alpha = self.gate(torch.cat([w_proj, e_proj], dim=1))
        v_fused = F.normalize(alpha * w_proj + (1.0 - alpha) * e_proj, p=2, dim=1)
        return f_proj, v_fused


# Standard Baseline FOP Model for no_gender track
class StandardFOP(nn.Module):
    def __init__(self, d_face=4096, d_voice=192, d_out=256, num_classes=56):
        super().__init__()
        self.proj_face = nn.Sequential(
            nn.Linear(d_face, d_out), nn.BatchNorm1d(d_out), nn.PReLU(), nn.Dropout(0.4), nn.Linear(d_out, d_out)
        )
        self.proj_voice = nn.Sequential(
            nn.Linear(d_voice, d_out), nn.BatchNorm1d(d_out), nn.PReLU(), nn.Dropout(0.4), nn.Linear(d_out, d_out)
        )
        self.head = nn.Linear(d_out, num_classes)

    def forward(self, f, v):
        fp = F.normalize(self.proj_face(f), p=2, dim=1)
        vp = F.normalize(self.proj_voice(v), p=2, dim=1)
        return fp, vp, self.head(fp), self.head(vp)

    def get_embeddings(self, f, v):
        fp = F.normalize(self.proj_face(f), p=2, dim=1)
        vp = F.normalize(self.proj_voice(v), p=2, dim=1)
        return fp, vp


# ==============================================================================
# Training Routines
# ==============================================================================

def train_sota_models(seeds, epochs=20, device="cpu"):
    print("[*] Loading training features for SOTA DualAudio Model...")
    df_labels = pd.read_csv("dataset/train_set/features/faces/train_English_faces.csv", header=None)
    labels = df_labels.iloc[:, -1].to_numpy()
    classes = np.unique(labels)
    y_map = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([y_map[c] for c in labels])
    num_classes = len(classes)

    f_sota = pd.read_csv("nayeem/embeddings/train_English_faces_vggface2_512.csv", header=None).values.astype(np.float32)
    w_sota = pd.read_csv("nayeem/embeddings/train_English_voices_wavlm_512.csv", header=None).values.astype(np.float32)
    if w_sota.shape[1] > 512:
        w_sota = w_sota[:, :512]
    e_sota = pd.read_csv("dataset/train_set/features/voices/train_English_voices.csv", header=None).iloc[:, :-1].values.astype(np.float32)

    print(f"[+] Loaded {len(labels)} train samples across {num_classes} classes.")
    print(f"    Face (SOTA): {f_sota.shape} | WavLM: {w_sota.shape} | ECAPA: {e_sota.shape}")

    models = []
    for s in seeds:
        print(f"--> Training SOTA R05 with seed {s} ({epochs} epochs)...")
        torch.manual_seed(s)
        np.random.seed(s)
        m = DualAudioCompactGated(d_face=512, d_w=512, d_e=192, d_out=128, num_classes=num_classes).to(device)
        crit_id = nn.CrossEntropyLoss()
        crit_opl = nn.MSELoss()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)

        ds = TensorDataset(torch.from_numpy(f_sota), torch.from_numpy(w_sota), torch.from_numpy(e_sota), torch.from_numpy(y_tr).long())
        loader = DataLoader(ds, batch_size=128, shuffle=True)

        for ep in range(epochs):
            m.train()
            for bf, bw, be, by in loader:
                bf, bw, be, by = bf.to(device), bw.to(device), be.to(device), by.to(device)
                opt.zero_grad()
                fp, vp, lf, lv = m(bf, bw, be)
                loss = crit_id(lf, by) + crit_id(lv, by) + 2.0 * crit_opl(fp, vp)
                loss.backward()
                opt.step()
        models.append(m)
    return models


def train_nogender_models(seeds, epochs=25, device="cpu"):
    print("\n[*] Loading training features for no_gender models...")
    df_face = pd.read_csv("dataset/train_set/features/faces/train_English_faces.csv", header=None)
    f_vgg = df_face.iloc[:, :-1].values.astype(np.float32)
    labels = df_face.iloc[:, -1].to_numpy()
    classes = np.unique(labels)
    y_map = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([y_map[c] for c in labels])
    num_classes = len(classes)

    v_ecapa = pd.read_csv("dataset/train_set/features/voices/train_English_voices.csv", header=None).iloc[:, :-1].values.astype(np.float32)

    models = []
    for s in seeds:
        print(f"--> Training no_gender FOP model with seed {s} ({epochs} epochs)...")
        torch.manual_seed(s)
        np.random.seed(s)
        m = StandardFOP(d_face=4096, d_voice=192, d_out=256, num_classes=num_classes).to(device)
        crit_id = nn.CrossEntropyLoss()
        crit_opl = nn.MSELoss()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)

        ds = TensorDataset(torch.from_numpy(f_vgg), torch.from_numpy(v_ecapa), torch.from_numpy(y_tr).long())
        loader = DataLoader(ds, batch_size=128, shuffle=True)

        for ep in range(epochs):
            m.train()
            for bf, bv, by in loader:
                bf, bv, by = bf.to(device), bv.to(device), by.to(device)
                opt.zero_grad()
                fp, vp, lf, lv = m(bf, bv)
                loss = crit_id(lf, by) + crit_id(lv, by) + 2.0 * crit_opl(fp, vp)
                loss.backward()
                opt.step()
        models.append(m)
    return models


# ==============================================================================
# Main Generation Function
# ==============================================================================

def generate_submission():
    seeds = [42, 123, 777]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    sub_dir = Path("nayeem_v6_refined/submission/submission_v6_sota")
    (sub_dir / "gender").mkdir(parents=True, exist_ok=True)
    (sub_dir / "no_gender").mkdir(parents=True, exist_ok=True)

    # 1. Train models
    sota_models = train_sota_models(seeds, epochs=20, device=device)
    nogender_models = train_nogender_models(seeds, epochs=25, device=device)

    # --------------------------------------------------------------------------
    # 2. Gender Track: English (SOTA InceptionResnetV1 + WavLM + ECAPA)
    # --------------------------------------------------------------------------
    print("\n[Inference] Processing track: gender / English...")
    with open("dataset/dev_set/gender/English_test.txt") as fp:
        en_pairs = [l.strip().split() for l in fp if l.strip()]
    pair_ids_en = [p[0] for p in en_pairs]

    f_dev_en = pd.read_csv("nayeem/embeddings/gender_English_test_faces_vggface2_512.csv", header=None).values.astype(np.float32)
    e_dev_en = pd.read_csv("dataset/dev_set/gender/features/English_test_voices.csv", header=None).values.astype(np.float32)

    df_wavlm_en = pd.read_csv("nayeem/embeddings/dev_english_voices_wavlm_512.csv")
    wavlm_lookup_en = dict(zip(df_wavlm_en["filename"], df_wavlm_en.iloc[:, 4:].values.astype(np.float32)))
    w_dev_en = np.array([wavlm_lookup_en[p[1].split("/")[-1]] for p in en_pairs], dtype=np.float32)

    scores_en = []
    for m in sota_models:
        m.eval()
        with torch.no_grad():
            fp, vp = m.get_embeddings(
                torch.from_numpy(f_dev_en).to(device),
                torch.from_numpy(w_dev_en).to(device),
                torch.from_numpy(e_dev_en).to(device)
            )
            fp = fp.cpu().numpy()
            vp = vp.cpu().numpy()

        mf, mv = np.mean(fp, axis=0, keepdims=True), np.mean(vp, axis=0, keepdims=True)
        fc = (fp - mf) / np.linalg.norm(fp - mf, axis=1, keepdims=True)
        vc = (vp - mv) / np.linalg.norm(vp - mv, axis=1, keepdims=True)
        fcs, vcs = apply_transductive_smoothing(fc, vc, k=2, alpha=0.15)
        dist = compute_snorm_scores(fcs, vcs)
        scores_en.append(dist)

    final_scores_en = np.mean(scores_en, axis=0)
    out_en_path = sub_dir / "gender" / "sub_score_v4_English_heard.txt"
    with open(out_en_path, "w") as fp:
        for pid, s in zip(pair_ids_en, final_scores_en):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] gender/English: {len(pair_ids_en)} scores written -> {out_en_path}")

    # --------------------------------------------------------------------------
    # 3. Gender Track: Bangla (SOTA InceptionResnetV1 + WavLM + ECAPA)
    # --------------------------------------------------------------------------
    print("\n[Inference] Processing track: gender / Bangla...")
    with open("dataset/dev_set/gender/Bangla_test.txt") as fp:
        bn_pairs = [l.strip().split() for l in fp if l.strip()]
    pair_ids_bn = [p[0] for p in bn_pairs]

    f_dev_bn = pd.read_csv("nayeem/embeddings/gender_Bangla_test_faces_vggface2_512.csv", header=None).values.astype(np.float32)
    e_dev_bn = pd.read_csv("dataset/dev_set/gender/features/Bangla_test_voices.csv", header=None).values.astype(np.float32)

    df_wavlm_bn = pd.read_csv("nayeem/embeddings/dev_bangla_voices_wavlm_512.csv")
    wavlm_lookup_bn = dict(zip(df_wavlm_bn["filename"], df_wavlm_bn.iloc[:, 4:].values.astype(np.float32)))
    w_dev_bn = np.array([wavlm_lookup_bn[p[1].split("/")[-1]] for p in bn_pairs], dtype=np.float32)

    scores_bn = []
    for m in sota_models:
        m.eval()
        with torch.no_grad():
            fp, vp = m.get_embeddings(
                torch.from_numpy(f_dev_bn).to(device),
                torch.from_numpy(w_dev_bn).to(device),
                torch.from_numpy(e_dev_bn).to(device)
            )
            fp = fp.cpu().numpy()
            vp = vp.cpu().numpy()

        mf, mv = np.mean(fp, axis=0, keepdims=True), np.mean(vp, axis=0, keepdims=True)
        fc = (fp - mf) / np.linalg.norm(fp - mf, axis=1, keepdims=True)
        vc = (vp - mv) / np.linalg.norm(vp - mv, axis=1, keepdims=True)
        fcs, vcs = apply_transductive_smoothing(fc, vc, k=2, alpha=0.15)
        dist = compute_snorm_scores(fcs, vcs)
        scores_bn.append(dist)

    final_scores_bn = np.mean(scores_bn, axis=0)
    out_bn_path = sub_dir / "gender" / "sub_score_v4_Bangla_unheard.txt"
    with open(out_bn_path, "w") as fp:
        for pid, s in zip(pair_ids_bn, final_scores_bn):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] gender/Bangla: {len(pair_ids_bn)} scores written -> {out_bn_path}")

    # --------------------------------------------------------------------------
    # 4. No-Gender Track: English
    # --------------------------------------------------------------------------
    print("\n[Inference] Processing track: no_gender / English...")
    with open("dataset/dev_set/no_gender/English_test.txt") as fp:
        ng_en_pairs = [l.strip().split() for l in fp if l.strip()]
    pair_ids_ng_en = [p[0] for p in ng_en_pairs]

    f_ng_en = pd.read_csv("dataset/dev_set/no_gender/features/English_test_faces.csv", header=None).values.astype(np.float32)
    v_ng_en = pd.read_csv("dataset/dev_set/no_gender/features/English_test_voices.csv", header=None).values.astype(np.float32)

    scores_ng_en = []
    for m in nogender_models:
        m.eval()
        with torch.no_grad():
            fp, vp = m.get_embeddings(torch.from_numpy(f_ng_en).to(device), torch.from_numpy(v_ng_en).to(device))
            fp = fp.cpu().numpy()
            vp = vp.cpu().numpy()
        mf, mv = np.mean(fp, axis=0, keepdims=True), np.mean(vp, axis=0, keepdims=True)
        fc = (fp - mf) / np.linalg.norm(fp - mf, axis=1, keepdims=True)
        vc = (vp - mv) / np.linalg.norm(vp - mv, axis=1, keepdims=True)
        fcs, vcs = apply_transductive_smoothing(fc, vc, k=2, alpha=0.15)
        dist = compute_snorm_scores(fcs, vcs)
        scores_ng_en.append(dist)

    final_scores_ng_en = np.mean(scores_ng_en, axis=0)
    out_ng_en_path = sub_dir / "no_gender" / "sub_score_v4_English_heard.txt"
    with open(out_ng_en_path, "w") as fp:
        for pid, s in zip(pair_ids_ng_en, final_scores_ng_en):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] no_gender/English: {len(pair_ids_ng_en)} scores written -> {out_ng_en_path}")

    # --------------------------------------------------------------------------
    # 5. No-Gender Track: Bangla
    # --------------------------------------------------------------------------
    print("\n[Inference] Processing track: no_gender / Bangla...")
    with open("dataset/dev_set/no_gender/Bangla_test.txt") as fp:
        ng_bn_pairs = [l.strip().split() for l in fp if l.strip()]
    pair_ids_ng_bn = [p[0] for p in ng_bn_pairs]

    f_ng_bn = pd.read_csv("dataset/dev_set/no_gender/features/Bangla_test_faces.csv", header=None).values.astype(np.float32)
    v_ng_bn = pd.read_csv("dataset/dev_set/no_gender/features/Bangla_test_voices.csv", header=None).values.astype(np.float32)

    scores_ng_bn = []
    for m in nogender_models:
        m.eval()
        with torch.no_grad():
            fp, vp = m.get_embeddings(torch.from_numpy(f_ng_bn).to(device), torch.from_numpy(v_ng_bn).to(device))
            fp = fp.cpu().numpy()
            vp = vp.cpu().numpy()
        mf, mv = np.mean(fp, axis=0, keepdims=True), np.mean(vp, axis=0, keepdims=True)
        fc = (fp - mf) / np.linalg.norm(fp - mf, axis=1, keepdims=True)
        vc = (vp - mv) / np.linalg.norm(vp - mv, axis=1, keepdims=True)
        fcs, vcs = apply_transductive_smoothing(fc, vc, k=2, alpha=0.15)
        dist = compute_snorm_scores(fcs, vcs)
        scores_ng_bn.append(dist)

    final_scores_ng_bn = np.mean(scores_ng_bn, axis=0)
    out_ng_bn_path = sub_dir / "no_gender" / "sub_score_v4_Bangla_unheard.txt"
    with open(out_ng_bn_path, "w") as fp:
        for pid, s in zip(pair_ids_ng_bn, final_scores_ng_bn):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] no_gender/Bangla: {len(pair_ids_ng_bn)} scores written -> {out_ng_bn_path}")

    # --------------------------------------------------------------------------
    # 6. Package into submission_v6_sota.zip
    # --------------------------------------------------------------------------
    zip_dest = Path("nayeem_v6_refined/submission/submission_v6_sota.zip")
    zip_dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_en_path, arcname="gender/sub_score_v4_English_heard.txt")
        zf.write(out_bn_path, arcname="gender/sub_score_v4_Bangla_unheard.txt")
        zf.write(out_ng_en_path, arcname="no_gender/sub_score_v4_English_heard.txt")
        zf.write(out_ng_bn_path, arcname="no_gender/sub_score_v4_Bangla_unheard.txt")

    print("\n" + "=" * 70)
    print(" SUBMISSION ARCHIVE VERIFICATION")
    print("=" * 70)
    with zipfile.ZipFile(zip_dest, "r") as zf:
        for info in zf.infolist():
            print(f"  {info.filename:45s} -> {info.file_size:6d} bytes")
    print(f"\n[+] SUBMISSION READY AT: {zip_dest} ({zip_dest.stat().st_size} bytes)")
    print("=" * 70)

if __name__ == "__main__":
    generate_submission()
