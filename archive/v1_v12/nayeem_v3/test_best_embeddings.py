import os
import sys
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import preprocessing, metrics
from scipy.optimize import brentq, linear_sum_assignment
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent))
from unseen_validation import create_unseen_speaker_split
from dataset import find_dataset_dir
from model import FOP
from loss import FOPLoss


def get_eer(gt, scores):
    fpr, tpr, _ = metrics.roc_curve(gt, scores)
    fnr = 1.0 - tpr
    try:
        f = interp1d(fpr, tpr)
        return brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        min_idx = np.argmin(np.abs(fnr - fpr))
        return (fpr[min_idx] + fnr[min_idx]) / 2.0


def evaluate_unseen_vectors(emb_f, emb_v, val_labels, spk_gender, metric="cosine", center=True):
    if center:
        mf = np.mean(emb_f, axis=0, keepdims=True)
        mv = np.mean(emb_v, axis=0, keepdims=True)
        emb_f = emb_f - mf
        emb_v = emb_v - mv

    if metric == "cosine":
        fnorm = emb_f / np.linalg.norm(emb_f, axis=1, keepdims=True)
        vnorm = emb_v / np.linalg.norm(emb_v, axis=1, keepdims=True)
        pos_scores = np.sum(fnorm * vnorm, axis=1)
    else:  # euclidean distance negated
        pos_scores = -np.linalg.norm(emb_f - emb_v, axis=1)

    np.random.seed(42)
    perm_neg = np.random.permutation(len(val_labels))
    diff_id_mask = val_labels != val_labels[perm_neg]
    val_genders = np.array([spk_gender.get(l) for l in val_labels])
    same_gen_diff_id = diff_id_mask & (val_genders == val_genders[perm_neg])

    if metric == "cosine":
        neg_scores_std = np.sum(fnorm[diff_id_mask] * vnorm[perm_neg][diff_id_mask], axis=1)
        neg_scores_gen = np.sum(fnorm[same_gen_diff_id] * vnorm[perm_neg][same_gen_diff_id], axis=1)
    else:
        neg_scores_std = -np.linalg.norm(emb_f[diff_id_mask] - emb_v[perm_neg][diff_id_mask], axis=1)
        neg_scores_gen = -np.linalg.norm(emb_f[same_gen_diff_id] - emb_v[perm_neg][same_gen_diff_id], axis=1)

    gt_std = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores_std))])
    all_std = np.concatenate([pos_scores, neg_scores_std])
    eer_std = get_eer(gt_std, all_std)

    gt_gen = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores_gen))])
    all_gen = np.concatenate([pos_scores, neg_scores_gen])
    eer_gen = get_eer(gt_gen, all_gen)

    return eer_std, eer_gen


def train_fop_variant(tr, dim_embed=256, epochs=40, batch_size=128, lr=1e-4, alpha=2.0, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    n_classes = tr["n_speakers"]
    le = preprocessing.LabelEncoder()
    tr_y = le.fit_transform(tr["labels"])

    model = FOP(face_feat_dim=4096, voice_feat_dim=192, dim_embed=dim_embed, n_class=n_classes).to(device)
    criterion = FOPLoss(alpha=alpha).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    n_batches = len(tr["faces"]) // batch_size
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr["faces"]))
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(tr["faces"][b_idx]).to(device)
            v = torch.tensor(tr["voices"][b_idx]).to(device)
            y = torch.tensor(tr_y[b_idx]).to(device)

            optimizer.zero_grad()
            [fused, logits], _, _ = model(f, v)
            loss, _, _, _, _ = criterion(fused, logits, y)
            loss.backward()
            optimizer.step()

    return model


def get_embeddings(model, faces, voices):
    model.eval()
    with torch.no_grad():
        f = torch.tensor(faces, dtype=torch.float32)
        v = torch.tensor(voices, dtype=torch.float32)
        emb_f, emb_v = model.get_embeddings(f, v)
    return emb_f.numpy(), emb_v.numpy()


class InfoNCEMetricModel(nn.Module):
    """
    Pure cross-modal metric model without closed-set classification head!
    Uses 2-layer residual projection + symmetric InfoNCE + orthogonal margin loss.
    """
    def __init__(self, f_in=4096, v_in=192, emb_dim=256):
        super().__init__()
        self.face_proj = nn.Sequential(
            nn.Linear(f_in, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )
        self.voice_proj = nn.Sequential(
            nn.Linear(v_in, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )
        self.temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, f, v):
        zf = F.normalize(self.face_proj(f), p=2, dim=1)
        zv = F.normalize(self.voice_proj(v), p=2, dim=1)
        return zf, zv

    def get_embeddings(self, f, v):
        return self.forward(f, v)


def train_infonce_model(tr, spk_gender, emb_dim=256, epochs=40, batch_size=128, lr=3e-4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    model = InfoNCEMetricModel(4096, 192, emb_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_labels = tr["labels"]
    tr_genders = np.array([spk_gender.get(l) for l in tr_labels])
    n_batches = len(tr["faces"]) // batch_size

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr["faces"]))
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(tr["faces"][b_idx]).to(device)
            v = torch.tensor(tr["voices"][b_idx]).to(device)
            y = tr_labels[b_idx]

            optimizer.zero_grad()
            zf, zv = model(f, v)

            # Similarity matrix: (B, B)
            t = model.temp.exp().clamp(max=100.0)
            sim = torch.matmul(zf, zv.T) * t

            # Ground truth matching: positive if same speaker ID
            # In general, diagonal is positive pair
            y_mat = torch.tensor(y[:, None] == y[None, :], dtype=torch.bool).to(device)
            
            # InfoNCE loss: cross-entropy over positive pair
            labels_diag = torch.arange(len(zf), device=device)
            loss_f2v = F.cross_entropy(sim, labels_diag)
            loss_v2f = F.cross_entropy(sim.T, labels_diag)
            loss_ce = 0.5 * (loss_f2v + loss_v2f)

            # Orthogonality loss on negative pairs in batch
            # For pairs with different identity, push cosine towards 0
            neg_mask = ~y_mat
            if neg_mask.sum() > 0:
                neg_sim = (torch.matmul(zf, zv.T))[neg_mask]
                loss_ortho = (neg_sim ** 2).mean()
            else:
                loss_ortho = torch.tensor(0.0)

            loss = loss_ce + 0.5 * loss_ortho
            loss.backward()
            optimizer.step()
        scheduler.step()

    return model


if __name__ == "__main__":
    dataset_dir = find_dataset_dir()
    print("Loading unseen speaker split...")
    split_data = create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=42)
    tr = split_data["train"]
    val = split_data["unseen_val"]
    spk_gender = split_data["spk_gender"]

    print(f"=== RUNNING EXTENSIVE EMBEDDINGS BENCHMARK ON UNSEEN IDENTITIES ===")

    # 1. Baseline FOP (128-D Euclidean, No Centering)
    m128 = train_fop_variant(tr, dim_embed=128, epochs=40, seed=42)
    ef128, ev128 = get_embeddings(m128, val["faces"], val["voices"])
    s_std, s_gen = evaluate_unseen_vectors(ef128, ev128, val["labels"], spk_gender, metric="euclidean", center=False)
    print(f"[1. Baseline FOP 128-D Euclidean]         Std: {s_std*100:.2f}% | Gen: {s_gen*100:.2f}% | Mean: {(s_std+s_gen)/2*100:.2f}%")

    # 2. FOP 256-D Centered Cosine
    m256 = train_fop_variant(tr, dim_embed=256, epochs=40, seed=42)
    ef256, ev256 = get_embeddings(m256, val["faces"], val["voices"])
    s_std, s_gen = evaluate_unseen_vectors(ef256, ev256, val["labels"], spk_gender, metric="cosine", center=True)
    print(f"[2. FOP 256-D + Centered Cosine]          Std: {s_std*100:.2f}% | Gen: {s_gen*100:.2f}% | Mean: {(s_std+s_gen)/2*100:.2f}%")

    # 3. FOP 384-D Centered Cosine
    m384 = train_fop_variant(tr, dim_embed=384, epochs=40, seed=42)
    ef384, ev384 = get_embeddings(m384, val["faces"], val["voices"])
    s_std, s_gen = evaluate_unseen_vectors(ef384, ev384, val["labels"], spk_gender, metric="cosine", center=True)
    print(f"[3. FOP 384-D + Centered Cosine]          Std: {s_std*100:.2f}% | Gen: {s_gen*100:.2f}% | Mean: {(s_std+s_gen)/2*100:.2f}%")

    # 4. FOP 512-D Centered Cosine
    m512 = train_fop_variant(tr, dim_embed=512, epochs=40, seed=42)
    ef512, ev512 = get_embeddings(m512, val["faces"], val["voices"])
    s_std, s_gen = evaluate_unseen_vectors(ef512, ev512, val["labels"], spk_gender, metric="cosine", center=True)
    print(f"[4. FOP 512-D + Centered Cosine]          Std: {s_std*100:.2f}% | Gen: {s_gen*100:.2f}% | Mean: {(s_std+s_gen)/2*100:.2f}%")

    # 5. Pure InfoNCE + Orthogonal Margin (No closed-set proxies)
    minfo = train_infonce_model(tr, spk_gender, emb_dim=256, epochs=40, seed=42)
    ef_info, ev_info = get_embeddings(minfo, val["faces"], val["voices"])
    s_std, s_gen = evaluate_unseen_vectors(ef_info, ev_info, val["labels"], spk_gender, metric="cosine", center=True)
    print(f"[5. Pure InfoNCE + Ortho Margin 256-D]    Std: {s_std*100:.2f}% | Gen: {s_gen*100:.2f}% | Mean: {(s_std+s_gen)/2*100:.2f}%")

    # 6. Ensemble: 256-D + 384-D + 512-D (Rank Average)
    def compute_all_scores(ef, ev):
        mf = np.mean(ef, axis=0, keepdims=True)
        mv = np.mean(ev, axis=0, keepdims=True)
        fc = (ef - mf) / np.linalg.norm(ef - mf, axis=1, keepdims=True)
        vc = (ev - mv) / np.linalg.norm(ev - mv, axis=1, keepdims=True)
        return np.sum(fc * vc, axis=1), fc, vc

    sc256, fc256, vc256 = compute_all_scores(ef256, ev256)
    sc384, fc384, vc384 = compute_all_scores(ef384, ev384)
    sc512, fc512, vc512 = compute_all_scores(ef512, ev512)

    # Rank normalize each
    r256 = pd.Series(sc256).rank(pct=True).to_numpy()
    r384 = pd.Series(sc384).rank(pct=True).to_numpy()
    r512 = pd.Series(sc512).rank(pct=True).to_numpy()
    ens_pos = (r256 + r384 + r512) / 3.0

    # Negative rank scores
    np.random.seed(42)
    perm_neg = np.random.permutation(len(val["labels"]))
    diff_id_mask = val["labels"] != val["labels"][perm_neg]
    val_genders = np.array([spk_gender.get(l) for l in val["labels"]])
    same_gen_diff_id = diff_id_mask & (val_genders == val_genders[perm_neg])

    neg256_std = np.sum(fc256[diff_id_mask] * vc256[perm_neg][diff_id_mask], axis=1)
    neg384_std = np.sum(fc384[diff_id_mask] * vc384[perm_neg][diff_id_mask], axis=1)
    neg512_std = np.sum(fc512[diff_id_mask] * vc512[perm_neg][diff_id_mask], axis=1)
    ens_neg_std = (
        pd.Series(neg256_std).rank(pct=True).to_numpy()
        + pd.Series(neg384_std).rank(pct=True).to_numpy()
        + pd.Series(neg512_std).rank(pct=True).to_numpy()
    ) / 3.0

    neg256_gen = np.sum(fc256[same_gen_diff_id] * vc256[perm_neg][same_gen_diff_id], axis=1)
    neg384_gen = np.sum(fc384[same_gen_diff_id] * vc384[perm_neg][same_gen_diff_id], axis=1)
    neg512_gen = np.sum(fc512[same_gen_diff_id] * vc512[perm_neg][same_gen_diff_id], axis=1)
    ens_neg_gen = (
        pd.Series(neg256_gen).rank(pct=True).to_numpy()
        + pd.Series(neg384_gen).rank(pct=True).to_numpy()
        + pd.Series(neg512_gen).rank(pct=True).to_numpy()
    ) / 3.0

    gt_std = np.concatenate([np.ones(len(ens_pos)), np.zeros(len(ens_neg_std))])
    all_std = np.concatenate([ens_pos, ens_neg_std])
    eer_std_ens = get_eer(gt_std, all_std)

    gt_gen = np.concatenate([np.ones(len(ens_pos)), np.zeros(len(ens_neg_gen))])
    all_gen = np.concatenate([ens_pos, ens_neg_gen])
    eer_gen_ens = get_eer(gt_gen, all_gen)

    print(f"[6. Multi-Dimension Rank Ensemble]        Std: {eer_std_ens*100:.2f}% | Gen: {eer_gen_ens*100:.2f}% | Mean: {(eer_std_ens+eer_gen_ens)/2*100:.2f}%")
