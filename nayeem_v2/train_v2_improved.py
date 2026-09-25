import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import preprocessing

# Add baseline_v1 to path
sys.path.insert(0, str(Path(__file__).parent))
from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir, load_train_features, load_dev_track


def train_improved_model(
    dataset_dir=None,
    dim_embed=256,
    epochs=50,
    batch_size=128,
    lr=1e-4,
    alpha=2.0,
    seed=42,
    output_dir="baseline_v1/submission_v2",
):
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V2 Improved] Using device: {device} | Dim: {dim_embed}")

    # 1. Load train features
    face_feats, voice_feats, labels, _ = load_train_features(dataset_dir)
    n_classes = len(np.unique(labels))

    # 2. Build model with scaled embedding dimension (256-D)
    model = FOP(
        face_feat_dim=face_feats.shape[1],
        voice_feat_dim=voice_feats.shape[1],
        dim_embed=dim_embed,
        n_class=n_classes,
        fusion="gated",
        dropout=0.5,
    ).to(device)

    criterion = FOPLoss(alpha=alpha).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # 3. Train on all 70 speakers
    print(f"[V2 Improved] Training on all {n_classes} speakers for {epochs} epochs...")
    n_batches = len(face_feats) // batch_size
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(face_feats))
        total_loss = 0.0
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(face_feats[b_idx]).to(device)
            v = torch.tensor(voice_feats[b_idx]).to(device)
            y = torch.tensor(labels[b_idx]).to(device)

            optimizer.zero_grad()
            [fused, logits], _, _ = model(f, v)
            loss, _, _, _, _ = criterion(fused, logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if ep % 10 == 0 or ep == epochs:
            print(f"  + Epoch [{ep:02d}/{epochs:02d}] Loss: {total_loss / n_batches:.4f}")

    # 4. Compute global modality centers on training embeddings
    model.eval()
    with torch.no_grad():
        all_f = torch.tensor(face_feats).to(device)
        all_v = torch.tensor(voice_feats).to(device)
        tr_emb_f, tr_emb_v = model.get_embeddings(all_f, all_v)
        tr_emb_f = tr_emb_f.cpu().numpy()
        tr_emb_v = tr_emb_v.cpu().numpy()

    mean_face = np.mean(tr_emb_f, axis=0, keepdims=True)
    mean_voice = np.mean(tr_emb_v, axis=0, keepdims=True)
    print(f"[V2 Improved] Computed global modality centers: face={mean_face.shape}, voice={mean_voice.shape}")

    # 5. Generate centered cosine similarity scores for all 4 Dev tracks
    out_dir = Path(output_dir)
    (out_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    (out_dir / "gender").mkdir(parents=True, exist_ok=True)

    tracks = [
        ("no_gender", "English", "sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
    ]

    for track, lang, fname in tracks:
        pair_ids, dev_faces, dev_voices = load_dev_track(dataset_dir, track=track, lang=lang)
        with torch.no_grad():
            t_f = torch.tensor(dev_faces).to(device)
            t_v = torch.tensor(dev_voices).to(device)
            emb_f, emb_v = model.get_embeddings(t_f, t_v)
            emb_f = emb_f.cpu().numpy()
            emb_v = emb_v.cpu().numpy()

        # Mean-centered cosine similarity
        fc = emb_f - mean_face
        vc = emb_v - mean_voice
        fc = fc / np.linalg.norm(fc, axis=1, keepdims=True)
        vc = vc / np.linalg.norm(vc, axis=1, keepdims=True)

        # Verification score: Cosine similarity
        # Note: In CodaBench eval_submission.py, the script computes:
        # fpr, tpr, _ = roc_curve(gt, -score)
        # Because eval_submission.py negates the score (-score),
        # a distance d (smaller = closer) becomes -d (larger = closer).
        # To maintain exact compatibility with eval_submission.py (-score),
        # we write cosine distance = (1 - cos_sim), so -score becomes (cos_sim - 1)!
        cos_distance = 1.0 - np.sum(fc * vc, axis=1)

        out_path = out_dir / track / fname
        with open(out_path, "w") as f:
            for pid, sc in zip(pair_ids, cos_distance):
                f.write(f"{pid} {sc:.6f}\n")

        print(f"  + Generated {len(pair_ids)} scores -> {out_path}")

    # 6. Package submission_v2.zip
    zip_path = out_dir / "submission_v2_improved.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for track, _, fname in tracks:
            f_path = out_dir / track / fname
            arcname = f"{track}/{fname}"
            zipf.write(f_path, arcname=arcname)
            print(f"    Added: {arcname}")

    print(f"\n[V2 Improved] Complete! Submission archive ready: {zip_path}")
    print(f"Archive size: {zip_path.stat().st_size} bytes")
    return str(zip_path)


if __name__ == "__main__":
    train_improved_model()
