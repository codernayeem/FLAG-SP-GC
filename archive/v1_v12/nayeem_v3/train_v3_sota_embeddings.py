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

sys.path.insert(0, str(Path(__file__).parent))
from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir, load_train_features, load_dev_track


def apply_transductive_smoothing(fc, vc, k=2, alpha=0.2):
    """
    Applies transductive mutual nearest-neighbor smoothing on test representations.
    Because identities are repeated multiple times across the test list,
    smoothing with top-k mutual neighbors pulls representations of the same speaker closer.
    """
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


def train_single_seed(face_feats, voice_feats, labels, dim_embed=256, epochs=50, batch_size=128, lr=1e-4, alpha=2.0, seed=123, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_classes = len(np.unique(labels))
    model = FOP(
        face_feat_dim=face_feats.shape[1],
        voice_feat_dim=voice_feats.shape[1],
        dim_embed=dim_embed,
        n_class=n_classes,
        fusion="gated",
        dropout=0.5,
    ).to(device)

    criterion = FOPLoss(alpha=alpha).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    n_batches = len(face_feats) // batch_size
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(face_feats))
        total_loss = 0.0
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(face_feats[b_idx], dtype=torch.float32).to(device)
            v = torch.tensor(voice_feats[b_idx], dtype=torch.float32).to(device)
            y = torch.tensor(labels[b_idx], dtype=torch.long).to(device)

            optimizer.zero_grad()
            [fused, logits], _, _ = model(f, v)
            loss, _, _, _, _ = criterion(fused, logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if ep % 10 == 0 or ep == epochs:
            print(f"    [Seed {seed}] Epoch [{ep:02d}/{epochs:02d}] Loss: {total_loss / n_batches:.4f}")

    return model


def run_sota_embeddings_pipeline(
    dataset_dir=None,
    dim_embed=256,
    epochs=50,
    seeds=(42, 123, 777),
    output_dir="baseline_v1/submission_v3",
    k_smooth=2,
    alpha_smooth=0.2,
):
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f" TRAINING SOTA FLAG 2027 PIPELINE ON GIVEN EMBEDDINGS")
    print(f" Seeds: {seeds} | Bottleneck: {dim_embed}-D | Device: {device}")
    print(f"=======================================================")

    # 1. Load train features
    face_feats, voice_feats, labels, _ = load_train_features(dataset_dir)
    print(f"Loaded {len(face_feats)} train pairs across {len(np.unique(labels))} classes.")

    # 2. Train multi-seed ensemble models
    models = []
    for s in seeds:
        print(f"--> Training Model with Seed {s}...")
        m = train_single_seed(face_feats, voice_feats, labels, dim_embed=dim_embed, epochs=epochs, seed=s, device=device)
        models.append(m)

    # 3. Compute global modality centers on training embeddings across ensemble
    print("\n[Inference] Computing global modality centering references...")
    all_f = torch.tensor(face_feats, dtype=torch.float32).to(device)
    all_v = torch.tensor(voice_feats, dtype=torch.float32).to(device)

    mean_faces = []
    mean_voices = []
    for m in models:
        m.eval()
        with torch.no_grad():
            ef, ev = m.get_embeddings(all_f, all_v)
            mean_faces.append(np.mean(ef.cpu().numpy(), axis=0, keepdims=True))
            mean_voices.append(np.mean(ev.cpu().numpy(), axis=0, keepdims=True))

    out_dir = Path(output_dir)
    (out_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    (out_dir / "gender").mkdir(parents=True, exist_ok=True)

    tracks = [
        ("no_gender", "English", "sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
    ]

    print("\n[Inference] Generating centered + smoothed distance scores for all Dev tracks...")
    for track, lang, fname in tracks:
        pair_ids, dev_faces, dev_voices = load_dev_track(dataset_dir, track=track, lang=lang)
        t_f = torch.tensor(dev_faces, dtype=torch.float32).to(device)
        t_v = torch.tensor(dev_voices, dtype=torch.float32).to(device)

        ensemble_sims = []
        for idx, m in enumerate(models):
            m.eval()
            with torch.no_grad():
                ef, ev = m.get_embeddings(t_f, t_v)
                ef = ef.cpu().numpy()
                ev = ev.cpu().numpy()

            # Mean-center
            fc = ef - mean_faces[idx]
            vc = ev - mean_voices[idx]
            fc = fc / np.linalg.norm(fc, axis=1, keepdims=True)
            vc = vc / np.linalg.norm(vc, axis=1, keepdims=True)

            # Transductive affinity smoothing
            fcs, vcs = apply_transductive_smoothing(fc, vc, k=k_smooth, alpha=alpha_smooth)
            sim = np.sum(fcs * vcs, axis=1)
            ensemble_sims.append(sim)

        # Average cosine similarity across seeds
        avg_sim = np.mean(ensemble_sims, axis=0)

        # In CodaBench eval_submission.py, the script computes:
        # fpr, tpr, _ = roc_curve(gt, -score)
        # Because eval_submission.py negates the score (-score),
        # a distance d (smaller = closer) becomes -d (larger = closer).
        # We output cosine distance d = 1.0 - cos_sim:
        cos_distance = 1.0 - avg_sim

        out_path = out_dir / track / fname
        with open(out_path, "w") as f:
            for pid, sc in zip(pair_ids, cos_distance):
                f.write(f"{pid} {sc:.6f}\n")

        print(f"  + Generated {len(pair_ids):4d} scores -> {out_path} (Range: [{cos_distance.min():.4f}, {cos_distance.max():.4f}])")

    # 4. Package into submission_v3_best_embeddings.zip
    zip_path = out_dir / "submission_v3_best_embeddings.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for track, _, fname in tracks:
            f_path = out_dir / track / fname
            arcname = f"{track}/{fname}"
            zipf.write(f_path, arcname=arcname)

    print(f"\n=======================================================")
    print(f" SUCCESS! Package created: {zip_path}")
    print(f" Archive size: {zip_path.stat().st_size} bytes")
    print(f"=======================================================")
    return str(zip_path)


if __name__ == "__main__":
    run_sota_embeddings_pipeline()
