import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parent))
from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir, load_train_features, load_dev_track


def apply_transductive_smoothing(fc, vc, k=2, alpha=0.15):
    """
    Applies transductive mutual nearest-neighbor smoothing on test representations.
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


def compute_snorm_scores(fcs, vcs):
    """
    Computes Symmetric Score Normalization (S-Norm) across the test list cohort.
    s_snorm = 0.5 * ((s - mu_f)/std_f + (s - mu_v)/std_v)
    Returns:
      snorm_sim: higher means more similar.
      distance: -snorm_sim (so lower means more similar, exactly matching roc_curve(gt, -score)).
    """
    # S matrix of size (N, N): all test faces against all test voices in this track
    S = np.dot(fcs, vcs.T)

    # Face cohort statistics (across columns)
    mu_f = np.mean(S, axis=1, keepdims=True)
    std_f = np.std(S, axis=1, keepdims=True) + 1e-6

    # Voice cohort statistics (across rows)
    mu_v = np.mean(S, axis=0, keepdims=True)
    std_v = np.std(S, axis=0, keepdims=True) + 1e-6

    # S-Norm matrix
    S_norm = 0.5 * ((S - mu_f) / std_f + (S - mu_v) / std_v)

    # The diagonal elements are the actual test pair scores (face_i, voice_i)
    snorm_sim = np.diag(S_norm)

    # Submitted distance score: -snorm_sim so lower score means positive pair
    distance_score = -snorm_sim
    return distance_score


def train_model_seed(face_feats, voice_feats, labels, dim_embed=256, epochs=50, batch_size=128, lr=1e-4, alpha=2.0, seed=42, device="cpu"):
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

    return model


def run_v4_advanced_pipeline(
    dataset_dir=None,
    dim_embed=256,
    epochs=50,
    seeds=(42, 123, 777, 999, 2026),
    output_dir="baseline_v1/submission_v4",
    k_smooth=2,
    alpha_smooth=0.15,
):
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f" TRAINING V4 ADVANCED FLAG 2027 ENSEMBLE PIPELINE")
    print(f" Seeds ({len(seeds)}): {seeds} | Bottleneck: {dim_embed}-D | Device: {device}")
    print(f"=======================================================")

    face_feats, voice_feats, labels, _ = load_train_features(dataset_dir)
    print(f"Loaded {len(face_feats)} train pairs across {len(np.unique(labels))} classes.")

    models = []
    for s in seeds:
        print(f"--> Training Model with Seed {s} ({epochs} epochs)...")
        m = train_model_seed(face_feats, voice_feats, labels, dim_embed=dim_embed, epochs=epochs, seed=s, device=device)
        models.append(m)

    out_dir = Path(output_dir)
    (out_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    (out_dir / "gender").mkdir(parents=True, exist_ok=True)

    tracks = [
        ("no_gender", "English", "sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "sub_score_v4_Bangla_unheard.txt"),
    ]

    print("\n[Inference] Generating Per-List Centered + Smoothed + S-Norm Scores...")
    for track, lang, fname in tracks:
        pair_ids, dev_faces, dev_voices = load_dev_track(dataset_dir, track=track, lang=lang)
        t_f = torch.tensor(dev_faces, dtype=torch.float32).to(device)
        t_v = torch.tensor(dev_voices, dtype=torch.float32).to(device)

        ensemble_scores = []
        for m in models:
            m.eval()
            with torch.no_grad():
                ef, ev = m.get_embeddings(t_f, t_v)
                ef = ef.cpu().numpy()
                ev = ev.cpu().numpy()

            # 1. Per-List Modality Mean-Centering (Adapts directly to Bengali acoustic shift)
            mf = np.mean(ef, axis=0, keepdims=True)
            mv = np.mean(ev, axis=0, keepdims=True)
            fc = (ef - mf) / np.linalg.norm(ef - mf, axis=1, keepdims=True)
            vc = (ev - mv) / np.linalg.norm(ev - mv, axis=1, keepdims=True)

            # 2. Transductive Nearest-Neighbor Smoothing
            fcs, vcs = apply_transductive_smoothing(fc, vc, k=k_smooth, alpha=alpha_smooth)

            # 3. Test-Cohort S-Norm (Symmetric Score Normalization)
            dist_snorm = compute_snorm_scores(fcs, vcs)
            ensemble_scores.append(dist_snorm)

        # Average distance scores across the 5 models
        final_distance = np.mean(ensemble_scores, axis=0)

        out_path = out_dir / track / fname
        with open(out_path, "w") as f:
            for pid, sc in zip(pair_ids, final_distance):
                f.write(f"{pid} {sc:.6f}\n")

        print(f"  + Generated {len(pair_ids):4d} scores -> {out_path} (Range: [{final_distance.min():.4f}, {final_distance.max():.4f}])")

    # Package into submission_v4_advanced.zip
    zip_path = out_dir / "submission_v4_advanced.zip"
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
    run_v4_advanced_pipeline()
