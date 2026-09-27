import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import preprocessing, metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent))
from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir, load_train_features, load_dev_track
from unseen_validation import create_unseen_speaker_split, compute_unseen_eer
from test_best_embeddings import get_eer


def merge_wavlm_parts(part1_csv, part2_csv, expected_rows=6485):
    print(f"Loading Part 1: {part1_csv}...")
    df1 = pd.read_csv(part1_csv)
    print(f"Loading Part 2: {part2_csv}...")
    df2 = pd.read_csv(part2_csv)

    print(f"Part 1 rows: {len(df1)}, Part 2 rows: {len(df2)}")
    df_combined = pd.concat([df1, df2], ignore_index=True)
    assert len(df_combined) == expected_rows, f"Expected {expected_rows} rows, got {len(df_combined)}"

    # Sort back to original dataset ordering
    df_combined = df_combined.sort_values("original_index").reset_index(drop=True)
    print("Combined and sorted back to original dataset ordering (0..6484).")

    # Extract 512 feature columns (columns '0' through '511')
    feat_cols = [str(i) for i in range(512)] if '0' in df_combined.columns else [c for c in df_combined.columns if c not in ['class_idx', 'original_index', 'pair_id', 'speaker_id']]
    wavlm_feats = df_combined[feat_cols].to_numpy(dtype=np.float32)
    labels = df_combined["class_idx"].to_numpy(dtype=np.int64)

    print(f"Extracted WavLM feature matrix: {wavlm_feats.shape} | Labels: {labels.shape}")
    assert wavlm_feats.shape == (expected_rows, 512)
    return wavlm_feats, labels, df_combined


def benchmark_wavlm_vs_ecapa(wavlm_feats, dataset_dir=None, epochs=40, seed=42):
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    # Load original face features
    face_feats, ecapa_feats, orig_labels, _ = load_train_features(dataset_dir)
    assert len(face_feats) == len(wavlm_feats)

    # 14-speaker unseen validation split
    split_data = create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=42)
    spk_gender = split_data["spk_gender"]

    # Reconstruct split masks based on labels
    val_spks = set(split_data["unseen_val"]["labels"])
    train_mask = ~np.isin(orig_labels, list(val_spks))
    val_mask = np.isin(orig_labels, list(val_spks))

    print(f"\nEvaluating WavLM (512-D) on {len(val_spks)} Unseen Validation Speakers...")
    device = torch.device("cpu")

    # Train FOP on WavLM features
    n_classes = len(np.unique(orig_labels[train_mask]))
    le = preprocessing.LabelEncoder()
    tr_y = le.fit_transform(orig_labels[train_mask])

    model = FOP(face_feat_dim=4096, voice_feat_dim=512, dim_embed=256, n_class=n_classes).to(device)
    criterion = FOPLoss(alpha=2.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)

    batch_size = 128
    tr_faces = face_feats[train_mask]
    tr_voices = wavlm_feats[train_mask]
    n_batches = len(tr_faces) // batch_size

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_faces))
        total_l = 0.0
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(tr_faces[b_idx], dtype=torch.float32).to(device)
            v = torch.tensor(tr_voices[b_idx], dtype=torch.float32).to(device)
            y = torch.tensor(tr_y[b_idx], dtype=torch.long).to(device)

            optimizer.zero_grad()
            [fused, logits], _, _ = model(f, v)
            loss, _, _, _, _ = criterion(fused, logits, y)
            loss.backward()
            optimizer.step()
            total_l += loss.item()

        if ep % 10 == 0 or ep == epochs:
            print(f"  + Epoch [{ep:02d}/{epochs:02d}] Loss: {total_l/n_batches:.4f}")

    # Evaluate on Unseen Validation Set
    model.eval()
    val_faces = face_feats[val_mask]
    val_voices = wavlm_feats[val_mask]
    val_labels = orig_labels[val_mask]

    with torch.no_grad():
        ef, ev = model.get_embeddings(
            torch.tensor(val_faces, dtype=torch.float32).to(device),
            torch.tensor(val_voices, dtype=torch.float32).to(device),
        )
        ef = ef.cpu().numpy()
        ev = ev.cpu().numpy()

    # Per-list mean centering
    mf = np.mean(ef, axis=0, keepdims=True)
    mv = np.mean(ev, axis=0, keepdims=True)
    fc = (ef - mf) / np.linalg.norm(ef - mf, axis=1, keepdims=True)
    vc = (ev - mv) / np.linalg.norm(ev - mv, axis=1, keepdims=True)

    pos_sims = np.sum(fc * vc, axis=1)

    np.random.seed(42)
    perm_neg = np.random.permutation(len(val_labels))
    diff_id_mask = val_labels != val_labels[perm_neg]
    val_genders = np.array([spk_gender.get(l) for l in val_labels])
    same_gen_diff_id = diff_id_mask & (val_genders == val_genders[perm_neg])

    neg_sims_std = np.sum(fc[diff_id_mask] * vc[perm_neg][diff_id_mask], axis=1)
    neg_sims_gen = np.sum(fc[same_gen_diff_id] * vc[perm_neg][same_gen_diff_id], axis=1)

    gt_std = np.concatenate([np.ones(len(pos_sims)), np.zeros(len(neg_sims_std))])
    eer_std = get_eer(gt_std, np.concatenate([pos_sims, neg_sims_std]))

    gt_gen = np.concatenate([np.ones(len(pos_sims)), np.zeros(len(neg_sims_gen))])
    eer_gen = get_eer(gt_gen, np.concatenate([pos_sims, neg_sims_gen]))

    print(f"\n============================================================")
    print(f" WAVLM 512-D AUDIO ENCODER UNSEEN BENCHMARK RESULTS")
    print(f"============================================================")
    print(f"Standard Unseen EER:          {eer_std*100:.2f}%  (ECAPA 192-D was 28.32%)")
    print(f"Gender-Constrained EER:       {eer_gen*100:.2f}%  (ECAPA 192-D was 25.95%)")
    print(f"Overall Mean Validation EER:  {(eer_std+eer_gen)/2*100:.2f}%  (ECAPA was 27.14%)")
    print(f"============================================================")
    return (eer_std + eer_gen) / 2.0
