import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn import metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(os.getcwd()) / "baseline_v1"))
from unseen_validation import create_unseen_speaker_split
from dataset import find_dataset_dir
from model import FOP
from loss import FOPLoss
from test_best_embeddings import train_fop_variant, get_embeddings, get_eer


def evaluate_score_arrays(pos_scores, neg_std, neg_gen):
    gt_std = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_std))])
    all_std = np.concatenate([pos_scores, neg_std])
    eer_std = get_eer(gt_std, all_std)

    gt_gen = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_gen))])
    all_gen = np.concatenate([pos_scores, neg_gen])
    eer_gen = get_eer(gt_gen, all_gen)

    return eer_std, eer_gen


if __name__ == "__main__":
    dataset_dir = find_dataset_dir()
    split_data = create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=42)
    tr = split_data["train"]
    val = split_data["unseen_val"]
    spk_gender = split_data["spk_gender"]

    print("Training 3 model seeds for 256-D and 512-D...")
    m256_s1 = train_fop_variant(tr, dim_embed=256, epochs=40, seed=42)
    m256_s2 = train_fop_variant(tr, dim_embed=256, epochs=40, seed=123)
    m512_s1 = train_fop_variant(tr, dim_embed=512, epochs=40, seed=42)
    m512_s2 = train_fop_variant(tr, dim_embed=512, epochs=40, seed=123)

    ef_256_1, ev_256_1 = get_embeddings(m256_s1, val["faces"], val["voices"])
    ef_256_2, ev_256_2 = get_embeddings(m256_s2, val["faces"], val["voices"])
    ef_512_1, ev_512_1 = get_embeddings(m512_s1, val["faces"], val["voices"])
    ef_512_2, ev_512_2 = get_embeddings(m512_s2, val["faces"], val["voices"])

    val_labels = val["labels"]
    np.random.seed(42)
    perm_neg = np.random.permutation(len(val_labels))
    diff_id_mask = val_labels != val_labels[perm_neg]
    val_genders = np.array([spk_gender.get(l) for l in val_labels])
    same_gen_diff_id = diff_id_mask & (val_genders == val_genders[perm_neg])

    def get_centered_sims(ef, ev):
        mf = np.mean(ef, axis=0, keepdims=True)
        mv = np.mean(ev, axis=0, keepdims=True)
        fc = (ef - mf) / np.linalg.norm(ef - mf, axis=1, keepdims=True)
        vc = (ev - mv) / np.linalg.norm(ev - mv, axis=1, keepdims=True)
        pos = np.sum(fc * vc, axis=1)
        neg_std = np.sum(fc[diff_id_mask] * vc[perm_neg][diff_id_mask], axis=1)
        neg_gen = np.sum(fc[same_gen_diff_id] * vc[perm_neg][same_gen_diff_id], axis=1)
        return pos, neg_std, neg_gen, fc, vc

    p_256_1, nstd_256_1, ngen_256_1, fc_256_1, vc_256_1 = get_centered_sims(ef_256_1, ev_256_1)
    p_256_2, nstd_256_2, ngen_256_2, fc_256_2, vc_256_2 = get_centered_sims(ef_256_2, ev_256_2)
    p_512_1, nstd_512_1, ngen_512_1, fc_512_1, vc_512_1 = get_centered_sims(ef_512_1, ev_512_1)
    p_512_2, nstd_512_2, ngen_512_2, fc_512_2, vc_512_2 = get_centered_sims(ef_512_2, ev_512_2)

    # Individual scores
    std1, gen1 = evaluate_score_arrays(p_256_1, nstd_256_1, ngen_256_1)
    print(f"\n[Model 256 Seed 42]   Std: {std1*100:.2f}% | Gen: {gen1*100:.2f}% | Mean: {(std1+gen1)/2*100:.2f}%")
    std2, gen2 = evaluate_score_arrays(p_256_2, nstd_256_2, ngen_256_2)
    print(f"[Model 256 Seed 123]  Std: {std2*100:.2f}% | Gen: {gen2*100:.2f}% | Mean: {(std2+gen2)/2*100:.2f}%")
    std3, gen3 = evaluate_score_arrays(p_512_1, nstd_512_1, ngen_512_1)
    print(f"[Model 512 Seed 42]   Std: {std3*100:.2f}% | Gen: {gen3*100:.2f}% | Mean: {(std3+gen3)/2*100:.2f}%")
    std4, gen4 = evaluate_score_arrays(p_512_2, nstd_512_2, ngen_512_2)
    print(f"[Model 512 Seed 123]  Std: {std4*100:.2f}% | Gen: {gen4*100:.2f}% | Mean: {(std4+gen4)/2*100:.2f}%")

    # Simple Linear Ensemble of 4 Models
    ens_pos = (p_256_1 + p_256_2 + p_512_1 + p_512_2) / 4.0
    ens_nstd = (nstd_256_1 + nstd_256_2 + nstd_512_1 + nstd_512_2) / 4.0
    ens_ngen = (ngen_256_1 + ngen_256_2 + ngen_512_1 + ngen_512_2) / 4.0
    std_ens, gen_ens = evaluate_score_arrays(ens_pos, ens_nstd, ens_ngen)
    print(f"\n[4-Model Ensemble (256-D + 512-D)] Std: {std_ens*100:.2f}% | Gen: {gen_ens*100:.2f}% | Mean: {(std_ens+gen_ens)/2*100:.2f}%")

    # Test-Time Whitening / PCA Subspace Projection
    def apply_whitening(fc, vc, n_remove=2):
        # Compute joint cross-modal covariance or per-modality PCA
        u_f, s_f, vt_f = np.linalg.svd(fc, full_matrices=False)
        u_v, s_v, vt_v = np.linalg.svd(vc, full_matrices=False)
        # Remove top principal components (which capture global modality / lighting / noise drift)
        fc_clean = fc - np.dot(fc, vt_f[:n_remove].T).dot(vt_f[:n_remove])
        vc_clean = vc - np.dot(vc, vt_v[:n_remove].T).dot(vt_v[:n_remove])
        fc_clean = fc_clean / np.linalg.norm(fc_clean, axis=1, keepdims=True)
        vc_clean = vc_clean / np.linalg.norm(vc_clean, axis=1, keepdims=True)
        pos = np.sum(fc_clean * vc_clean, axis=1)
        nstd = np.sum(fc_clean[diff_id_mask] * vc_clean[perm_neg][diff_id_mask], axis=1)
        ngen = np.sum(fc_clean[same_gen_diff_id] * vc_clean[perm_neg][same_gen_diff_id], axis=1)
        return evaluate_score_arrays(pos, nstd, ngen)

    for n_pc in [1, 2, 3, 5]:
        s_w, g_w = apply_whitening(fc_512_1, vc_512_1, n_remove=n_pc)
        print(f"[PCA Null-Space (Remove {n_pc} PCs)] Std: {s_w*100:.2f}% | Gen: {g_w*100:.2f}% | Mean: {(s_w+g_w)/2*100:.2f}%")

    # Transductive Mutual K-Nearest Neighbor Smoothing (k-NN)
    def apply_transductive_smoothing(fc, vc, k=3, alpha=0.3):
        # Mutual similarity within modality
        aff_f = np.dot(fc, fc.T)
        aff_v = np.dot(vc, vc.T)
        # Top-k neighbors
        idx_f = np.argsort(-aff_f, axis=1)[:, 1:k+1]
        idx_v = np.argsort(-aff_v, axis=1)[:, 1:k+1]
        fc_smooth = (fc + alpha * np.mean(fc[idx_f], axis=1))
        vc_smooth = (vc + alpha * np.mean(vc[idx_v], axis=1))
        fc_smooth = fc_smooth / np.linalg.norm(fc_smooth, axis=1, keepdims=True)
        vc_smooth = vc_smooth / np.linalg.norm(vc_smooth, axis=1, keepdims=True)

        pos = np.sum(fc_smooth * vc_smooth, axis=1)
        nstd = np.sum(fc_smooth[diff_id_mask] * vc_smooth[perm_neg][diff_id_mask], axis=1)
        ngen = np.sum(fc_smooth[same_gen_diff_id] * vc_smooth[perm_neg][same_gen_diff_id], axis=1)
        return evaluate_score_arrays(pos, nstd, ngen)

    for k in [2, 3, 5]:
        for alpha in [0.2, 0.4]:
            s_s, g_s = apply_transductive_smoothing(fc_512_1, vc_512_1, k=k, alpha=alpha)
            print(f"[Transductive k-NN (k={k}, a={alpha})] Std: {s_s*100:.2f}% | Gen: {g_s*100:.2f}% | Mean: {(s_s+g_s)/2*100:.2f}%")
