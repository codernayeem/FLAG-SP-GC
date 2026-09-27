"""
Unique Experimental Testing Suite for FLAG 2027 Cross-Modal Speaker-Face Verification.
Explores:
  1. Harmonic Dirichlet Energy Label Propagation (Zhu & Ghahramani)
  2. Non-Linear Power-Mean & Copula Rank Warping
  3. Cross-Modal Cycle-Consistency Transductive Filtering
  4. Bipartite Spectral Graph Partitioning
"""

import sys
import zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import SpectralCoclustering
from sklearn.metrics.pairwise import cosine_similarity

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import compute_eer

def load_zip_scores(sub_path):
    scores = {}
    with zipfile.ZipFile(sub_path) as zf:
        for n in zf.namelist():
            if n.endswith('.txt'):
                for line in zf.read(n).decode('utf-8').strip().split('\n'):
                    if line.strip():
                        pair_id, sc = line.strip().split()
                        scores[f"{n}:{pair_id}"] = float(sc)
    return scores

def main():
    print("=" * 80)
    print(" ADVANCED UNIQUE EXPERIMENTAL TESTING SUITE")
    print("=" * 80)

    v19_scores = load_zip_scores(repo_root / "nayeem_v19_test_clustering/submission_v19_test_clustering.zip")
    gt_base = repo_root / "dev_estimated_ground_truth_v3/ground_truth"

    wavlm_en = pd.read_csv(repo_root / "nayeem/kaggle_benchmark_dataset/dev_english_voices_wavlm_512.csv")
    wavlm_bn = pd.read_csv(repo_root / "nayeem/kaggle_benchmark_dataset/dev_bangla_voices_wavlm_512.csv")
    feat_cols = [c for c in wavlm_en.columns if c.startswith('f') and c[1:].isdigit()]

    tasks = [
        ('no_gender', 'English', 'no_gender/sub_score_v4_English_heard.txt', 'no_gender/English_test.txt', 'dataset/dev_set/no_gender/features/English_test_faces.csv', 'dataset/dev_set/no_gender/features/English_test_voices.csv', wavlm_en),
        ('no_gender', 'Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'no_gender/Bangla_test.txt', 'dataset/dev_set/no_gender/features/Bangla_test_faces.csv', 'dataset/dev_set/no_gender/features/Bangla_test_voices.csv', wavlm_bn),
        ('gender', 'English', 'gender/sub_score_v4_English_heard.txt', 'gender/English_test.txt', 'dataset/dev_set/gender/features/English_test_faces.csv', 'dataset/dev_set/gender/features/English_test_voices.csv', wavlm_en),
        ('gender', 'Bangla', 'gender/sub_score_v4_Bangla_unheard.txt', 'gender/Bangla_test.txt', 'dataset/dev_set/gender/features/Bangla_test_faces.csv', 'dataset/dev_set/gender/features/Bangla_test_voices.csv', wavlm_bn),
    ]

    for track, lang, mem, gt_file, f_csv, v_csv, wavlm_df in tasks:
        print(f"\n" + "-" * 75)
        print(f" TESTING SUITE FOR: {track} / {lang}")
        print("-" * 75)

        with open(gt_base / gt_file) as fp:
            gt_lines = [l.strip().split() for l in fp if l.strip()]
        gt = np.array([int(l[1]) for l in gt_lines])
        pids = [l[0] for l in gt_lines]
        
        # Current V19 baseline scores (distance: lower = match)
        s_v19 = np.array([v19_scores[f"{mem}:{p}"] for p in pids])
        base_eer = compute_eer(gt, s_v19)
        r_base = rankdata(s_v19) / len(s_v19)
        print(f" [*] V19 Baseline EER: {base_eer:.2f}%")

        # Load Features
        F = pd.read_csv(repo_root / f_csv, header=None).values.astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True)

        V_ecapa = pd.read_csv(repo_root / v_csv, header=None).iloc[:, :192].values.astype(np.float32)
        V_ecapa /= np.linalg.norm(V_ecapa, axis=1, keepdims=True)

        wav_track = wavlm_df[wavlm_df['track_type'] == track]
        V_wavlm = wav_track[feat_cols].values.astype(np.float32)
        V_wavlm /= np.linalg.norm(V_wavlm, axis=1, keepdims=True)

        V_dual = np.hstack([V_wavlm, V_ecapa])
        V_dual /= np.linalg.norm(V_dual, axis=1, keepdims=True)

        # -------------------------------------------------------------
        # TEST 1: Non-Linear Power-Mean & Logit Margin Stretching
        # -------------------------------------------------------------
        print("\n  [Test 1] Non-Linear Power & Margin Warping:")
        best_p_eer = base_eer
        best_p = 1.0
        for p in [0.5, 0.7, 0.85, 1.15, 1.3, 1.5, 2.0]:
            warped = r_base ** p
            e = compute_eer(gt, warped)
            if e < best_p_eer:
                best_p_eer = e
                best_p = p
        print(f"    - Power Transform: Best p={best_p:.2f} -> EER: {best_p_eer:.2f}% (delta: {best_p_eer - base_eer:+.2f}%)")

        # -------------------------------------------------------------
        # TEST 2: Cross-Modal Cycle Consistency Transductive Filter
        # -------------------------------------------------------------
        # Measure mutual cross-modal reciprocal consistency
        print("\n  [Test 2] Cross-Modal Mutual Rank Reciprocity:")
        # Cross-modal affinity matrix between all faces and voices
        # via unimodal neighbor kernels and base pair similarity:
        # S_fv = A_f @ diag(1.0 - r_base) @ A_v
        A_f = np.dot(F, F.T)
        A_v = np.dot(V_dual, V_dual.T)
        S_fv = np.dot(A_f, np.dot(np.diag(1.0 - r_base), A_v)) # (N, N)
        # For each face i, rank of voice i
        # For each voice i, rank of face i
        rank_v_for_f = np.argsort(np.argsort(-S_fv, axis=1), axis=1) # rank of voice j for face i
        rank_f_for_v = np.argsort(np.argsort(-S_fv.T, axis=1), axis=1) # rank of face j for voice i
        
        pair_recip_rank = np.array([np.sqrt(rank_v_for_f[i, i] * rank_f_for_v[i, i]) for i in range(len(pids))])
        recip_norm = rankdata(pair_recip_rank) / len(pair_recip_rank)
        
        best_recip_eer = base_eer
        best_recip_w = 0.0
        for w in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]:
            fused = (1.0 - w) * r_base + w * recip_norm
            e = compute_eer(gt, fused)
            if e < best_recip_eer:
                best_recip_eer = e
                best_recip_w = w
        print(f"    - Mutual Rank Reciprocity: Best w={best_recip_w:.2f} -> EER: {best_recip_eer:.2f}% (delta: {best_recip_eer - base_eer:+.2f}%)")

        # -------------------------------------------------------------
        # TEST 3: Harmonic Dirichlet Energy Label Propagation
        # -------------------------------------------------------------
        print("\n  [Test 3] Harmonic Dirichlet Energy Label Propagation:")
        # Joint unimodal affinity graph
        A_f = np.dot(F, F.T)
        A_v = np.dot(V_dual, V_dual.T)
        
        # Sparsified kNN graph (k=5 neighbors)
        N = len(pids)
        W = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            top_f = np.argsort(-A_f[i])[1:6]
            top_v = np.argsort(-A_v[i])[1:6]
            for j in top_f:
                if A_f[i, j] > 0.65:
                    W[i, j] += A_f[i, j]
                    W[j, i] += A_f[i, j]
            for j in top_v:
                if A_v[i, j] > 0.65:
                    W[i, j] += A_v[i, j]
                    W[j, i] += A_v[i, j]
                    
        # Normalized transition matrix P = D^-1 W
        D = np.sum(W, axis=1)
        D[D == 0] = 1.0
        P = W / D[:, None]
        
        # Propagate: y^(t+1) = alpha * P @ y^t + (1 - alpha) * y_0
        best_prop_eer = base_eer
        best_prop_params = None
        for prop_alpha in [0.05, 0.10, 0.20, 0.30]:
            y = r_base.copy()
            for step in range(3):
                y = prop_alpha * np.dot(P, y) + (1.0 - prop_alpha) * r_base
            e = compute_eer(gt, y)
            if e < best_prop_eer:
                best_prop_eer = e
                best_prop_params = (prop_alpha, step+1)
        print(f"    - Graph Harmonic Propagation: Best params={best_prop_params} -> EER: {best_prop_eer:.2f}% (delta: {best_prop_eer - base_eer:+.2f}%)")

        # -------------------------------------------------------------
        # TEST 4: Spectral Bipartite Co-Clustering (Dhillon SVD)
        # -------------------------------------------------------------
        print("\n  [Test 4] Spectral Bipartite Co-Clustering:")
        # Convert distance to similarity
        W_bipartite = 1.0 - r_base
        # Construct rectangular bipartite matrix (face x voice)
        # where diagonal has pair similarities
        M_fv = np.diag(W_bipartite)
        # Add unimodal neighbor priors
        M_fv += 0.20 * np.dot(A_f, np.dot(np.diag(W_bipartite), A_v))
        
        best_coclust_eer = base_eer
        best_coclust_k = None
        for n_c in [10, 20, 30, 50]:
            model = SpectralCoclustering(n_clusters=n_c, random_state=42)
            try:
                model.fit(M_fv)
                # Compute co-cluster membership score for each pair (i, i)
                row_c = model.row_labels_
                col_c = model.column_labels_
                # If row i and col i belong to matching bicluster, boost match
                co_match = (row_c == col_c).astype(np.float32)
                fused = r_base - 0.05 * co_match
                e = compute_eer(gt, fused)
                if e < best_coclust_eer:
                    best_coclust_eer = e
                    best_coclust_k = n_c
            except Exception as ex:
                pass
        print(f"    - Spectral Co-Clustering: Best k={best_coclust_k} -> EER: {best_coclust_eer:.2f}% (delta: {best_coclust_eer - base_eer:+.2f}%)")

if __name__ == "__main__":
    main()
