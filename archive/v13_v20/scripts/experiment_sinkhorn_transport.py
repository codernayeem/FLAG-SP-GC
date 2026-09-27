import os, sys, io, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import rankdata

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import (
    compute_eer,
    load_submission_dict,
    fit_calibration_models,
    predict_calibrated_eer
)

def sinkhorn_knopp(cost_matrix, reg=0.05, max_iter=100, tol=1e-6):
    """
    Solves entropy-regularized optimal transport between two uniform marginals:
    min <P, M> + reg * <P, log(P) - 1>
    s.t. P 1 = r, P^T 1 = c
    """
    K = cost_matrix.shape[0]
    r = np.ones(K) / K
    c = np.ones(K) / K
    
    # Kernel matrix
    M = cost_matrix - np.min(cost_matrix)
    K_mat = np.exp(-M / reg)
    
    u = np.ones(K) / K
    v = np.ones(K) / K
    
    for _ in range(max_iter):
        u_prev = u
        u = r / (np.dot(K_mat, v) + 1e-12)
        v = c / (np.dot(K_mat.T, u) + 1e-12)
        if np.max(np.abs(u - u_prev)) < tol:
            break
            
    P = np.dot(np.diag(u), np.dot(K_mat, np.diag(v)))
    return P

def run_sinkhorn_experiment():
    tracks = [
        ('no_gender', 'English', 'heard', 'no_gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/no_gender/features/English_test_faces.csv', 'nayeem/embeddings/dev_english_voices_wavlm_512.csv'),
        ('no_gender', 'Bangla', 'unheard', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/no_gender/features/Bangla_test_faces.csv', 'nayeem/embeddings/dev_bangla_voices_wavlm_512.csv'),
        ('gender', 'English', 'heard', 'gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/gender/features/English_test_faces.csv', 'nayeem/embeddings/dev_english_voices_wavlm_512.csv'),
        ('gender', 'Bangla', 'unheard', 'gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/gender/features/Bangla_test_faces.csv', 'nayeem/embeddings/dev_bangla_voices_wavlm_512.csv'),
    ]

    v10_zip = repo_root / "nayeem_v10_disentangled/submission_v10_superblend.zip"
    v13_zip = repo_root / "nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip"
    calibrators = fit_calibration_models()
    gt_base = repo_root / "dev_estimated_ground_truth_v3/ground_truth"

    print("=" * 80)
    print(" DIRECTION A: BIPARTITE OPTIMAL TRANSPORT (SINKHORN) MANIFOLD MATCHING ")
    print("=" * 80)

    best_res = None
    best_config = None
    best_scores = None

    # Load base scores
    base_data = {}
    for c_idx, (track, lang, cond, mem, f_csv, v_csv) in enumerate(tracks):
        v10_dict = load_submission_dict(v10_zip, mem)
        v13_dict = load_submission_dict(v13_zip, mem)
        pids = list(v10_dict.keys())
        sc_v10 = np.array([v10_dict[p] for p in pids])
        sc_v13 = np.array([v13_dict[p] for p in pids])

        f_feat = pd.read_csv(repo_root / f_csv, header=None).values.astype(np.float32)
        f_feat /= np.linalg.norm(f_feat, axis=1, keepdims=True)

        df_wav = pd.read_csv(repo_root / v_csv)
        v_feat = df_wav[df_wav['track_type'] == track].iloc[:, 4:].values.astype(np.float32)
        v_feat /= np.linalg.norm(v_feat, axis=1, keepdims=True)

        # Ground truth
        gt_file = gt_base / track / f"{lang}_test.txt"
        with open(gt_file) as fp:
            lines = [l.strip().split() for l in fp if l.strip()]
        y_true = [int(l[1]) for l in lines]

        base_data[mem] = {
            'pids': pids,
            'sc_v10': sc_v10,
            'sc_v13': sc_v13,
            'f_feat': f_feat,
            'v_feat': v_feat,
            'y_true': y_true
        }

    # Evaluate baseline
    v10_raw = [compute_eer(base_data[m]['y_true'], base_data[m]['sc_v10']) for _, _, _, m, _, _ in tracks]
    v13_raw = [compute_eer(base_data[m]['y_true'], base_data[m]['sc_v13']) for _, _, _, m, _, _ in tracks]
    print(f"[*] Baseline V10 Raw Proxy EER: {np.mean(v10_raw):.2f}%")
    print(f"[*] Baseline V13 Raw Proxy EER: {np.mean(v13_raw):.2f}%\n")

    # Grid search over K, reg, and alpha
    for K in [20, 25, 30, 35]:
        for reg in [0.01, 0.03, 0.05, 0.10]:
            for alpha in [0.20, 0.35, 0.50, 0.65]:
                new_scores = {}
                raw_eers = []

                for c_idx, (track, lang, cond, mem, _, _) in enumerate(tracks):
                    d = base_data[mem]
                    pids = d['pids']
                    sc = d['sc_v13'] # Build on top of V13 Prototype cluster!
                    f_feat = d['f_feat']
                    v_feat = d['v_feat']
                    y_true = d['y_true']

                    cluster_f = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average')
                    labels_f = cluster_f.fit_predict(f_feat)
                    
                    cluster_v = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average')
                    labels_v = cluster_v.fit_predict(v_feat)

                    # Cluster pair affinities
                    cluster_scores = defaultdict(list)
                    for i in range(len(pids)):
                        cluster_scores[(labels_f[i], labels_v[i])].append(sc[i])
                        
                    cost_matrix = np.ones((K, K), dtype=np.float32)
                    for j in range(K):
                        for k in range(K):
                            if (j, k) in cluster_scores:
                                cost_matrix[j, k] = 1.0 - np.mean(cluster_scores[(j, k)])
                            else:
                                cost_matrix[j, k] = 1.0

                    P = sinkhorn_knopp(cost_matrix, reg=reg)
                    ot_affinity = np.log(P + 1e-12)
                    ot_scores = np.array([ot_affinity[labels_f[i], labels_v[i]] for i in range(len(pids))])
                    
                    r_base = rankdata(sc) / len(sc)
                    r_ot = rankdata(ot_scores) / len(ot_scores)
                    
                    refined = (1.0 - alpha) * r_base + alpha * r_ot
                    new_scores[mem] = dict(zip(pids, refined))
                    raw_eers.append(compute_eer(y_true, refined))

                mean_proxy = np.mean(raw_eers)
                if best_res is None or mean_proxy < best_res:
                    best_res = mean_proxy
                    best_config = (K, reg, alpha)
                    best_scores = new_scores
                    print(f"  [NEW BEST SINKHORN] K={K:2d}, reg={reg:.2f}, alpha={alpha:.2f} -> Raw Avg EER: {best_res:.2f}% (Std_En: {raw_eers[0]:.2f}%, Std_Bn: {raw_eers[1]:.2f}%, Gen_En: {raw_eers[2]:.2f}%, Gen_Bn: {raw_eers[3]:.2f}%)")

    print("\n" + "=" * 80)
    print(f" OPTIMAL TRANSPORT TUNING COMPLETE! Best Config: K={best_config[0]}, reg={best_config[1]}, alpha={best_config[2]}")
    print(f" Best Raw Proxy Average EER: {best_res:.2f}%")
    print("=" * 80)

    # Build V16 package
    out_dir = repo_root / "nayeem_v16_optimal_transport"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "submission_v16_optimal_transport.zip"

    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, s_dict in best_scores.items():
            buf = io.StringIO()
            for p, s in s_dict.items():
                buf.write(f"{p} {s:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    print(f"\n[+] Built refined package: {out_zip} ({os.path.getsize(out_zip)} bytes)")
    res = predict_calibrated_eer(out_zip, calibrators)
    print("\n" + "=" * 80)
    print(" V16 OPTIMAL TRANSPORT (SINKHORN) ESTIMATOR REPORT")
    print("=" * 80)
    print(f" Official V10 CodaBench Real:     28.45%  -->  V16 Predicted Real: {res['calibrated_avg']:.2f}%")
    print(f" V10 Raw Proxy EER:                7.06%  -->  V16 Raw Proxy:     {res['raw_proxy_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m, _, _) in enumerate(tracks):
        print(f"  {t:<10} / {l:<7}: Raw={res['raw_cells'][i]:5.2f}% | Predicted Real={res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    run_sinkhorn_experiment()
